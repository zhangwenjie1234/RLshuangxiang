import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, TensorDataset, random_split

from .vflbase import BaseVFL

try:
    import pytorch_ssim
except ImportError:
    pytorch_ssim = None


def TV(x):
    batch_size = x.size(0)
    h_x, w_x = x.size(2), x.size(3)
    count_h = x[:, :, 1:, :].numel()
    count_w = x[:, :, :, 1:].numel()
    h_tv = torch.pow(x[:, :, 1:, :] - x[:, :, : h_x - 1, :], 2).sum()
    w_tv = torch.pow(x[:, :, :, 1:] - x[:, :, :, : w_x - 1], 2).sum()
    return 2 * (h_tv / count_h + w_tv / count_w) / batch_size


def l2loss(x):
    return (x ** 2).mean()


def get_PSNR(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse.item() == 0:
        return torch.tensor(100.0, device=img1.device)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


class VectorFIADecoder(nn.Module):
    def __init__(self, input_dim, image_shape):
        super().__init__()
        output_dim = int(np.prod(image_shape))
        hidden_dim = max(512, min(2048, input_dim * 2))
        self.image_shape = tuple(image_shape)
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        out = self.model(x)
        return out.view(x.size(0), *self.image_shape)


class ConvFIADecoder(nn.Module):
    def __init__(self, input_shape, output_nc):
        super().__init__()
        input_nc = input_shape[0]
        self.model = nn.Sequential(
            nn.ConvTranspose2d(input_nc, 128, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, output_nc, 4, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.model(x)


class SpatialVectorFIADecoder(nn.Module):
    def __init__(self, input_dim, image_shape):
        super().__init__()
        self.image_shape = tuple(image_shape)
        output_dim = int(np.prod(image_shape))
        if input_dim != output_dim:
            raise ValueError(
                f"SpatialVectorFIADecoder requires input_dim == output_dim, got {input_dim} and {output_dim}"
            )

        channels = self.image_shape[0]
        self.project = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(inplace=True),
            nn.Linear(input_dim, input_dim),
            nn.ReLU(inplace=True),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        out = self.project(x)
        out = out.view(x.size(0), *self.image_shape)
        return self.refine(out)


class Attacker(BaseVFL):
    def __init__(self, args, model, train_dataset, test_dataset):
        super().__init__(args, model, train_dataset, test_dataset)
        self.fia_mode = getattr(args, "fia_mode", "optimization")
        self.fia_has_run_final = False
        self.decoder_model = None
        self.decoder_ckpt_path = os.path.join(self.log_dir, "ressfl_fia_decoder.pt")
        self.fia_res_dir = os.path.join(
            self.output_root,
            "fia_results",
            self.args.dataset,
            self.fia_mode,
        )
        os.makedirs(self.fia_res_dir, exist_ok=True)
        print(f"Attacker: ResSFL FIA (Mode: {self.fia_mode})")

    def _build_visual_grid(self, image_batch, max_samples, vis_scale, vis_padding):
        vis_batch = image_batch[:max_samples].detach().cpu()
        if vis_scale > 1:
            vis_batch = F.interpolate(vis_batch, scale_factor=vis_scale, mode="nearest")

        vis_grid = torchvision.utils.make_grid(
            vis_batch,
            nrow=max_samples,
            padding=vis_padding,
            pad_value=1.0,
        )
        return vis_grid

    def _save_reconstruction_visuals(self, reconstructed, real_img, prefix, batch_idx, full_img=None):
        save_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        os.makedirs(self.fia_res_dir, exist_ok=True)

        num_samples = int(getattr(self.args, "fia_save_num_samples", 6))
        if reconstructed.dim() != 4 or real_img.dim() != 4:
            return

        batch_size = min(reconstructed.size(0), real_img.size(0))
        if batch_size <= 0:
            return

        vis_scale = max(1, int(getattr(self.args, "fia_vis_scale", 12)))
        vis_padding = max(0, int(getattr(self.args, "fia_vis_padding", 8)))
        group_size = max(1, num_samples) if num_samples > 0 else min(6, batch_size)
        max_groups = int(getattr(self.args, "fia_save_num_groups", 1))
        num_groups = min(max_groups, int(np.ceil(batch_size / group_size)))

        for group_idx in range(num_groups):
            start_idx = group_idx * group_size
            end_idx = min(start_idx + group_size, batch_size)
            if start_idx >= end_idx:
                break

            recon_slice = reconstructed[start_idx:end_idx]
            real_slice = real_img[start_idx:end_idx]
            full_slice = None if full_img is None else full_img[start_idx:end_idx]
            current_group_size = end_idx - start_idx
            base_name = f"{prefix}_P{self.args.attack_id}_B{batch_idx}_G{group_idx}_{save_tag}"

            recon_grid = self._build_visual_grid(
                recon_slice,
                max_samples=current_group_size,
                vis_scale=vis_scale,
                vis_padding=vis_padding,
            )
            real_grid = self._build_visual_grid(
                real_slice,
                max_samples=current_group_size,
                vis_scale=vis_scale,
                vis_padding=vis_padding,
            )

            torchvision.utils.save_image(
                recon_grid,
                os.path.join(self.fia_res_dir, f"{base_name}_recon.jpg"),
            )
            torchvision.utils.save_image(
                real_grid,
                os.path.join(self.fia_res_dir, f"{base_name}_real.jpg"),
            )
            if full_slice is not None and full_slice.dim() == 4:
                full_grid = self._build_visual_grid(
                    full_slice,
                    max_samples=current_group_size,
                    vis_scale=vis_scale,
                    vis_padding=vis_padding,
                )
                torchvision.utils.save_image(
                    full_grid,
                    os.path.join(self.fia_res_dir, f"{base_name}_full.jpg"),
                )

    def _list_data_files(self):
        return sorted(
            [
                file_name
                for file_name in os.listdir(self.data_dir)
                if file_name.endswith(".pt")
            ]
        )

    def _load_batch(self, batch_file):
        data_list, emb_list, _, labels = torch.load(
            os.path.join(self.data_dir, batch_file),
            map_location="cpu",
        )
        real_img = data_list[self.args.attack_id].float().to(self.device)
        target_emb = emb_list[self.args.attack_id].float().to(self.device)
        full_img = self._recover_full_image(data_list)
        return real_img, target_emb, full_img, labels.to(self.device)

    def _recover_full_image(self, data_list):
        if not data_list:
            return None
        if self.args.division_mode != "vertical":
            return None

        sample_tensor = data_list[0]
        if not isinstance(sample_tensor, torch.Tensor) or sample_tensor.dim() != 4:
            return None

        if self.args.dataset == "criteo":
            return None

        try:
            full_img = torch.cat([party.float() for party in data_list], dim=3)
        except RuntimeError:
            return None
        return full_img.to(self.device)

    def _select_data_files(self, data_files):
        max_batches = int(getattr(self.args, "fia_max_batches", -1))
        if max_batches <= 0 or len(data_files) <= max_batches:
            print(f"[ResSFL FIA] Using all {len(data_files)} cached batches.")
            return data_files

        selected_indices = np.linspace(
            0, len(data_files) - 1, num=max_batches, dtype=int
        )
        selected_files = [data_files[idx] for idx in selected_indices]
        print(
            f"[ResSFL FIA] Using {len(selected_files)}/{len(data_files)} cached batches "
            "for attack evaluation."
        )
        return selected_files

    def _build_decoder(self, sample_emb, sample_img):
        if sample_emb.dim() == 2:
            if sample_emb.shape[1] == int(np.prod(sample_img.shape[1:])):
                return SpatialVectorFIADecoder(sample_emb.shape[1], sample_img.shape[1:])
            return VectorFIADecoder(sample_emb.shape[1], sample_img.shape[1:])
        if sample_emb.dim() == 4:
            return ConvFIADecoder(sample_emb.shape[1:], sample_img.shape[1])
        raise ValueError(
            f"Unsupported embedding shape for FIA decoder: {tuple(sample_emb.shape)}"
        )

    def _build_decoder_dataloaders(self, data_files):
        img_list = []
        emb_list = []
        for batch_file in data_files:
            imgs, embs, _, _ = self._load_batch(batch_file)
            img_list.append(imgs.detach().cpu())
            emb_list.append(embs.detach().cpu())

        imgs_all = torch.cat(img_list, dim=0).float()
        embs_all = torch.cat(emb_list, dim=0).float()
        dataset = TensorDataset(embs_all, imgs_all)

        if len(dataset) < 2:
            raise RuntimeError("Decoder FIA requires at least two samples to create a train/validation split.")

        val_ratio = float(getattr(self.args, "fia_decoder_val_ratio", 0.2))
        val_size = max(1, int(len(dataset) * val_ratio))
        train_size = len(dataset) - val_size
        if train_size <= 0:
            train_size = len(dataset) - 1
            val_size = 1

        split_seed = int(getattr(self.args, "completion_aux_seed", 0))
        split_generator = torch.Generator().manual_seed(split_seed)
        train_dataset, val_dataset = random_split(
            dataset,
            [train_size, val_size],
            generator=split_generator,
        )

        batch_size = max(1, int(getattr(self.args, "fia_decoder_batch_size", 32)))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader, imgs_all[0:1], embs_all[0:1]

    def _collect_metrics(self, reconstructed, real_img, mse_criterion):
        mse_value = mse_criterion(reconstructed, real_img).item()
        return mse_value

    def attack(self, init=False):
        data_files = self._list_data_files()
        if not data_files:
            print("[ResSFL FIA] No cached attack data found, skipping.")
            return
        data_files = self._select_data_files(data_files)

        if self.fia_mode == "optimization":
            self._run_optimization_fia(data_files)
        elif self.fia_mode == "decoder":
            if init or self.decoder_model is None:
                self._train_decoder(data_files)
            self._run_decoder_fia(data_files)
        else:
            raise ValueError(f"Unsupported fia_mode: {self.fia_mode}")
        self.fia_has_run_final = True

    def _run_optimization_fia(self, data_files):
        print("[ResSFL FIA] Iterative Optimization Running...")
        criterion = nn.MSELoss().to(self.device)
        steps = max(1, int(getattr(self.args, "fia_opt_steps", 200)))
        lr = float(getattr(self.args, "fia_opt_lr", 0.03))
        tv_weight = float(getattr(self.args, "fia_tv_weight", 0.001))
        l2_weight = float(getattr(self.args, "fia_l2_weight", 1e-6))
        progress_interval = max(1, int(getattr(self.args, "fia_progress_interval", 10)))
        print(
            f"[ResSFL FIA] Reconstructing {len(data_files)} cached batches "
            f"with {steps} optimization steps each."
        )
        print(
            f"[ResSFL FIA] Optimizer settings: lr={lr:.5f}, "
            f"tv_weight={tv_weight:.6f}, l2_weight={l2_weight:.6f}"
        )

        all_mse = []
        self.model.passive[self.args.attack_id].eval()

        for batch_idx, batch_file in enumerate(data_files):
            real_img, target_emb, full_img, _ = self._load_batch(batch_file)
            fake_logits = torch.randn_like(real_img, requires_grad=True, device=self.device)
            optimizer = torch.optim.Adam([fake_logits], lr=lr)

            for _ in range(steps):
                optimizer.zero_grad()
                fake_img = torch.sigmoid(fake_logits)
                fake_emb = self.model.passive[self.args.attack_id](fake_img)
                loss = criterion(fake_emb, target_emb)
                if fake_img.dim() == 4 and (tv_weight > 0.0 or l2_weight > 0.0):
                    if tv_weight > 0.0:
                        loss = loss + tv_weight * TV(fake_img)
                    if l2_weight > 0.0:
                        loss = loss + l2_weight * l2loss(fake_img)
                loss.backward()
                optimizer.step()

            reconstructed = torch.sigmoid(fake_logits).detach()
            mse_value = self._collect_metrics(reconstructed, real_img, criterion)
            all_mse.append(mse_value)

            if batch_idx == 0:
                self._save_reconstruction_visuals(
                    reconstructed,
                    real_img,
                    prefix="fia_opt",
                    batch_idx=batch_idx,
                    full_img=full_img,
                )

            if (
                (batch_idx + 1) % progress_interval == 0
                or (batch_idx + 1) == len(data_files)
            ):
                avg_mse = float(np.mean(all_mse))
                print(
                    f"[ResSFL FIA] Progress {batch_idx + 1}/{len(data_files)} "
                    f"| Running Avg MSE: {avg_mse:.6f}"
                )

        mean_mse = float(np.mean(all_mse))
        print(f"[FIA Result][Optimization] Average Reconstruction MSE: {mean_mse:.6f}")
        self.metrics.attack_mse.append(mean_mse)
        self.metrics.write()

    def _train_decoder(self, data_files):
        print(f"[ResSFL FIA] Training Decoder on {len(data_files)} cached batches...")
        train_loader, val_loader, sample_img, sample_emb = self._build_decoder_dataloaders(data_files)
        self.decoder_model = self._build_decoder(sample_emb, sample_img).to(self.device)

        optimizer = torch.optim.Adam(
            self.decoder_model.parameters(),
            lr=float(getattr(self.args, "fia_decoder_lr", getattr(self.args, "lr_attack_model", 1e-3))),
        )
        criterion = nn.MSELoss().to(self.device)
        num_epochs = max(1, int(getattr(self.args, "fia_decoder_epochs", getattr(self.args, "attack_model_epochs", 10))))
        best_val_loss = float("inf")
        best_state_dict = None

        for epoch in range(num_epochs):
            train_loss_total = 0.0
            train_batches = 0
            self.decoder_model.train()
            for embs, imgs in train_loader:
                embs = embs.to(self.device)
                imgs = imgs.to(self.device)
                out = self.decoder_model(embs)
                loss = criterion(out, imgs)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss_total += loss.item()
                train_batches += 1

            avg_train_loss = train_loss_total / max(1, train_batches)

            self.decoder_model.eval()
            val_loss_total = 0.0
            val_batches = 0
            with torch.no_grad():
                for embs, imgs in val_loader:
                    embs = embs.to(self.device)
                    imgs = imgs.to(self.device)
                    out = self.decoder_model(embs)
                    val_loss_total += criterion(out, imgs).item()
                    val_batches += 1

            avg_val_loss = val_loss_total / max(1, val_batches)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_state_dict = {
                    key: value.detach().cpu().clone()
                    for key, value in self.decoder_model.state_dict().items()
                }

            print(
                f"[ResSFL FIA] Decoder Epoch {epoch + 1}/{num_epochs} "
                f"Train MSE: {avg_train_loss:.6f} | Val MSE: {avg_val_loss:.6f}"
            )

        if best_state_dict is not None:
            self.decoder_model.load_state_dict(best_state_dict)
            torch.save(best_state_dict, self.decoder_ckpt_path)
        else:
            torch.save(self.decoder_model.state_dict(), self.decoder_ckpt_path)
        print(f"[ResSFL FIA] Decoder checkpoint saved to {self.decoder_ckpt_path}")

    def _run_decoder_fia(self, data_files):
        if self.decoder_model is None:
            sample_img, sample_emb, _, _ = self._load_batch(data_files[0])
            self.decoder_model = self._build_decoder(sample_emb, sample_img).to(self.device)
            if os.path.exists(self.decoder_ckpt_path):
                state_dict = torch.load(self.decoder_ckpt_path, map_location=self.device)
                self.decoder_model.load_state_dict(state_dict)
            else:
                raise RuntimeError(
                    "Decoder FIA requested before decoder training completed."
                )

        print(
            f"[ResSFL FIA] Decoder-based Inference Running on {len(data_files)} cached batches..."
        )
        criterion = nn.MSELoss().to(self.device)
        all_mse = []
        self.decoder_model.eval()
        progress_interval = max(1, int(getattr(self.args, "fia_progress_interval", 10)))

        with torch.no_grad():
            for batch_idx, batch_file in enumerate(data_files):
                real_img, target_emb, full_img, _ = self._load_batch(batch_file)
                reconstructed = self.decoder_model(target_emb)

                mse_value = self._collect_metrics(reconstructed, real_img, criterion)
                all_mse.append(mse_value)

                if batch_idx == 0:
                    self._save_reconstruction_visuals(
                        reconstructed,
                        real_img,
                        prefix="fia_decoder",
                        batch_idx=batch_idx,
                        full_img=full_img,
                    )

                if (
                    (batch_idx + 1) % progress_interval == 0
                    or (batch_idx + 1) == len(data_files)
                ):
                    avg_mse = float(np.mean(all_mse))
                    print(
                        f"[ResSFL FIA] Progress {batch_idx + 1}/{len(data_files)} "
                        f"| Running Avg MSE: {avg_mse:.6f}"
                    )

        mean_mse = float(np.mean(all_mse))
        print(f"[FIA Result][Decoder] Average Reconstruction MSE: {mean_mse:.6f}")
        self.metrics.attack_mse.append(mean_mse)
        self.metrics.write()
