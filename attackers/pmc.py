import os
import random
import time
import torch
from torch import nn
from .vflbase import BaseVFL
import utils.datasets as datasets


class Flatten(nn.Module):
    """Flatten the input."""

    def __init__(self):
        super(Flatten, self).__init__()

    def forward(self, x):
        return x.view(x.size(0), -1)


class Completion(nn.Module):
    """Completion model with regularization to prevent overfitting."""

    def __init__(self, input_size, num_classes, dataset):
        super(Completion, self).__init__()
        if dataset == "cifar100":
            self.completion = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                Flatten(),
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Dropout(p=0.5),
                nn.Linear(128, num_classes),
            )
        else:
            self.completion = nn.Sequential(
                Flatten(),
                nn.Linear(input_size, 128),
                nn.ReLU(),
                nn.Dropout(p=0.5),
                nn.Linear(128, num_classes),
            )

    def forward(self, x):
        pred = self.completion(x)
        return pred


class Attacker(BaseVFL):
    """
    Passive model completion (PMC) with stricter held-out evaluation.
    """

    def __init__(self, args, model, train_dataset, test_dataset):
        super(Attacker, self).__init__(args, model, train_dataset, test_dataset)
        self.args = args
        print("Attacker: {} (Strict Evaluation Mode)".format(args.attack))

    def train(self):
        super().train()

    def test(self):
        super().test()

    def _amc_log(self, message):
        if self.args.attack == 'amc':
            print(message)

    def _unpack_cached_batch(self, batch_data):
        if len(batch_data) == 4:
            _, emb, _, labels = batch_data
            return emb, labels
        if len(batch_data) == 3:
            emb, _, labels = batch_data
            return emb, labels
        raise ValueError(
            "Unexpected cached completion batch format: expected 3 or 4 items, "
            f"got {len(batch_data)}."
        )

    def attack(self, init=False):
        """
        Train on a small randomly sampled auxiliary set.
        Evaluate on the remaining held-out samples.
        """
        attack_t0 = time.time()
        self._amc_log(
            "[AMC Debug] attack() entered | init={} | epoch={} | batch={}.".format(
                init,
                getattr(self, 'epoch', -1) + 1,
                getattr(self, 'batch_idx', -1) + 1,
            )
        )
        self.completion_models = []
        self.completion_optimizers = []
        self.completion_loss = torch.nn.CrossEntropyLoss()

        all_batches = sorted(
            [batch_file for batch_file in os.listdir(self.data_dir) if batch_file.endswith(".pt")]
        )
        if len(all_batches) == 0:
            self._amc_log("[AMC Debug] No cached batches found. attack() returns immediately.")
            return
        self._amc_log("[AMC Debug] Found {} cached batch files.".format(len(all_batches)))

        data = torch.load(os.path.join(self.data_dir, all_batches[0]), map_location="cpu")
        tmp_emb, tmp_labels = self._unpack_cached_batch(data)
        input_size_list = [
            tmp_emb[passive_id].reshape(tmp_emb[passive_id].shape[0], -1).shape[1]
            for passive_id in range(self.args.num_passive)
        ]
        num_classes = datasets.datasets_classes[self.args.dataset]
        self._amc_log(
            "[AMC Debug] Completion heads ready | classes={} | input_sizes={}.".format(
                num_classes, input_size_list
            )
        )

        for passive_id in range(self.args.num_passive):
            attack_model = Completion(input_size_list[passive_id], num_classes, self.args.dataset)
            self.completion_models.append(attack_model.to(self.device))
            self.completion_optimizers.append(
                torch.optim.Adam(
                    attack_model.parameters(),
                    lr=0.001,
                    weight_decay=1e-4,
                )
            )

        batch_sizes = {}
        sample_refs = []
        for file_idx, batch_file in enumerate(all_batches, start=1):
            batch_data = torch.load(os.path.join(self.data_dir, batch_file), map_location="cpu")
            _, labels = self._unpack_cached_batch(batch_data)
            batch_sizes[batch_file] = labels.size(0)
            sample_refs.extend((batch_file, idx) for idx in range(labels.size(0)))
            if self.args.attack == 'amc' and (file_idx % 100 == 0 or file_idx == len(all_batches)):
                print(
                    "[AMC Debug] Cache scan progress: {}/{} files | collected samples={}.".format(
                        file_idx, len(all_batches), len(sample_refs)
                    )
                )

        total_samples = len(sample_refs)
        if total_samples == 0:
            self._amc_log("[AMC Debug] Cached sample count is zero. attack() returns immediately.")
            return

        if self.args.completion_aux_num_labels > 0:
            num_train_samples = min(total_samples, self.args.completion_aux_num_labels)
            sampling_desc = "{} samples".format(num_train_samples)
        else:
            num_train_samples = min(
                total_samples,
                max(1, int(total_samples * self.args.completion_aux_ratio))
            )
            sampling_desc = "{:.3%} of stored samples ({} / {})".format(
                self.args.completion_aux_ratio,
                num_train_samples,
                total_samples
            )

        rng = random.Random(self.args.completion_aux_seed)
        selected_refs = rng.sample(sample_refs, num_train_samples)
        aux_by_batch = {}
        for batch_file, idx in selected_refs:
            aux_by_batch.setdefault(batch_file, []).append(idx)

        print("Completion auxiliary sampling: random {}.".format(sampling_desc))
        if self.args.attack == 'amc':
            print(
                "[AMC Debug] Cached batches: {} | Total cached samples: {} | Aux samples: {}".format(
                    len(all_batches), total_samples, num_train_samples
                )
            )

        for passive_id in range(self.args.num_passive):
            self.completion_models[passive_id].train()
            if self.args.attack == 'amc':
                print("[AMC Debug] Passive {} completion training start.".format(passive_id))

            for epoch_idx in range(self.args.attack_model_epochs):
                for aux_idx, (batch_file, sample_indices) in enumerate(aux_by_batch.items(), start=1):
                    batch_data = torch.load(os.path.join(self.data_dir, batch_file), map_location="cpu")
                    emb, labels = self._unpack_cached_batch(batch_data)

                    idx_tensor = torch.tensor(sample_indices, dtype=torch.long)
                    emb_gpu = emb[passive_id].index_select(0, idx_tensor).to(self.device)
                    labels_gpu = labels.index_select(0, idx_tensor).to(self.device)

                    pred = self.completion_models[passive_id](emb_gpu)
                    loss = self.completion_loss(pred, labels_gpu)
                    self.completion_optimizers[passive_id].zero_grad()
                    loss.backward()
                    self.completion_optimizers[passive_id].step()
                    if self.args.attack == 'amc' and (aux_idx % 20 == 0 or aux_idx == len(aux_by_batch)):
                        print(
                            "[AMC Debug] Passive {} completion epoch {}/{} progress: {}/{} aux batches | loss={:.6f}.".format(
                                passive_id,
                                epoch_idx + 1,
                                self.args.attack_model_epochs,
                                aux_idx,
                                len(aux_by_batch),
                                loss.item(),
                            )
                        )

                if self.args.attack == 'amc':
                    print(
                        "[AMC Debug] Passive {} completion epoch {}/{} done.".format(
                            passive_id, epoch_idx + 1, self.args.attack_model_epochs
                        )
                    )

        tot_acc = []
        for passive_id in range(self.args.num_passive):
            self.completion_models[passive_id].eval()
            correct = 0
            test_samples_count = 0
            if self.args.attack == 'amc':
                print("[AMC Debug] Passive {} held-out evaluation start.".format(passive_id))

            with torch.no_grad():
                for eval_idx, batch_file in enumerate(all_batches, start=1):
                    batch_data = torch.load(os.path.join(self.data_dir, batch_file), map_location="cpu")
                    emb, labels = self._unpack_cached_batch(batch_data)

                    holdout_mask = torch.ones(batch_sizes[batch_file], dtype=torch.bool)
                    for idx in aux_by_batch.get(batch_file, []):
                        holdout_mask[idx] = False
                    if not torch.any(holdout_mask):
                        continue

                    idx_tensor = holdout_mask.nonzero(as_tuple=False).squeeze(1)
                    emb_gpu = emb[passive_id].index_select(0, idx_tensor).to(self.device)
                    labels_gpu = labels.index_select(0, idx_tensor).to(self.device)

                    preds = self.completion_models[passive_id](emb_gpu)
                    correct += preds.argmax(dim=1).eq(labels_gpu).sum().item()
                    test_samples_count += labels_gpu.size(0)
                    if self.args.attack == 'amc' and (eval_idx % 100 == 0 or eval_idx == len(all_batches)):
                        print(
                            "[AMC Debug] Passive {} held-out progress: {}/{} files | samples={} | running_acc={:.2f}%.".format(
                                passive_id,
                                eval_idx,
                                len(all_batches),
                                test_samples_count,
                                100.0 * correct / max(1, test_samples_count),
                            )
                        )

            acc = 100.0 * correct / max(1, test_samples_count)
            tot_acc.append(acc)
            print(
                "Average Attack Accuracy of Passive {} (Held-out Test Set): {:.2f}%".format(
                    passive_id, acc
                )
            )

        self.metrics.attack_acc.append(tot_acc)
        self.metrics.write()
        self._amc_log(
            "[AMC Debug] attack() finished in {:.2f}s.".format(time.time() - attack_t0)
        )
