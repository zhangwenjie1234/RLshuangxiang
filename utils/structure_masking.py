import torch
import torch.nn.functional as F
import numpy as np
import utils.dp as dp


class StructureMasker:
    """
    Auxiliary-data-calibrated structural masker.

    The masking prior is calibrated once on an auxiliary held-out validation
    split and then fixed during private training, so private train batches no
    longer update the structure prior online.
    """

    def __init__(self, args, vflbase_instance, num_groups=16):
        self.args = args
        self.vflbase = vflbase_instance
        self.num_groups = num_groups

        self.importance_accumulators = {}
        self.warmup_counts = {}
        self.static_importance = {}
        self.party_importance_scores = {}

    def _accumulate_importance(self, party_id, output):
        device = output.device
        _, d = output.shape

        if party_id not in self.importance_accumulators:
            self.importance_accumulators[party_id] = torch.zeros(d, device=device)
            self.warmup_counts[party_id] = 0

        out_norm = F.normalize(output, p=2, dim=1)
        s_base = torch.mm(out_norm, out_norm.t())

        group_size = max(1, d // self.num_groups)
        step_importance = torch.zeros(d, device=device)

        for g in range(self.num_groups):
            start = g * group_size
            end = (g + 1) * group_size if g < self.num_groups - 1 else d
            if start >= d:
                break

            masked_out = output.clone()
            masked_out[:, start:end] = 0.0
            masked_norm = F.normalize(masked_out, p=2, dim=1)
            s_masked = torch.mm(masked_norm, masked_norm.t())
            degradation = torch.mean(torch.abs(s_base - s_masked))
            step_importance[start:end] = degradation

        self.importance_accumulators[party_id] += step_importance
        self.warmup_counts[party_id] += 1

    def _finalize_static_importance(self, party_id):
        if party_id in self.static_importance:
            return
        if party_id not in self.importance_accumulators:
            return

        avg_importance = self.importance_accumulators[party_id] / max(1, self.warmup_counts[party_id])
        self.party_importance_scores[party_id] = float(avg_importance.mean().item())
        imp_min, imp_max = avg_importance.min(), avg_importance.max()
        if imp_max - imp_min < 1e-8:
            norm_importance = torch.ones_like(avg_importance) * 0.5
        else:
            norm_importance = (avg_importance - imp_min) / (imp_max - imp_min)

        self.static_importance[party_id] = norm_importance
        print(f"  [Structure Masker] Party {party_id} auxiliary structure importance locked!")

    def calibrate_from_aux_data(self, aux_dataset, model, device, max_batches=None):
        if not getattr(self.args, "rl", False):
            return
        if aux_dataset is None or len(aux_dataset) == 0:
            return

        self.importance_accumulators = {}
        self.warmup_counts = {}
        self.static_importance = {}
        self.party_importance_scores = {}

        was_training_model = model.training
        was_training_active = model.active.training
        passive_training_flags = [module.training for module in model.passive]

        model.eval()
        model.active.eval()
        for module in model.passive:
            module.eval()

        total_batches = len(aux_dataset) if max_batches is None else min(len(aux_dataset), max_batches)
        with torch.no_grad():
            for batch_idx, batch_data in enumerate(aux_dataset):
                if batch_idx >= total_batches:
                    break
                data, _ = batch_data
                data = [d.to(device) for d in data]
                emb, _, _ = model(data)
                for party_id, output in enumerate(emb):
                    self._accumulate_importance(party_id, output.detach())

        for party_id in range(self.vflbase.args.num_passive):
            self._finalize_static_importance(party_id)

        model.train(was_training_model)
        model.active.train(was_training_active)
        for module, was_training in zip(model.passive, passive_training_flags):
            module.train(was_training)

    def calibrate_from_public_data(self, public_dataset, model, device, max_batches=None):
        # Backward-compatible wrapper: the caller may still use the old method
        # name while the semantics are now "auxiliary held-out validation data".
        self.calibrate_from_aux_data(public_dataset, model, device, max_batches=max_batches)

    def get_party_importance_scores(self, num_parties):
        scores = []
        for party_id in range(num_parties):
            scores.append(float(self.party_importance_scores.get(party_id, 0.0)))
        return scores

    def estimate_keep_rate(self, party_id):
        if not getattr(self.args, "rl", False):
            return 1.0
        return float(np.clip(getattr(self.vflbase, "q_forward_fixed", 0.3), 1e-6, 1.0))

    def _get_fixed_forward_keep_prob(self, party_id, output):
        target_keep = float(np.clip(getattr(self.vflbase, "q_forward_fixed", 0.3), 1e-6, 1.0))
        if target_keep >= 1.0 - 1e-8:
            return torch.ones_like(output)
        if output.dim() != 2 or party_id not in self.static_importance:
            return torch.full_like(output, target_keep)

        norm_importance = self.static_importance[party_id].to(output.device)
        weights = norm_importance + 1e-3
        weights = weights / (weights.mean() + 1e-8)
        keep_prob = target_keep * weights
        keep_prob = torch.clamp(keep_prob, min=min(0.05, target_keep), max=1.0)
        mean_keep = keep_prob.mean()
        if mean_keep.item() > 1e-8:
            keep_prob = torch.clamp(keep_prob * (target_keep / mean_keep), min=min(0.05, target_keep), max=1.0)
        return keep_prob.expand_as(output)

    def get_hook(self, party_id):
        def hook(module, input, output):
            if not getattr(self.args, "rl", False):
                return output

            forward_plan = getattr(self.vflbase, "current_forward_defense_plan", None)
            if forward_plan is None or party_id not in forward_plan:
                return output

            self.vflbase.current_forward_defense_stats.setdefault(party_id, {})

            plan = forward_plan[party_id]
            if plan.get("enabled", False):
                output, forward_stats = dp.dp_forward_perturb_adaptive(
                    output,
                    passive_id=party_id,
                    epsilon=plan.get("epsilon", 0.0),
                    device=output.device,
                    norm_tracker=getattr(self.vflbase, "forward_norm_tracker", None),
                    initial_clip=plan.get("initial_clip", 1.0),
                )
                self.vflbase.current_forward_defense_stats[party_id].update(forward_stats)

            keep_prob = self._get_fixed_forward_keep_prob(party_id, output)
            mask = torch.bernoulli(keep_prob).to(output.device)
            # Match the backward path's post-noise sparsification behavior:
            # zero out a subset of released coordinates without re-scaling the
            # surviving ones, so we do not amplify forward noise after masking.
            masked_output = output * mask
            if party_id in self.vflbase.current_forward_defense_stats:
                self.vflbase.current_forward_defense_stats[party_id]["mask_keep_prob"] = float(keep_prob.mean().item())
                self.vflbase.current_forward_defense_stats[party_id]["mask_realized_keep"] = float(mask.float().mean().item())
            return masked_output

        return hook
