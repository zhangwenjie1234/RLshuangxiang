import numpy as np
import torch
import torch.nn.functional as F


def compute_dimension_normalized_l2_score(tensor, l2_value=None):
    if tensor is None:
        return 0.0
    dim = max(int(tensor.numel()), 1)
    norm_value = float(l2_value) if l2_value is not None else float(torch.norm(tensor, p=2).item())
    return norm_value / np.sqrt(dim)


def normalize_party_scores(raw_scores):
    if len(raw_scores) == 0:
        return []
    scores = np.array(raw_scores, dtype=np.float64)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    mean_score = float(np.mean(scores))
    if mean_score <= 1e-12:
        return [1.0 for _ in raw_scores]
    return (scores / (mean_score + 1e-12)).tolist()


def compute_noisy_l2_base_score(stats):
    return compute_dimension_normalized_l2_score(
        stats["released_grad"],
        l2_value=stats["debiased_norm"],
    )


def compute_clean_aux_embedding_scores(vfl, max_batches=None):
    if len(vfl.aux_val_dataset) == 0:
        return None

    was_training_model = vfl.model.training
    was_training_active = vfl.model.active.training
    passive_training_flags = [module.training for module in vfl.model.passive]

    vfl.model.eval()
    vfl.model.active.eval()
    for module in vfl.model.passive:
        module.eval()

    party_features = [[] for _ in range(vfl.args.num_passive)]
    label_list = []

    try:
        with torch.no_grad():
            for batch_idx, batch_data in enumerate(vfl.aux_val_dataset):
                if max_batches is not None and batch_idx >= max_batches:
                    break

                data, labels = batch_data
                data = [d.to(vfl.device) for d in data]
                emb, _, _ = vfl.model(data)

                for passive_id in range(vfl.args.num_passive):
                    feature = emb[passive_id].detach().reshape(emb[passive_id].shape[0], -1).cpu()
                    party_features[passive_id].append(feature)
                label_list.append(labels.detach().cpu())
    finally:
        vfl.model.train(was_training_model)
        vfl.model.active.train(was_training_active)
        for module, was_training in zip(vfl.model.passive, passive_training_flags):
            module.train(was_training)

    if len(label_list) == 0:
        return None

    labels_all = torch.cat(label_list, dim=0).long()
    scores = []
    for passive_id in range(vfl.args.num_passive):
        if len(party_features[passive_id]) == 0:
            scores.append(0.0)
            continue

        features = torch.cat(party_features[passive_id], dim=0).float()
        features = F.normalize(features, p=2, dim=1)
        centroids = []
        valid_classes = []
        for class_idx in range(vfl.num_classes):
            class_mask = labels_all == class_idx
            if not torch.any(class_mask):
                continue
            class_feature = features[class_mask]
            centroid = class_feature.mean(dim=0, keepdim=True)
            centroid = F.normalize(centroid, p=2, dim=1)
            centroids.append(centroid)
            valid_classes.append(class_idx)

        if len(centroids) < 2:
            scores.append(0.0)
            continue

        centroid_tensor = torch.cat(centroids, dim=0)
        similarity = torch.mm(features, centroid_tensor.t())
        pred_indices = similarity.argmax(dim=1).tolist()
        pred_labels = torch.tensor(
            [valid_classes[idx] for idx in pred_indices],
            dtype=labels_all.dtype,
        )
        accuracy = pred_labels.eq(labels_all).float().mean().item()
        scores.append(100.0 * accuracy)

    return scores


def build_canonical_aux_identification(vfl, max_batches=None):
    clean_embedding_scores = compute_clean_aux_embedding_scores(vfl, max_batches=max_batches)

    if clean_embedding_scores is None:
        clean_embedding_scores = [0.0 for _ in range(vfl.args.num_passive)]

    clean_norm = normalize_party_scores(clean_embedding_scores)
    canonical_scores = clean_norm.copy()

    vfl.canonical_id_scores = canonical_scores
    vfl.canonical_id_details = {
        "clean_embedding_scores": clean_embedding_scores,
        "clean_norm": clean_norm,
        "canonical_norm": normalize_party_scores(canonical_scores),
    }
    return canonical_scores


def calculate_public_main_task_acc(vfl, ref_batch_idx=0):
    if len(vfl.public_val_dataset) == 0:
        return 0.0

    public_batch = vfl.public_val_dataset[ref_batch_idx % len(vfl.public_val_dataset)]
    data, labels = public_batch
    data = [d.to(vfl.device) for d in data]
    labels = labels.to(vfl.device)

    was_training_model = vfl.model.training
    was_training_active = vfl.model.active.training
    passive_training_flags = [module.training for module in vfl.model.passive]

    vfl.model.eval()
    vfl.model.active.eval()
    for module in vfl.model.passive:
        module.eval()

    with torch.no_grad():
        _, _, pred = vfl.model(data)
        public_acc = vfl._calculate_main_task_acc(pred, labels)

    vfl.model.train(was_training_model)
    vfl.model.active.train(was_training_active)
    for module, was_training in zip(vfl.model.passive, passive_training_flags):
        module.train(was_training)

    return public_acc


def calculate_public_party_grad_norms(vfl, ref_batch_idx=0):
    if len(vfl.public_val_dataset) == 0:
        return [1.0 for _ in range(vfl.args.num_passive)]

    public_batch = vfl.public_val_dataset[ref_batch_idx % len(vfl.public_val_dataset)]
    data, labels = public_batch
    data = [d.to(vfl.device) for d in data]
    labels = labels.to(vfl.device)

    was_training_model = vfl.model.training
    was_training_active = vfl.model.active.training
    passive_training_flags = [module.training for module in vfl.model.passive]

    vfl.model.eval()
    vfl.model.active.eval()
    for module in vfl.model.passive:
        module.eval()

    emb, _, pred = vfl.model(data)
    loss = vfl.loss(pred, labels)
    grad = torch.autograd.grad(loss, emb, retain_graph=False, create_graph=False)
    grad_norms = [max(torch.norm(g, p=2).item(), 1e-8) for g in grad]

    vfl.model.train(was_training_model)
    vfl.model.active.train(was_training_active)
    for module, was_training in zip(vfl.model.passive, passive_training_flags):
        module.train(was_training)

    return grad_norms


def construct_rl_state(vfl, smooth_strong, smooth_secondary, smooth_weak, gap_sm, gap_mw, smooth_utility):
    total_steps = vfl.args.epochs * vfl.iteration
    current_step = vfl.epoch * vfl.iteration + vfl.batch_idx
    progress = current_step / total_steps

    current_avg_spent = vfl.privacy_monitor.get_avg_spent(force=True)
    target_eps = vfl.args.epsilon
    budget_usage = current_avg_spent / target_eps

    state = np.array([
        smooth_strong / 100.0,
        smooth_secondary / 100.0,
        smooth_weak / 100.0,
        gap_sm / 100.0,
        gap_mw / 100.0,
        smooth_utility / 100.0,
        progress,
        budget_usage,
    ], dtype=np.float32)
    return state


def evaluate_rl_performance(vfl):
    if not vfl.args.rl or vfl.rl_agent is None:
        return None

    print("\n=== Starting Deterministic Evaluation (RL Agent) ===")
    vfl.model.eval()
    vfl.model.active.eval()
    for i in range(vfl.args.num_passive):
        vfl.model.passive[i].eval()

    total_reward = 0.0
    steps = 0
    eval_batches = min(50, len(vfl.public_val_dataset))
    prev_eval_action = None

    for batch_idx, batch_data in enumerate(vfl.public_val_dataset):
        if steps >= eval_batches:
            break

        data, labels = batch_data
        data = [d.to(vfl.device) for d in data]
        labels = labels.to(vfl.device)

        emb, _, pred = vfl.model(data)
        loss = vfl.loss(pred, labels)
        grad = torch.autograd.grad(loss, emb, retain_graph=False, create_graph=False)

        batch_main_acc = vfl._calculate_main_task_acc(pred, labels)
        raw_cluster_acc = normalize_party_scores(
            [compute_dimension_normalized_l2_score(g.detach()) for g in grad]
        )

        valid_strongest_idx = [idx for idx in vfl.strongest_idx_list if idx < len(raw_cluster_acc)]
        valid_secondary_idx = [idx for idx in vfl.secondary_idx_list if idx < len(raw_cluster_acc)]

        acc_strongest = [acc for i, acc in enumerate(raw_cluster_acc) if i in valid_strongest_idx]
        acc_secondary = [acc for i, acc in enumerate(raw_cluster_acc) if i in valid_secondary_idx]
        acc_weak = [acc for i, acc in enumerate(raw_cluster_acc) if i not in valid_strongest_idx and i not in valid_secondary_idx]

        smooth_strong = np.mean(acc_strongest) if len(acc_strongest) > 0 else 0
        smooth_secondary = np.mean(acc_secondary) if len(acc_secondary) > 0 else 0
        smooth_weak = np.mean(acc_weak) if len(acc_weak) > 0 else 0
        smooth_utility = batch_main_acc

        gap_sm = max(0, smooth_strong - smooth_secondary)
        gap_mw = max(0, smooth_secondary - smooth_weak)

        state_t = construct_rl_state(
            vfl,
            smooth_strong,
            smooth_secondary,
            smooth_weak,
            gap_sm,
            gap_mw,
            smooth_utility,
        )

        action_t_tanh, _, _ = vfl.rl_agent.choose_action(state_t, evaluate=True)
        action_t_tanh_numpy = action_t_tanh.cpu().numpy().flatten()
        if prev_eval_action is None or vfl.sac_action_ema <= 0.0:
            executed_eval_action = action_t_tanh_numpy
        else:
            executed_eval_action = (
                vfl.sac_action_ema * prev_eval_action
                + (1.0 - vfl.sac_action_ema) * action_t_tanh_numpy
            )
        eps_tuple = vfl.rl_agent.scale_action(
            executed_eval_action,
            base_step_eps=vfl.base_step_eps,
        )
        reward_t = vfl.rl_agent.calculate_reward(
            state_t,
            state_t,
            eps_tuple,
        )

        total_reward += reward_t
        steps += 1
        prev_eval_action = executed_eval_action

    avg_reward = total_reward / steps if steps > 0 else 0.0
    print(f"Average Deterministic Reward: {avg_reward:.4f}")
    print("=== Evaluation Done ===\n")
    return avg_reward
