import torch
import numpy as np
import math
from opacus.accountants.analysis import rdp as rdp_analysis

RDP_ORDERS = np.array([
    1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0,
    8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 32.0, 45.0, 64.0, 90.0,
    128.0, 256.0, 512.0, 1024.0,
])


def _gaussian_noise_multiplier_from_step_epsilon(step_epsilon, delta=1e-5):
    step_epsilon = float(max(step_epsilon, 1e-12))
    noise_factor = np.sqrt(2 * np.log(1.25 / delta))
    raw_nm = noise_factor / step_epsilon
    return max(min(raw_nm, 500.0), 0.01)


def _step_rdp_from_epsilon(step_epsilon, q, steps, delta=1e-5, orders=None):
    if orders is None:
        orders = RDP_ORDERS
    if step_epsilon <= 1e-12 or steps <= 0:
        return np.zeros(len(orders), dtype=float)
    safe_q = max(float(q), 1e-7)
    noise_multiplier = _gaussian_noise_multiplier_from_step_epsilon(step_epsilon, delta=delta)
    return rdp_analysis.compute_rdp(
        q=safe_q,
        noise_multiplier=noise_multiplier,
        steps=steps,
        orders=orders,
    )


def _epsilon_from_rdp(rdp_vector, delta=1e-5, orders=None):
    if orders is None:
        orders = RDP_ORDERS
    eps_at_alphas = rdp_vector + (np.log(1.0 / delta) / (orders - 1))
    return float(np.min(eps_at_alphas))


def compute_step_epsilon_for_target(target_eps, total_steps, q, delta=1e-5, orders=None):
    if orders is None:
        orders = RDP_ORDERS

    target_eps = float(max(target_eps, 1e-8))
    total_steps = int(max(total_steps, 1))
    safe_q = max(float(q), 1e-7)

    low, high = 0.01, 100.0
    for _ in range(30):
        mid = (low + high) / 2
        rdp = rdp_analysis.compute_rdp(q=safe_q, noise_multiplier=mid, steps=total_steps, orders=orders)
        eps_at_alphas = rdp + (np.log(1.0 / delta) / (orders - 1))

        if np.min(eps_at_alphas) < target_eps:
            high = mid
        else:
            low = mid

    noise_factor = np.sqrt(2 * np.log(1.25 / delta))
    return float(noise_factor / high)


def compute_epsilon_from_constant_step(step_epsilon, total_steps, q, delta=1e-5, orders=None):
    if orders is None:
        orders = RDP_ORDERS
    rdp = _step_rdp_from_epsilon(step_epsilon, q=q, steps=total_steps, delta=delta, orders=orders)
    return _epsilon_from_rdp(rdp, delta=delta, orders=orders)


def project_final_average_epsilon(
    current_rdp_history,
    remaining_steps,
    q,
    future_step_eps_list,
    delta=1e-5,
    orders=None,
):
    if orders is None:
        orders = RDP_ORDERS

    current_rdp_history = np.asarray(current_rdp_history, dtype=float)
    if current_rdp_history.ndim == 1:
        current_rdp_history = current_rdp_history[None, :]

    future_rdp = np.zeros(len(orders), dtype=float)
    for step_eps in future_step_eps_list:
        future_rdp += _step_rdp_from_epsilon(
            step_eps,
            q=q,
            steps=remaining_steps,
            delta=delta,
            orders=orders,
        )

    total_eps = 0.0
    for i in range(current_rdp_history.shape[0]):
        total_eps += _epsilon_from_rdp(current_rdp_history[i] + future_rdp, delta=delta, orders=orders)
    return total_eps / max(current_rdp_history.shape[0], 1)


def solve_backward_step_epsilon_for_total(
    current_rdp_history,
    remaining_steps,
    q,
    total_target_eps,
    forward_step_epsilon,
    delta=1e-5,
    orders=None,
    initial_high=10.0,
):
    if orders is None:
        orders = RDP_ORDERS

    remaining_steps = int(max(remaining_steps, 0))
    if remaining_steps <= 0:
        return 0.0

    low, high = 1e-8, max(float(initial_high), 1e-6)
    projected_high = project_final_average_epsilon(
        current_rdp_history=current_rdp_history,
        remaining_steps=remaining_steps,
        q=q,
        future_step_eps_list=[forward_step_epsilon, high],
        delta=delta,
        orders=orders,
    )
    while projected_high < total_target_eps and high < 1e4:
        high *= 2.0
        projected_high = project_final_average_epsilon(
            current_rdp_history=current_rdp_history,
            remaining_steps=remaining_steps,
            q=q,
            future_step_eps_list=[forward_step_epsilon, high],
            delta=delta,
            orders=orders,
        )

    for _ in range(30):
        mid = (low + high) / 2.0
        projected_mid = project_final_average_epsilon(
            current_rdp_history=current_rdp_history,
            remaining_steps=remaining_steps,
            q=q,
            future_step_eps_list=[forward_step_epsilon, mid],
            delta=delta,
            orders=orders,
        )
        if projected_mid < total_target_eps:
            low = mid
        else:
            high = mid
    return float(max(low, 1e-8))


def compute_step_epsilon(args, steps_per_epoch, q, target_eps=None):

    target_eps = args.epsilon if target_eps is None else target_eps
    epochs = args.epochs
    total_steps = epochs * steps_per_epoch
    return compute_step_epsilon_for_target(target_eps, total_steps, q, delta=1e-5, orders=RDP_ORDERS)
def compute_epsilon(args, actual_total_steps):
    """
    借鉴 dp_noise 的 RDP 逻辑，反推单步隐私消耗
    """
    from opacus.accountants.analysis import rdp as rdp_analysis
    
    target_eps = args.epsilon
    epochs = args.epochs
    batch_size = args.batch_size
    delta = 1e-5

    total_steps = actual_total_steps
    # 计算总迭代步数 T 和采样率 q
    q = args.epochs / actual_total_steps

    # 预设 alpha 集合
    alphas = np.array([1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 
                       8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 32.0, 45.0, 64.0, 90.0, 128.0])
    
    # 二分搜索噪声倍数 nm
    low, high = 0.01, 100.0
    for _ in range(20):
        mid = (low + high) / 2
        rdp = rdp_analysis.compute_rdp(q=q, noise_multiplier=mid, steps=total_steps, orders=alphas)
        eps_at_alphas = rdp + (np.log(1.0 / delta) / (alphas - 1))
        if np.min(eps_at_alphas) < target_eps:
            high = mid
        else:
            low = mid
    
    # 将最终搜索到的 noise_multiplier 反推为单步 epsilon 用于账户核算
    noise_factor = np.sqrt(2 * np.log(1.25 / delta))
    step_epsilon = noise_factor / high 
    return step_epsilon
def dp_defense(grad, args, device='cpu'):
    """
    Apply DP defense to the specific attack party's gradient.
    Supports both Gaussian (L2) and Laplace (L1) mechanisms.
    """
    # 获取攻击者的梯度 (args.attack_id)
    flatten_grad = grad[args.attack_id].flatten()
    grad_norm = abs(flatten_grad.norm(dim=0, p=2))
    
    # Clip gradient
    # 注意：这里假设 args 里面有 epsilon，如果没有传参则可能报错，所以确保 args 完整
    epsilon = args.epsilon
    
    clip_grad = flatten_grad.clip(-grad_norm, grad_norm).reshape(grad[args.attack_id].shape)
    
    # Get mechanism type
    mechanism = getattr(args, 'mechanism', 'gaussian')
    
    if mechanism == 'laplace':
        # Laplace Noise: Scale = Sensitivity / Epsilon
        scale = grad_norm / epsilon
        noise = torch.distributions.laplace.Laplace(0, scale).sample(clip_grad.shape).to(device)
    else:
        # Gaussian Noise
        delta = 1e-5
        gaussian_factor = np.sqrt(2 * np.log(1.25 / delta))
        sigma = (grad_norm * gaussian_factor) / epsilon
        noise = torch.randn_like(clip_grad, device=device) * sigma

    noise_grad = clip_grad + noise
    
    # Reconstruct the gradient tuple
    noise_grad_list = []
    for i in range(args.num_passive):
        if i == args.attack_id:
            noise_grad_list.append(noise_grad)
        else:
            noise_grad_list.append(grad[i])
    
    return tuple(noise_grad_list)


def dp_defense_all(grad, args, device='cpu'):
    """
    Apply DP defense to ALL passive parties' gradients.
    """
    # Stack gradients to process together
    grad_tensor = torch.stack(list(grad), dim=0)
    flatten_grad = grad_tensor.flatten()
    grad_norm = abs(flatten_grad.norm(dim=0, p=2))
    
    epsilon = args.epsilon

    # Clip gradient
    clip_grad = flatten_grad.clip(-grad_norm, grad_norm).reshape(grad_tensor.shape)

    # Get mechanism type
    mechanism = getattr(args, 'mechanism', 'gaussian')

    if mechanism == 'laplace':
        scale = grad_norm / epsilon
        noise = torch.distributions.laplace.Laplace(0, scale).sample(clip_grad.shape).to(device)
    else:
        # Gaussian Noise
        delta = 1e-5
        gaussian_factor = np.sqrt(2 * np.log(1.25 / delta))
        sigma = (grad_norm * gaussian_factor) / epsilon
        noise = torch.randn_like(clip_grad, device=device) * sigma

    noise_grad = clip_grad + noise
    
    # Return as a tuple of tensors
    return tuple(noise_grad)


def dp_defense_adaptive(grad, passive_id, epsilon, device, adaptive_state, target_quantile=0.5, lr_c=0.2):

    # 1. 获取并初始化裁剪阈值 C [cite: 158]
    if passive_id not in adaptive_state:
        adaptive_state[passive_id] = 0.0005  # 论文建议初始值 0.1 [cite: 161]
    
    current_C = adaptive_state[passive_id]
    
    # 2. 计算全局 L2 范数 
    grad_norm = torch.norm(grad, p=2)
    
    # 3. 计算本轮是否被裁剪的指示器 b [cite: 130]
    # b = 1 if norm <= C else 0
    b = 1.0 if grad_norm <= current_C else 0.0
    
    # 4. 对指示器 b 加噪以保护分位数隐私 (论文 Algorithm 1) [cite: 132]
    # 在 VFL 这种单参与方决策场景下，我们直接使用当前步的 epsilon 进行扰动
    delta = 1e-5
    std_b = 1.0 / epsilon # 简化处理，确保分位数估计也满足 DP
    b_noisy = b + np.random.normal(0, std_b)
    
    # 5. 使用几何更新规则更新下一轮的 C [cite: 122, 134]
    # C_{t+1} = C_t * exp(-lr_c * (b_noisy - gamma))
    new_C = current_C * math.exp(-lr_c * (b_noisy - target_quantile))
    adaptive_state[passive_id] = new_C
    
    # 6. 执行全局范数裁剪 [cite: 30, 134]
    clip_coef = min(1.0, current_C / (grad_norm + 1e-9))
    grad_clipped = grad * clip_coef
    
    # 7. 注入高斯噪声 [cite: 30, 134]
    gaussian_factor = np.sqrt(2 * np.log(1.25 / delta))
    sigma = (current_C * gaussian_factor) / epsilon
    noise = torch.randn_like(grad, device=device) * sigma
    
    # 诊断打印
    if np.random.rand() < 0.02: # 约每 50 步打印一次
        # 计算当前梯度的范数用于对比
        grad_norm = torch.norm(grad, p=2).item()
        # 计算 SNR
        delta = 1e-5
        gaussian_factor = np.sqrt(2 * np.log(1.25 / delta))
        sigma = (current_C * gaussian_factor) / epsilon
        snr = grad_norm / (sigma + 1e-9)

        print(f"[ACVFL-Check] Party:{passive_id} | C:{current_C:.6f} | GradNorm:{grad_norm:.6f} | SNR:{snr:.4f} | "
              f"Match:{'Below-C' if grad_norm <= current_C else 'Above-C'}")
    return grad_clipped + noise


def dp_noise(grad, args, device='cpu', steps_per_epoch=None, q=None):
    # 1. 基础参数获取 (保持原变量名)
    C = getattr(args, 'clip_threshold', 0.001) 
    target_eps = args.epsilon
    epochs = args.epochs
    delta = 1e-5
    
    total_steps = epochs * steps_per_epoch
    alphas = np.array([1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 
                       8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 32.0, 45.0, 64.0, 90.0, 128.0])
    
    search_target = target_eps 
    
    low, high = 0.01, 100.0
    for _ in range(20):
        mid = (low + high) / 2
        rdp = rdp_analysis.compute_rdp(q=q, noise_multiplier=mid, steps=total_steps, orders=alphas)
        eps_at_alphas = rdp + (np.log(1.0 / delta) / (alphas - 1))
        if np.min(eps_at_alphas) < search_target:
            high = mid
        else:
            low = mid
    
    nm = high # 锁定噪声倍数
    # 反推每步逻辑消耗，用于 PrivacyMonitor 合账
    noise_factor = np.sqrt(2 * np.log(1.25 / delta))
    step_epsilon = noise_factor / nm
    
    # 2. 执行物理加噪
    sigma = nm * C
    noisy_grad_list = []
    for i in range(len(grad)):
        g = grad[i]
        b_sz = g.shape[0]
        g_flat = g.view(b_sz, -1)
        
        # 样本级 L2 裁剪
        sample_norm = torch.norm(g_flat, p=2, dim=1, keepdim=True)
        clip_coef = torch.clamp(C / (sample_norm + 1e-9), max=1.0)
        g_clipped = g * clip_coef.view([b_sz] + [1] * (g.dim() - 1))
        
        # 注入恒定强度的噪声
        noise = torch.randn_like(g_clipped, device=device) * sigma
        noisy_grad_list.append(g_clipped + noise)
        
    used_eps = step_epsilon # 保持返回变量名
    return tuple(noisy_grad_list), used_eps
def dp_perturb_adaptive(grad, passive_id, epsilon, device, history_grads=None, mechanism='gaussian', current_step=-1):
    # 保持原有初始化逻辑
    clip_factor = 0.5
    use_history = False
    beta = 0.5
    
    if (history_grads is not None and passive_id in history_grads and 
        history_grads[passive_id] is not None and 
        history_grads[passive_id].shape == grad.shape):
        use_history = True

    if not use_history:
        threshold = torch.abs(grad).detach()
    else:
        threshold = clip_factor * torch.abs(history_grads[passive_id])

    min_physical_threshold = 0.0005 
    threshold = torch.clamp(threshold, min=min_physical_threshold)
    grad_clipped = torch.min(torch.max(grad, -threshold), threshold)

    if epsilon > 1e-6:
        if mechanism == 'laplace':
            scale_tensor = threshold / epsilon
            m = torch.distributions.laplace.Laplace(0, scale_tensor)
            noise = m.sample().to(device)
        else: 
            delta = 1e-5
            gaussian_factor = np.sqrt(2 * np.log(1.25 / delta))
            # if current_step != -1 and current_step % 100 == 0:
            #     with torch.no_grad():
            #         # 计算这步理论上应该有的噪声倍数 (nm)
            #         theory_nm = gaussian_factor / epsilon
            #         # 计算当前梯度的实际物理量级
            #         grad_mag = torch.mean(torch.abs(grad)).item()
                    
            #         print(f"\n[DP-CORE-DEBUG] Party:{passive_id} | Step:{current_step}")
            #         print(f"  > Input Step-Epsilon: {epsilon:.6f}")
            #         print(f"  > Computed Theory NM: {theory_nm:.4f}")
            #         print(f"  > Current Grad Magnitude: {grad_mag:.10f}")
            #         print(f"  > Min Physical Threshold: {min_physical_threshold}")
            sigma_tensor = (threshold * gaussian_factor ) / epsilon
            noise = torch.randn_like(grad, device=device) * sigma_tensor
        
        # if current_step != -1 and current_step % 100 == 0:
        #     with torch.no_grad():
        #         actual_sigma = torch.std(noise).item()
        #         # 核心：SNR = 信号 / 噪声。如果 SNR > 1，说明信号比噪声强，防御必败。
        #         snr = grad_mag / (actual_sigma + 1e-12)
        #         print(f"  > Realized Noise Sigma: {actual_sigma:.10f}")
        #         print(f"  > REAL-TIME SNR: {snr:.4f} (Expect < 0.1 for eps=1.0)")
        noise_grad = grad_clipped + noise
    else:
        noise_grad = grad_clipped

    current_grad_detached = grad.detach().clone()
    if history_grads is not None:
        if use_history:
            history_grads[passive_id] = beta * history_grads[passive_id] + \
                                        (1 - beta) * current_grad_detached
        else:
            history_grads[passive_id] = current_grad_detached

    return noise_grad


def dp_perturb_sampling_adaptive(
    grad,
    passive_id,
    epsilon,
    sampling_rate,
    device,
    history_grads=None,
    norm_tracker=None,
    beta=0.9,
    initial_clip=1.0,
    sensitivity_scale=2.0,
    clip_growth_limit=2.0,
):

    """
    Delayed-EMA + strict clipping + independent Gaussian noise + post-noise sparsification.

    The current round uses only the previously released safe state `C_{t-1}` to clip the
    private gradient. The next clip bound is updated from the noisy released gradient norm,
    so the adaptive state remains post-processing of DP outputs.
    """
    q = max(min(sampling_rate, 1.0), 0.05)
    prev_clip = max(float(initial_clip), 1e-8)
    if norm_tracker is not None and passive_id in norm_tracker:
        prev_clip = max(float(norm_tracker[passive_id]), 1e-8)

    current_norm = torch.norm(grad, p=2)
    clip_coef = min(1.0, prev_clip / (current_norm.item() + 1e-9))
    grad_clipped = grad * clip_coef
    clipped_norm = torch.norm(grad_clipped, p=2).item()

    current_sigma = 0.0
    noise_std = 0.0
    if epsilon > 1e-6:
        delta = 1e-5
        gaussian_factor = np.sqrt(2 * np.log(1.25 / delta))
        current_sigma = gaussian_factor / epsilon
        sensitivity = max(float(sensitivity_scale) * prev_clip, 1e-8)
        noise_std = sensitivity * current_sigma
        noise = torch.randn_like(grad_clipped, device=device) * noise_std
        grad_released = grad_clipped + noise
    else:
        grad_released = grad_clipped

    grad_released = torch.nan_to_num(grad_released, nan=0.0, posinf=0.0, neginf=0.0)
    mask = (torch.rand_like(grad_released) < q).float().to(device)
    final_grad = grad_released * mask
    final_grad = torch.nan_to_num(final_grad, nan=0.0, posinf=0.0, neginf=0.0)
    final_norm = torch.norm(final_grad, p=2).item()
    structure_score = final_norm
    if final_grad.dim() >= 2 and final_grad.shape[0] > 1:
        flat_final = final_grad.view(final_grad.size(0), -1)
        row_norms = torch.norm(flat_final, p=2, dim=1)
        if row_norms.numel() > 1:
            structure_score = row_norms.std().item() + row_norms.mean().item()

    released_norm = torch.norm(grad_released, p=2).item()
    debiased_norm = released_norm
    safe_norm = released_norm
    if norm_tracker is not None:
        noise_floor = math.sqrt(float(grad_released.numel())) * noise_std
        debiased_norm = max(released_norm - noise_floor, 0.0)
        min_clip = max(float(initial_clip), 1e-8)
        max_clip = max(prev_clip, min_clip) * max(float(clip_growth_limit), 1.0)
        safe_norm = min(max(debiased_norm, min_clip), max_clip)
        norm_tracker[passive_id] = beta * prev_clip + (1 - beta) * safe_norm

    non_zero = torch.count_nonzero(final_grad).item()
    total = final_grad.numel()
    real_sparsity = 1.0 - (non_zero / total) if total > 0 else 1.0
    stats = {
        "sparsity": real_sparsity,
        "sigma": current_sigma,
        "noise_std": noise_std,
        "clip": prev_clip,
        "norm": current_norm.item(),
        "clip_coef": clip_coef,
        "clipped_norm": clipped_norm,
        "released_norm": released_norm,
        "debiased_norm": debiased_norm,
        "next_clip_target": safe_norm,
        "final_norm": final_norm,
        "structure_score": structure_score,
        "expected_noise_l2": math.sqrt(float(grad_released.numel())) * noise_std,
        "snr": clipped_norm / (math.sqrt(float(grad_released.numel())) * noise_std + 1e-12),
        "released_grad": grad_released.detach().clone(),
    }
    return final_grad, stats

def dp_forward_perturb_adaptive(
    emb,
    passive_id,
    epsilon,
    device,
    norm_tracker=None,
    beta=0.9,
    initial_clip=1.0,
    sensitivity_scale=1.0,
    clip_growth_limit=2.0,
):
    """
    RL-only forward-path adaptive clipping and Gaussian perturbation.

    The clipping state is updated only from the noisy released embeddings so
    later structure-aware masking stays pure post-processing.
    """
    if emb.dim() < 2:
        raise ValueError(f"Expected batched embedding tensor, got shape {tuple(emb.shape)}")

    batch_size = emb.shape[0]
    flat_emb = emb.view(batch_size, -1)
    feature_dim = flat_emb.shape[1]
    raw_sample_norms = torch.norm(flat_emb, p=2, dim=1)
    clip_floor = max(float(initial_clip), 1e-8)
    prev_clip = clip_floor
    if norm_tracker is not None and passive_id in norm_tracker:
        prev_clip = max(float(norm_tracker[passive_id]), 1e-8)

    sample_norms = raw_sample_norms.unsqueeze(1)
    clip_coef = torch.clamp(prev_clip / (sample_norms + 1e-9), max=1.0)
    flat_clipped = flat_emb * clip_coef
    emb_clipped = flat_clipped.view_as(emb)

    current_sigma = 0.0
    noise_std = 0.0
    if epsilon > 1e-6:
        delta = 1e-5
        gaussian_factor = np.sqrt(2 * np.log(1.25 / delta))
        current_sigma = gaussian_factor / epsilon
        sensitivity = max(float(sensitivity_scale) * prev_clip, 1e-8)
        noise_std = sensitivity * current_sigma
        emb_released = emb_clipped + torch.randn_like(emb_clipped, device=device) * noise_std
    else:
        emb_released = emb_clipped

    emb_released = torch.nan_to_num(emb_released, nan=0.0, posinf=0.0, neginf=0.0)
    flat_released = emb_released.view(batch_size, -1)

    clipped_sample_norms = torch.norm(flat_clipped, p=2, dim=1)
    released_sample_norms = torch.norm(flat_released, p=2, dim=1)

    released_mean_norm = released_sample_norms.mean().item()
    debiased_norm = released_mean_norm
    safe_norm = prev_clip
    if norm_tracker is not None and epsilon > 1e-6:
        noise_floor = math.sqrt(float(feature_dim)) * noise_std
        debiased_norm = max(released_mean_norm - noise_floor, 0.0)
        min_clip = max(clip_floor, 1e-8)
        max_clip = max(prev_clip, min_clip) * max(float(clip_growth_limit), 1.0)
        safe_norm = min(max(debiased_norm, min_clip), max_clip)
        norm_tracker[passive_id] = beta * prev_clip + (1 - beta) * safe_norm

    stats = {
        "sigma": current_sigma,
        "noise_std": noise_std,
        "clip": prev_clip,
        "norm": raw_sample_norms.mean().item(),
        "clip_coef": clip_coef.mean().item(),
        "clipped_norm": clipped_sample_norms.mean().item(),
        "released_norm": released_mean_norm,
        "debiased_norm": debiased_norm,
        "next_clip_target": safe_norm,
        "final_norm": released_mean_norm,
        "expected_noise_l2": math.sqrt(float(feature_dim)) * noise_std,
        "snr": clipped_sample_norms.mean().item() / (math.sqrt(float(feature_dim)) * noise_std + 1e-12),
        "released_emb": emb_released.detach().clone(),
    }
    return emb_released, stats

def dp_forward_adaptive(emb, passive_id, epsilon, lambda_f, alpha_f, adaptive_clipping_state, history_grads):
    """
    前向自适应加噪 (Ada-VFed 风格的软稀疏门)
    结合了 RL 输出的 alpha_f (范数裁剪) 和 lambda_f (重要性维度噪声分配)
    """
    device = emb.device
    b_sz, dim = emb.shape

    # ==========================================
    # 1. 自适应阈值截断 (Adaptive L2 Clipping) -> 受 RL 动作 alpha_f 控制
    # ==========================================
    current_batch_norm = torch.mean(torch.norm(emb, p=2, dim=1)).item()
    
    beta = 0.9
    if passive_id not in adaptive_clipping_state:
        adaptive_clipping_state[passive_id] = current_batch_norm
    else:
        adaptive_clipping_state[passive_id] = beta * adaptive_clipping_state[passive_id] + (1 - beta) * current_batch_norm
        
    ema_norm = adaptive_clipping_state[passive_id]
    
    # 物理裁剪阈值 C
    C = max(ema_norm * alpha_f, 1e-4) 
    
    # 执行样本级 L2 裁剪
    sample_norms = torch.norm(emb, p=2, dim=1, keepdim=True)
    clip_coef = torch.clamp(C / (sample_norms + 1e-9), max=1.0)
    emb_clipped = emb * clip_coef

    # ==========================================
    # 2. 特征级异构加噪 (Soft Sparse Gate) -> 受 RL 动作 lambda_f 控制
    # ==========================================
    if epsilon > 1e-6:
        # 计算特征重要性 (依赖全局反向传播的真实历史梯度)
        if passive_id in history_grads and history_grads[passive_id] is not None:
            # 对一个 batch 的梯度求平均绝对值，作为该维度的重要性
            hist_grad = history_grads[passive_id]
            importance = torch.mean(torch.abs(hist_grad), dim=0)
        else:
            # 初始阶段(第0步)没有梯度时，默认所有维度同等重要
            importance = torch.ones(dim, device=device)
        
        # 使用 softmax 结合 lambda_f (温度/聚焦因子) 计算预算分配权重
        weights = torch.softmax(importance * lambda_f, dim=0)
        
        # 分配单维度的 epsilon (重要维度分得多，非重要维度分得少)
        eps_d = weights * dim * epsilon
        
        # 计算各维度独立的噪声标准差
        delta = 1e-5
        gaussian_factor = np.sqrt(2 * np.log(1.25 / delta))
        sigma_d = (C * gaussian_factor) / (eps_d + 1e-9)
        
        # 注入异构噪声 (广播机制为每个维度加不同方差的噪声)
        noise = torch.randn_like(emb_clipped, device=device) * sigma_d.unsqueeze(0)
        emb_noisy = emb_clipped + noise
    else:
        emb_noisy = emb_clipped
        
    return emb_noisy
    



class DopplerFilter:
    def __init__(self, args, shape, device):
        """
        DOPPLER Filter implementation based on NeurIPS 2024 Paper.
        """
        self.device = device
        
        # 解析系数
        try:
            self.a_coeffs = [float(x) for x in args.doppler_a.split(',')] if args.doppler_a else []
            self.b_coeffs = [float(x) for x in args.doppler_b.split(',')]
        except:
            print("Error parsing Doppler coefficients, using default 1st order.")
            self.a_coeffs = [-0.81818181]
            self.b_coeffs = [0.09090909, 0.09090909]

        self.n_a = len(self.a_coeffs)
        self.n_b = len(self.b_coeffs)

        # Buffer for m (output history) and g (input history)
        self.m_buffer = [torch.zeros(shape).to(device) for _ in range(self.n_a)]
        self.g_buffer = [torch.zeros(shape).to(device) for _ in range(self.n_b)]

        # Buffer for Bias Correction factors
        self.c_a_buffer = [0.0] * self.n_a
        self.c_b_buffer = [0.0] * self.n_b
        self.c_a_curr = 0.0

    def step(self, current_grad):
        """
        Apply filter to the current noisy gradient.
        Args:
            current_grad: The privatized gradient at step t (g_t)
        Returns:
            Filtered gradient (m_hat_t)
        """
        # === 修复 Shape Mismatch 的关键逻辑 ===
        # 检查 Buffer 中的历史梯度形状是否与当前梯度一致
        # 如果不一致（例如遇到最后一个 Batch），则重置滤波器状态
        if len(self.g_buffer) > 0 and self.g_buffer[0].shape != current_grad.shape:
            # 1. 重置历史梯度和输出 Buffer 为新形状的零张量
            self.m_buffer = [torch.zeros_like(current_grad) for _ in range(self.n_a)]
            self.g_buffer = [torch.zeros_like(current_grad) for _ in range(self.n_b)]
            
            # 2. 重置偏差修正系数 (相当于重启滤波器)
            self.c_a_buffer = [0.0] * self.n_a
            self.c_b_buffer = [0.0] * self.n_b
            self.c_a_curr = 0.0
            
            # 可选：打印调试信息，但为了不刷屏通常省略
            # print(f"DopplerFilter: Shape mismatch detected (New: {current_grad.shape}). Resetting filter.")

        # === 以下逻辑保持不变 ===

        # 1. Update g_buffer (Insert g_t at front)
        self.g_buffer.insert(0, current_grad)
        if len(self.g_buffer) > self.n_b:
            self.g_buffer.pop()

        # 2. Compute m_t (Paper Alg 2 Line 6)
        m_t = torch.zeros_like(current_grad)
        
        # Input part (b terms)
        for tau, b_val in enumerate(self.b_coeffs):
            if tau < len(self.g_buffer):
                m_t += b_val * self.g_buffer[tau]
        
        # Recursive part (a terms)
        for tau, a_val in enumerate(self.a_coeffs):
            if tau < len(self.m_buffer):
                m_t -= a_val * self.m_buffer[tau]

        # Update m_buffer
        self.m_buffer.insert(0, m_t)
        if len(self.m_buffer) > self.n_a:
            self.m_buffer.pop()

        # 3. Compute Bias Correction (Paper Alg 2 Line 7)
        self.c_b_buffer.insert(0, 1.0)
        if len(self.c_b_buffer) > self.n_b:
            self.c_b_buffer.pop()
        
        c_a_t = 0.0
        for tau, b_val in enumerate(self.b_coeffs):
             if tau < len(self.c_b_buffer):
                 c_a_t += b_val * self.c_b_buffer[tau]
        for tau, a_val in enumerate(self.a_coeffs):
            if tau < len(self.c_a_buffer):
                c_a_t -= a_val * self.c_a_buffer[tau]
        
        self.c_a_curr = c_a_t
        
        self.c_a_buffer.insert(0, c_a_t)
        if len(self.c_a_buffer) > self.n_a:
            self.c_a_buffer.pop()

        # 4. Normalize (Paper Alg 2 Line 8)
        if abs(self.c_a_curr) > 1e-9:
            m_hat = m_t / self.c_a_curr
        else:
            m_hat = m_t 
            
        return m_hat

    
