import random
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal


Transition = namedtuple(
    "Transition",
    ("state", "action", "next_state", "reward", "done"),
)


class ReplayBuffer:
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, log_std_min=-20, log_std_max=2):
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        self.layer1 = nn.Linear(state_dim, 256)
        self.layer2 = nn.Linear(256, 128)
        self.mean_layer = nn.Linear(128, action_dim)
        self.log_std_layer = nn.Linear(128, action_dim)

    def forward(self, state):
        x = F.relu(self.layer1(state))
        x = F.relu(self.layer2(x))
        mean = self.mean_layer(x)
        log_std = self.log_std_layer(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std


class RewardCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.layer1_q1 = nn.Linear(state_dim + action_dim, 256)
        self.layer2_q1 = nn.Linear(256, 128)
        self.layer3_q1 = nn.Linear(128, 1)

        self.layer1_q2 = nn.Linear(state_dim + action_dim, 256)
        self.layer2_q2 = nn.Linear(256, 128)
        self.layer3_q2 = nn.Linear(128, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)

        q1 = F.relu(self.layer1_q1(sa))
        q1 = F.relu(self.layer2_q1(q1))
        q1 = self.layer3_q1(q1)

        q2 = F.relu(self.layer1_q2(sa))
        q2 = F.relu(self.layer2_q2(q2))
        q2 = self.layer3_q2(q2)
        return q1, q2


class RLPDPAgent:
    def __init__(self, state_dim, action_dim, args):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.state_dim = state_dim
        self.action_dim = action_dim

        self.gamma = args.sac_gamma
        self.tau = args.sac_tau
        self.batch_size = getattr(args, "sac_batch_size", args.batch_size)
        self.alpha = args.sac_alpha
        self.target_entropy = -float(self.action_dim)
        self.grad_clip = float(getattr(args, "sac_grad_clip", 5.0))

        self.max_price = getattr(args, "max_price", 5.0)
        self.beta = getattr(args, "beta_payment", 0.1)
        self.w_utility = getattr(args, "w_utility", 100.0)

        self.lambda_eps = 0.0
        self.lambda_risk = 0.0
        self.alpha_lambda_eps = getattr(args, "alpha_lambda_eps", 0.01)
        self.alpha_lambda_risk = getattr(args, "alpha_lambda_risk", 0.01)
        self.E_target = getattr(args, "target_total_eps", 1.5)
        self.R_target = getattr(args, "target_risk", 0.15)

        self.actor = Actor(
            state_dim,
            action_dim,
            log_std_min=getattr(args, "sac_log_std_min", -5.0),
            log_std_max=getattr(args, "sac_log_std_max", 0.5),
        ).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=args.sac_lr_actor)

        self.reward_critic = RewardCritic(state_dim, action_dim).to(self.device)
        self.reward_critic_optimizer = optim.Adam(self.reward_critic.parameters(), lr=args.sac_lr_critic)
        self.reward_critic_target = RewardCritic(state_dim, action_dim).to(self.device)
        self.reward_critic_target.load_state_dict(self.reward_critic.state_dict())

        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=args.sac_lr_alpha)

        self.replay_buffer = ReplayBuffer(10000)

        self.w_comm_s = getattr(args, "w_comm_strong", 0.05)
        self.w_comm_m = getattr(args, "w_comm_secondary", 0.2)
        self.w_comm_w = getattr(args, "w_comm_weak", 3.0)
        self.sample_rate_low = 0.00
        self.sample_rate_high = 1.0
        self.q_weak_fixed = float(np.clip(getattr(args, "q_weak_fixed", 0.6), 1e-6, 1.0))

    def choose_action(self, state, evaluate=False):
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        mean, log_std = self.actor(state_tensor)

        if evaluate:
            action_tanh = torch.tanh(mean)
        else:
            std = log_std.exp()
            dist = Normal(mean, std)
            z = dist.rsample()
            action_tanh = torch.tanh(z)
        return action_tanh.detach(), mean.detach(), log_std.detach()

    def scale_action(self, action_tanh, base_step_eps=None):
        if isinstance(action_tanh, np.ndarray):
            action_tensor = torch.tensor(action_tanh, dtype=torch.float32)
        else:
            action_tensor = action_tanh

        if base_step_eps is None:
            base_step_eps = 0.05

        price_strongest = ((action_tensor[0].item() + 1.0) / 2.0) * self.max_price
        price_secondary = ((action_tensor[1].item() + 1.0) / 2.0) * self.max_price
        eps_weak = base_step_eps

        def scale_q_universal(val):
            return (val + 1.0) * 0.5 * (self.sample_rate_high - self.sample_rate_low) + self.sample_rate_low

        q_strongest = min(scale_q_universal(action_tensor[3].item()), self.q_weak_fixed)
        q_secondary = min(scale_q_universal(action_tensor[4].item()), self.q_weak_fixed)
        q_weak = self.q_weak_fixed
        return (price_strongest, price_secondary, eps_weak, q_strongest, q_secondary, q_weak)

    def calculate_reward(self, state_t, state_t_plus_1, action_values):
        (price_s, price_m, eps_w, q_s, q_m, q_w) = action_values
        utility_t1 = state_t_plus_1[5]

        r_utility = utility_t1 * self.w_utility
        r_payment = - self.beta * (price_s + price_m * 5.0)
        r_comm_cost = -1.0 * (
            self.w_comm_s * q_s +
            self.w_comm_m * q_m +
            self.w_comm_w * q_w
        )

        reward = r_utility + r_payment + r_comm_cost
        return reward

    def calculate_punishment(self, state_t_plus_1, args):
        current_attack_risk = state_t_plus_1[0]
        secondary_attack_risk = state_t_plus_1[1]
        current_total_eps = state_t_plus_1[7]

        risk_violation = max(0.0, current_attack_risk - self.R_target) + max(0.0, secondary_attack_risk - self.R_target)
        eps_violation = max(0.0, current_total_eps - self.E_target)

        total_punishment = (self.lambda_risk * risk_violation) + (self.lambda_eps * eps_violation)

        self.lambda_risk = max(0.0, self.lambda_risk + self.alpha_lambda_risk * risk_violation)
        self.lambda_eps = max(0.0, self.lambda_eps + self.alpha_lambda_eps * eps_violation)

        return total_punishment

    def learn(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        transitions = self.replay_buffer.sample(self.batch_size)
        batch = Transition(*zip(*transitions))

        state_batch = torch.tensor(np.array(batch.state), dtype=torch.float32).to(self.device)
        action_batch = torch.tensor(np.array(batch.action), dtype=torch.float32).to(self.device)
        next_state_batch = torch.tensor(np.array(batch.next_state), dtype=torch.float32).to(self.device)
        done_batch = torch.tensor(batch.done, dtype=torch.float32).unsqueeze(1).to(self.device)
        reward_batch = torch.tensor(batch.reward, dtype=torch.float32).unsqueeze(1).to(self.device)
        self.alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            mean, log_std = self.actor(next_state_batch)
            std = log_std.exp()
            dist = Normal(mean, std)
            z = dist.rsample()
            next_action_tanh = torch.tanh(z)
            next_log_prob = dist.log_prob(z) - torch.log(1 - next_action_tanh.pow(2) + 1e-6)
            next_log_prob = next_log_prob.sum(1, keepdim=True)

        with torch.no_grad():
            target_q1, target_q2 = self.reward_critic_target(next_state_batch, next_action_tanh)
            target_q = torch.min(target_q1, target_q2)
            target_q = reward_batch + (1.0 - done_batch) * self.gamma * (target_q - self.alpha * next_log_prob)

        current_q1, current_q2 = self.reward_critic(state_batch, action_batch)
        reward_critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.reward_critic_optimizer.zero_grad()
        reward_critic_loss.backward()
        if self.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(self.reward_critic.parameters(), self.grad_clip)
        self.reward_critic_optimizer.step()

        mean, log_std = self.actor(state_batch)
        std = log_std.exp()
        dist = Normal(mean, std)
        z = dist.rsample()
        action_tanh = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1 - action_tanh.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)

        actor_q1, actor_q2 = self.reward_critic(state_batch, action_tanh)
        actor_q = torch.min(actor_q1, actor_q2)

        actor_loss = (self.alpha * log_prob - actor_q).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        if self.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        if self.grad_clip > 0.0 and self.log_alpha.grad is not None:
            torch.nn.utils.clip_grad_norm_([self.log_alpha], self.grad_clip)
        self.alpha_optimizer.step()

        self.update_target_nets()

    def update_target_nets(self):
        for param, target_param in zip(self.reward_critic.parameters(), self.reward_critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

    def decay_lr(self, factor=0.1):
        optimizers = [
            self.actor_optimizer,
            self.reward_critic_optimizer,
            self.alpha_optimizer
        ]

        for opt in optimizers:
            for param_group in opt.param_groups:
                old_lr = param_group['lr']
                new_lr = old_lr * factor
                param_group['lr'] = new_lr

        print(f"[RL Control] LR changed from {old_lr:.6f} to {new_lr:.6f}.\n")
