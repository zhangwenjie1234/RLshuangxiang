import torch
from utils.metrics import Metrics
import time
import os
import sys
import numpy as np
import utils.datasets as datasets
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from matplotlib import pyplot as plt
import attackers.our as our
from collections import deque
import attackers.RL as rl_agent_module
from utils.privacy import PrivacyMonitor
import utils.dp as dp
import utils.ppdl as ppdl
import utils.rl_helpers as rl_helpers
from datetime import datetime
from utils.structure_masking import StructureMasker
from utils.smoother import TemporalConsensusSmoother
from utils.malicious_optimizer import MaliciousSGD

class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()
class BaseVFL(object):
    def __init__(self, args, entire_model, train_dataset, test_dataset):
        # setup arguments
        self.args = args
        self.output_root = os.path.abspath(getattr(self.args, 'result_root', '.'))
        if isinstance(test_dataset, tuple) and len(test_dataset) == 2:
            public_val_dataset, final_test_dataset = test_dataset
        else:
            public_val_dataset = test_dataset
            final_test_dataset = test_dataset

        run_suffix = ''
        if getattr(self.args, 'acvfl', False):
            run_suffix = '_ACVFL_{}'.format(self.args.epsilon)
        elif self.args.defense_all:
            run_suffix = '_DPALL_{}'.format(self.args.epsilon)
        elif self.args.defense:
            run_suffix = '_DP_{}'.format(self.args.epsilon)
        elif self.args.ppdl:
            run_suffix = '_PPDL_tau{}_theta{}_noise{}'.format(
                self.args.ppdl_tau,
                self.args.ppdl_theta_u,
                self.args.ppdl_noise_std
            )
        elif self.args.our:
            run_suffix = '_OUR'
        if self.args.rl:
            run_suffix += '_RL'

        self.data_dir = os.path.join(self.output_root, 'data', self.args.attack, self.args.dataset,
            'data_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}'.format(self.args.num_passive,
                self.args.batch_size,
                self.args.attack_every_n_iter,
                self.args.epochs,
                self.args.attack_epoch,
                self.args.attack_id,
                self.args.simple,
                self.args.padding_mode,
                self.args.as_order,
                self.args.balanced,
                self.args.division_mode) + run_suffix)
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
        elif self.args.attack in ['reconstruction', 'pmc', 'amc', 'ressfl_fia']:
            for file_name in os.listdir(self.data_dir):
                if file_name.endswith('.pt'):
                    os.remove(os.path.join(self.data_dir, file_name))
        self.label_guess_dir = os.path.join(self.output_root, 'label_guess', self.args.attack, self.args.dataset,
            'data_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}'.format(self.args.num_passive,
                self.args.batch_size,
                self.args.attack_every_n_iter,
                self.args.epochs,
                self.args.attack_epoch,
                self.args.attack_id,
                self.args.simple,
                self.args.padding_mode,
                self.args.as_order,
                self.args.balanced,
                self.args.division_mode) + run_suffix)
        if not os.path.exists(self.label_guess_dir):
            os.makedirs(self.label_guess_dir)
        self.log_dir = os.path.join(self.output_root, 'log', self.args.attack, self.args.dataset,
            'log_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}'.format(self.args.num_passive,
                self.args.batch_size,
                self.args.attack_every_n_iter,
                self.args.epochs,
                self.args.attack_epoch,
                self.args.attack_id,
                self.args.simple,
                self.args.padding_mode,
                self.args.as_order,
                self.args.balanced,
                self.args.division_mode) + run_suffix)

        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        # --- 初始化日志与 Config 保存 ---
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存详细参数到 config.txt
        config_path = os.path.join(self.log_dir, 'config_{}.txt'.format(timestamp))
        with open(config_path, 'w', encoding='utf-8') as f:
            f.write("Time: {}\n".format(datetime.now()))
            f.write("Arguments:\n")
            for k, v in sorted(vars(args).items()): 
                f.write("{}: {}\n".format(k, v))
        
        # 重定向输出
        log_file_path = os.path.join(self.log_dir, 'run_{}.txt'.format(timestamp))
        sys.stdout = Logger(log_file_path)
        print(">>> Log Directory: {}".format(self.log_dir))
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # process dataset
        self._process_data(train_dataset, public_val_dataset, final_test_dataset)
        self.model = entire_model.to(self.device)

        self.structure_masker = StructureMasker(self.args, self)
        for i in range(self.args.num_passive):
            self.model.passive[i].register_forward_hook(self.structure_masker.get_hook(i))

        self.loss = torch.nn.CrossEntropyLoss()

        
        wd = 5e-4 if self.args.dataset == 'cifar10' else 0.0
        mom = 0.9 if self.args.dataset == 'cifar10' else 0.0

        self.optimizer_entire = torch.optim.SGD(self.model.parameters(), lr=args.lr_active, weight_decay=wd, momentum=mom)
        self.optimizer_active = torch.optim.SGD(self.model.active.parameters(), lr=args.lr_active, weight_decay=wd, momentum=mom)
        self.optimizer_passive = []
        for i in range(args.num_passive):
            lr = args.lr_attack if i == args.attack_id else args.lr_passive
            if self.args.attack == 'amc':
                self.optimizer_passive.append(
                    MaliciousSGD(
                        self.model.passive[i].parameters(),
                        lr=lr,
                        momentum=float(getattr(self.args, 'amc_momentum', 0.9)),
                        gamma=float(getattr(self.args, 'amc_gamma', 1.0)),
                        rmax=float(getattr(self.args, 'amc_rmax', 5.0)),
                        rmin=float(getattr(self.args, 'amc_rmin', 1.0)),
                        weight_decay=wd,
                    )
                )
            else:
                self.optimizer_passive.append(
                    torch.optim.SGD(
                        self.model.passive[i].parameters(),
                        lr=lr,
                        weight_decay=wd,
                        momentum=mom,
                    )
                )

        # 【仅限 CIFAR-10】挂载余弦退火调度器
        if self.args.dataset == 'cifar10':
            self.scheduler_entire = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer_entire, T_max=self.args.epochs)
            self.scheduler_active = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer_active, T_max=self.args.epochs)
            self.scheduler_passive = []
            for i in range(args.num_passive):
                self.scheduler_passive.append(torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer_passive[i], T_max=self.args.epochs))

        # setup metrics
        self.metrics = Metrics(args)
        self.iteration = None
        self.num_classes = datasets.datasets_classes[self.args.dataset]

        self.local_history_grads = {}
        self.train_dataset_len = len(train_dataset.dataset) if hasattr(train_dataset, 'dataset') else len(train_dataset)
        sample_rate = self.args.batch_size / self.train_dataset_len
        self.privacy_monitor = PrivacyMonitor(
            num_parties=self.args.num_passive, 
            sample_rate=sample_rate, 
            delta=1e-5,
            mechanism='gaussian',
            use_dim_amplification=False,
        )
        self.forward_privacy_monitor = PrivacyMonitor(
            num_parties=self.args.num_passive,
            sample_rate=sample_rate,
            delta=1e-5,
            mechanism='gaussian',
            use_dim_amplification=False,
            verbose=False,
        )
        self.backward_privacy_monitor = PrivacyMonitor(
            num_parties=self.args.num_passive,
            sample_rate=sample_rate,
            delta=1e-5,
            mechanism='gaussian',
            use_dim_amplification=False,
            verbose=False,
        )
        self.log_acc_history = []
        self.attack_acc_history = []
        self.esi_tracker = deque(maxlen=self.args.sac_window_size)

        self.norm_tracker = {}
        self.forward_norm_tracker = {}
        self.tc_smoother = TemporalConsensusSmoother(num_parties=self.args.num_passive)
        self.smooth_sizes = [0.0] * self.args.num_passive
        self.smooth_waits = [0] * self.args.num_passive
        self.epoch = 0
        self.batch_idx = 0

        self.adaptive_clipping_state = {}
        self.current_forward_defense_plan = None
        self.current_forward_defense_stats = {}
        self.q_forward_fixed = float(np.clip(getattr(self.args, 'q_forward', 0.3), 1e-6, 1.0))
        self.q_weak_fixed = float(np.clip(getattr(self.args, 'q_weak_fixed', 0.5), 1e-6, 1.0))
        self.fixed_forward_eps = 0.0
        self.forward_total_eps_target = 0.0
        self.backward_total_eps_target = 0.0
        self.projected_composed_eps = 0.0
        self.sample_rate = sample_rate
        self.total_training_steps = self.args.epochs * len(self.train_dataset)
        self.target_avg_epsilon = self.args.epsilon
        self.rl_agent = None 
        if self.args.rl:
            print("Risk-Aware RL Agent Enabled (Batch-Level Decision).")
            actual_steps_per_epoch = len(self.train_dataset)  
            q = self.args.batch_size / self.train_dataset_len 
            self.total_training_steps = self.args.epochs * actual_steps_per_epoch
            self.sample_rate = q
            self._initialize_bidirectional_privacy_plan()

            state_dim = 8
            action_dim = 6
            self.rl_agent = rl_agent_module.RLPDPAgent(state_dim, action_dim, args)
            # RL 辅助变量
            self.critial_idx_list = [] 
            self.strongest_idx_list = [] 
            self.secondary_idx_list = []
            self.all_rewards_log = []
            self.idx_count_list = [0] * args.num_passive
            self.latest_party_scores = [1.0 for _ in range(self.args.num_passive)]
            self.canonical_id_scores = []
            self.canonical_id_details = {}
            self.static_identification_done = False
            
            # 状态跟踪窗口
            self.state_window_size = self.args.sac_window_size
            self.utility_tracker = deque(maxlen=self.state_window_size)
            self.strong_acc_tracker = deque(maxlen=self.state_window_size)
            self.secondary_acc_tracker = deque(maxlen=self.state_window_size)
            self.weak_acc_tracker = deque(maxlen=self.state_window_size)
            
            self.last_state = None
            self.last_action = None
            self.prev_executed_action = None
            self.sac_update_interval = max(1, int(getattr(self.args, 'sac_update_interval', 4)))
            self.sac_updates_per_step = max(1, int(getattr(self.args, 'sac_updates_per_step', 1)))
            self.sac_action_ema = float(np.clip(getattr(self.args, 'sac_action_ema', 0.8), 0.0, 0.999))
            
            
            if self.args.our:
                print("Warning: --rl is active, --our is being disabled.")
                self.args.our = False

    def _initialize_bidirectional_privacy_plan(self):
        total_target_eps = float(self.args.epsilon)
        forward_ratio = float(np.clip(getattr(self.args, 'forward_budget_ratio', 0.3), 1e-6, 1.0 - 1e-6))

        manual_forward_step_eps = float(getattr(self.args, 'forward_fixed_eps', -1.0))
        if manual_forward_step_eps > 0.0:
            self.fixed_forward_eps = manual_forward_step_eps
            self.forward_total_eps_target = dp.compute_epsilon_from_constant_step(
                self.fixed_forward_eps,
                total_steps=self.total_training_steps,
                q=self.sample_rate,
                delta=self.privacy_monitor.delta,
            )
        else:
            self.forward_total_eps_target = total_target_eps * forward_ratio
            self.fixed_forward_eps = dp.compute_step_epsilon_for_target(
                self.forward_total_eps_target,
                total_steps=self.total_training_steps,
                q=self.sample_rate,
                delta=self.privacy_monitor.delta,
            )

        empty_rdp = np.zeros_like(self.privacy_monitor.rdp_history)
        self.base_step_eps = dp.solve_backward_step_epsilon_for_total(
            current_rdp_history=empty_rdp,
            remaining_steps=self.total_training_steps,
            q=self.sample_rate,
            total_target_eps=total_target_eps,
            forward_step_epsilon=self.fixed_forward_eps,
            delta=self.privacy_monitor.delta,
            initial_high=max(self.fixed_forward_eps, 1.0),
        )
        self.backward_total_eps_target = dp.compute_epsilon_from_constant_step(
            self.base_step_eps,
            total_steps=self.total_training_steps,
            q=self.sample_rate,
            delta=self.privacy_monitor.delta,
        )
        self.projected_composed_eps = dp.project_final_average_epsilon(
            current_rdp_history=empty_rdp,
            remaining_steps=self.total_training_steps,
            q=self.sample_rate,
            future_step_eps_list=[self.fixed_forward_eps, self.base_step_eps],
            delta=self.privacy_monitor.delta,
        )

        print(
            f"[RL Initialization] Forward budget target(view) = {self.forward_total_eps_target:.4f} "
            f"(ratio={forward_ratio:.2f}, q_forward={self.q_forward_fixed:.2f})"
        )
        print(f"[RL Initialization] Fixed forward per-step eps = {self.fixed_forward_eps:.6f}")
        print(f"[RL Initialization] Planned backward budget(view) = {self.backward_total_eps_target:.4f}")
        print(f"[RL Initialization] Initial backward per-step eps cap = {self.base_step_eps:.6f}")
        print(f"[RL Initialization] Projected composed eps at final step = {self.projected_composed_eps:.4f}")

    def _get_current_backward_cap_eps(self, epoch, batch_idx):
        if not getattr(self.args, 'rl', False):
            return 0.0
        return float(max(self.base_step_eps, 1e-8))

    def _process_data(self, train_dataset, public_val_dataset, test_dataset):
        sample_list = None
        if self.args.division_mode == 'random':
            if self.args.dataset not in ['mnist', 'cifar10']:
                raise ValueError("Random division only supports MNIST and CIFAR-10.")

            sample_list = []
            if self.args.num_passive == 1:
                sample_list.append(list(range(28)) if self.args.dataset == "mnist" else list(range(32)))
            elif self.args.num_passive == 2:
                if self.args.dataset == "mnist":
                    list_0 = [1, 4, 5, 7, 9, 11, 13, 14, 16, 18, 19, 23, 24, 26]
                    list_1 = [0, 2, 3, 6, 8, 10, 12, 15, 17, 20, 21, 22, 25, 27]
                else:
                    list_0 = [0, 3, 4, 5, 6, 7, 9, 14, 15, 16, 22, 23, 28, 29, 30, 31]
                    list_1 = [1, 2, 8, 10, 11, 12, 13, 17, 18, 19, 20, 21, 24, 25, 26, 27]
                sample_list.extend([list_0, list_1])
            elif self.args.num_passive == 4:
                if self.args.dataset == "mnist":
                    list_0 = [1, 2, 3, 17, 20, 23, 27]
                    list_1 = [6, 8, 11, 12, 13, 14, 24]
                    list_2 = [5, 7, 9, 10, 22, 25, 26]
                    list_3 = [0, 4, 15, 16, 18, 19, 21]
                else:
                    list_0 = [0, 4, 6, 14, 20, 24, 25, 28]
                    list_1 = [1, 3, 9, 15, 17, 19, 22, 27]
                    list_2 = [5, 7, 11, 16, 18, 21, 23, 31]
                    list_3 = [2, 8, 10, 12, 13, 26, 29, 30]
                sample_list.extend([list_0, list_1, list_2, list_3])
        elif self.args.division_mode == 'imbalanced':
            if self.args.dataset not in ['mnist', 'cifar10']:
                raise ValueError("Imbalance division only supports MNIST and CIFAR-10.")

            sample_list = []
            if self.args.num_passive == 1:
                sample_list.append(list(range(28)) if self.args.dataset == "mnist" else list(range(32)))
            elif self.args.num_passive == 2:
                if self.args.dataset == "mnist":
                    list_0 = [0, 2, 3, 4, 7, 9, 10, 11, 12, 14, 15, 16, 18, 19, 21, 22, 23, 25, 26, 27]
                    list_1 = [1, 5, 6, 8, 13, 17, 20, 24]
                else:
                    list_0 = [0, 3, 4, 7, 8, 9, 10, 13, 14, 15, 16, 18, 21, 22, 24, 25, 26, 28, 30, 31]
                    list_1 = [1, 2, 5, 6, 11, 12, 17, 19, 20, 23, 27, 29]
                sample_list.extend([list_0, list_1])
            elif self.args.num_passive == 4:
                if self.args.dataset == "mnist":
                    list_0 = [1, 3, 4, 5, 7, 11, 14, 15, 19, 21, 23, 27]
                    list_1 = [2, 6, 9, 10, 12, 22]
                    list_2 = [0, 13, 17]
                    list_3 = [8, 16, 18, 20, 24, 25, 26]
                else:
                    list_0 = [0, 3, 6, 7, 12, 14, 15, 16, 23, 27, 29, 30, 31]
                    list_1 = [1, 2, 10, 13, 19, 22, 24]
                    list_2 = [8, 9, 11, 26]
                    list_3 = [4, 5, 17, 18, 20, 21, 25, 28]
                sample_list.extend([list_0, list_1, list_2, list_3])

        def process_loader(loader):
            processed_dataset = []
            processed_len = 0
            for batch_data in loader:
                data, labels = batch_data

                if self.args.padding_mode:
                    processed_data = []
                    for i in range(self.args.num_passive):
                        if i == self.args.attack_id:
                            processed_data.append(data)
                        else:
                            processed_data.append(torch.rand(data.shape))
                elif self.args.division_mode == 'vertical':
                    if self.args.dataset == "criteo":
                        processed_data = list(torch.chunk(data, self.args.num_passive, dim=1))
                    else:
                        processed_data = list(torch.chunk(data, self.args.num_passive, dim=3))
                elif self.args.division_mode in ['random', 'imbalanced']:
                    processed_data = []
                    for i in range(self.args.num_passive):
                        processed_data.append(data.index_select(3, torch.tensor(sample_list[i])))
                else:
                    raise ValueError("Unsupported division mode: {}".format(self.args.division_mode))

                processed_dataset.append([processed_data, labels])
                processed_len += len(data)

            return processed_dataset, processed_len

        self.train_dataset, self.train_dataset_len = process_loader(train_dataset)
        self.public_val_dataset, self.public_val_dataset_len = process_loader(public_val_dataset)
        self.test_dataset, self.test_dataset_len = process_loader(test_dataset)
        self.aux_val_dataset = self.public_val_dataset
        self.aux_val_dataset_len = self.public_val_dataset_len

        print("Finish processing dataset.")
    
    def _calculate_main_task_acc(self, pred, labels):
        
        pred_labels = pred.argmax(dim=1)
        correct = pred_labels.eq(labels).sum().item()
        if labels.shape[0] == 0:
            return 0.0
        return 100. * correct / labels.shape[0]

    def _get_fixed_forward_eps_list(self):
        if not getattr(self.args, 'rl', False):
            return [0.0] * self.args.num_passive
        fixed_forward_eps = float(max(getattr(self, 'fixed_forward_eps', 0.0), 0.0))
        return [fixed_forward_eps] * self.args.num_passive

    def _step_rl_privacy_accounting(self, forward_eps_list, backward_eps_list, backward_q_list):
        if not getattr(self.args, 'rl', False):
            return
        release_specs = []
        if forward_eps_list is not None:
            forward_q_list = [1.0] * self.args.num_passive
            self.forward_privacy_monitor.step(forward_eps_list, q_sparse_list=forward_q_list)
            release_specs.append((forward_eps_list, forward_q_list))
        if backward_eps_list is not None:
            self.backward_privacy_monitor.step(backward_eps_list, q_sparse_list=backward_q_list)
            release_specs.append((backward_eps_list, backward_q_list))
        if release_specs:
            self.privacy_monitor.compose(release_specs)

    def _set_current_forward_defense(self, forward_eps_list):
        initial_clip = float(getattr(self.args, 'clip_threshold_forward', 1.0))
        self.current_forward_defense_stats = {}
        self.current_forward_defense_plan = {}
        for party_id, forward_eps in enumerate(forward_eps_list):
            forward_eps = float(max(forward_eps, 0.0))
            enabled = bool(forward_eps > 0.0)
            self.current_forward_defense_plan[party_id] = {
                'enabled': enabled,
                'targeted': enabled,
                'reason': 'active' if enabled else 'zero_eps',
                'epsilon': forward_eps,
                'initial_clip': initial_clip,
            }

    def _clear_current_forward_defense(self):
        self.current_forward_defense_plan = None
        self.current_forward_defense_stats = {}

    def _log_amc_optimizer_stats(self, batch_idx):
        if self.args.attack != 'amc':
            return
        if (batch_idx + 1) % 100 != 0 and (batch_idx + 1) != self.iteration:
            return

        logs = []
        for i, opt in enumerate(self.optimizer_passive):
            stats = getattr(opt, "last_step_stats", None)
            if stats is None:
                continue
            logs.append(
                "P{}:S={:.3f}/{:.3f}/{:.3f} G={:.3f} V={:.3f} T={} NF={} RV={} FB={}".format(
                    i,
                    stats["scale_mean"],
                    stats["scale_min"],
                    stats["scale_max"],
                    stats["grad_norm_mean"],
                    stats["velocity_norm_mean"],
                    stats["num_tensors"],
                    stats.get("nonfinite_grad_tensors", 0),
                    stats.get("reset_velocity_tensors", 0),
                    stats.get("fallback_step_tensors", 0),
                )
            )
        if logs:
            print("  [AMC Opt  ] {}".format(" ".join(logs)))

    def train(self):
        self.iteration = len(self.train_dataset)
        stop_training = False
        q = self.args.batch_size / self.train_dataset_len
        self.eval_reward_history = []

        if getattr(self.args, 'rl', False) and len(self.public_val_dataset) > 0:
            max_public_batches = getattr(self.args, 'structure_public_batches', 20)
            if max_public_batches > 0 and len(self.structure_masker.static_importance) == 0:
                print("\n[Structure Masker] Calibrating structural prior from auxiliary held-out validation data...")
                self.structure_masker.calibrate_from_aux_data(
                    self.aux_val_dataset,
                    self.model,
                    self.device,
                    max_batches=max_public_batches,
                )
            if max_public_batches > 0:
                print("\n[Canonical ID] Building epsilon-invariant auxiliary identification scores...")
                rl_helpers.build_canonical_aux_identification(self, max_batches=max_public_batches)
                canonical_norm = self.canonical_id_details.get("canonical_norm", rl_helpers.normalize_party_scores(self.canonical_id_scores))
                clean_scores = self.canonical_id_details.get("clean_embedding_scores", [0.0 for _ in range(self.args.num_passive)])
                for i, final_score in enumerate(canonical_norm):
                    party_name = ["MLP", "FC1", "ResNet18", "CNN"][i] if i < 4 else f"P{i}"
                    print(
                        f"  [ID {i} ({party_name})] "
                        f"CleanSep={clean_scores[i]:.2f}% "
                        f"Canonical={final_score:.4f}"
                    )

        for epoch in range(self.args.epochs):
            self.epoch = epoch

            self.model.train()
            self.model.active.train()
            for i in range(self.args.num_passive):
                self.model.passive[i].train()

            train_loss = 0.0
            correct = 0
            total = 0
            dispersion_list = []


            total_updates_count = [0] * self.args.num_passive
            total_accumulated_gradients = [0] * self.args.num_passive
            interval_stats = {
                i: {
                    'eps': [],
                    'q': [],
                    'zero': [],
                    'sig': [],
                    'noise_std': [],
                    'clip': [],
                    'norm': [],
                    'clip_coef': [],
                    'clipped_norm': [],
                    'released_norm': [],
                    'debiased_norm': [],
                    'next_clip_target': [],
                    'final_norm': [],
                    'snr': [],
                    'f_eps': [],
                    'f_targeted': [],
                    'f_enabled': [],
                    'f_noise_std': [],
                    'f_clip': [],
                    'f_norm': [],
                    'f_next_clip': [],
                    'f_mask_keep_prob': [],
                    'f_mask_realized_keep': [],
                }
                for i in range(self.args.num_passive)
            }

            for batch_idx, batch_data in enumerate(self.train_dataset):
                self.batch_idx = batch_idx
                current_avg_spent = self.privacy_monitor.get_avg_spent(force=True)
                if current_avg_spent > self.args.epsilon + 1e-5: 
                    print(f"\n[Privacy Alert] Privacy budget ({self.args.epsilon}) exhausted at Epoch {epoch+1}, Step {batch_idx+1}!")
                    self.privacy_monitor.report() 
                    return
                data, labels = batch_data

                current_step_total_eps_list = None
                current_step_forward_eps_list = None
                current_step_backward_eps_list = None
                current_step_q_list = None
                grad_emb_noised_for_update = None
                current_backward_cap_eps = 0.0

                if self.args.rl:
                    current_backward_cap_eps = self._get_current_backward_cap_eps(epoch, batch_idx)
                    if not self.static_identification_done:
                        current_step_total_eps_list = [current_backward_cap_eps] * self.args.num_passive
                        current_step_q_list = [self.q_weak_fixed] * self.args.num_passive
                    else:
                        raw_cluster_acc = self.latest_party_scores.copy()
                        raw_main_task_acc = rl_helpers.calculate_public_main_task_acc(self, batch_idx)
                        public_grad_norms = rl_helpers.calculate_public_party_grad_norms(self, batch_idx)

                        valid_strongest_idx = [idx for idx in self.strongest_idx_list if idx < len(raw_cluster_acc)]
                        valid_secondary_idx = [idx for idx in self.secondary_idx_list if idx < len(raw_cluster_acc)]
                        acc_strongest = [acc for i, acc in enumerate(raw_cluster_acc) if i in valid_strongest_idx]
                        acc_secondary = [acc for i, acc in enumerate(raw_cluster_acc) if i in valid_secondary_idx]
                        acc_weak = [acc for i, acc in enumerate(raw_cluster_acc) if i not in valid_strongest_idx and i not in valid_secondary_idx]
                        raw_mean_strongest = np.mean(acc_strongest) if len(acc_strongest) > 0 else 0
                        raw_mean_secondary = np.mean(acc_secondary) if len(acc_secondary) > 0 else 0
                        raw_mean_weak = np.mean(acc_weak) if len(acc_weak) > 0 else 0

                        self.attack_acc_history.append(raw_cluster_acc.copy())
                        self.utility_tracker.append(raw_main_task_acc)
                        self.strong_acc_tracker.append(raw_mean_strongest)
                        self.secondary_acc_tracker.append(raw_mean_secondary)
                        self.weak_acc_tracker.append(raw_mean_weak)

                        done = (batch_idx == self.iteration - 1)

                        if len(self.utility_tracker) < self.state_window_size:
                            eps_s = current_backward_cap_eps
                            eps_m = current_backward_cap_eps
                            eps_w = current_backward_cap_eps
                            q_s, q_m, q_w = self.q_weak_fixed, self.q_weak_fixed, self.q_weak_fixed

                            if len(self.rl_agent.replay_buffer) > self.rl_agent.batch_size:
                                if batch_idx % self.sac_update_interval == 0:
                                    for _ in range(self.sac_updates_per_step):
                                        self.rl_agent.learn()
                        else:
                            smooth_strong = np.mean(self.strong_acc_tracker)
                            smooth_secondary = np.mean(self.secondary_acc_tracker)
                            smooth_weak = np.mean(self.weak_acc_tracker)
                            smooth_utility = np.mean(self.utility_tracker)
                            gap_sm = (smooth_strong - smooth_secondary) if (smooth_strong > 0 and smooth_secondary > 0) else 0
                            gap_mw = (smooth_secondary - smooth_weak) if (smooth_secondary > 0 and smooth_weak > 0) else 0

                            state_t = rl_helpers.construct_rl_state(
                                self,
                                smooth_strong, smooth_secondary, smooth_weak,
                                gap_sm, gap_mw, smooth_utility
                            )

                            if self.last_state is not None and self.last_action is not None:
                                eps_tuple = self.rl_agent.scale_action(
                                    self.last_action, base_step_eps=current_backward_cap_eps
                                )
                                reward_t = self.rl_agent.calculate_reward(self.last_state, state_t, eps_tuple)
                                punishment_t = self.rl_agent.calculate_punishment(state_t, self.args)
                                final_reward = reward_t - punishment_t
                                self.all_rewards_log.append(final_reward)
                                self.rl_agent.replay_buffer.push(
                                    self.last_state, self.last_action, state_t,
                                    final_reward, done
                                )

                            action_t_tanh, _, _ = self.rl_agent.choose_action(state_t)
                            action_t_tanh_numpy = action_t_tanh.cpu().numpy().flatten()
                            if self.prev_executed_action is None or self.sac_action_ema <= 0.0:
                                executed_action = action_t_tanh_numpy
                            else:
                                executed_action = (
                                    self.sac_action_ema * self.prev_executed_action
                                    + (1.0 - self.sac_action_ema) * action_t_tanh_numpy
                                )

                            (price_s, price_m, eps_w, q_s, q_m, q_w) = self.rl_agent.scale_action(
                                executed_action,
                                base_step_eps=current_backward_cap_eps
                            )
                            q_w = self.q_weak_fixed

                            s_id = self.strongest_idx_list[0] if len(self.strongest_idx_list) > 0 else 0
                            m_id = self.secondary_idx_list[0] if len(self.secondary_idx_list) > 0 else 0

                            delta_c = getattr(self.args, 'delta_c', 1e-5)
                            norm_s = public_grad_norms[s_id] if s_id < len(public_grad_norms) else 1.0
                            norm_m = public_grad_norms[m_id] if m_id < len(public_grad_norms) else 1.0
                            public_norm_mean = max(float(np.mean(public_grad_norms)), 1e-8)

                            I_s = norm_s / (public_norm_mean + delta_c)
                            I_m = norm_m / (public_norm_mean + delta_c)

                            eps_max_limit = current_backward_cap_eps
                            p_max = self.rl_agent.max_price
                            C_0 = p_max / (eps_max_limit + 1e-5)
                            c_s = C_0 / (I_s + delta_c)
                            c_m = C_0 / (I_m + delta_c)

                            eps_w_anchor = eps_w
                            strong_min_ratio = getattr(self.args, 'eps_strong_min_ratio', 0.6)
                            strong_max_ratio = getattr(self.args, 'eps_strong_max_ratio', 0.95)
                            secondary_min_ratio = getattr(self.args, 'eps_secondary_min_ratio', 0.4)
                            secondary_max_ratio = getattr(self.args, 'eps_secondary_max_ratio', 0.85)

                            eps_min_limit = eps_w_anchor * strong_min_ratio
                            eps_max_limit = eps_w_anchor * strong_max_ratio
                            eps_max_limit_secondary = eps_w_anchor * secondary_max_ratio
                            eps_min_limit_secondary = eps_w_anchor * secondary_min_ratio

                            eps_s = min(max(price_s / c_s, eps_min_limit), eps_max_limit)
                            eps_m = min(max(price_m / c_m, eps_min_limit_secondary), eps_max_limit_secondary)

                            if len(self.rl_agent.replay_buffer) > self.rl_agent.batch_size:
                                if batch_idx % self.sac_update_interval == 0:
                                    for _ in range(self.sac_updates_per_step):
                                        self.rl_agent.learn()
                            self.last_state = state_t
                            self.last_action = executed_action
                            self.prev_executed_action = executed_action
                            if done:
                                self.last_state = None
                                self.last_action = None
                                self.prev_executed_action = None

                        current_step_total_eps_list = []
                        current_step_q_list = []
                        for i in range(self.args.num_passive):
                            if i in self.strongest_idx_list:
                                cur_eps_total, cur_q = eps_s, q_s
                            elif i in self.secondary_idx_list:
                                cur_eps_total, cur_q = eps_m, q_m
                            else:
                                cur_eps_total, cur_q = eps_w, q_w
                            current_step_total_eps_list.append(cur_eps_total)
                            current_step_q_list.append(cur_q)

                    current_step_forward_eps_list = self._get_fixed_forward_eps_list()
                    current_step_backward_eps_list = [float(eps) for eps in current_step_total_eps_list]
                    self._set_current_forward_defense(current_step_forward_eps_list)

                data = [d.to(self.device) for d in data]
                labels = labels.to(self.device)
                emb, logit, pred = self.model(data)
                batch_main_acc = self._calculate_main_task_acc(pred, labels)

                if self.args.rl and self.current_forward_defense_stats:
                    for i in range(self.args.num_passive):
                        f_stats = self.current_forward_defense_stats.get(i)
                        if f_stats is None:
                            continue
                        f_plan = None
                        if self.current_forward_defense_plan is not None:
                            f_plan = self.current_forward_defense_plan.get(i)
                        f_enabled = bool(f_plan is not None and f_plan.get('enabled', False))
                        f_targeted = bool(f_plan is not None and f_plan.get('targeted', False))
                        interval_stats[i]['f_eps'].append(
                            current_step_forward_eps_list[i]
                            if current_step_forward_eps_list is not None
                            else 0.0
                        )
                        interval_stats[i]['f_targeted'].append(1.0 if f_targeted else 0.0)
                        interval_stats[i]['f_enabled'].append(1.0 if f_enabled else 0.0)
                        interval_stats[i]['f_noise_std'].append(f_stats.get('noise_std', 0.0))
                        interval_stats[i]['f_clip'].append(f_stats.get('clip', 0.0))
                        interval_stats[i]['f_norm'].append(f_stats.get('norm', 0.0))
                        interval_stats[i]['f_next_clip'].append(f_stats.get('next_clip_target', 0.0))
                        interval_stats[i]['f_mask_keep_prob'].append(f_stats.get('mask_keep_prob', 1.0))
                        interval_stats[i]['f_mask_realized_keep'].append(f_stats.get('mask_realized_keep', 1.0))

                if self.args.rl:
                    self.log_acc_history.append(batch_main_acc)
                loss = self.loss(pred, labels)
              
                log_eps_str=[]
                # zero grad for all optimizers
                self.optimizer_entire.zero_grad()
                self.optimizer_active.zero_grad()
                for i in range(self.args.num_passive):
                    self.optimizer_passive[i].zero_grad()

                loss.backward(retain_graph=True)
                grad = torch.autograd.grad(loss, emb, retain_graph=True, create_graph=True)
                if not (self.args.defense or self.args.defense_all or getattr(self.args, 'acvfl', False) or self.args.rl):
                    if batch_idx % 50 == 0:  # Print every 50 batches to avoid flooding the console
                        with torch.no_grad():
                            norms = [f"P{i}: {torch.norm(g, p=2).item():.4f}" for i, g in enumerate(grad)]
                            print(f"[Step {batch_idx}] Clean Grad Norms: {', '.join(norms)}")
                if getattr(self.args, 'acvfl', False):
                    step_epsilon = dp.compute_step_epsilon(self.args, self.iteration ,q)
                    
                    noisy_grad_list = []
                    for i in range(self.args.num_passive):

                        noisy_g = dp.dp_defense_adaptive(
                            grad[i], 
                            passive_id=i, 
                            epsilon=step_epsilon, 
                            device=self.device,
                            adaptive_state=self.adaptive_clipping_state,
                            target_quantile=0.5, 
                            lr_c=0.2           
                        )

                        if emb[i].requires_grad:
                            emb[i].backward(noisy_g, retain_graph=True)
                            
                        noisy_grad_list.append(noisy_g)

                    self.privacy_monitor.step([step_epsilon] * self.args.num_passive)
                    grad = tuple(noisy_grad_list)

                elif self.args.rl:
                    # 1. 静态识别强弱势方 (Epoch 0)
                    if not self.static_identification_done:
                        grad_emb_noised_for_update = []
                        released_norm_scores = []
                        self._step_rl_privacy_accounting(
                            current_step_forward_eps_list,
                            current_step_backward_eps_list,
                            current_step_q_list,
                        )
                        for i in range(self.args.num_passive):
                            noisy_g, stats = dp.dp_perturb_sampling_adaptive(
                                grad[i], passive_id=i, epsilon=current_step_backward_eps_list[i],
                                sampling_rate=current_step_q_list[i], device=self.device,
                                history_grads=self.local_history_grads,
                                norm_tracker=self.norm_tracker,
                                initial_clip=getattr(self.args, 'clip_threshold', 1.0),
                            )
                            grad_emb_noised_for_update.append(noisy_g)
                            released_norm_scores.append(rl_helpers.compute_noisy_l2_base_score(stats))
                            interval_stats[i]['eps'].append(current_step_backward_eps_list[i])
                            interval_stats[i]['q'].append(current_step_q_list[i])
                            interval_stats[i]['zero'].append(stats['sparsity'])
                            interval_stats[i]['sig'].append(stats['sigma'])
                            interval_stats[i]['noise_std'].append(stats['noise_std'])
                            interval_stats[i]['clip'].append(stats['clip'])
                            interval_stats[i]['norm'].append(stats['norm'])
                            interval_stats[i]['clip_coef'].append(stats['clip_coef'])
                            interval_stats[i]['clipped_norm'].append(stats['clipped_norm'])
                            interval_stats[i]['released_norm'].append(stats['released_norm'])
                            interval_stats[i]['debiased_norm'].append(stats['debiased_norm'])
                            interval_stats[i]['next_clip_target'].append(stats['next_clip_target'])
                            interval_stats[i]['final_norm'].append(stats['final_norm'])
                            interval_stats[i]['snr'].append(stats['snr'])
                            log_eps_str.append(
                                f"P{i}:F={current_step_forward_eps_list[i]:.3f}/"
                                f"B={current_step_backward_eps_list[i]:.3f}/"
                                f"Q={current_step_q_list[i]:.2f}"
                            )

                        normalized_scores = rl_helpers.normalize_party_scores(released_norm_scores)
                        self.latest_party_scores = normalized_scores.copy()

                        # 反向传播
                        for i in range(self.args.num_passive):
                            if emb[i].requires_grad:
                                emb[i].backward(grad_emb_noised_for_update[i], retain_graph=True)
                        
                        if batch_idx == min(299, self.iteration - 1) and epoch == 0:
                            print(f"\n[Static ID] Canonical Auxiliary Identification (Steps: {batch_idx+1})")
                            if len(self.canonical_id_scores) == self.args.num_passive:
                                ranking_scores = self.canonical_id_scores
                                ranking_source = "epsilon-invariant canonical auxiliary ID"
                                canonical_norm = self.canonical_id_details.get(
                                    "canonical_norm",
                                    rl_helpers.normalize_party_scores(self.canonical_id_scores),
                                )
                                print(f"  [Static ID] Final Source -> {ranking_source}")
                                for i, canonical_score in enumerate(canonical_norm):
                                    party_name = ["MLP", "FC1", "ResNet18", "CNN"][i] if i < 4 else f"P{i}"
                                    print(
                                        f"  [ID {i} ({party_name})] CanonicalScore: {canonical_score:.4f}"
                                    )
                            else:
                                ranking_scores = self.latest_party_scores.copy()
                                ranking_source = "fallback noisy-L2 proxy"
                                print(f"  [Static ID] Final Source -> {ranking_source}")

                            self.latest_party_scores = rl_helpers.normalize_party_scores(ranking_scores)
                            sorted_indices = np.argsort(np.array(ranking_scores, dtype=np.float64))[::-1]
                            
                            if self.args.num_passive == 2:
                                self.strongest_idx_list.append(sorted_indices[0])
                            else:
                                self.strongest_idx_list.append(sorted_indices[0])
                                self.secondary_idx_list.append(sorted_indices[1])

                            self.static_identification_done = True
                            print(f"  [Static ID] Result -> Strongest: {self.strongest_idx_list}, Secondary: {self.secondary_idx_list}")


                    else:
                        grad_emb_noised_for_update = [None] * self.args.num_passive
                        current_step_score_list = []
                        self._step_rl_privacy_accounting(
                            current_step_forward_eps_list,
                            current_step_backward_eps_list,
                            current_step_q_list,
                        )

                        for i in range(self.args.num_passive):
                            cur_eps = current_step_backward_eps_list[i]
                            cur_q = current_step_q_list[i]

                            log_eps_str.append(
                                f"P{i}:F={current_step_forward_eps_list[i]:.3f}/"
                                f"B={cur_eps:.3f}/Q={cur_q:.2f}"
                            )
                            grad_for_update = grad[i].detach().clone()

                            noisy_sparse_grad, stats = dp.dp_perturb_sampling_adaptive(
                                grad_for_update,
                                passive_id=i,
                                epsilon=cur_eps,
                                sampling_rate=cur_q,
                                device=self.device,
                                history_grads=self.local_history_grads,
                                norm_tracker=self.norm_tracker,
                                initial_clip=getattr(self.args, 'clip_threshold', 1.0),
                            )
                            interval_stats[i]['eps'].append(cur_eps)
                            interval_stats[i]['q'].append(cur_q)
                            interval_stats[i]['zero'].append(stats['sparsity'])
                            interval_stats[i]['sig'].append(stats['sigma'])
                            interval_stats[i]['noise_std'].append(stats['noise_std'])
                            interval_stats[i]['clip'].append(stats['clip'])
                            interval_stats[i]['norm'].append(stats['norm'])
                            interval_stats[i]['clip_coef'].append(stats['clip_coef'])
                            interval_stats[i]['clipped_norm'].append(stats['clipped_norm'])
                            interval_stats[i]['released_norm'].append(stats['released_norm'])
                            interval_stats[i]['debiased_norm'].append(stats['debiased_norm'])
                            interval_stats[i]['next_clip_target'].append(stats['next_clip_target'])
                            interval_stats[i]['final_norm'].append(stats['final_norm'])
                            interval_stats[i]['snr'].append(stats['snr'])
                            current_step_score_list.append(rl_helpers.compute_noisy_l2_base_score(stats))

                            if self.args.rl and getattr(self.args, 'tc_smoother', False):
                                should_apply, final_smoothed_grad, current_size = self.tc_smoother.step(
                                    party_id=i,
                                    new_noisy_grad=noisy_sparse_grad,
                                    current_eps=cur_eps
                                )
                            else:
                                should_apply = True
                                final_smoothed_grad = noisy_sparse_grad
                                current_size = 1

                            self.smooth_waits[i] = current_size

                            if should_apply:
                                if emb[i].requires_grad and final_smoothed_grad.shape == emb[i].shape:
                                    emb[i].backward(final_smoothed_grad, retain_graph=True)
                                    grad_emb_noised_for_update[i] = final_smoothed_grad
                                    self.smooth_sizes[i] = 0.9 * self.smooth_sizes[i] + 0.1 * current_size
                                    total_updates_count[i] += 1
                                    total_accumulated_gradients[i] += current_size
                        for i in range(self.args.num_passive):
                            if grad_emb_noised_for_update[i] is None:
                                grad_emb_noised_for_update[i] = torch.zeros_like(emb[i].detach())
                        self.latest_party_scores = rl_helpers.normalize_party_scores(current_step_score_list)
                        grad = grad_emb_noised_for_update


                else:
                    if self.args.ppdl:
                        step_epsilon = dp.compute_step_epsilon(self.args, self.iteration, q)
                        grad, used_eps = ppdl.ppdl_defense(grad, self.args, step_eps=step_epsilon, device=self.device) 
                        if hasattr(self, 'privacy_monitor'):
                            q_sparse_list = [1.0] * self.args.num_passive
                            self.privacy_monitor.step([used_eps] * self.args.num_passive, q_sparse_list=q_sparse_list)                
                    elif self.args.defense:
                        grad = dp.dp_defense(grad, self.args, device=self.device)
                    elif self.args.defense_all:
                        grad, used_eps = dp.dp_noise(grad, self.args, device=self.device, steps_per_epoch=self.iteration, q=q)
                        self.privacy_monitor.step([used_eps] * self.args.num_passive)
                    if not self.args.acvfl:
                        for i in range(self.args.num_passive):
                            if emb[i].requires_grad:
                                emb[i].backward(grad[i], retain_graph=True)

                # attack
                if self.args.attack in ['reconstruction', 'pmc', 'amc', 'ressfl_fia']:
                    # record embeddings, gradients, and labels
                    # process emb
                    passive_emb = []
                    for passive_id in range(self.args.num_passive):
                        passive_emb.append(emb[passive_id].clone().detach().cpu())

                    # process grad
                    # grad = torch.autograd.grad(loss, emb, create_graph=True)
                    if self.args.defense:
                        if (batch_idx + 1) % self.args.attack_every_n_iter == 0 or (batch_idx + 1) == self.iteration:
                            grad = dp.dp_defense(grad, self.args, device=self.device)
                            emb[self.args.attack_id].backward(grad[self.args.attack_id])
                    if self.args.defense_all:
                        if (batch_idx + 1) % self.args.attack_every_n_iter == 0 or (batch_idx + 1) == self.iteration:
                            grad = dp.dp_defense_all(grad, self.args, device=self.device)
                            for i in range(self.args.num_passive):
                                emb[i].backward(grad[i])
                    if self.args.dispersion:
                        if (batch_idx + 1) % self.args.attack_every_n_iter == 0 or (batch_idx + 1) == self.iteration:
                            dispersion_list.append(self.dispersion(emb, grad, labels))
                    passive_grad = []
                    for passive_id in range(self.args.num_passive):
                        passive_grad.append(grad[passive_id].clone().detach().cpu())

                    if self.args.attack == 'ressfl_fia':
                        raw_data = [party_data.clone().detach().cpu() for party_data in data]
                        cache_payload = [raw_data, passive_emb, passive_grad, labels.cpu()]
                    else:
                        cache_payload = [passive_emb, passive_grad, labels.cpu()]

                    torch.save(cache_payload, os.path.join(self.data_dir, "data_{}.pt".format(batch_idx)))
                    if self.args.attack == 'amc' and (
                        (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == self.iteration
                    ):
                        print(
                            "[AMC Debug] Cached train batch {}/{} to {}.".format(
                                batch_idx + 1,
                                self.iteration,
                                os.path.join(self.data_dir, "data_{}.pt".format(batch_idx)),
                            )
                        )
                    del passive_emb, passive_grad, grad

                if (self.args.set_attack_epoch and epoch == self.args.attack_epoch) or not self.args.set_attack_epoch:
                    if (batch_idx + 1) % self.args.attack_every_n_iter == 0 or (batch_idx + 1) == self.iteration:
                        start_time = time.time_ns()
                        performed_attack = False

                        if self.args.attack == 'sign':
                            grad_logit = torch.autograd.grad(loss, logit, create_graph=True)
                            grad_for_attack = grad_logit 
                            if self.args.rl:
                                grad_for_attack = grad_emb_noised_for_update                                
                            elif self.args.defense:
                                grad = dp.dp_defense(grad, self.args, device=self.device)
                                emb[self.args.attack_id].backward(grad[self.args.attack_id])
                                grad_for_attack = grad                                 
                            elif self.args.defense_all:
                                grad = dp.dp_defense_all(grad, self.args, device=self.device)
                                for i in range(self.args.num_passive):
                                    emb[i].backward(grad[i])
                                grad_for_attack = grad

                            elif getattr(self.args, 'acvfl', False):
                                grad_for_attack = grad    
                                
                            elif self.args.our:
                                grad_for_attack = grad

                            if self.args.dispersion:
                                self.dispersion(emb, grad, labels)
                            self.attack(grad_for_attack, labels, batch_idx)
                            performed_attack = True
                            del grad_logit, grad
                        elif self.args.attack == 'cluster':
                            # grad = torch.autograd.grad(loss, emb, create_graph=True)
                            
                            if self.args.defense:
                                grad = dp.dp_defense(grad, self.args, device=self.device)
                                emb[self.args.attack_id].backward(grad[self.args.attack_id])
                            if self.args.defense_all:
                                grad = dp.dp_defense_all(grad, self.args, device=self.device)
                                for i in range(self.args.num_passive):
                                    emb[i].backward(grad[i])
                            if self.args.dispersion:
                                dispersion_list.append(self.dispersion(emb, grad, labels))

                            if self.args.use_emb:
                                self.attack(emb, labels, batch_idx)
                            else:                                
                                self.attack(grad, labels, batch_idx)
                            performed_attack = True
                            del grad

                        if performed_attack:
                            end_time = time.time_ns()
                            attack_nseconds = end_time - start_time
                            second = int(attack_nseconds / (1000 * 1000))
                            msecond = int(attack_nseconds / 1000) % 1000
                            nsecond = int(attack_nseconds) % 1000
                            print("Attack Runtime: {}:{}:{} (ns)".format(second, msecond, nsecond))
                            self.metrics.attack_runtime.append(attack_nseconds)

                
                self.optimizer_entire.step()
                self.optimizer_active.step()
                for i in range(self.args.num_passive):
                    self.optimizer_passive[i].step()
                self._log_amc_optimizer_stats(batch_idx)
                if self.args.rl:
                    self._clear_current_forward_defense()

                train_loss += loss.item()
                total += labels.size(0)
                pred_labels = pred.argmax(dim=1)
                correct += pred_labels.eq(labels).sum().item()

                # --- 核心修改 2：插入隐私检查与强制打印逻辑 ---
                current_eps = self.privacy_monitor.get_avg_spent(force=True)
                if current_eps > self.args.epsilon + 1e-5:
                    print(f"\n[Privacy Alert] Privacy budget ({self.args.epsilon}) exhausted at Epoch {epoch+1}, Step {batch_idx+1}!")
                    
                    # 1. 打印主任务当前的训练准确率
                    tmp_loss = train_loss / (batch_idx + 1)
                    tmp_acc = 100. * correct / total
                    print(f"Train set (Partial): Average loss: {tmp_loss:.4f}, Accuracy: {correct}/{total} ({tmp_acc:.2f}%)")
                    
                    # 2. 强制触发攻击评估
                    forced_idx = self.iteration - 1 
                    print(f">>> [Final Attack Evaluation at step {batch_idx+1}]")
                    
                    if self.args.attack == 'cluster':
                        if self.args.use_emb:
                            self.attack(emb, labels, forced_idx)
                        else:
                            self.attack(grad, labels, forced_idx)
                    elif self.args.attack == 'sign':
                        self.attack(grad, labels, forced_idx)
                    
                    elif self.args.attack in ['reconstruction', 'pmc', 'amc', 'ressfl_fia']:
                        self.attack()

                    stop_training = True
                    break

                if self.args.rl and ((batch_idx + 1) % 100 == 0):
                    was_training = self.model.training
                    
                    eval_reward = rl_helpers.evaluate_rl_performance(self)
                    if eval_reward is not None:
                        self.eval_reward_history.append(eval_reward)

                    if was_training:
                        self.model.train()
                        self.model.active.train()
                        for i in range(self.args.num_passive):
                            self.model.passive[i].train()

                if (batch_idx + 1) % self.args.attack_every_n_iter == 0 or (batch_idx + 1) == self.iteration:
                    print('Epoch:{}/{}, Step:{} \tLoss: {:.6f}'.format(epoch+1, self.args.epochs, batch_idx+1, loss.item()))
                    if self.args.rl:
                        # 构建简洁的日志字符串
                        action_log = []
                        debug_log = []
                        forward_noise_log = []
                        forward_mask_log = []
                        
                        for i in range(self.args.num_passive):
                            # === [修复] 安全计算平均值 ===
                            if len(interval_stats[i]['eps']) > 0:
                                avg_eps = np.mean(interval_stats[i]['eps'])
                                avg_q = np.mean(interval_stats[i]['q'])
                                avg_zero = np.mean(interval_stats[i]['zero'])
                                avg_sig = np.mean(interval_stats[i]['sig'])
                                avg_noise_std = np.mean(interval_stats[i]['noise_std'])
                                avg_clip = np.mean(interval_stats[i]['clip'])
                                avg_norm = np.mean(interval_stats[i]['norm'])
                                avg_clip_coef = np.mean(interval_stats[i]['clip_coef'])
                                avg_clipped_norm = np.mean(interval_stats[i]['clipped_norm'])
                                avg_released_norm = np.mean(interval_stats[i]['released_norm'])
                                avg_debiased_norm = np.mean(interval_stats[i]['debiased_norm'])
                                avg_next_clip = np.mean(interval_stats[i]['next_clip_target'])
                                avg_final_norm = np.mean(interval_stats[i]['final_norm'])
                                avg_snr = np.mean(interval_stats[i]['snr'])
                                avg_f_eps = np.mean(interval_stats[i]['f_eps']) if len(interval_stats[i]['f_eps']) > 0 else 0.0
                                avg_f_targeted = np.mean(interval_stats[i]['f_targeted']) if len(interval_stats[i]['f_targeted']) > 0 else 0.0
                                avg_f_enabled = np.mean(interval_stats[i]['f_enabled']) if len(interval_stats[i]['f_enabled']) > 0 else 0.0
                                avg_f_noise_std = np.mean(interval_stats[i]['f_noise_std']) if len(interval_stats[i]['f_noise_std']) > 0 else 0.0
                                avg_f_clip = np.mean(interval_stats[i]['f_clip']) if len(interval_stats[i]['f_clip']) > 0 else 0.0
                                avg_f_norm = np.mean(interval_stats[i]['f_norm']) if len(interval_stats[i]['f_norm']) > 0 else 0.0
                                avg_f_next_clip = np.mean(interval_stats[i]['f_next_clip']) if len(interval_stats[i]['f_next_clip']) > 0 else 0.0
                                avg_f_keep = np.mean(interval_stats[i]['f_mask_keep_prob']) if len(interval_stats[i]['f_mask_keep_prob']) > 0 else 0.0
                                avg_f_keep_real = np.mean(interval_stats[i]['f_mask_realized_keep']) if len(interval_stats[i]['f_mask_realized_keep']) > 0 else 0.0
                            else:
                                # 如果是空列表(比如在预热阶段)，直接给0或占位符
                                avg_eps = 0.0
                                avg_q = 0.0
                                avg_zero = 0.0
                                avg_sig = 0.0
                                avg_noise_std = 0.0
                                avg_clip = 0.0
                                avg_norm = 0.0
                                avg_clip_coef = 0.0
                                avg_clipped_norm = 0.0
                                avg_released_norm = 0.0
                                avg_debiased_norm = 0.0
                                avg_next_clip = 0.0
                                avg_final_norm = 0.0
                                avg_snr = 0.0
                                avg_f_eps = 0.0
                                avg_f_targeted = 0.0
                                avg_f_enabled = 0.0
                                avg_f_noise_std = 0.0
                                avg_f_clip = 0.0
                                avg_f_norm = 0.0
                                avg_f_next_clip = 0.0
                                avg_f_keep = 0.0
                                avg_f_keep_real = 0.0
                            
                            # 格式化: P0:E=9.0/Q=0.7 P1:...
                            action_log.append(f"P{i}:StepE={avg_eps:.1f}/Q={avg_q:.2f}")
                            # 格式化: P0:Z=45%/S=0.1 P1:...
                            debug_log.append(f"P{i}:Z={avg_zero*100:.0f}%/S={avg_sig:.6f}")
                            if avg_f_enabled > 1e-8 and avg_f_noise_std > 1e-8:
                                forward_noise_log.append(
                                    f"P{i}:On/StepE={avg_f_eps:.1f}/N={avg_f_noise_std:.2f}"
                                )
                            else:
                                forward_noise_log.append(f"P{i}:Off")

                            if avg_f_keep_real > 1e-8:
                                forward_mask_log.append(
                                    f"P{i}:K={avg_f_keep_real*100:.0f}%"
                                )
                            else:
                                forward_mask_log.append(f"P{i}:K=Off")
                        
                        print(f"  [RL Action] {' '.join(action_log)} (Avg)")
                        print(f"  [RL Debug ] {' '.join(debug_log)} (Avg)")
                        print(f"  [RL FwdNz ] {' '.join(forward_noise_log)}")
                        print(f"  [RL FwdMs ] {' '.join(forward_mask_log)}")

                        smooth_logs = []
                        for i in range(self.args.num_passive):
                            count = total_updates_count[i]
                            total = total_accumulated_gradients[i]
                            val = total / count if count > 0 else 0.0
                            pending = self.smooth_waits[i] 
                            smooth_logs.append(f"P{i}:Sz={val:.1f}/Wait={pending}")
                        print(f"  [RL Smooth] {' '.join(smooth_logs)}")

                        for i in range(self.args.num_passive):
                            interval_stats[i] = {
                                'eps': [],
                                'q': [],
                                'zero': [],
                                'sig': [],
                                'noise_std': [],
                                'clip': [],
                                'norm': [],
                                'clip_coef': [],
                                'clipped_norm': [],
                                'released_norm': [],
                                'debiased_norm': [],
                                'next_clip_target': [],
                                'final_norm': [],
                                'snr': [],
                                'f_eps': [],
                                'f_targeted': [],
                                'f_enabled': [],
                                'f_noise_std': [],
                                'f_clip': [],
                                'f_norm': [],
                                'f_next_clip': [],
                                'f_mask_keep_prob': [],
                                'f_mask_realized_keep': [],
                            }
            if stop_training:
                break

            if self.args.attack in ['reconstruction', 'pmc', 'amc', 'ressfl_fia']:
                skip_epoch_end_fia = (
                    self.args.attack == 'ressfl_fia'
                    and bool(getattr(self.args, 'fia_run_final_only', 1))
                )
                if not skip_epoch_end_fia:
                    if self.args.attack == 'amc':
                        print(
                            "[AMC Debug] Epoch-end attack evaluation start | epoch={}/{} | cached_files={}".format(
                                epoch + 1,
                                self.args.epochs,
                                len([f for f in os.listdir(self.data_dir) if f.endswith('.pt')]),
                            )
                        )
                    start_time = time.time_ns()

                    if not self.args.set_attack_epoch:
                        if epoch == 0:
                            self.attack(init=True)
                        else:
                            self.attack()
                    else:
                        if epoch + 1 < self.args.attack_epoch:
                            pass
                        elif epoch + 1 == self.args.attack_epoch:
                            self.attack(init=True)
                        else:
                            self.attack()

                    end_time = time.time_ns()
                    attack_nseconds = end_time - start_time
                    second = int(attack_nseconds / (1000 * 1000))
                    msecond = int(attack_nseconds / 1000) % 1000
                    nsecond = int(attack_nseconds) % 1000
                    if self.args.attack == 'amc':
                        print(
                            "[AMC Debug] Epoch-end attack evaluation done | epoch={}/{}.".format(
                                epoch + 1,
                                self.args.epochs,
                            )
                        )
                    print("Attack Runtime: {}:{}:{} (ns)".format(second, msecond, nsecond))
                    self.metrics.attack_runtime.append(attack_nseconds)

            # deal the dispersion list
            if self.args.attack in ['cluster', 'pmc', 'amc'] and self.args.dispersion:
                dispersion_list = np.array(dispersion_list)
                dispersion = dispersion_list.mean(axis=0)
                dispersion = dispersion.tolist()
                print("Dispersion: {}".format(dispersion))
                self.metrics.dispersion.append(dispersion)
                self.metrics.write()

            # evaluate the model each epoch
            self._evaluate()
            if self.args.dataset == 'cifar10':
                self.scheduler_entire.step()
                self.scheduler_active.step()
                for sched in self.scheduler_passive:
                    sched.step()
            if getattr(self.args, 'acvfl', False):
                print("\n" + "="*20 + " ACVFL Global Status Check " + "="*20)
                for pid in range(self.args.num_passive):
                    c_val = self.adaptive_clipping_state.get(pid, 0.1)
                    print(f"  [Party {pid}] Final Adaptive Norm C: {c_val:.6f}")
                print("="*60 + "\n")
        print("\n" + "="*20 + " Final Average Privacy Analysis " + "="*20)
        
        total_final_eps = 0.0
        for i in range(self.args.num_passive):
            total_rdp_i = self.privacy_monitor.rdp_history[i]
            total_eps_at_alphas = total_rdp_i + (np.log(1.0 / self.privacy_monitor.delta) / (self.privacy_monitor.alphas - 1))
            final_eps_i = np.min(total_eps_at_alphas)
            total_final_eps += final_eps_i
            if getattr(self.args, 'rl', False):
                forward_rdp_i = self.forward_privacy_monitor.rdp_history[i]
                backward_rdp_i = self.backward_privacy_monitor.rdp_history[i]
                forward_eps_at_alphas = forward_rdp_i + (np.log(1.0 / self.forward_privacy_monitor.delta) / (self.forward_privacy_monitor.alphas - 1))
                backward_eps_at_alphas = backward_rdp_i + (np.log(1.0 / self.backward_privacy_monitor.delta) / (self.backward_privacy_monitor.alphas - 1))
                final_forward_eps_i = np.min(forward_eps_at_alphas)
                final_backward_eps_i = np.min(backward_eps_at_alphas)
                print(
                    f"  Party {i} Composed eps: {final_eps_i:.4f} "
                    f"(Forward-only view: {final_forward_eps_i:.4f}, "
                    f"Backward-only view: {final_backward_eps_i:.4f})"
                )
            else:
                print(f"  Party {i} Cumulative eps: {final_eps_i:.4f}")
        
        final_system_avg = total_final_eps / self.args.num_passive
        print("-" * 60)
        print(f"  System Total eps Sum: {total_final_eps:.4f}")
        print(f"  System Average eps   : {final_system_avg:.4f} (Target: {self.args.epsilon})")
        if getattr(self.args, 'rl', False):
            weak_party_ids = [
                i for i in range(self.args.num_passive)
                if i not in self.strongest_idx_list and i not in self.secondary_idx_list
            ]
            if len(weak_party_ids) > 0:
                weak_eps_values = []
                for i in weak_party_ids:
                    total_rdp_i = self.privacy_monitor.rdp_history[i]
                    total_eps_at_alphas = total_rdp_i + (
                        np.log(1.0 / self.privacy_monitor.delta) / (self.privacy_monitor.alphas - 1)
                    )
                    weak_eps_values.append(float(np.min(total_eps_at_alphas)))
                weak_avg_eps = float(np.mean(weak_eps_values))
                print(
                    f"  Weak-party Average eps: {weak_avg_eps:.4f} "
                    f"(Target: {self.args.epsilon})"
                )
            print("  Note: RL logs labeled StepE are per-step privacy controls, not final cumulative eps.")
            print("  Note: total eps is composed from the joint forward+backward RDP ledger.")
            print("  Note: weak parties are designed to approach the target budget; strong/secondary parties may stay below it.")
            print("  Note: forward-only/backward-only eps views are diagnostic and should not be added directly.")
        print("="*72 + "\n")

    def test(self):
        print("\n============== Test ==============")
        self.iteration = len(self.test_dataset)

        if (
            self.args.attack == 'ressfl_fia'
            and bool(getattr(self.args, 'fia_run_final_only', 1))
            and not getattr(self, 'fia_has_run_final', False)
        ):
            start_time = time.time_ns()
            self.attack(init=True)
            end_time = time.time_ns()
            attack_nseconds = end_time - start_time
            second = int(attack_nseconds / (1000 * 1000))
            msecond = int(attack_nseconds / 1000) % 1000
            nsecond = int(attack_nseconds) % 1000
            print("Attack Runtime: {}:{}:{} (ns)".format(second, msecond, nsecond))
            self.metrics.attack_runtime.append(attack_nseconds)

        # test entire model and show test loss and accuracy
        self.model.eval()
        self.model.active.eval()
        for i in range(self.args.num_passive):
            self.model.passive[i].eval()

        test_loss = 0
        correct = 0
        with torch.no_grad():
            for batch_idx, batch_data in enumerate(self.test_dataset):
                data, labels = batch_data
                
                data = [d.to(self.device) for d in data]
                labels = labels.to(self.device)

                emb, _, pred = self.model(data)


                if (batch_idx + 1) % int(self.args.attack_every_n_iter / 5) == 0 or (batch_idx + 1) == self.iteration:
                    start_time = time.time_ns()

                    if self.args.attack == 'cluster' and self.args.use_emb:
                        self.attack(emb, labels, batch_idx)

                    end_time = time.time_ns()
                    attack_nseconds = end_time - start_time
                    second = int(attack_nseconds / (1000 * 1000))
                    msecond = int(attack_nseconds / 1000) % 1000
                    nsecond = int(attack_nseconds) % 1000
                    print("Attack Runtime: {}:{}:{} (ns)".format(second, msecond, nsecond))
                    self.metrics.attack_runtime.append(attack_nseconds)

                test_loss += self.loss(pred, labels).item()
                pred = pred.argmax(dim=1, keepdim=True)
                correct += pred.eq(labels.view_as(pred)).sum().item()
        test_loss /= len(self.test_dataset)
        test_acc = 100. * correct / self.test_dataset_len
        print('Test set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)'.format(
            test_loss, correct, self.test_dataset_len, test_acc))        
        
        self.metrics.test_loss.append(test_loss)
        self.metrics.test_acc.append(test_acc)
        self.metrics.write()

        return test_acc
    def _construct_rl_state(self, smooth_strong, smooth_secondary, smooth_weak, gap_sm, gap_mw, smooth_utility):
        return rl_helpers.construct_rl_state(
            self,
            smooth_strong,
            smooth_secondary,
            smooth_weak,
            gap_sm,
            gap_mw,
            smooth_utility,
        )

    def evaluate_rl_performance(self):
        return rl_helpers.evaluate_rl_performance(self)

    def _evaluate(self):
        # evaluate entire model and show training loss and accuracy
        self.model.eval()
        self.model.active.eval()
        for i in range(self.args.num_passive):
            self.model.passive[i].eval()

        train_loss = 0
        correct = 0
        with torch.no_grad():
            for batch_data in self.train_dataset:
                data, labels = batch_data 

                data = [d.to(self.device) for d in data]
                labels = labels.to(self.device)

                _, _, pred = self.model(data)
                train_loss += self.loss(pred, labels).item()
                pred = pred.argmax(dim=1, keepdim=True)
                correct += pred.eq(labels.view_as(pred)).sum().item()
        train_loss /= len(self.train_dataset)
        train_acc = 100. * correct / self.train_dataset_len
        print('Train set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
            train_loss, correct, self.train_dataset_len, train_acc))        
        
        self.metrics.train_loss.append(train_loss)
        self.metrics.train_acc.append(train_acc)
        self.metrics.write()

        return train_acc

    def attack(self, data, labels, batch_idx=0):
        pass

    def dispersion(self, emb, grad, labels):
        num_classes = datasets.datasets_classes[self.args.dataset]
        passive_emb = []
        for passive_id in range(len(emb)):
            passive_emb.append(emb[passive_id].reshape(emb[passive_id].shape[0], -1).detach().cpu().numpy())  # KMeans expected dim <= 2.
        passive_emb = np.array(passive_emb)

        dispersion_list = []
        for passive_id in range(self.args.num_passive):
            # algorithm{'lloyd', 'elkan', 'auto', 'full'}, default='lloyd'
            kmeans = KMeans(n_clusters=num_classes, random_state=0, n_init='auto')
            kmeans.fit(passive_emb[passive_id])

            # calculate the closest point to the center
            dis = kmeans.transform(passive_emb[passive_id]).min(axis=1)  # n_samples * n_clusters
            dispersion = dis.sum()
            dispersion_list.append(dispersion)
            print("Passive {} dispersion: {}".format(passive_id, dispersion))
        return dispersion_list
