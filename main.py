import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
import argparse
import os
import importlib
import utils.models as models, utils.datasets as datasets
import utils.plotting as plotting
from torch.utils.data import DataLoader, random_split
from datetime import datetime
import torch
import random
import numpy as np

FIA_HIDDEN_ARG_KEYS = {
    'fia_opt_steps',
    'fia_opt_lr',
    'fia_tv_weight',
    'fia_l2_weight',
    'fia_max_batches',
    'fia_progress_interval',
    'fia_save_num_samples',
    'fia_save_num_groups',
    'fia_vis_scale',
    'fia_vis_padding',
    'fia_run_final_only',
    'fia_decoder_lr',
    'fia_decoder_epochs',
    'fia_decoder_batch_size',
    'fia_decoder_val_ratio',
}

def apply_fia_preset(args):
    if args.attack != 'ressfl_fia':
        return

    preset = getattr(args, 'fia_preset', 'custom')
    if preset == 'custom':
        return

    preset_values = {
        'fast': {
            'fia_max_batches': 32,
            'fia_decoder_epochs': 20,
            'fia_decoder_lr': 0.001,
            'fia_save_num_samples': 0,
            'fia_save_num_groups': 2,
            'fia_vis_scale': 12,
            'fia_vis_padding': 8,
            'fia_opt_steps': 200,
        },
        'paper': {
            'fia_max_batches': 128,
            'fia_decoder_epochs': 30,
            'fia_decoder_lr': 0.001,
            'fia_save_num_samples': 6,
            'fia_save_num_groups': 4,
            'fia_vis_scale': 12,
            'fia_vis_padding': 8,
            'fia_opt_steps': 600,
        },
        'thorough': {
            'fia_max_batches': 256,
            'fia_decoder_epochs': 40,
            'fia_decoder_lr': 0.001,
            'fia_save_num_samples': 6,
            'fia_save_num_groups': 6,
            'fia_vis_scale': 12,
            'fia_vis_padding': 8,
            'fia_opt_steps': 1000,
        },
    }

    for key, value in preset_values[preset].items():
        setattr(args, key, value)


def main():
    seed = 42  
    random.seed(seed)
    np.random.seed(seed) 
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) 
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    parser = argparse.ArgumentParser()
    hidden_help = argparse.SUPPRESS

    parser.add_argument('--attack',
                        help='name of attack approach;',
                        type=str,
                        choices=['sign', 'cluster', 'reconstruction', 'pmc', 'amc', 'noll', 'ressfl_fia'],
                        default='sign')
    parser.add_argument('--dataset',
                        help='name of dataset;',
                        type=str,
                        choices=datasets.datasets_choices,
                        default='mnist')
    parser.add_argument('--epochs',
                        help='number of epochs;',
                        type=int,
                        default=10)
    parser.add_argument('--batch_size',
                        help='batch size;',
                        type=int,
                        default=128)
    parser.add_argument('--lr_passive',
                        help='learning rate for passive party;',
                        type=float,
                        default=0.01)
    parser.add_argument('--lr_active',
                        help='learning rate for active party;',
                        type=float,
                        default=0.01)
    parser.add_argument('--lr_attack',
                        help='learning rate for attacker;',
                        type=float,
                        default=0.01)
    parser.add_argument('--set_attack_epoch',
                        help='whether to set attack epoch;',
                        action='store_true',
                        default=False)
    parser.add_argument('--attack_epoch',
                        help='epoch at which attack happens;',
                        type=int,
                        default=1)
    parser.add_argument('--attack_id',
                        help='id of the attacker;',
                        type=int,
                        default=2)
    parser.add_argument('--num_passive',
                        help='number of passive parties;',
                        type=int,
                        default=4)
    parser.add_argument('--use_emb',
                        help='whether to use embedding, if not, will use gradients;',
                        action='store_true',
                        default=False)
    parser.add_argument('--attack_every_n_iter',
                        help='attack every n iterations;',
                        type=int,
                        default=100)
    parser.add_argument('--simple',
                        help='use simple model',
                        action='store_true',
                        default=False)
    parser.add_argument('--padding_mode',
                        help='using the extreme assumption that only one passive party has data and the rest are padded with random data in [0, 1);',
                        action='store_true',
                        default=False)
    parser.add_argument('--division_mode',
                        help='choose the data division mode;',
                        type=str,
                        choices=['vertical', 'random', 'imbalanced'],
                        default='vertical')
    parser.add_argument('--tsne',
                        help='whether to use tsne for attack;',
                        action='store_true',
                        default=False)
    parser.add_argument('--as_order',
                        help='whether to use order dataset;',
                        action='store_true',
                        default=False)
    parser.add_argument('--attack_model_epochs',
                        help='number of epochs for attack model (reconstruction or completion model);',
                        type=int,
                        default=5)
    parser.add_argument('--completion_aux_ratio',
                        help='fraction of stored batches used as auxiliary labeled data for completion attack.',
                        type=float,
                        default=0.005)
    parser.add_argument('--completion_aux_num_labels',
                        help='fixed number of auxiliary labeled samples for completion attack; use 0 to fall back to ratio-based sampling.',
                        type=int,
                        default=40)
    parser.add_argument('--completion_aux_seed',
                        help='random seed used when sampling auxiliary data for completion attack.',
                        type=int,
                        default=0)
    parser.add_argument('--lr_attack_model',
                        help='learning rate for attack model (reconstruction or completion model);',
                        type=float,
                        default=0.1)
    parser.add_argument('--amc_momentum',
                        help='momentum parameter used by the active model completion malicious optimizer.',
                        type=float,
                        default=0.9)
    parser.add_argument('--amc_gamma',
                        help='resetting/scaling parameter used by the active model completion malicious optimizer.',
                        type=float,
                        default=1.0)
    parser.add_argument('--amc_rmax',
                        help='maximum acceleration rate used by the active model completion malicious optimizer.',
                        type=float,
                        default=5.0)
    parser.add_argument('--amc_rmin',
                        help='minimum acceleration rate used by the active model completion malicious optimizer.',
                        type=float,
                        default=1.0)
    parser.add_argument('--balanced',
                        help='use balanced Criteo dataset;',
                        action='store_true',
                        default=False)
    parser.add_argument('--defense',
                        help='use defense;',
                        action='store_true',
                        default=False)
    parser.add_argument('--defense_all',
                        help='use defense for all passive parties;',
                        action='store_true',
                        default=False)
    parser.add_argument('--epsilon',
                        help='epsilon for defense;',
                        type=float,
                        default=8.0)
    parser.add_argument('--round',
                        help='round for log;',
                        type=int,
                        default=0)
    parser.add_argument('--result_root',
                        help='root directory for experiment outputs;',
                        type=str,
                        default='.')
    parser.add_argument('--public_val_ratio',
                        help='fraction of the original test split reserved as an auxiliary held-out validation split for RL calibration/identification;',
                        type=float,
                        default=0.5)
    parser.add_argument('--public_val_seed',
                        help='random seed for splitting the auxiliary held-out validation and final test datasets;',
                        type=int,
                        default=42)
    parser.add_argument('--dispersion',
                        help='calculate dispersion',
                        action='store_true',
                        default=False)
    parser.add_argument('--our',
                        help='use our method',
                        action='store_true',
                        default=False)
    parser.add_argument('--hg',
                        help='(HG) Use heterogeneous models for passive parties (exp);'
                             'Requires --num_passive=4 and mnist/fashionmnist.',
                        action='store_true',
                        default=False)
    parser.add_argument('--mechanism',
                    help='differential privacy mechanism (laplace or gaussian)',
                    type=str,
                    choices=['laplace', 'gaussian'],
                    default='gaussian')
    parser.add_argument('--rl',
                        action='store_true',
                        default=False)
    parser.add_argument('--plot_rl_curves',
                        help='whether to save RL reward/evaluation plots after training; 1 enables plotting and 0 disables it.',
                        type=int,
                        choices=[0, 1],
                        default=1)
    parser.add_argument('--tc_smoother',
                        help='enable Temporal-Consensus Smoother for post-DP;',
                        action='store_true',
                        default=True)
    parser.add_argument('--structure_public_batches',
                        help='number of auxiliary held-out validation batches used to calibrate the StructureMasker prior; '
                             'set to 0 to disable auxiliary calibration.',
                        type=int,
                        default=20)

    
    parser.add_argument('--sac_lr_actor',
                        help='learning rate for RL Actor network',
                        type=float, default=3e-4)
    parser.add_argument('--sac_lr_critic',
                        help='learning rate for RL Critic networks (Q and R)',
                        type=float, default=3e-4)
    parser.add_argument('--sac_lr_alpha',
                        help='learning rate for RL Alpha (temperature)',
                        type=float, default=3e-4)
    parser.add_argument('--sac_gamma',
                        help='discount factor for RL',
                        type=float, default=0.99)
    parser.add_argument('--sac_batch_size',
                        help='batch size for RL replay buffer',
                        type=int, default=128)
    parser.add_argument('--sac_tau',
                        help='polyak (soft) update rate for target networks',
                        type=float, default=0.005)
    parser.add_argument('--sac_alpha',
                        help='Initial alpha (entropy coefficient)',
                        type=float, default=0.2)
    parser.add_argument('--sac_update_interval',
                        help='number of training batches between SAC updates; larger values usually reduce policy oscillation.',
                        type=int, default=4)
    parser.add_argument('--sac_updates_per_step',
                        help='number of SAC gradient steps performed at each update event.',
                        type=int, default=1)
    parser.add_argument('--sac_grad_clip',
                        help='gradient clipping norm for SAC actor/critic/alpha; set <= 0 to disable clipping.',
                        type=float, default=5.0)
    parser.add_argument('--sac_action_ema',
                        help='EMA coefficient for smoothing executed RL actions across batches; 0 disables smoothing.',
                        type=float, default=0.8)
    parser.add_argument('--sac_log_std_min',
                        help='minimum log standard deviation for SAC actor exploration.',
                        type=float, default=-5.0)
    parser.add_argument('--sac_log_std_max',
                        help='maximum log standard deviation for SAC actor exploration.',
                        type=float, default=0.5)

    parser.add_argument('--sac_window_size',
                        help='Size of the smoothing window (batches) for RL state.',
                        type=int,
                        default=50)
    parser.add_argument('--clip_threshold', type=float, default=0.0005, #ppdl 0.03
                        help='Clipping threshold (C) for adaptive constraints')#mnist0.0005 fashionmnist0.005
    parser.add_argument('--clip_threshold_forward', type=float, default=10.0, 
                    help='Clipping threshold (C) for FORWARD embeddings')

    parser.add_argument('--w_comm_strong', type=float, default=0.1, help='Cost weight for strong party communication')
    parser.add_argument('--w_comm_secondary', type=float, default=0.2, help='Cost weight for secondary party communication')
    parser.add_argument('--w_comm_weak', type=float, default=1.0, help='Cost weight for weak party communication')

    
    parser.add_argument('--doppler',
                        help='Enable DOPPLER low-pass filter for DP noise reduction',
                        action='store_true',
                        default=True)
    parser.add_argument('--doppler_a',
                        help='Coefficients a_tau for Doppler filter (comma separated)',
                        type=str,
                        default='-0.81818181') 
    parser.add_argument('--doppler_b',
                        help='Coefficients b_tau for Doppler filter (comma separated)',
                        type=str,
                        default='0.09090909,0.09090909')
    
    parser.add_argument('--ppdl', action='store_true', default=False, 
                        help='Enable PPDL (Privacy-Preserving Deep Learning) defense baseline.')
    parser.add_argument('--ppdl_tau', type=float, default=0.001, 
                        help='PPDL: Threshold value tau for gradient selection (default: 0.1).')
    parser.add_argument('--ppdl_theta_u', type=float, default=0.1, 
                        help='PPDL: Max fraction (theta_u) of parameters to update (default: 0.5).')
    parser.add_argument('--ppdl_noise_std', type=float, default=0.01, 
                        help='PPDL: Standard deviation for Gaussian noise (default: 0.05).')
    
    parser.add_argument('--acvfl',help='use TIFS 2024 adaptive clipping;',action='store_true')
    parser.add_argument('--acvfl_gamma', type=float, default=0.1)

    parser.add_argument('--fia_mode', default='optimization', choices=['optimization', 'decoder'], help='FIA attack mode')
    parser.add_argument('--fia_preset',
                        default='custom',
                        choices=['custom', 'fast', 'paper', 'thorough'],
                        help='high-level FIA preset; use custom to control low-level FIA hyperparameters manually')
    parser.add_argument('--fia_opt_steps', default=200, type=int, help=hidden_help)
    parser.add_argument('--fia_opt_lr',
                        default=0.03,
                        type=float,
                        help=hidden_help)
    parser.add_argument('--fia_tv_weight',
                        default=0.001,
                        type=float,
                        help=hidden_help)
    parser.add_argument('--fia_l2_weight',
                        default=1e-6,
                        type=float,
                        help=hidden_help)
    parser.add_argument('--fia_max_batches',
                        default=256,
                        type=int,
                        help=hidden_help)
    parser.add_argument('--fia_progress_interval',
                        default=10,
                        type=int,
                        help=hidden_help)
    parser.add_argument('--fia_save_num_samples',
                        default=0,
                        type=int,
                        help=hidden_help)
    parser.add_argument('--fia_save_num_groups',
                        default=1,
                        type=int,
                        help=hidden_help)
    parser.add_argument('--fia_vis_scale',
                        default=12,
                        type=int,
                        help=hidden_help)
    parser.add_argument('--fia_vis_padding',
                        default=8,
                        type=int,
                        help=hidden_help)
    parser.add_argument('--fia_run_final_only',
                        default=1,
                        type=int,
                        choices=[0, 1],
                        help=hidden_help)
    parser.add_argument('--fia_decoder_lr',
                        default=0.001,
                        type=float,
                        help=hidden_help)
    parser.add_argument('--fia_decoder_epochs',
                        default=40,
                        type=int,
                        help=hidden_help)
    parser.add_argument('--fia_decoder_batch_size',
                        default=32,
                        type=int,
                        help=hidden_help)
    parser.add_argument('--fia_decoder_val_ratio',
                        default=0.2,
                        type=float,
                        help=hidden_help)

    # --- 1. 定价机制与收益权重 (Pricing & Reward Shaping) ---
    parser.add_argument('--max_price', 
                        help='Leader允许给出的最高隐私收购单价 (p_max);', 
                        type=float, 
                        default=5.0)
    parser.add_argument('--beta_payment', 
                        help='Leader收益中支付成本(Payment Cost)的惩罚权重;', 
                        type=float, 
                        default=0.01)
    parser.add_argument('--w_utility', 
                        help='Leader收益中模型准确率(Utility)的放大权重 (用于对齐Reward的量级);', 
                        type=float, 
                        default=50.0)

    # --- 2. 双重拉格朗日对偶更新控制 (Dual Ascent for Lagrangian) ---
    parser.add_argument('--alpha_lambda_eps', 
                        help='隐私预算拉格朗日乘子(lambda_eps)的更新步长(学习率);', 
                        type=float, 
                        default=0.01)
    parser.add_argument('--alpha_lambda_risk', 
                        help='攻击风险拉格朗日乘子(lambda_risk)的更新步长(学习率);', 
                        type=float, 
                        default=0.01)

    # --- 3. 系统的绝对安全红线 (Safety Thresholds / Constraints) ---
    parser.add_argument('--target_total_eps', 
                        help='系统允许的单步全局总隐私预算上限 (E_target);', 
                        type=float, 
                        default=32)  # 假设强+次强+弱 的均值期望上限
    parser.add_argument('--target_risk', 
                        help='系统允许的最大推断攻击成功率 (R_target, 例如 15%%);', 
                        type=float, 
                        default=0.25)
    
    # --- 4. 客户端动态敏感度调节 (Dynamic Sensitivity) ---
    parser.add_argument('--delta_c', 
                        help='计算敏感度 c_i = 1/(||grad|| + delta) 时的平滑项,防止除以0;', 
                        type=float, 
                        default=1e-5)
    
    parser.add_argument('--eps_strong_min_ratio',
                        help='Minimum epsilon ratio for strongest parties relative to weak-party epsilon in RL mode.',
                        type=float,
                        default=1.0)
    parser.add_argument('--eps_strong_max_ratio',
                        help='Maximum epsilon ratio for strongest parties relative to weak-party epsilon in RL mode.',
                        type=float,
                        default=1.0)
    parser.add_argument('--eps_secondary_min_ratio',
                        help='Minimum epsilon ratio for secondary parties relative to weak-party epsilon in RL mode.',
                        type=float,
                        default=1.0)
    parser.add_argument('--eps_secondary_max_ratio',
                        help='Maximum epsilon ratio for secondary parties relative to weak-party epsilon in RL mode.',
                        type=float,
                        default=1.0)
    parser.add_argument('--q_weak_fixed',
                        help='Fixed sparsification rate q for weak parties in RL mode.',
                        type=float,
                        default=0.1)
    parser.add_argument('--q_forward',
                        help='Fixed forward post-noise sparsification rate q_forward in RL mode.',
                        type=float,
                        default=1.0)
    parser.add_argument('--forward_budget_ratio',
                        help='Fraction of total privacy budget initially reserved for the forward path in RL mode.',
                        type=float,
                        default=0.9)
    parser.add_argument('--forward_fixed_eps',
                        help='Optional manual fixed forward-path step epsilon in RL mode. Use -1 to let the planner derive it from total_eps and forward_budget_ratio.',
                        type=float,
                        default=-1.0)


    args = parser.parse_args()

    if args.rl and args.our:
        raise ValueError("不能同时使用 --rl 和 --our.")
    if args.set_attack_epoch and args.attack_epoch > args.epochs:
        raise ValueError('--attack_epoch should be smaller than or equals to --epochs')
    if not args.set_attack_epoch and args.attack_epoch != 1:
        raise ValueError('--attack_epoch should be 1 if not use `--set_attack_epoch`')
    if not (0.0 < args.completion_aux_ratio <= 1.0):
        raise ValueError('--completion_aux_ratio should be in the interval (0, 1].')
    if not (0.0 < args.q_weak_fixed <= 1.0):
        raise ValueError('--q_weak_fixed should be in the interval (0, 1].')
    if not (0.0 < args.q_forward <= 1.0):
        raise ValueError('--q_forward should be in the interval (0, 1].')
    if not (0.0 < args.forward_budget_ratio < 1.0):
        raise ValueError('--forward_budget_ratio should be in the interval (0, 1).')
    if args.forward_fixed_eps != -1.0 and args.forward_fixed_eps <= 0.0:
        raise ValueError('--forward_fixed_eps should be positive, or -1 to use the fixed fallback.')
    if args.structure_public_batches < 0:
        raise ValueError('--structure_public_batches should be non-negative.')
    if args.fia_max_batches == 0:
        args.fia_max_batches = -1
    if args.fia_max_batches < -1:
        raise ValueError('--fia_max_batches should be -1, 0, or a positive integer.')
    if args.fia_progress_interval <= 0:
        raise ValueError('--fia_progress_interval should be a positive integer.')
    if args.fia_save_num_samples < 0:
        raise ValueError('--fia_save_num_samples should be non-negative.')
    if args.fia_save_num_groups <= 0:
        raise ValueError('--fia_save_num_groups should be a positive integer.')
    if args.fia_vis_scale <= 0:
        raise ValueError('--fia_vis_scale should be a positive integer.')
    if args.fia_vis_padding < 0:
        raise ValueError('--fia_vis_padding should be non-negative.')
    if args.fia_decoder_epochs <= 0:
        raise ValueError('--fia_decoder_epochs should be a positive integer.')
    if args.fia_decoder_batch_size <= 0:
        raise ValueError('--fia_decoder_batch_size should be a positive integer.')
    if not (0.0 < args.fia_decoder_val_ratio < 0.5):
        raise ValueError('--fia_decoder_val_ratio should be in the interval (0, 0.5).')
    if args.completion_aux_num_labels < 0:
        raise ValueError('--completion_aux_num_labels should be non-negative.')
    if args.attack_id >= args.num_passive:
        raise ValueError('--attack_id should be smaller than --num_passive')
    if args.padding_mode and args.num_passive < 2:
        raise ValueError('--padding_mode should be used with --num_passive >= 2')
    if args.padding_mode and args.dataset == "criteo":
        raise ValueError("Dataset Criteo can not use padding_mode.")
    if not (0.0 < args.eps_strong_min_ratio <= args.eps_strong_max_ratio <= 1.0):
        raise ValueError('--eps_strong_min_ratio and --eps_strong_max_ratio should satisfy 0 < min <= max <= 1.')
    if not (0.0 < args.eps_secondary_min_ratio <= args.eps_secondary_max_ratio <= 1.0):
        raise ValueError('--eps_secondary_min_ratio and --eps_secondary_max_ratio should satisfy 0 < min <= max <= 1.')
    if args.num_passive != 1 and not args.padding_mode:
        if args.dataset in ['mnist', 'fashionmnist'] and args.num_passive not in [2, 4, 7]:#247
            raise ValueError("The number of passive parties for {} must be 1, 2, 4 or 7.".format(datasets.datasets_name[args.dataset]))
        elif args.dataset in ['cifar10', 'cifar100'] and args.num_passive not in [2, 4, 8]:
            raise ValueError("The number of passive parties for {} must be 1, 2, 4 or 8.".format(datasets.datasets_name[args.dataset]))
        elif args.dataset == "criteo" and args.num_passive != 3:
            raise ValueError("The number of passive parties for {} must be 1 or 3.".format(datasets.datasets_name[args.dataset]))
    if args.balanced and args.dataset != "criteo":
        raise ValueError("{} dataset should not use --balanced.".format(datasets.datasets_name[args.dataset]))
    if args.tsne and args.attack != 'cluster':
        raise ValueError("--tsne should be used with --attack='cluster'")
    if args.use_emb and args.attack != 'cluster':
        raise ValueError("--use_emb should be used with --attack='cluster'")
    if args.division_mode in ['random', 'imbalanced'] and args.dataset not in ['mnist', 'cifar10']:
        raise ValueError("Dataset {} can not use division_mode={}.".format(datasets.datasets_name[args.dataset], args.division_mode))
    if args.defense and args.defense_all:
        raise ValueError("Can not use both --defense and --defense_all.")

    apply_fia_preset(args)

    
 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print('Arguments:')
    args_vars = vars(args)
    format_args = '\t%' + str(max([len(i) for i in args_vars.keys()])) + 's : %s'
    for pair in sorted(args_vars.items()):
        if pair[0] in FIA_HIDDEN_ARG_KEYS:
            continue
        print(format_args % pair)
    if args.attack == 'ressfl_fia':
        if args.fia_mode == 'decoder':
            print(
                "\t%{}s : %s".format(max([len(i) for i in args_vars.keys()])) % (
                    'fia_summary',
                    f"mode={args.fia_mode}, preset={args.fia_preset}, attack_id={args.attack_id}, "
                    f"batches={args.fia_max_batches}, epochs={args.fia_decoder_epochs}, "
                    f"lr={args.fia_decoder_lr}, groups={args.fia_save_num_groups}"
                )
            )
        else:
            print(
                "\t%{}s : %s".format(max([len(i) for i in args_vars.keys()])) % (
                    'fia_summary',
                    f"mode={args.fia_mode}, preset={args.fia_preset}, attack_id={args.attack_id}, "
                    f"batches={args.fia_max_batches}, opt_steps={args.fia_opt_steps}, "
                    f"opt_lr={args.fia_opt_lr}, groups={args.fia_save_num_groups}"
                )
            )

    dir = "/".join(os.path.abspath(__file__).split("/")[:-1])
    output_root = os.path.abspath(args.result_root)

    if args.dataset == "criteo":
        filedir = "balanced" if args.balanced else "imbalanced"
        log_dir = os.path.join(output_root, "log", args.attack, args.dataset, filedir)
    else:
        log_dir = os.path.join(output_root, "log", args.attack, args.dataset)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    data_dir = os.path.join(output_root, "data", args.attack, args.dataset)
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    data_dir = os.path.join(output_root, "label_guess", args.attack, args.dataset)
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    dataset_path = os.path.join(dir, 'dataset')
    if args.dataset == "criteo":
        data_train = datasets.datasets_dict[args.dataset](dataset_path, train=True, balanced=args.balanced)
    elif args.dataset == "cifar10":
        data_train = datasets.datasets_dict[args.dataset](dataset_path, train=True, download=True, transform=datasets.transforms_augment[args.dataset])
    else:
        data_train = datasets.datasets_dict[args.dataset](dataset_path, train=True, download=True, transform=datasets.transforms_default[args.dataset])
    dataloader_train = DataLoader(data_train, batch_size=args.batch_size, shuffle=False)
    if args.dataset == "criteo":
        data_test = datasets.datasets_dict[args.dataset](dataset_path, train=False, balanced=args.balanced)
    else:
        data_test = datasets.datasets_dict[args.dataset](dataset_path, train=False, transform=datasets.transforms_default[args.dataset])
    public_val_data = data_test
    final_test_data = data_test

    dataloader_public_val = DataLoader(public_val_data, batch_size=args.batch_size, shuffle=False)
    dataloader_test = DataLoader(final_test_data, batch_size=args.batch_size, shuffle=False)
    if args.rl:
        print(
            f"Dataset Split -> train: {len(data_train)}, aux_val: {len(public_val_data)}, final_test: {len(final_test_data)}"
        )
    if args.simple:
        entire_model = models.entire_simple[args.dataset](num_passive=args.num_passive, padding_mode=args.padding_mode, division_mode=args.division_mode, args=args)
    else:
        entire_model = models.entire[args.dataset](num_passive=args.num_passive, padding_mode=args.padding_mode, division_mode=args.division_mode, args=args)

    entire_model = entire_model.to(device)
    attacker_path = 'attackers.%s' % args.attack
    attacker = getattr(importlib.import_module(attacker_path), 'Attacker')

    t = attacker(args, entire_model, dataloader_train, (dataloader_public_val, dataloader_test))
    t.train()

    if args.rl:
        plotting.plot_rl_training_curves(args, t, output_root)
    t.test()


def order_dataset(dataset, data):
    num_classes = datasets.datasets_classes[dataset]
    data_ordered = []
    if dataset in ['mnist', 'fashionmnist', 'cifar10', 'cifar100']:
        class_idx = [[] for _ in range(num_classes)]
        for i in range(len(data)):
            class_idx[data[i][1]].append(i)

        while True:
            num_empty = 0
            for i in range(num_classes):
                if len(class_idx[i]) == 0:
                    num_empty += 1
            if num_empty == num_classes:
                break
            for i in range(num_classes):
                if len(class_idx[i]) == 0:
                    continue
                else:
                    data_ordered.append(data[class_idx[i][0]])
                    class_idx[i].pop(0)
    else:
        raise ValueError('this dataset should not use --as_order.')
    return data_ordered

if __name__ == '__main__':
    main()
