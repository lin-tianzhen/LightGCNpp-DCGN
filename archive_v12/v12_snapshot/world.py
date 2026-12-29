'''
Created on Mar 1, 2020
Pytorch Implementation of LightGCN in
Xiangnan He et al. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation

@author: Jianbai Ye (gusye@mail.ustc.edu.cn)
'''

import os
from os.path import join
import torch
from enum import Enum
from parse import parse_args
import multiprocessing

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
args = parse_args()

ROOT_PATH = os.path.dirname(os.path.dirname(__file__))
CODE_PATH = join(ROOT_PATH, 'code')
DATA_PATH = join(ROOT_PATH, 'data')
BOARD_PATH = join(CODE_PATH, 'runs')
FILE_PATH = join(CODE_PATH, 'checkpoints')
import sys
sys.path.append(join(CODE_PATH, 'sources'))


if not os.path.exists(FILE_PATH):
    os.makedirs(FILE_PATH, exist_ok=True)


config = {}
all_dataset = ['lastfm', 'gowalla', 'yelp2018', 'amazon-book', 'ml-100k', 'ml-1m', 'yelp2018-ass']
all_models  = ['mf', 'lgn','adapool','adapoolsd','ultra','ca']
# config['batch_size'] = 4096
config['bpr_batch_size'] = args.bpr_batch
config['latent_dim_rec'] = args.recdim
config['lightGCN_n_layers']= args.layer
config['dropout'] = args.dropout
config['keep_prob']  = args.keepprob
config['A_n_fold'] = args.a_fold
config['test_u_batch_size'] = args.testbatch
config['multicore'] = args.multicore
config['lr'] = args.lr
config['decay'] = args.decay
config['pretrain'] = args.pretrain
config['A_split'] = False
config['bigdata'] = False

config['alpha'] = args.alpha
config['beta'] = args.beta
config['gamma'] = args.gamma

config['save_layer_emb'] = args.save_layer_emb

config['gate_m'] = args.gate_m
config['warmup'] = args.warmup
config['anneal'] = args.anneal
config['pi_min'] = args.pi_min
config['tau_min'] = args.tau_min
config['lam_smooth'] = args.lam_smooth
config['mu_graph'] = args.mu_graph
config['lam_decorr'] = args.lam_decorr
config['rho0'] = args.rho0
config['lam_ent'] = args.lam_ent
config['ent_nu'] = args.ent_nu
config['feat_drop'] = args.feat_drop
config['r_min'] = args.r_min
config['r_max'] = args.r_max
config['rbar_mom'] = args.rbar_mom
config['use_2hop'] = args.use_2hop
config['ada_norm_each_layer'] = args.ada_norm_each_layer

config['gate_z_scale'] = args.gate_z_scale
config['gate_lr_mult'] = args.gate_lr_mult
config['fix_eta'] = args.fix_eta
config['eta_scale'] = args.eta_scale
config['lam_anchor'] = args.lam_anchor
config['item_decorr_w'] = args.item_decorr_w
config['dana'] = args.dana
config['diag'] = args.diag
config['patience'] = args.patience
config['eta_max'] = args.eta_max
config['gate_spectral_norm'] = args.gate_spectral_norm
config['selftest'] = args.selftest
config['norm_out'] = args.norm_out
config['d_max'] = args.d_max
config['proj_mean'] = args.proj_mean
config['use_rho'] = args.use_rho
config['gain_max'] = args.gain_max
config['side_proj'] = args.side_proj
config['focus_k'] = args.focus_k
config['gate_low_only'] = args.gate_low_only
config['gate_safe'] = args.gate_safe
config['gate_patience'] = args.gate_patience
config['gate_tol'] = args.gate_tol

# v6 validation-guided pooling calibration
config['cap_on'] = args.cap_on
config['cap_start'] = args.cap_start
config['cap_every'] = args.cap_every
config['cap_probe_users'] = args.cap_probe_users
config['cap_grid_gamma'] = args.cap_grid_gamma
config['cap_grid_eta'] = args.cap_grid_eta
config['cap_metric'] = args.cap_metric
config['cap_tol'] = args.cap_tol
config['cap_ndcg_slack'] = args.cap_ndcg_slack
config['cap_clip'] = args.cap_clip
config['cap_train'] = args.cap_train
config['cap_save'] = args.cap_save

# v7: layer tilt / side-specific gamma grids, and grid verbosity
config['cap_grid_lam'] = args.cap_grid_lam
config['cap_grid_side'] = args.cap_grid_side
config['cap_verbose'] = args.cap_verbose
config['au_gamma'] = args.au_gamma
# v10: masked-edge BPR (0 = off, exact v7 path)
config['mask_rate'] = args.mask_rate
# v12: multi-negative contrastive objective (ccl_w < 0 = off, exact v7 path)
config['ccl_w'] = args.ccl_w
config['ccl_mode'] = args.ccl_mode
config['ccl_neg'] = args.ccl_neg
config['ccl_margin'] = args.ccl_margin
config['cap_target_recall'] = args.cap_target_recall
config['cap_target_ndcg'] = args.cap_target_ndcg
config['cap_ckpt'] = args.cap_ckpt

# v8/v9: scale-decoupled node-adaptive pooling (AdaPool-SD)
config['sd_au_gamma'] = args.sd_au_gamma
config['sd_n_samples'] = args.sd_n_samples
config['sd_norm_score'] = args.sd_norm_score
config['sd_norm_layers'] = args.sd_norm_layers
config['sd_use_rho'] = args.sd_use_rho

# UltraGCN (CIKM 2021) — weighted-BCE + item-item constraint, no message passing
config['ultra_lam'] = args.ultra_lam
config['ultra_gamma'] = args.ultra_gamma
config['ultra_neg_weight'] = args.ultra_neg_weight
config['ultra_neg'] = args.ultra_neg
config['ultra_K'] = args.ultra_K
config['ultra_batch'] = args.ultra_batch
config['ultra_lr'] = args.ultra_lr

# CA-LightGCN++: collaboration-consistency (CIR) neighbour weighting
config['cir_mode'] = args.cir_mode
config['cir_eta'] = args.cir_eta
config['cir_clip'] = args.cir_clip

GPU = torch.cuda.is_available()
device = torch.device(f'cuda:{args.gpu}' if GPU else "cpu")
CORES = multiprocessing.cpu_count() // 2
seed = args.seed

dataset = args.dataset
model_name = args.model
if dataset not in all_dataset:
    raise NotImplementedError(f"Haven't supported {dataset} yet!, try {all_dataset}")
if model_name not in all_models:
    raise NotImplementedError(f"Haven't supported {model_name} yet!, try {all_models}")




TRAIN_epochs = args.epochs
LOAD = args.load
PATH = args.path
topks = eval(args.topks)
tensorboard = args.tensorboard
comment = args.comment
# let pandas shut up
from warnings import simplefilter
simplefilter(action="ignore", category=FutureWarning)



def cprint(words : str):
    print(f"\033[0;30;43m{words}\033[0m")

logo = r"""
██╗      ██████╗ ███╗   ██╗
██║     ██╔════╝ ████╗  ██║
██║     ██║  ███╗██╔██╗ ██║
██║     ██║   ██║██║╚██╗██║
███████╗╚██████╔╝██║ ╚████║
╚══════╝ ╚═════╝ ╚═╝  ╚═══╝
"""
# font: ANSI Shadow
# refer to http://patorjk.com/software/taag/#p=display&f=ANSI%20Shadow&t=Sampling
# print(logo)
