"""Global runtime configuration assembled from config.json + CLI overrides."""
import os
import multiprocessing
import torch
from warnings import simplefilter
from parse import parse_args

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
simplefilter(action='ignore', category=FutureWarning)

args = parse_args()

ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_PATH = os.path.join(ROOT_PATH, 'code')
DATA_PATH = os.path.join(ROOT_PATH, 'data')
BOARD_PATH = os.path.join(CODE_PATH, 'runs')
FILE_PATH = os.path.join(CODE_PATH, 'checkpoints')
os.makedirs(FILE_PATH, exist_ok=True)

ALL_DATASETS = ['lastfm', 'gowalla', 'yelp2018', 'amazon-book',
                'ml-100k', 'ml-1m', 'yelp2018-ass']
ALL_MODELS = ['mf', 'lgn', 'adapool']
if args.dataset not in ALL_DATASETS:
    raise NotImplementedError(f"Unsupported dataset {args.dataset}; choose from {ALL_DATASETS}")
if args.model not in ALL_MODELS:
    raise NotImplementedError(f"Unsupported model {args.model}; choose from {ALL_MODELS}")

config = {
    'bpr_batch_size': args.bpr_batch,
    'latent_dim_rec': args.recdim,
    'lightGCN_n_layers': args.layer,
    'dropout': args.dropout,
    'keep_prob': args.keepprob,
    'A_n_fold': args.a_fold,
    'test_u_batch_size': args.testbatch,
    'multicore': args.multicore,
    'lr': args.lr,
    'decay': args.decay,
    'pretrain': args.pretrain,
    'A_split': False,
    'bigdata': False,
    'save_layer_emb': args.save_layer_emb,

    'alpha': args.alpha,
    'beta': args.beta,
    'gamma': args.gamma,
    'ada_norm_each_layer': args.ada_norm_each_layer,
    'use_2hop': args.use_2hop,
    'diag': args.diag,
    'selftest': args.selftest,
    'patience': args.patience,

    'ccl_w': args.ccl_w,
    'ccl_mode': args.ccl_mode,
    'ccl_neg': args.ccl_neg,

    'cap_on': args.cap_on,
    'cap_start': args.cap_start,
    'cap_every': args.cap_every,
    'cap_probe_users': args.cap_probe_users,
    'cap_metric': args.cap_metric,
    'cap_tol': args.cap_tol,
    'cap_ndcg_slack': args.cap_ndcg_slack,
    'cap_clip': args.cap_clip,
    'cap_train': args.cap_train,
    'cap_save': args.cap_save,
    'cap_ckpt': args.cap_ckpt,
    'cap_grid_gamma': args.cap_grid_gamma,
    'cap_grid_eta': args.cap_grid_eta,
    'cap_grid_lam': args.cap_grid_lam,
    'cap_grid_side': args.cap_grid_side,
    'cap_verbose': args.cap_verbose,
}

GPU = torch.cuda.is_available()
device = torch.device(f'cuda:{args.gpu}' if GPU else 'cpu')
CORES = multiprocessing.cpu_count() // 2
seed = args.seed
dataset = args.dataset
model_name = args.model
TRAIN_epochs = args.epochs
LOAD = args.load
PATH = args.path
topks = eval(args.topks)
tensorboard = args.tensorboard
comment = args.comment


def cprint(words: str):
    print(f"\033[0;30;43m{words}\033[0m")
