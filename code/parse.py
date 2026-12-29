"""Command-line interface with defaults loaded from config.json."""
import argparse
import json
import os


DEFAULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')


def load_defaults(path=DEFAULTS_PATH):
    with open(path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    return {k: v for k, v in cfg.items() if not k.startswith('_')}


def parse_args():
    parser = argparse.ArgumentParser(description="AdaPool-LightGCN (v12)")
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--model', type=str, help='mf | lgn | adapool')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--patience', type=int)

    parser.add_argument('--bpr_batch', type=int)
    parser.add_argument('--recdim', type=int)
    parser.add_argument('--layer', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--decay', type=float)
    parser.add_argument('--dropout', type=int)
    parser.add_argument('--keepprob', type=float)
    parser.add_argument('--a_fold', type=int)
    parser.add_argument('--testbatch', type=int)
    parser.add_argument('--multicore', type=int)
    parser.add_argument('--pretrain', type=int)
    parser.add_argument('--load', type=int)
    parser.add_argument('--comment', type=str)
    parser.add_argument('--tensorboard', type=int)
    parser.add_argument('--path', type=str)
    parser.add_argument('--topks', nargs='?', type=str)
    parser.add_argument('--save_layer_emb', type=int)

    # LightGCN++ backbone
    parser.add_argument('--alpha', type=float)
    parser.add_argument('--beta', type=float)
    parser.add_argument('--gamma', type=float)
    parser.add_argument('--ada_norm_each_layer', type=int)
    parser.add_argument('--use_2hop', type=int)
    parser.add_argument('--diag', type=int)
    parser.add_argument('--selftest', type=int)

    # Multi-negative BPR objective (ccl_w < 0 disables, exact single-negative BPR)
    parser.add_argument('--ccl_w', type=float,
                        help='>=0 enables multi-negative BPR; <0 disables it')
    parser.add_argument('--ccl_mode', type=str, choices=['mnbpr'])
    parser.add_argument('--ccl_neg', type=int,
                        help='uniform negatives per positive (K)')

    # Validation-guided static degree-conditional pooling
    parser.add_argument('--cap_on', type=int)
    parser.add_argument('--cap_start', type=int)
    parser.add_argument('--cap_every', type=int)
    parser.add_argument('--cap_probe_users', type=int)
    parser.add_argument('--cap_metric', type=str, choices=['recall', 'ndcg', 'sum'])
    parser.add_argument('--cap_tol', type=float)
    parser.add_argument('--cap_ndcg_slack', type=float)
    parser.add_argument('--cap_clip', type=float)
    parser.add_argument('--cap_train', type=int)
    parser.add_argument('--cap_save', type=int)
    parser.add_argument('--cap_ckpt', type=str)
    parser.add_argument('--cap_grid_gamma', type=str)
    parser.add_argument('--cap_grid_eta', type=str)
    parser.add_argument('--cap_grid_lam', type=str)
    parser.add_argument('--cap_grid_side', type=str)
    parser.add_argument('--cap_verbose', type=int)

    parser.set_defaults(**load_defaults())
    return parser.parse_args()
