import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="AdaPool-LightGCN (v12)")
    parser.add_argument('--dataset', type=str,default='gowalla', help="available datasets: [lastfm, gowalla, yelp2018, amazon-book]")
    parser.add_argument('--model', type=str, help='mf | lgn | adapool')
    parser.add_argument('--seed', type=int,default=2020)
    parser.add_argument('--gpu', type=int,default=0)
    parser.add_argument('--epochs', type=int, default=1600)
    parser.add_argument('--patience', type=int, default=100)

    parser.add_argument('--bpr_batch', type=int,default=2048)
    parser.add_argument('--recdim', type=int,default=64)
    parser.add_argument('--layer', type=int,default=3)
    parser.add_argument('--lr', type=float,default=0.001)
    parser.add_argument('--decay', type=float,default=0.0001)
    parser.add_argument('--dropout', type=int,default=0)
    parser.add_argument('--keepprob', type=float,default=0.6)
    parser.add_argument('--a_fold', type=int,default=100)
    parser.add_argument('--testbatch', type=int,default=100)
    parser.add_argument('--multicore', type=int,default=0)
    parser.add_argument('--pretrain', type=int,default=0)
    parser.add_argument('--load', type=int,default=0)
    parser.add_argument('--comment', type=str,default='lgn')
    parser.add_argument('--tensorboard', type=int,default=0)
    parser.add_argument('--path', type=str,default="./checkpoints")
    parser.add_argument('--topks', nargs='?', type=str,default="[20,40]")
    parser.add_argument('--save_layer_emb', type=int,default=0)

    # LightGCN++ backbone
    parser.add_argument('--alpha', type=float,default=0.6)
    parser.add_argument('--beta', type=float,default=-0.1)
    parser.add_argument('--gamma', type=float,default=0.2)
    parser.add_argument('--ada_norm_each_layer', type=int,default=1)
    parser.add_argument('--use_2hop', type=int,default=1)
    parser.add_argument('--diag', type=int,default=1)
    parser.add_argument('--selftest', type=int,default=1)

    # Multi-negative BPR objective (ccl_w < 0 disables, exact single-negative BPR)
    parser.add_argument('--ccl_w', type=float, default=1.0,
                        help='>=0 enables multi-negative BPR; <0 disables it')
    parser.add_argument('--ccl_mode', type=str, default='mnbpr', choices=['center','mnbpr','e0'])
    parser.add_argument('--ccl_neg', type=int,default=64,
                        help='uniform negatives per positive (K)')

    # Validation-guided static degree-conditional pooling
    parser.add_argument('--cap_on', type=int,default=1)
    parser.add_argument('--cap_start', type=int,default=300)
    parser.add_argument('--cap_every', type=int,default=100)
    parser.add_argument('--cap_probe_users', type=int,default=3000)
    parser.add_argument('--cap_metric', type=str, default='recall', choices=['recall', 'ndcg', 'sum'])
    parser.add_argument('--cap_tol', type=float,default=1e-3)
    parser.add_argument('--cap_ndcg_slack', type=float,default=0.001)
    parser.add_argument('--cap_clip', type=float,default=1.00)
    parser.add_argument('--cap_train', type=int,default=0)
    parser.add_argument('--cap_save', type=int,default=0)
    parser.add_argument('--cap_ckpt', type=str,default='')
    parser.add_argument('--cap_grid_gamma', type=str,
                        default='0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40')
    parser.add_argument('--cap_grid_eta', type=str,
                        default='-0.60,-0.30,0.0,0.30,0.60')
    parser.add_argument('--cap_grid_lam', type=str, default='0.0',
                        help='grid for the degree-conditional LAYER tilt; '
                             '0.0 reproduces v6')
    parser.add_argument('--cap_grid_side', type=str, default='0.0',
                        help='grid for the user/item gamma offset; '
                             '0.0 reproduces v6')
    parser.add_argument('--cap_verbose', type=int, default=0,
                        help='print the top validation candidates each calibration')

    return parser.parse_args()
