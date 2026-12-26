'''
Created on Mar 1, 2020
Pytorch Implementation of LightGCN in
Xiangnan He et al. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation

@author: Jianbai Ye (gusye@mail.ustc.edu.cn)
'''
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Go lightGCN")
    parser.add_argument('--bpr_batch', type=int,default=2048, help="the batch size for bpr loss training procedure")
    parser.add_argument('--recdim', type=int,default=64, help="the embedding size of lightGCN")
    parser.add_argument('--layer', type=int,default=2, help="the layer num of lightGCN")
    parser.add_argument('--lr', type=float,default=0.001, help="the learning rate")
    parser.add_argument('--decay', type=float,default=1e-4, help="the weight decay for l2 normalizaton")
    parser.add_argument('--dropout', type=int,default=0, help="using the dropout or not")
    parser.add_argument('--keepprob', type=float,default=0.6, help="the batch size for bpr loss training procedure")
    parser.add_argument('--a_fold', type=int,default=100, help="the fold num used to split large adj matrix, like gowalla")
    parser.add_argument('--testbatch', type=int,default=100, help="the batch size of users for testing")
    parser.add_argument('--dataset', type=str,default='gowalla', help="available datasets: [lastfm, gowalla, yelp2018, amazon-book]")
    parser.add_argument('--path', type=str,default="./checkpoints", help="path to save weights")
    parser.add_argument('--topks', nargs='?',default="[20,40]", help="@k test list")
    parser.add_argument('--tensorboard', type=int, default=0, help="enable tensorboard")
    parser.add_argument('--comment', type=str,default="lgn")
    parser.add_argument('--load', type=int,default=0)
    parser.add_argument('--epochs', type=int,default=2000)
    parser.add_argument('--multicore', type=int, default=0, help='whether we use multiprocessing or not in test')
    parser.add_argument('--pretrain', type=int, default=0, help='whether we use pretrained weight or not')
    parser.add_argument('--seed', type=int, default=2020, help='random seed')
    parser.add_argument('--gpu', type=int, default=0, help='gpu number')
    parser.add_argument('--model', type=str, default='lgn', help='rec-model, support [mf, lgn]')
    parser.add_argument('--save_layer_emb', type=int, default=0)
    
    parser.add_argument('--alpha', type=float, default=0.6)
    parser.add_argument('--beta', type=float, default=-0.1)
    parser.add_argument('--gamma', type=float, default=0.2)

    # ada-pool parameters
    parser.add_argument('--gate_m', type=int, default=16)
    # v2 defaults: early gate activation, no input dropout, meaningful decorrelation
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--anneal', type=int, default=20)
    parser.add_argument('--pi_min', type=float, default=0.3)   # unused in v2
    parser.add_argument('--tau_min', type=float, default=0.8)  # unused in v2
    parser.add_argument('--lam_smooth', type=float, default=1e-3)
    parser.add_argument('--mu_graph', type=float, default=0.0)
    parser.add_argument('--lam_decorr', type=float, default=0.05)
    parser.add_argument('--rho0', type=float, default=0.25)
    parser.add_argument('--lam_ent', type=float, default=1e-3)
    parser.add_argument('--ent_nu', type=float, default=0.5)
    parser.add_argument('--feat_drop', type=float, default=0.0)
    parser.add_argument('--r_min', type=float, default=0.5)
    parser.add_argument('--r_max', type=float, default=5.0)
    parser.add_argument('--rbar_mom', type=float, default=0.9)
    parser.add_argument('--use_2hop', type=int, default=1)
    parser.add_argument('--ada_norm_each_layer', type=int, default=1)

    # AdaPool v2: gating strength, trust region and DANA controls
    parser.add_argument('--gate_z_scale', type=float, default=1.0)
    parser.add_argument('--gate_lr_mult', type=float, default=5.0)
    parser.add_argument('--fix_eta', type=int, default=1)
    parser.add_argument('--eta_scale', type=float, default=1.0)
    parser.add_argument('--lam_anchor', type=float, default=1e-2)
    parser.add_argument('--item_decorr_w', type=float, default=2.0)

    return parser.parse_args()
