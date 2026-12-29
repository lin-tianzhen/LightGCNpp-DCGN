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
    parser.add_argument('--model', type=str, default='lgn', help='rec-model, support [mf, lgn, adapool, adapoolsd]')
    parser.add_argument('--save_layer_emb', type=int, default=0)
    
    parser.add_argument('--alpha', type=float, default=0.6)
    parser.add_argument('--beta', type=float, default=-0.1)
    parser.add_argument('--gamma', type=float, default=0.2)

    parser.add_argument('--patience', type=int, default=100,
                        help='validation checks without improvement before early stop')

    # ---- AdaPool v5 defaults ----
    # v4: MPP + trust region stopped the v3.1 collapse, but unfreezing a
    # full-strength gate at ep400 still cost ~0.011 recall vs the converged
    # ++ baseline (0.171 vs 0.18250 at ep950). v5 makes the gate a small,
    # validation-safe residual on top of a *converged* baseline.
    parser.add_argument('--gate_m', type=int, default=16)
    # The ++ baseline reaches its Gowalla peak around ep950; keep the exact
    # baseline path until then, then refine with the gate.
    parser.add_argument('--warmup', type=int, default=900)
    parser.add_argument('--anneal', type=int, default=100)
    parser.add_argument('--pi_min', type=float, default=0.3)   # unused (kept for v1 scripts)
    parser.add_argument('--tau_min', type=float, default=0.8)   # unused (kept for v1 scripts)
    parser.add_argument('--lam_smooth', type=float, default=1e-4)
    parser.add_argument('--mu_graph', type=float, default=0.0)
    parser.add_argument('--lam_decorr', type=float, default=1e-3)
    parser.add_argument('--rho0', type=float, default=0.8)
    parser.add_argument('--lam_ent', type=float, default=1e-4)
    parser.add_argument('--ent_nu', type=float, default=0.5)
    parser.add_argument('--feat_drop', type=float, default=0.0)
    parser.add_argument('--r_min', type=float, default=0.5)
    parser.add_argument('--r_max', type=float, default=5.0)
    parser.add_argument('--rbar_mom', type=float, default=0.9)  # unused in v4
    parser.add_argument('--use_2hop', type=int, default=1)
    parser.add_argument('--ada_norm_each_layer', type=int, default=1)

    parser.add_argument('--gate_z_scale', type=float, default=0.3)
    parser.add_argument('--gate_lr_mult', type=float, default=1.0)
    parser.add_argument('--d_max', type=float, default=0.5,
                        help='trust region on the pooling logit perturbation')
    parser.add_argument('--proj_mean', type=int, default=1,
                        help='pin graph-average alpha to a_base (mean-preserving projection)')
    parser.add_argument('--use_rho', type=int, default=0,
                        help='use dynamic cross-layer norm ratio as gate input (unstable, off)')
    parser.add_argument('--fix_eta', type=int, default=0)
    parser.add_argument('--eta_scale', type=float, default=0.0)
    parser.add_argument('--lam_anchor', type=float, default=1e-2)
    parser.add_argument('--item_decorr_w', type=float, default=1.0)

    # DANA is an ablation switch (OFF by default, eta=0 => identity)
    parser.add_argument('--dana', type=int, default=0)
    parser.add_argument('--eta_max', type=float, default=1.0)
    parser.add_argument('--gate_spectral_norm', type=int, default=0)
    parser.add_argument('--diag', type=int, default=1,
                        help='print gate/degree diagnostics every 50 epochs')
    parser.add_argument('--selftest', type=int, default=1,
                        help='verify baseline nesting / projection / boundary at startup')
    parser.add_argument('--norm_out', type=int, default=0,
                        help='anneal in an output-norm guard (anti scale-game)')

    # ---- v5: low-disturbance residual gate + validation-driven safety switch ----
    parser.add_argument('--gain_max', type=float, default=0.3,
                        help='upper bound of the gate gain (1.0 = full v4 strength)')
    parser.add_argument('--side_proj', type=int, default=1,
                        help='mean-preserving projection per side (users/items)')
    parser.add_argument('--focus_k', type=float, default=1.0,
                        help='sharpness of the low-degree focus sigmoid(-k*s)')
    parser.add_argument('--gate_low_only', type=int, default=1,
                        help='concentrate adaptive freedom on low-degree nodes')
    parser.add_argument('--gate_safe', type=int, default=0,
                        help='restore a warm-up snapshot if the gate hurts validation')
    parser.add_argument('--gate_patience', type=int, default=10,
                        help='validation checks below the reference before rollback')
    parser.add_argument('--gate_tol', type=float, default=0.0,
                        help='allowed validation ndcg@20 deterioration before counting')

    # ---- v6: validation-guided degree-conditional pooling calibration ----
    # The v5 log shows epochs 1..warmup are bitwise the ++ baseline yet plateau
    # at 0.1755 on the training machine (reference machine: 0.18250), while the
    # BPR-trained gate contributes ~0.  Calibration re-selects the *pooling
    # operating point* (gamma' and the degree slope eta on e^(0)) on validation,
    # using a cached layer stack: no extra propagation, no BPR scale game.
    parser.add_argument('--cap_on', type=int, default=1,
                        help='enable validation-guided pooling calibration')
    parser.add_argument('--cap_start', type=int, default=300,
                        help='first epoch (1-based) to calibrate')
    parser.add_argument('--cap_every', type=int, default=100,
                        help='epochs between calibrations')
    parser.add_argument('--cap_probe_users', type=int, default=3000,
                        help='validation users used for the coordinate search')
    parser.add_argument('--cap_grid_gamma', type=str,
                        default='0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40')
    parser.add_argument('--cap_grid_eta', type=str,
                        default='-0.60,-0.30,0.0,0.30,0.60')
    parser.add_argument('--cap_metric', type=str, default='recall',
                        help='selection metric: recall | ndcg | sum')
    parser.add_argument('--cap_tol', type=float, default=1e-3,
                        help='minimum validation gain over the baseline point')
    parser.add_argument('--cap_ndcg_slack', type=float, default=1e-3,
                        help='maximum allowed validation ndcg@20 drop')
    parser.add_argument('--cap_clip', type=float, default=1.0,
                        help='clip on eta*s_v in the norm-alignment factor')
    parser.add_argument('--cap_train', type=int, default=0,
                        help='also keep the calibrated pooling during BPR training')
    parser.add_argument('--cap_save', type=int, default=1,
                        help='save a model checkpoint at each calibration epoch')
    parser.add_argument('--cap_ckpt', type=str, default='',
                        help='checkpoint for the standalone cap_probe.py sweep')

    # ---- v7: two extra, strictly nested degrees of freedom ---------------
    # The v6 1600-epoch log: 11 calibrations, eta never != 0, gamma' toggled
    # 0.20<->0.25, and the test-set mean recall in applied windows (0.17517)
    # was NOT above non-applied windows (0.17529).  The 2-DoF head is too
    # small and the 3000-user probe too noisy.  Defaults keep v6 behaviour.
    parser.add_argument('--cap_grid_lam', type=str, default='0.0',
                        help='grid for the degree-conditional LAYER tilt; '
                             '0.0 reproduces v6')
    parser.add_argument('--cap_grid_side', type=str, default='0.0',
                        help='grid for the user/item gamma offset; '
                             '0.0 reproduces v6')
    parser.add_argument('--cap_verbose', type=int, default=0,
                        help='print the top validation candidates each calibration')
    parser.add_argument('--au_gamma', type=float, default=-1.0,
                        help='DirectAU-style objective weight: <0 keeps BPR (exact '
                             'v7 path); >=0 replaces BPR by (1-g)*alignment + '
                             'g*uniformity on L2-normalised final embeddings')
    parser.add_argument('--mask_rate', type=float, default=0.0,
                        help='v10 masked-edge BPR: fraction of train edges removed '
                             'from the propagation graph per round; those edges are '
                             'the ONLY BPR positives of the round (scored like a '
                             'test edge: its own edge is absent from the graph). '
                             'ceil(1/rate) rounds per epoch, so the epoch keeps the '
                             'baseline number of triples. Keep it SMALL (0.05): '
                             'larger values also thin out the rest of the graph, '
                             'which the evaluation graph never is. 0 = off, exact v7 path')
    parser.add_argument('--ccl_w', type=float, default=-1.0,
                        help='v12 multi-negative contrastive objective: weight of the '
                             'negative term in center/e0 mode. <0 keeps BPR (exact v7 '
                             'path); >=0 replaces BPR by hub-free CCL (default), or '
                             'adds CCL on E0 in e0 mode; ignored in mnbpr mode')
    parser.add_argument('--ccl_mode', type=str, default='mnbpr',
                        choices=['center', 'mnbpr', 'e0'],
                        help='mnbpr: K-negative BPR on inner products (default, '
                             'recommended); center: hub-free CCL (still forms a hub, '
                             'ablation only); e0: BPR + CCL on raw ID embeddings (ablation)')
    parser.add_argument('--ccl_neg', type=int, default=64,
                        help='negatives per positive for --ccl_w >= 0 (uniform, '
                             'rejected while they are train items of the user)')
    parser.add_argument('--ccl_margin', type=float, default=0.9,
                        help='margin m of the CCL negative term (SimpleX uses 0.9 on Gowalla)')
    parser.add_argument('--cap_target_recall', type=float, default=0.18,
                        help='cap_probe.py target recall@20 marker')
    parser.add_argument('--cap_target_ndcg', type=float, default=0.15,
                        help='cap_probe.py target ndcg@20 marker')

    # ---- v8/v9: scale-decoupled node-adaptive pooling (AdaPool-SD) ----------
    parser.add_argument('--sd_au_gamma', type=float, default=0.3,
                        help='AdaPool-SD objective: >=0 uses DirectAU '
                             '(alignment + uniformity) with balance g; '
                             '<0 falls back to BPR')
    parser.add_argument('--sd_n_samples', type=int, default=2048,
                        help='AdaPool-SD DirectAU: random embedding sample size '
                             'for the uniformity estimate')
    parser.add_argument('--sd_norm_score', type=int, default=0,
                        help='AdaPool-SD BPR fallback: 1 = cosine BPR (ablation, '
                             'destroys ranking), 0 = inner-product BPR (safe)')
    parser.add_argument('--sd_norm_layers', type=int, default=0,
                        help='AdaPool-SD: L2-normalise each layer before pooling '
                             '(directional pooling ablation). 0 = off')
    parser.add_argument('--sd_use_rho', type=int, default=1,
                        help='AdaPool-SD: feed detached cross-layer norm ratios '
                             'to the gate. 1 = on')

    # ---- UltraGCN (CIKM 2021) -------------------------------------------
    parser.add_argument('--ultra_lam', type=float, default=1.0,
                        help='UltraGCN: weight of the item-item constraint loss L_I')
    parser.add_argument('--ultra_gamma', type=float, default=1e-4,
                        help='UltraGCN: L2 regularisation weight on the embeddings')
    parser.add_argument('--ultra_neg_weight', type=float, default=100.0,
                        help='UltraGCN: weight of the negative BCE term (pos term = 1)')
    parser.add_argument('--ultra_neg', type=int, default=300,
                        help='UltraGCN: negatives sampled per positive edge (R)')
    parser.add_argument('--ultra_K', type=int, default=10,
                        help='UltraGCN: similar items kept per item (K)')
    parser.add_argument('--ultra_batch', type=int, default=1024,
                        help='UltraGCN: positive edges per training step')
    parser.add_argument('--ultra_lr', type=float, default=1e-4,
                        help='UltraGCN: learning rate')

    # ---- CA-LightGCN++: collaboration-consistency (CIR) neighbour weighting ----
    parser.add_argument('--cir_mode', type=str, default='jc',
                        choices=['jc', 'sc', 'lhn', 'cn', 'none'],
                        help='CA-LightGCN++: same-side topological similarity used '
                             'by the Common-Interacted-Ratio prior. jc=Jaccard '
                             '(default, best in the CAGCN paper), sc=Salton, '
                             'lhn=LHN, cn=common neighbours, none=prior OFF '
                             '(exact LightGCN++ operator)')
    parser.add_argument('--cir_eta', type=float, default=1.0,
                        help='CA-LightGCN++: exponent of the CIR factor g=phi^eta '
                             'inside the normalised adjacency. 0 = prior OFF '
                             '(exact LightGCN++ operator)')
    parser.add_argument('--cir_clip', type=float, default=4.0,
                        help='CA-LightGCN++: clip the per-edge factor g to '
                             '[1/clip, clip] so no single edge dominates a row')

    return parser.parse_args()
