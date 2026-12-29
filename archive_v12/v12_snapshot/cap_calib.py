'''
Validation-guided degree-conditional layer-pooling calibration (AdaPool v7).

Why this module exists
----------------------
On the v5 Gowalla run, epochs 1..900 execute the *exact* LightGCN++ code path
and still plateau at recall@20 = 0.1755, while the same configuration on the
reference machine reaches 0.18250.  The v5 BPR-trained gate contributes ~0
(a0range = [0.186, 0.202]) and is rolled back by GateSafe.  Therefore tuning
the trainer-side gate cannot close the gap: the *pooling operating point*
itself has to be re-selected on the machine that is actually used.

v6 evidence (1600-epoch Windows run) and why v7 exists
------------------------------------------------------
v6 restricted the head to two degrees of freedom: a global pooling ratio
gamma' and a degree slope eta on e^(0), with all propagated layers constrained
to be uniform, a_{v,k} = (1-a_{v,0})/K.  Across 11 calibration events the
coordinate search never selected eta != 0, toggled gamma' between 0.20 and
0.25, and the test-set mean recall in "applied" windows (0.17517) was *not*
above the "not applied" windows (0.17529).  The validation gain did not
transfer: the 3000-user probe was too noisy and the family was too small.

v7 adds two strictly nested degrees of freedom (both default to zero, which
reproduces v6 bit-for-bit):

  * lam: degree-conditional TILT over the layer axis.  For k >= 1,
        a_{v,k} = (1-a_{v,0}) * softmax_k(lam * s_v * t_k),
    with t_k a centred coordinate in [-1, 1].  Low-degree nodes can now rely
    on deeper layers while high-degree nodes stay shallow; this is the
    "per-node, per-layer pooling weight" of the method design, rather than a
    single scalar on e^(0).  A layer-axis mean-preserving projection removes
    any *global* layer preference (that is the backbone's gamma/alpha/beta
    job) while retaining the degree-conditional tilt.
  * side_delta: separate mean e^(0) ratios for users and items, with a
    weighted-average constraint so the graph-average ratio stays gamma'.

Selection is ALWAYS on validation.  For a publishable number, use ONE final
full-validation calibration on the selected checkpoint and report test once;
do not re-select on test.

All randomness in this module uses a private numpy generator: the global
np.random stream used by UniformSample_original / utils.shuffle is untouched.
'''
import numpy as np
import torch

import utils


# --------------------------------------------------------------------------- #
# Pooling family
# --------------------------------------------------------------------------- #
def alpha_of(model, gamma, eta, clip=1.0, lam=0.0, side_delta=0.0):
    """Return (N, K+1) node-adaptive pooling weights (no gradient).

    Parameters
    ----------
    gamma      : graph-average weight of layer 0 (v6: gamma')
    eta        : degree slope of the relative e^(0) norm-alignment factor
    lam        : degree-conditional tilt along the propagated-layer axis (v7)
    side_delta : user-side offset of gamma', compensated on the item side (v7)

    With (lam=0, side_delta=0) this is *exactly* the v6 alpha_of.
    """
    with torch.no_grad():
        s = model.s_v
        r = torch.exp(torch.clamp(float(eta) * s, -clip, clip))
        r = r / r.mean()
        g = float(gamma)
        a0 = (g * r).clamp(min=1e-4, max=0.95)
        # The upper clamp (needed to keep a_k > 0) slightly shifts the mean;
        # three projection sweeps restore mean_v(a0) = gamma to ~1e-6.
        for _ in range(3):
            a0 = (a0 - a0.mean() + g).clamp(min=1e-4, max=0.95)

        lam = float(lam)
        side_delta = float(side_delta)
        K = int(model.K)

        # ---- v7: user/item side-specific gamma', with a fixed graph mean ----
        if side_delta != 0.0:
            nu, ni = int(model.num_users), int(model.num_items)
            du = side_delta
            di = -du * nu / float(ni)      # (nu*du + ni*di)/N = 0
            gu, gi = g + du, g + di
            for _ in range(3):
                u = (a0[:nu] - a0[:nu].mean() + gu).clamp(min=1e-4, max=0.95)
                i = (a0[nu:] - a0[nu:].mean() + gi).clamp(min=1e-4, max=0.95)
                a0 = torch.cat([u, i], dim=0)

        # ---- v6 exact path: keep it bitwise identical for the ablation ----
        if lam == 0.0 and side_delta == 0.0:
            ak = (1.0 - a0) / float(K)
            return torch.stack([a0] + [ak] * K, dim=1)

        # ---- v7: degree-conditional tilt over k = 1..K ----
        t = torch.linspace(-1.0, 1.0, K, device=s.device, dtype=s.dtype)
        w = torch.softmax(lam * s.unsqueeze(1) * t.unsqueeze(0), dim=1)
        mass = (1.0 - a0).unsqueeze(1)
        ak = mass * w
        # Layer-axis mean-preserving projection applied ONLY to k >= 1:
        # removes the global layer preference, keeps the degree-conditional
        # (centred) tilt, and leaves a_{v,0} (gamma'/eta/side semantics)
        # untouched.  Row mass is restored exactly after each sweep.
        target_k = (1.0 - a0.mean()) / float(K)
        for _ in range(3):
            ak = (ak - ak.mean(dim=0, keepdim=True)
                  + target_k).clamp(min=1e-4)
            ak = ak / ak.sum(dim=1, keepdim=True) * mass
        return torch.cat([a0.unsqueeze(1), ak], dim=1)


def layer_stack(model):
    """Cache (N, K+1, d) propagation outputs from the current E0."""
    with torch.no_grad():
        _, _, u_layers, i_layers = model.computer()
    return torch.cat([u_layers, i_layers], dim=0)


def pooled_embeddings(layers, alpha):
    """(N, d) final embeddings for a given node-adaptive pooling matrix."""
    return torch.einsum('nl,nld->nd', alpha, layers)


# --------------------------------------------------------------------------- #
# Cheap, faithful validation ranking
# --------------------------------------------------------------------------- #
def rank_metrics(model, dataset, out, users, ground_truth, k=20, batch=512,
                 mask_train=True):
    """recall@k / ndcg@k averaged over `users`, using the project's own metrics.

    `ground_truth` is a dict: user -> array of held-out item ids.  Training
    positives are masked exactly as Procedure.Valid / Procedure.Test do.
    """
    n_u = model.num_users
    u_out, i_out = out[:n_u], out[n_u:]
    users = np.asarray(users, dtype=np.int64)
    dev = u_out.device
    rec_sum, nd_sum = 0.0, 0.0
    with torch.no_grad():
        for st in range(0, len(users), batch):
            bu = users[st:st + batch]
            idx = torch.as_tensor(bu, dtype=torch.long, device=dev)
            rating = torch.matmul(u_out[idx], i_out.t())
            if mask_train:
                all_pos = dataset.getUserPosItems(list(bu))
                ri, ii = [], []
                for j, items in enumerate(all_pos):
                    if len(items):
                        ri.extend([j] * len(items))
                        ii.extend(items.tolist() if hasattr(items, 'tolist') else list(items))
                if ri:
                    rating[ri, ii] = -(1 << 10)
            _, topk = torch.topk(rating, k=k)
            pred = topk.cpu().numpy()
            gt = [ground_truth[int(u)] for u in bu]
            r = utils.getLabel(gt, pred)
            rec_sum += utils.RecallPrecision_ATk(gt, r, k)['recall']
            nd_sum += utils.NDCGatK_r(gt, r, k)
    n = float(max(1, len(users)))
    return rec_sum / n, nd_sum / n


def _users_subset(dataset, which, n_users, seed=0):
    """Deterministic subset of validation/test users (private RNG only).

    n_users <= 0 (or >= the number of users) means the FULL set.  Use the full
    validation set for the final hyper-parameter selection: the v6 log showed
    that a 3000-user probe overfits the coordinate search.
    """
    keys = np.array(sorted((dataset.validDict if which == 'valid'
                            else dataset.testDict).keys()), dtype=np.int64)
    if n_users <= 0 or n_users >= len(keys):
        return keys
    rng = np.random.RandomState(seed)
    sel = rng.choice(len(keys), size=n_users, replace=False)
    return np.sort(keys[sel])


# --------------------------------------------------------------------------- #
# Coordinate search
# --------------------------------------------------------------------------- #
def coordinate_search(model, dataset, layers, gamma_grid, eta_grid,
                      n_probe_users=3000, metric='recall', k=20, tol=0.0,
                      ndcg_slack=1e-3, base_gamma=None, verbose=False,
                      lam_grid=None, side_grid=None, base_eta=0.0,
                      base_lam=0.0, base_side=0.0):
    """Select (gamma', eta, lam, side_delta) by coordinate ascent on validation.

    Returns a dict with the selected point, the baseline point, both metrics,
    the applied flag and the full candidate table.  Falls back to the baseline
    point when the gain is below `tol` or ndcg drops by more than `ndcg_slack`.

    `base_gamma` should be the CURRENTLY APPLIED gamma', not the backbone's
    gamma: v6 compared every search against the fixed backbone point, which
    reported a spurious positive gain whenever the head was already active.
    """
    base_gamma = model.gamma if base_gamma is None else float(base_gamma)
    lam_grid = [0.0] if lam_grid is None else list(lam_grid)
    side_grid = [0.0] if side_grid is None else list(side_grid)
    users = _users_subset(dataset, 'valid', n_probe_users)
    gt = dataset.validDict
    table = {}

    def ev(g, e, l, d):
        key = (round(float(g), 6), round(float(e), 6),
               round(float(l), 6), round(float(d), 6))
        if key not in table:
            out = pooled_embeddings(layers, alpha_of(model, g, e, lam=l,
                                                     side_delta=d))
            table[key] = rank_metrics(model, dataset, out, users, gt, k=k)
        return table[key]

    def score(key):
        rec, nd = table[key]
        return rec if metric == 'recall' else (nd if metric == 'ndcg' else rec + nd)

    base = (round(float(base_gamma), 6), round(float(base_eta), 6),
            round(float(base_lam), 6), round(float(base_side), 6))
    base_rec, base_nd = ev(*base)
    best, best_score = base, score(base)

    def sweep(which, values):
        nonlocal best, best_score
        for v in values:
            key = list(best)
            key[which] = round(float(v), 6)
            key = tuple(key)
            ev(*key)
            if score(key) > best_score:
                best, best_score = key, score(key)

    sweep(0, gamma_grid)        # global pooling ratio
    sweep(1, eta_grid)          # degree slope on e^(0)
    sweep(2, lam_grid)          # v7: degree-conditional layer tilt
    sweep(3, side_grid)         # v7: user/item side offset
    sweep(0, gamma_grid)        # one extra refinement pass on gamma'

    sel_rec, sel_nd = table[best]
    gain = score(best) - score(base)
    applied = (gain >= tol and sel_nd >= base_nd - ndcg_slack
               and best != base)
    if verbose:
        order = sorted(table.items(), key=lambda kv: -score(kv[0]))
        for key, (r, n) in order[:12]:
            print(f"[CalibGrid] gamma={key[0]:.3f} eta={key[1]:+.3f} "
                  f"lam={key[2]:+.3f} side={key[3]:+.3f} "
                  f"val recall@{k}={r:.5f} ndcg@{k}={n:.5f}")
    return {
        'gamma': best[0], 'eta': best[1], 'lam': best[2], 'side': best[3],
        'val_recall': sel_rec, 'val_ndcg': sel_nd,
        'base_recall': base_rec, 'base_ndcg': base_nd,
        'gain': gain, 'applied': applied,
        'table': table, 'n_users': len(users),
        'base': base, 'metric': metric,
    }


def default_grids(cap_grid_gamma, cap_grid_eta,
                  cap_grid_lam='0.0', cap_grid_side='0.0'):
    """Parse comma-separated grids without touching global RNG/state."""
    def parse(x):
        return [float(v) for v in str(x).split(',') if v.strip()]
    return (parse(cap_grid_gamma), parse(cap_grid_eta),
            parse(cap_grid_lam), parse(cap_grid_side))
