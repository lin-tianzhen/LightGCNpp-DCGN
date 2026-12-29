'''
Validation-guided degree-conditional layer-pooling calibration (AdaPool v6).

Why this module exists
----------------------
On the v5 Gowalla run, epochs 1..900 execute the *exact* LightGCN++ code path
and still plateau at recall@20 = 0.1755, while the same configuration on the
reference machine reaches 0.18250.  The v5 BPR-trained gate contributes ~0
(a0range = [0.186, 0.202]) and is rolled back by GateSafe.  Therefore tuning
the trainer-side gate cannot close the gap: the *pooling operating point*
itself has to be re-selected on the machine that is actually used.

Key observation that makes this cheap and stable
------------------------------------------------
Propagation row-normalises the embedding before every sparse multiplication,
so ||e^(k)|| for k >= 1 is invariant to the scale of E0.  Consequently the
whole family

    out_v = a_{v,0} * e^(0)_v  +  sum_{k>=1} a_{v,k} * e^(k)_v
    a_{v,0} = gamma' * exp(eta * s_v) / mean_v(exp(eta * s_v))
    a_{v,k} = (1 - a_{v,0}) / K,                       k >= 1

is a *post-hoc* function of a cached layer stack.  No propagation, no BPR
step and no gradient through the gate are needed.  This is exactly the
"degree-conditional gate + learnable norm alignment of e^(0)" of the method
design, but its two degrees of freedom (global pooling ratio gamma', degree
slope eta) are chosen by the validation metric instead of by a non-scale-
invariant BPR objective.  At (gamma'=gamma, eta=0) it is bitwise the
LightGCN++ baseline; mean_v(alpha) is pinned to
[gamma', (1-gamma')/K, ...] by construction, so the mean-preserving
projection of v4/v5 is automatic.

All randomness in this module uses a private numpy generator: the global
np.random stream used by UniformSample_original / utils.shuffle is untouched.
'''
import numpy as np
import torch

import utils


# --------------------------------------------------------------------------- #
# Pooling family
# --------------------------------------------------------------------------- #
def alpha_of(model, gamma, eta, clip=1.0):
    """Return (N, K+1) node-adaptive pooling weights (no gradient).

    s_v is the standardised log-degree feature already stored on the model.
    exp(eta*s_v)/mean(...) is the *relative* norm-alignment factor of e^(0):
    it has mean 1, so gamma' keeps its meaning as the graph-average weight of
    layer 0 and the global score scale is not inflated.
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
        ak = (1.0 - a0) / float(model.K)
        return torch.stack([a0] + [ak] * model.K, dim=1)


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
    """Deterministic subset of validation/test users (private RNG only)."""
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
                      ndcg_slack=1e-3, base_gamma=None, verbose=False):
    """Select (gamma', eta) by coordinate ascent on validation recall@k.

    Returns a dict with the selected point, the baseline point, both metrics,
    the applied flag and the full candidate table.  Falls back to the baseline
    point when the gain is below `tol` or ndcg drops by more than `ndcg_slack`.
    """
    base_gamma = model.gamma if base_gamma is None else float(base_gamma)
    users = _users_subset(dataset, 'valid', n_probe_users)
    gt = dataset.validDict
    table = {}

    def ev(g, e):
        key = (round(float(g), 6), round(float(e), 6))
        if key not in table:
            out = pooled_embeddings(layers, alpha_of(model, g, e))
            table[key] = rank_metrics(model, dataset, out, users, gt, k=k)
        return table[key]

    def score(key):
        rec, nd = table[key]
        return rec if metric == 'recall' else (nd if metric == 'ndcg' else rec + nd)

    base = (round(float(base_gamma), 6), 0.0)
    base_rec, base_nd = ev(*base)
    best, best_score = base, score(base)

    # sweep 1: global pooling ratio (eta = 0)
    for g in gamma_grid:
        key = (round(float(g), 6), 0.0)
        ev(*key)
        if score(key) > best_score:
            best, best_score = key, score(key)
    # sweep 2: degree-conditional e^(0) norm alignment at the best gamma
    for e in eta_grid:
        key = (best[0], round(float(e), 6))
        ev(*key)
        if score(key) > best_score:
            best, best_score = key, score(key)
    # sweep 3: refine gamma at the selected eta (one extra coordinate pass)
    for g in gamma_grid:
        key = (round(float(g), 6), best[1])
        ev(*key)
        if score(key) > best_score:
            best, best_score = key, score(key)

    sel_rec, sel_nd = table[best]
    gain = score(best) - score(base)
    applied = (gain >= tol and sel_nd >= base_nd - ndcg_slack
               and best != base)
    if verbose:
        order = sorted(table.items(), key=lambda kv: -score(kv[0]))
        for key, (r, n) in order[:8]:
            print(f"[CalibGrid] gamma={key[0]:.3f} eta={key[1]:+.3f} "
                  f"val recall@{k}={r:.5f} ndcg@{k}={n:.5f}")
    return {
        'gamma': best[0], 'eta': best[1],
        'val_recall': sel_rec, 'val_ndcg': sel_nd,
        'base_recall': base_rec, 'base_ndcg': base_nd,
        'gain': gain, 'applied': applied,
        'table': table, 'n_users': len(users),
        'base': base, 'metric': metric,
    }


def default_grids(cap_grid_gamma, cap_grid_eta):
    """Parse comma-separated grids without touching global RNG/state."""
    g = [float(x) for x in str(cap_grid_gamma).split(',') if x.strip()]
    e = [float(x) for x in str(cap_grid_eta).split(',') if x.strip()]
    return g, e
