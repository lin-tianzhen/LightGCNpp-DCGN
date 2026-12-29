"""Validation-guided static degree-conditional pooling calibration.

The pooling head is frozen (no BPR gradient) and selected by coordinate ascent
on validation over a cached layer stack, using a private numpy RNG.
"""
import numpy as np
import torch
import utils


def alpha_of(model, gamma, eta, clip=1.0, lam=0.0, side_delta=0.0):
    """(N, K+1) mean-preserving node-adaptive pooling weights (no gradient)."""
    with torch.no_grad():
        s = model.s_v
        r = torch.exp(torch.clamp(float(eta) * s, -clip, clip))
        r = r / r.mean()
        g = float(gamma)
        a0 = (g * r).clamp(min=1e-4, max=0.95)
        for _ in range(3):
            a0 = (a0 - a0.mean() + g).clamp(min=1e-4, max=0.95)

        lam = float(lam)
        side_delta = float(side_delta)
        K = int(model.K)

        if side_delta != 0.0:
            nu, ni = int(model.num_users), int(model.num_items)
            du = side_delta
            di = -du * nu / float(ni)
            gu, gi = g + du, g + di
            for _ in range(3):
                u = (a0[:nu] - a0[:nu].mean() + gu).clamp(min=1e-4, max=0.95)
                i = (a0[nu:] - a0[nu:].mean() + gi).clamp(min=1e-4, max=0.95)
                a0 = torch.cat([u, i], dim=0)

        if lam == 0.0 and side_delta == 0.0:
            ak = (1.0 - a0) / float(K)
            return torch.stack([a0] + [ak] * K, dim=1)

        t = torch.linspace(-1.0, 1.0, K, device=s.device, dtype=s.dtype)
        w = torch.softmax(lam * s.unsqueeze(1) * t.unsqueeze(0), dim=1)
        mass = (1.0 - a0).unsqueeze(1)
        ak = mass * w
        target_k = (1.0 - a0.mean()) / float(K)
        for _ in range(3):
            ak = (ak - ak.mean(dim=0, keepdim=True) + target_k).clamp(min=1e-4)
            ak = ak / ak.sum(dim=1, keepdim=True) * mass
        return torch.cat([a0.unsqueeze(1), ak], dim=1)


def layer_stack(model):
    with torch.no_grad():
        _, _, u_layers, i_layers = model.computer()
    return torch.cat([u_layers, i_layers], dim=0)


def pooled_embeddings(layers, alpha):
    return torch.einsum('nl,nld->nd', alpha, layers)


def rank_metrics(model, dataset, out, users, ground_truth, k=20, batch=512,
                 mask_train=True):
    n_u = model.num_users
    u_out, i_out = out[:n_u], out[n_u:]
    users = np.asarray(users, dtype=np.int64)
    rec_sum, nd_sum = 0.0, 0.0
    with torch.no_grad():
        for st in range(0, len(users), batch):
            bu = users[st:st + batch]
            idx = torch.as_tensor(bu, dtype=torch.long, device=u_out.device)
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
    keys = np.array(sorted((dataset.validDict if which == 'valid'
                            else dataset.testDict).keys()), dtype=np.int64)
    if n_users <= 0 or n_users >= len(keys):
        return keys
    rng = np.random.RandomState(seed)
    return np.sort(keys[rng.choice(len(keys), size=n_users, replace=False)])


def coordinate_search(model, dataset, layers, gamma_grid, eta_grid,
                      n_probe_users=0, metric='sum', k=20, tol=0.0,
                      ndcg_slack=1e-3, base_gamma=None, verbose=False,
                      lam_grid=None, side_grid=None, base_eta=0.0,
                      base_lam=0.0, base_side=0.0):
    """Coordinate ascent on (gamma', eta, lam, side_delta) over validation."""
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
            out = pooled_embeddings(layers, alpha_of(model, g, e, lam=l, side_delta=d))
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

    sweep(0, gamma_grid)
    sweep(1, eta_grid)
    sweep(2, lam_grid)
    sweep(3, side_grid)
    sweep(0, gamma_grid)

    sel_rec, sel_nd = table[best]
    gain = score(best) - score(base)
    applied = (gain >= tol and sel_nd >= base_nd - ndcg_slack and best != base)
    if verbose:
        for key, (r, n) in sorted(table.items(), key=lambda kv: -score(kv[0]))[:12]:
            print(f"[CalibGrid] gamma={key[0]:.3f} eta={key[1]:+.3f} "
                  f"lam={key[2]:+.3f} side={key[3]:+.3f} "
                  f"val recall@{k}={r:.5f} ndcg@{k}={n:.5f}")
    return {
        'gamma': best[0], 'eta': best[1], 'lam': best[2], 'side': best[3],
        'val_recall': sel_rec, 'val_ndcg': sel_nd,
        'base_recall': base_rec, 'base_ndcg': base_nd,
        'gain': gain, 'applied': applied,
        'table': table, 'n_users': len(users), 'base': base, 'metric': metric,
    }


def default_grids(cap_grid_gamma, cap_grid_eta,
                  cap_grid_lam='0.0', cap_grid_side='0.0'):
    parse = lambda x: [float(v) for v in str(x).split(',') if v.strip()]
    return (parse(cap_grid_gamma), parse(cap_grid_eta),
            parse(cap_grid_lam), parse(cap_grid_side))
