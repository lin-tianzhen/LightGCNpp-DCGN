"""
cir_graph.py -- Collaboration-Consistency (CIR) re-weighted asymmetric adjacency.

CA-LightGCN++  (Collaboration-Aware LightGCN++)

LightGCN++ (RecSys'24) uses the operator

        A_{t,n} = |N_t|^{-alpha} * |N_n|^{-beta},     n in N(t)

i.e. the weight a neighbour receives only depends on the two DEGREES.  It cannot
tell a neighbour that is *structurally consistent* with the rest of the target
node's neighbourhood from a noisy/accidental one.

This module adds the missing second-order, structure-level prior: the
Common-Interacted Ratio (CIR, Wang et al., WWW'23) of the directed edge t<-n

        phi_t(n) = mean_{n' in N(t), n' != n} sim(n', n)

where sim() is a topological similarity between two same-side nodes measured on
the *training* bipartite graph (jc  : Jaccard, |N_x & N_y| / |N_x | N_y|
                                             sc  : Salton cosine, |N_x & N_y| / sqrt(|N_x||N_y|)
                                             lhn : |N_x & N_y| / (|N_x| |N_y|)).

The operator becomes

        A^ca_{t,n} = |N_t|^{-alpha} * |N_n|^{-beta} * g_t(n),
        g_t(n)     = clip( phi_t(n)^eta / weighted-row-mean , 1/clip, clip )

and the row is rescaled so that  sum_n A^ca_{t,n} == sum_n A_{t,n}  EXACTLY.
Consequences:
  * the LightGCN++ norm-scaling law ( ||e_t^{(k)}|| ~ |N_t|^{1-alpha} ) is kept
    per row; only the *allocation* of influence among neighbours changes;
  * eta = 0 (or mode = 'none') reproduces the LightGCN++ operator bit-exactly,
    so every run is a strict ablation of the baseline.

The factors are computed once from the training interactions and cached next to
the standard cached adjacency (data/<dataset>/s_ca_adj_*.npz).
"""
import os
import time

import numpy as np
import scipy.sparse as sp


# --------------------------------------------------------------------------- #
#  CIR factors
# --------------------------------------------------------------------------- #
def _same_side_sim(C, deg, mode):
    """Topological similarity between same-side nodes from co-occurrence C.

    C     : symmetric co-occurrence counts (C[x, y] = # common neighbours of x,y)
    deg   : 1-hop degree of the nodes (C's diagonal before zeroing)
    Returns a csr matrix with the same sparsity pattern (self pairs removed).
    """
    C = C.tocsr().copy()
    C.setdiag(0)
    C.eliminate_zeros()
    coo = C.tocoo()
    c = coo.data.astype(np.float64)
    a, b = coo.row, coo.col
    if mode == 'jc':                       # Jaccard
        val = c / (deg[a] + deg[b] - c)
    elif mode == 'sc':                     # Salton / cosine
        val = c / np.sqrt(deg[a] * deg[b])
    elif mode == 'lhn':                    # Leicht-Holme-Newman
        val = c / (deg[a] * deg[b])
    elif mode == 'cn':                     # common neighbours (raw count)
        val = c
    else:
        raise ValueError(f'unknown cir mode: {mode}')
    return sp.csr_matrix((val, (a, b)), shape=C.shape)


def _cir_per_edge(R_rows, S, block=2048):
    """phi_t(n) for every stored entry (t, n) of the csr matrix R_rows.

    phi_t(n) = mean_{n' in N(t), n' != n} S[n', n]
    Returned vector is aligned with R_rows.tocsr().data (row-major order).
    """
    R_rows = R_rows.tocsr()
    S = S.tocsr()
    indptr, indices = R_rows.indptr, R_rows.indices
    out = np.zeros(R_rows.nnz, dtype=np.float64)
    n_t = R_rows.shape[0]
    for t in range(n_t):
        st, en = indptr[t], indptr[t + 1]
        if en - st <= 1:                   # no other neighbour -> phi = 0
            continue
        nbrs = indices[st:en]
        # sum of the similarity rows of all neighbours (S[nbrs, :].sum(0))
        v = np.asarray(S[nbrs].sum(axis=0)).ravel()
        out[st:en] = v[nbrs] / float(en - st - 1)
    return out


def compute_cir_factors(R, mode='jc', verbose=True, cache=None):
    """Return (phi_u, phi_i) aligned with R.tocsr().data and R.T.tocsr().data."""
    if cache is not None and os.path.exists(cache):
        z = np.load(cache)
        if verbose:
            print(f'[CIR] loaded cached factors {cache}')
        return z['phi_u'], z['phi_i'], int(z['n_u']), int(z['n_i'])

    t0 = time.time()
    R = R.tocsr().astype(np.float64)
    R.data[:] = 1.0
    n_u, n_i = R.shape
    d_u = np.asarray(R.sum(1)).ravel()
    d_i = np.asarray(R.sum(0)).ravel()

    # ---- user side: similarity between ITEMS (co-users) ---- #
    C_item = (R.T @ R).tocsr()
    S_item = _same_side_sim(C_item, d_i, mode)
    del C_item
    phi_u = _cir_per_edge(R, S_item)
    del S_item

    # ---- item side: similarity between USERS (co-items) ---- #
    C_user = (R @ R.T).tocsr()
    S_user = _same_side_sim(C_user, d_u, mode)
    del C_user
    phi_i = _cir_per_edge(R.T.tocsr(), S_user)
    del S_user

    if verbose:
        print(f'[CIR] mode={mode} factors computed in {time.time()-t0:.1f}s '
              f'phi_u(mean={phi_u.mean():.4f}, zero={float((phi_u <= 0).mean()):.4f}) '
              f'phi_i(mean={phi_i.mean():.4f}, zero={float((phi_i <= 0).mean()):.4f})',
              flush=True)
    if cache is not None:
        np.savez(cache, phi_u=phi_u, phi_i=phi_i, n_u=n_u, n_i=n_i)
    return phi_u, phi_i, n_u, n_i


# --------------------------------------------------------------------------- #
#  CA-adjacency
# --------------------------------------------------------------------------- #
def _rescale_factor(phi, rows, n_rows, deg_nb, eta, clip, beta):
    """g = phi^eta rescaled per row so that the row sum of d_nb^{-beta} * g is
    unchanged w.r.t. the LightGCN++ row (i.e. exactly row-sum preserving)."""
    e = np.clip(phi, 0.0, None) + 1e-12           # avoid 0 ** eta
    f = np.power(e, eta) if eta != 0.0 else np.ones_like(e)
    base = np.power(deg_nb, -beta)                # LightGCN++ neighbour weight
    num = np.bincount(rows, weights=base, minlength=n_rows)
    den = np.bincount(rows, weights=base * f, minlength=n_rows)
    scale = num / np.maximum(den, 1e-30)
    g = f * scale[rows]
    if clip and clip > 1.0:
        g = np.clip(g, 1.0 / clip, clip)
    return g


def build_ca_adj(dataset, alpha, beta, mode='jc', eta=1.0, clip=4.0, verbose=True):
    """Build (and cache) the CIR-reweighted LightGCN++ adjacency (scipy csr)."""
    cache = os.path.join(dataset.path, f's_ca_adj_{alpha}_{beta}_{mode}_{eta}_{clip}.npz')
    if os.path.exists(cache):
        if verbose:
            print(f'[CIR] loading cached CA adjacency {cache}', flush=True)
        return sp.load_npz(cache)

    R = dataset.UserItemNet.tocsr()
    R.data[:] = 1.0
    n_u, n_i = R.shape
    d_u = np.asarray(R.sum(1)).ravel().astype(np.float64)
    d_i = np.asarray(R.sum(0)).ravel().astype(np.float64)
    d_u[d_u == 0] = 1.0
    d_i[d_i == 0] = 1.0

    if mode == 'none' or eta == 0.0:
        # exact LightGCN++ operator (kept for the eta=0 ablation)
        a_ui = sp.diags(np.power(d_u, -alpha)) @ R @ sp.diags(np.power(d_i, -beta))
        a_iu = sp.diags(np.power(d_i, -alpha)) @ R.T @ sp.diags(np.power(d_u, -beta))
    else:
        cir_cache = os.path.join(dataset.path, f's_cir_{mode}_factors.npz')
        phi_u, phi_i, nu, ni = compute_cir_factors(R, mode=mode, cache=cir_cache)
        assert nu == n_u and ni == n_i

        Rc = R.tocsr()
        rows_u = np.repeat(np.arange(n_u), np.diff(Rc.indptr))
        g_u = _rescale_factor(phi_u, rows_u, n_u, d_i[Rc.indices], eta, clip, beta)
        W_u = sp.csr_matrix((g_u, Rc.indices.copy(), Rc.indptr.copy()), shape=(n_u, n_i))

        Rt = Rc.T.tocsr()
        rows_i = np.repeat(np.arange(n_i), np.diff(Rt.indptr))
        g_i = _rescale_factor(phi_i, rows_i, n_i, d_u[Rt.indices], eta, clip, beta)
        W_i = sp.csr_matrix((g_i, Rt.indices.copy(), Rt.indptr.copy()), shape=(n_i, n_u))

        # A_ui[u, i] = d_u^{-alpha} * d_i^{-beta} * g_u(i)
        a_ui = sp.diags(np.power(d_u, -alpha)) @ W_u @ sp.diags(np.power(d_i, -beta))
        # A_iu[i, u] = d_i^{-alpha} * d_u^{-beta} * g_i(u)
        a_iu = sp.diags(np.power(d_i, -alpha)) @ W_i @ sp.diags(np.power(d_u, -beta))

    adj = sp.bmat([[None, a_ui], [a_iu, None]], format='csr', dtype=np.float64)
    adj = adj.tocsr().astype(np.float32)
    sp.save_npz(cache, adj)
    if verbose:
        print(f'[CIR] built CA adjacency nnz={adj.nnz} cached at {cache}', flush=True)
    return adj


def ca_graph_tensor(dataset, config, device):
    """Return the CA adjacency as a torch sparse FloatTensor on `device`."""
    import torch
    alpha = float(config['alpha'])
    beta = float(config['beta'])
    mode = str(config.get('cir_mode', 'jc'))
    eta = float(config.get('cir_eta', 1.0))
    clip = float(config.get('cir_clip', 4.0))
    adj = build_ca_adj(dataset, alpha, beta, mode=mode, eta=eta, clip=clip)
    coo = adj.tocoo()
    index = torch.LongTensor(np.vstack([coo.row, coo.col]))
    data = torch.FloatTensor(coo.data.astype(np.float32))
    g = torch.sparse.FloatTensor(index, data, torch.Size(coo.shape))
    return g.coalesce().to(device)