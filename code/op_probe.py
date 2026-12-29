'''
Operator probe (v9.1 diagnostic, read-only w.r.t. training).

pool_probe.py showed that ANY re-weighting of the cached layer stack
{e0, e1, e2, e3} buys at most +0.0019 TEST recall@20, because the propagated
layers are nearly collinear (cos 0.94-0.96): they span ~1 direction per node,
so re-weighting mostly rescales.  The only way to add information through the
graph is to propagate with a DIFFERENT operator, which produces directions the
power series of one matrix cannot reach.

On a trained checkpoint (E0 frozen) this script:
  1. rebuilds the bipartite train graph and three propagation operators
       lgcnpp : D^-0.6 A D^+0.1   (the backbone's operator, sanity check)
       sym    : D^-1/2 A D^-1/2   (standard LightGCN)
       row    : D^-1 A            (mean of neighbours)
       col    : A D^-1            (neighbour-weighted by 1/its degree)
  2. propagates E0 K times with each operator (per-layer L2 norm, as the
     backbone does) and reports how collinear the new layers are with the
     trained ones;
  3. evaluates a two-operator pooling on VALIDATION:
         out = a0*e0 + (1-a0) * ((1-m)*mean(e_k) + m*mean(v_k))
     for a0 in a grid and m in a grid, optionally norm-preserving;
  4. prints TEST for the top validation candidates (diagnostic only).

Selection is ALWAYS on validation.  A frozen-E0 result is a lower-bound-ish
signal: if nothing helps here, training a two-branch model is unlikely to.

Usage
-----
  python op_probe.py --cap_ckpt checkpoints/<config>_ep1400.pth \
      --dataset gowalla --model adapool --layer 3 --alpha 0.6 --beta -0.1 \
      --gamma 0.2 --topks="[20,40]" --probe_users 0
'''
import argparse
import os
import sys
import numpy as np
import torch

# Our own flags must be removed from sys.argv BEFORE importing world
# (world.py parses the project's arguments strictly).
_ap = argparse.ArgumentParser()
_ap.add_argument('--probe_users', type=int, default=0,
                 help='0 = full validation set (final); N>0 = deterministic subset')
_ap.add_argument('--test_topk', type=int, default=6,
                 help='print TEST for the top-k validation candidates (diagnostic)')
args_probe, _ = _ap.parse_known_args()
_keep, _skip = [], False
for a in sys.argv:
    if _skip:
        _skip = False
        continue
    if a in ('--probe_users', '--test_topk'):
        _skip = True
        continue
    if a.startswith('--probe_users=') or a.startswith('--test_topk='):
        continue
    _keep.append(a)
sys.argv = _keep

import world
import register
from register import dataset
import cap_calib

if not world.args.cap_ckpt:
    raise SystemExit('[op_probe] --cap_ckpt is required')
ckpt_path = world.args.cap_ckpt
if not os.path.isabs(ckpt_path):
    ckpt_path = os.path.join(world.CODE_PATH, ckpt_path)
if not os.path.exists(ckpt_path):
    raise SystemExit(f'[op_probe] checkpoint not found: {ckpt_path}')

# The checkpoint is the source of truth for the layer count (see pool_probe.py).
state = torch.load(ckpt_path, map_location='cpu')
sd = state['model'] if isinstance(state, dict) and 'model' in state else state
for _key in ('a_base', 'log_a_base', 'degree_slope'):
    if isinstance(sd, dict) and _key in sd and sd[_key].dim() == 1:
        world.config['lightGCN_n_layers'] = int(sd[_key].numel()) - 1
        break

Recmodel = register.MODELS[world.model_name](world.config, dataset).to(world.device)
Recmodel.load_state_dict(sd)
Recmodel.eval()
for fn in ('disable_gate', 'disable_calibration'):
    if hasattr(Recmodel, fn):
        getattr(Recmodel, fn)()
print(f'[op_probe] ckpt={os.path.basename(ckpt_path)[:60]}... epoch='
      f'{state.get("epoch", "?") if isinstance(state, dict) else "?"} '
      f'version={getattr(Recmodel, "IMPL_VERSION", "unknown")}', flush=True)

nu = Recmodel.num_users
K = int(Recmodel.n_layers)
N = nu + Recmodel.num_items
dev = world.device
alpha_cfg, beta_cfg = float(world.config['alpha']), float(world.config['beta'])

# ---------------------------------------------------------------- operators
R = dataset.UserItemNet.tocsr().astype(np.float32)
R.data[:] = 1.0
coo = R.tocoo()
rows = torch.from_numpy(coo.row.astype(np.int64))
cols = torch.from_numpy(coo.col.astype(np.int64))
du = torch.from_numpy(np.asarray(R.sum(1)).reshape(-1)).clamp(min=1)     # user deg
di = torch.from_numpy(np.asarray(R.sum(0)).reshape(-1)).clamp(min=1)     # item deg
idx_ui = torch.stack([rows, cols + nu])                                  # user -> item
idx_iu = torch.stack([cols + nu, rows])                                  # item -> user


def make_op(kind):
    if kind == 'lgcnpp':
        v_ui = du ** (-alpha_cfg)
        w_iu = di ** (-beta_cfg)
        v_iu = di ** (-alpha_cfg)
        w_ui = du ** (-beta_cfg)
        vals_ui, vals_iu = v_ui[rows] * w_iu[cols], v_iu[cols] * w_ui[rows]
    elif kind == 'sym':
        s_u, s_i = du ** -0.5, di ** -0.5
        vals_ui, vals_iu = s_u[rows] * s_i[cols], s_i[cols] * s_u[rows]
    elif kind == 'row':                       # D^-1 A : weight = 1/deg(source)
        vals_ui, vals_iu = du[rows] ** -1, di[cols] ** -1
    elif kind == 'col':                       # A D^-1 : weight = 1/deg(target)
        vals_ui, vals_iu = di[cols] ** -1, du[rows] ** -1
    else:
        raise ValueError(kind)
    index = torch.cat([idx_ui, idx_iu], dim=1)
    vals = torch.cat([vals_ui, vals_iu]).to(dev)
    return torch.sparse_coo_tensor(index.to(dev), vals, (N, N)).coalesce()


OPS = {k: make_op(k) for k in ('lgcnpp', 'sym', 'row', 'col')}


def max_abs_diff(A, B):
    a = A.coalesce()
    b = B.coalesce().to(dev).coalesce()
    ok = torch.equal(a.indices(), b.indices())
    return float((a.values() - b.values()).abs().max()) if ok else float('inf')


_err = max_abs_diff(OPS['lgcnpp'], Recmodel.Graph)
print(f'[op_probe] N={N} K={K} edges={idx_ui.shape[1]} | rebuilt lgcnpp operator vs '
      f'model.Graph max|diff|={_err:.2e} (must be ~0)', flush=True)
del OPS['lgcnpp']

# ---------------------------------------------------------------- layers
with torch.no_grad():
    E0 = Recmodel.embedding_user.weight.detach()
    I0 = Recmodel.embedding_item.weight.detach()
    X0 = torch.cat([E0, I0], dim=0)                                      # (N, d)
    layers = cap_calib.layer_stack(Recmodel).detach().to(dev)            # (N, K+1, d)
    base = torch.tensor([float(world.config['gamma'])] +
                        [(1 - float(world.config['gamma'])) / K] * K, device=dev)
    out_base = torch.einsum('l,nld->nd', base, layers)
    nrm_base = out_base.norm(dim=1)
    e_bar = layers[:, 1:].mean(dim=1)                                    # (N, d)

    new = {}
    for kind, op in OPS.items():
        x, stack = X0, []
        for _ in range(K):
            x = torch.sparse.mm(op, torch.nn.functional.normalize(x, dim=1))
            stack.append(x)
        new[kind] = torch.stack(stack, dim=1)                            # (N, K, d)

    cos = torch.nn.functional.cosine_similarity
    print('\n[op_probe] how new is each operator?  (median cos over nodes)')
    print('   operator  ' + '  '.join(f'cos(v{k+1},e{k+1})' for k in range(K))
          + '   cos(mean v, mean e)')
    for kind, V in new.items():
        cks = [float(cos(V[:, k], layers[:, k + 1], dim=1).median()) for k in range(K)]
        cbar = float(cos(V.mean(1), e_bar, dim=1).median())
        print(f'   {kind:8s}  ' + '  '.join(f'{c:14.3f}' for c in cks)
              + f'   {cbar:14.3f}')
    print('   (reference: cos(e1,e2)=%.3f cos(e2,e3)=%.3f)' % (
        float(cos(layers[:, 1], layers[:, 2], dim=1).median()),
        float(cos(layers[:, 2], layers[:, 3], dim=1).median())), flush=True)

val_users = cap_calib._users_subset(dataset, 'valid', args_probe.probe_users)
test_users = cap_calib._users_subset(dataset, 'test', args_probe.probe_users)
print(f'[op_probe] val_users={len(val_users)} test_users={len(test_users)}', flush=True)


def compose(a0, m, V, norm_keep):
    w = V.mean(1)
    prop = (1.0 - m) * e_bar + m * w if m > 0 else e_bar
    out = a0 * layers[:, 0] + (1.0 - a0) * prop
    if norm_keep:
        out = out * (nrm_base / (out.norm(dim=1) + 1e-12)).unsqueeze(1)
    return out


def evaluate(out, users='val'):
    if users == 'val':
        return cap_calib.rank_metrics(Recmodel, dataset, out, val_users,
                                      dataset.validDict, k=20, batch=1024)
    return cap_calib.rank_metrics(Recmodel, dataset, out, test_users,
                                  dataset.testDict, k=20, batch=1024)


results = []
with torch.no_grad():
    b_r, b_n = evaluate(out_base)
    print(f'\n[op_probe] BASELINE val recall@20={b_r:.5f} ndcg@20={b_n:.5f}', flush=True)
    a0_grid = [0.10, 0.15, 0.20, 0.25, 0.30]
    m_grid = [0.1, 0.2, 0.3, 0.5, 0.7]
    for kind, V in new.items():
        for a0 in a0_grid:
            for m in m_grid:
                for nk in (False, True):
                    r, n = evaluate(compose(a0, m, V, nk))
                    results.append((r, n, kind, a0, m, nk))
                    print(f'[op_probe]   {kind:4s} a0={a0:.2f} m={m:.1f} '
                          f'norm_keep={int(nk)}  val recall={r:.5f} ({r - b_r:+.5f}) '
                          f'ndcg={n:.5f} ({n - b_n:+.5f})', flush=True)

results.sort(key=lambda x: -(x[0] + x[1]))
print(f'\n[op_probe] VALIDATION ranking ({len(results)} points), top 15')
print('   val_recall  val_ndcg   op    a0    m    norm_keep')
for r, n, kind, a0, m, nk in results[:15]:
    print(f'   {r:.5f}    {n:.5f}   {kind:4s}  {a0:.2f}  {m:.1f}  {int(nk)}')
print('\n[op_probe] best per operator (gain vs baseline):')
for kind in new:
    rows = [x for x in results if x[2] == kind]
    if rows:
        x = rows[0]
        print(f'   {kind:4s}: a0={x[3]:.2f} m={x[4]:.1f} norm_keep={int(x[5])}  '
              f'recall {x[0] - b_r:+.5f}  ndcg {x[1] - b_n:+.5f}')

print(f'\n[op_probe] TEST of baseline and top-{args_probe.test_topk} validation '
      f'candidates (diagnostic only)')
with torch.no_grad():
    t_r, t_n = evaluate(out_base, 'test')
    print(f'   BASELINE                                   TEST recall={t_r:.5f} ndcg={t_n:.5f}')
    for r, n, kind, a0, m, nk in results[:args_probe.test_topk]:
        tr, tn = evaluate(compose(a0, m, new[kind], nk), 'test')
        print(f'   {kind:4s} a0={a0:.2f} m={m:.1f} norm_keep={int(nk)}              '
              f'TEST recall={tr:.5f} ({tr - t_r:+.5f}) ndcg={tn:.5f} ({tn - t_n:+.5f})')
print('\n[op_probe] done')
