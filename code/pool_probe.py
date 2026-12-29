'''
Pool-head headroom probe (v9 diagnostic, read-only w.r.t. training).

Question answered WITHOUT retraining: on a trained checkpoint, how much
validation recall@20 / ndcg@20 can ANY re-weighting of the cached layer stack
{e0, e1, ..., eK} buy -- beyond the convex, degree-conditional family that the
v6/v7 calibration already searched and found saturated (+0.005 val, +0.0004
test)?

Families (selection ALWAYS on validation; test printed as diagnostic only):
  A  convex global a0 (equal weights on k >= 1)            -> sanity, = v6 grid
  B  SIGNED weights: a = base + t * c, c in two directions -> allows negative
     weights on deep layers (sharpening); not reachable by any convex pooling
  C  norm-preserving variant of every point above: the re-weighted embedding
     is rescaled node-wise to the baseline norm, isolating DIRECTION effects
     from item-norm (popularity / BPR-scale) effects
  D  side-specific: apply the best points to users only / items only
  E  oracle degree-adaptive: free convex a0 per (side x degree-quartile) group,
     coordinate-ascent on validation (upper bound for eta-type adaptivity)

Usage
-----
  python pool_probe.py --cap_ckpt checkpoints/<config>_ep1000.pth \
      --dataset gowalla --model adapool --layer 3 --alpha 0.6 --beta -0.1 \
      --gamma 0.2 --topks="[20,40]" --probe_users 0
'''
import argparse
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
import model as models
import cap_calib

if not world.args.cap_ckpt:
    raise SystemExit('[pool_probe] --cap_ckpt is required')
import os
ckpt_path = world.args.cap_ckpt
if not os.path.isabs(ckpt_path):
    ckpt_path = os.path.join(world.CODE_PATH, ckpt_path)
if not os.path.exists(ckpt_path):
    raise SystemExit(f'[pool_probe] checkpoint not found: {ckpt_path}')

# The checkpoint is the source of truth for the layer count: a run with
# --layer 4 writes pool parameters of width K+1=5, and loading it into a
# K=3 model fails with "size mismatch for a_base". Detect K from the
# checkpoint and build the model accordingly (--layer is then only a fallback).
state = torch.load(ckpt_path, map_location='cpu')
sd = state['model'] if isinstance(state, dict) and 'model' in state else state
_ckpt_K = None
for _key in ('a_base', 'log_a_base', 'degree_slope'):
    if isinstance(sd, dict) and _key in sd and sd[_key].dim() == 1:
        _ckpt_K = int(sd[_key].numel()) - 1
        break
_arg_K = int(world.config['lightGCN_n_layers'])
if _ckpt_K is not None and _ckpt_K != _arg_K:
    print(f'[pool_probe] NOTE: checkpoint was trained with K={_ckpt_K} layers '
          f'but --layer {_arg_K} was given; using K={_ckpt_K} from the checkpoint.',
          flush=True)
    world.config['lightGCN_n_layers'] = _ckpt_K
print(f'[pool_probe] K={int(world.config["lightGCN_n_layers"])}', flush=True)

Recmodel = register.MODELS[world.model_name](world.config, dataset).to(world.device)
Recmodel.load_state_dict(sd)
Recmodel.eval()
for fn in ('disable_gate', 'disable_calibration'):
    if hasattr(Recmodel, fn):
        getattr(Recmodel, fn)()
print(f'[pool_probe] ckpt={os.path.basename(ckpt_path)} epoch='
      f'{state.get("epoch", "?") if isinstance(state, dict) else "?"} '
      f'version={getattr(Recmodel, "IMPL_VERSION", "unknown")}', flush=True)

nu, K, d = Recmodel.num_users, int(Recmodel.n_layers), Recmodel.latent_dim
layers = cap_calib.layer_stack(Recmodel).detach()          # (N, K+1, d)
N = layers.shape[0]
base = Recmodel.a_base.detach().to(layers.device)          # (K+1,)
if base.numel() != K + 1:                                  # e.g. K changed
    base = torch.tensor([world.config['gamma']] + [(1 - world.config['gamma']) / K] * K,
                        device=layers.device)
side = torch.arange(N, device=layers.device) >= nu         # False=user, True=item
deg = torch.sparse.sum(Recmodel.Graph, dim=1).to_dense().clamp(min=1).to(layers.device)

with torch.no_grad():
    out_base = torch.einsum('l,nld->nd', base, layers)
    nrm_base = out_base.norm(dim=1)
    ln = layers.norm(dim=2)
    cos = torch.nn.functional.cosine_similarity
    print(f'[pool_probe] N={N} K={K} base={base.cpu().numpy().round(3)}')
    print('[pool_probe] median layer norms      :',
          [round(float(ln[:, k].median()), 3) for k in range(K + 1)])
    print('[pool_probe] median |contribution|   :',
          [round(float((base[k] * ln[:, k]).median()), 3) for k in range(K + 1)])
    if K >= 3:
        print('[pool_probe] median cos(e1,e2)=%.3f cos(e%d,e%d)=%.3f cos(e1,e%d)=%.3f '
              'cos(e0,e2)=%.3f cos(e0,e%d)=%.3f' % (
                  float(cos(layers[:, 1], layers[:, 2], dim=1).median()),
                  K - 1, K, float(cos(layers[:, K - 1], layers[:, K], dim=1).median()),
                  K, float(cos(layers[:, 1], layers[:, K], dim=1).median()),
                  float(cos(layers[:, 0], layers[:, 2], dim=1).median()),
                  K, float(cos(layers[:, 0], layers[:, K], dim=1).median())))
    # implicit node-adaptive pooling already present in the baseline:
    # effective ID share  rho_v = |base0*e0_v| / |out_v|
    rho = (base[0] * ln[:, 0]) / (nrm_base + 1e-12)
    q = torch.quantile(rho, torch.tensor([.1, .25, .5, .75, .9], device=rho.device))
    print('[pool_probe] effective ID share |a0*e0|/|out| quantiles(10/25/50/75/90):',
          [round(float(x), 3) for x in q])
    rho_c = cos(base[0] * layers[:, 0], out_base, dim=1)
    print('[pool_probe] median cos(a0*e0, out)=%.3f  (how much out is "ID")' %
          float(rho_c.median()))

val_users = cap_calib._users_subset(dataset, 'valid', args_probe.probe_users)
test_users = cap_calib._users_subset(dataset, 'test', args_probe.probe_users)
print(f'[pool_probe] val_users={len(val_users)} test_users={len(test_users)}', flush=True)

_cache = {}


def evaluate(alpha, norm_keep=False, users='val'):
    a = alpha if alpha.dim() == 2 else alpha.unsqueeze(0).expand(N, -1)
    out = torch.einsum('nl,nld->nd', a.to(layers.device), layers)
    if norm_keep:
        out = out * (nrm_base / (out.norm(dim=1) + 1e-12)).unsqueeze(1)
    if users == 'val':
        return cap_calib.rank_metrics(Recmodel, dataset, out, val_users,
                                      dataset.validDict, k=20, batch=1024)
    return cap_calib.rank_metrics(Recmodel, dataset, out, test_users,
                                  dataset.testDict, k=20, batch=1024)


def out_of(alpha, norm_keep=False):
    a = alpha.unsqueeze(0).expand(N, -1) if alpha.dim() == 1 else alpha
    o = torch.einsum('nl,nld->nd', a.to(layers.device), layers)
    if norm_keep:
        o = o * (nrm_base / (o.norm(dim=1) + 1e-12)).unsqueeze(1)
    return o


results = []          # (recall, ndcg, family, desc, alpha, norm_keep)
b_r = b_n = float('nan')   # baseline, set by the first add() call below


def add(family, desc, alpha, norm_keep, users='val'):
    r, n = evaluate(alpha, norm_keep, users)
    results.append((r, n, family, desc, alpha.detach().cpu(), norm_keep))
    # Progress line: the full run is several hundred full-validation
    # evaluations (family E dominates), so stream instead of staying silent.
    print(f'[pool_probe]   {len(results):3d} {family} {desc:52s} '
          f'val recall={r:.5f} ({r - b_r:+.5f}) ndcg={n:.5f} ({n - b_n:+.5f})',
          flush=True)
    return r, n


with torch.no_grad():
    b_r, b_n = add('O', 'baseline (trained pooling point)', base, False)
    print(f'\n[pool_probe] BASELINE val recall@20={b_r:.5f} ndcg@20={b_n:.5f}', flush=True)

    a0_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    for a0 in a0_grid:
        a = torch.tensor([a0] + [(1 - a0) / K] * K, device=layers.device)
        add('A', f'convex a0={a0:.2f}', a, False)
        add('C', f'convex a0={a0:.2f} +norm-keep', a, True)

    # Two zero-sum directions over the propagated layers k = 1..K (K=3 gives
    # [-1,0,+1] and [+1,-2,+1]; for other K the same shapes are resampled).
    tilt = torch.linspace(-1.0, 1.0, K, device=layers.device)
    arch = torch.ones(K, device=layers.device)
    arch[1:-1] = -2.0 / max(K - 2, 1)
    dirs = {'tilt[shallow..deep]': tilt, 'arch[+,middle-,+]': arch}
    for name, cv in dirs.items():
        for t in [-0.30, -0.20, -0.10, -0.05, 0.05, 0.10, 0.20, 0.30]:
            a = base.clone()
            a[1:] = a[1:] + t * cv
            tag = '' if bool((a[1:] >= 0).all()) else ' (signed)'
            add('B', f'{name} t={t:+.2f}{tag}', a, False)
            add('C', f'{name} t={t:+.2f}{tag} +norm-keep', a, True)

    # Interim summary of the cheap families BEFORE the expensive oracle search
    # (E is ~380 evaluations), so a stopped run still leaves usable numbers.
    print('\n[pool_probe] INTERIM best per family A/B/C (gain vs baseline):', flush=True)
    for fam in ('A', 'B', 'C'):
        rows = [x for x in results if x[2] == fam]
        if rows:
            x = rows[0]
            print(f'   {fam}: {x[3]:52s} recall {x[0] - b_r:+.5f}  ndcg {x[1] - b_n:+.5f}',
                  flush=True)

    # E: oracle degree-adaptive convex a0 per (side x degree-quartile), 8 groups
    for norm_keep in (False, True):
        qe = torch.quantile(deg, torch.tensor([.25, .5, .75], device=deg.device))
        gid = (torch.bucketize(deg, qe) + 4 * side.long())        # 0..7
        a0_g = torch.full((8,), float(base[0]), device=layers.device)

        def alpha_of_groups(a0_g):
            a0n = a0_g[gid]
            rest = (1.0 - a0n).unsqueeze(1) / K
            return torch.cat([a0n.unsqueeze(1), rest.expand(-1, K)], dim=1)
        best = -1.0
        for _ in range(3):                                        # 3 sweeps
            for g in range(8):
                _, cur = evaluate(alpha_of_groups(a0_g), norm_keep)
                cand_best, cand_v = a0_g[g].item(), cur
                for v in a0_grid:
                    a0_g[g] = v
                    r, n = evaluate(alpha_of_groups(a0_g), norm_keep)
                    sc = r + n
                    if sc > cand_v + 1e-9:
                        cand_best, cand_v = v, sc
                a0_g[g] = cand_best
                best = cand_v
        add('E', f'oracle a0 per (side x degree-quartile) '
                 f'+norm-keep={int(norm_keep)}', alpha_of_groups(a0_g), norm_keep)
        print(f'[pool_probe] E groups a0={a0_g.cpu().numpy().round(2)} '
              f'(0-3 users low->high degree, 4-7 items)', flush=True)

results.sort(key=lambda x: -(x[0] + x[1]))
print(f'\n[pool_probe] VALIDATION ranking ({len(results)} points), top 18')
print('   val_recall  val_ndcg   fam  description')
for r, n, fam, desc, _, _ in results[:18]:
    print(f'   {r:.5f}    {n:.5f}   {fam}   {desc}')
print('\n[pool_probe] best per family (gain vs baseline):')
for fam in ('A', 'B', 'C', 'E'):
    rows = [x for x in results if x[2] == fam]
    if rows:
        x = rows[0]
        print(f'   {fam}: {x[3]:48s} recall {x[0] - b_r:+.5f}  ndcg {x[1] - b_n:+.5f}')

print(f'\n[pool_probe] TEST of baseline and top-{args_probe.test_topk} validation '
      f'candidates (diagnostic only)')
t_r, t_n = evaluate(base, False, 'test')
print(f'   BASELINE                                      TEST recall={t_r:.5f} ndcg={t_n:.5f}')
seen = set()
shown = 0
for r, n, fam, desc, alpha, nk in results:
    if shown >= args_probe.test_topk:
        break
    key = (fam, tuple(np.round(alpha.numpy().ravel(), 3)), nk)
    if key in seen:
        continue
    seen.add(key)
    tr, tn = evaluate(alpha, nk, 'test')
    print(f'   {fam} {desc:44s} TEST recall={tr:.5f} ({tr - t_r:+.5f}) ndcg={tn:.5f} ({tn - t_n:+.5f})')
    shown += 1
print('\n[pool_probe] done')
