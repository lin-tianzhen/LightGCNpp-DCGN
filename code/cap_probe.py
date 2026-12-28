'''
Standalone headroom probe for the v7 calibrated pooling head.

Purpose: decide, in a few minutes and WITHOUT retraining, whether a given
trained checkpoint can reach recall@20 > 0.18 (or ndcg@20 > 0.15) by
re-selecting the pooling operating point (gamma', eta, lam, side_delta).
main.py saves these checkpoints at each calibration epoch when --cap_save 1.

Selection is ALWAYS done on validation; test numbers are printed only as a
diagnostic of the headroom of the top validation candidates.  For a
publishable result, fix ONE validation-selected point and report test once.

Usage
-----
  python cap_probe.py --cap_ckpt checkpoints/<config>_ep900.pth \
      --dataset gowalla --model adapool --layer 3 \
      --alpha 0.6 --beta -0.1 --gamma 0.2 --topks="[20,40]" \
      --cap_probe_users 0 \
      --cap_grid_gamma "0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40" \
      --cap_grid_eta="-0.6,-0.3,0.0,0.3,0.6" \
      --cap_grid_lam="-0.6,-0.3,0.0,0.3,0.6" \
      --cap_grid_side="-0.05,0.0,0.05"

`--cap_probe_users 0` selects the FULL validation set.  The v6 1600-epoch log
showed a 3000-user probe overfits: validation gains of +0.001..+0.004 did not
transfer to test (applied windows 0.17517 vs non-applied 0.17529).
'''
import os
import numpy as np
import torch

import world
import register
from register import dataset
import model as models
import cap_calib

if not world.args.cap_ckpt:
    raise SystemExit('[cap_probe] --cap_ckpt is required')

ckpt_path = world.args.cap_ckpt
if not os.path.isabs(ckpt_path):
    ckpt_path = os.path.join(world.CODE_PATH, ckpt_path)
if not os.path.exists(ckpt_path):
    raise SystemExit(f'[cap_probe] checkpoint not found: {ckpt_path}')

Recmodel = register.MODELS[world.model_name](world.config, dataset).to(world.device)
state = torch.load(ckpt_path, map_location='cpu')
sd = state['model'] if isinstance(state, dict) and 'model' in state else state
Recmodel.load_state_dict(sd)
Recmodel.eval()
if hasattr(Recmodel, 'disable_gate'):
    Recmodel.disable_gate()
if hasattr(Recmodel, 'disable_calibration'):
    Recmodel.disable_calibration()
print(f'[cap_probe] ckpt={ckpt_path} epoch={state.get("epoch", "?") if isinstance(state, dict) else "?"} '
      f'cap={state.get("cap", "?") if isinstance(state, dict) else "?"}', flush=True)
print(f'[cap_probe] class={type(Recmodel).__name__} '
      f'version={getattr(Recmodel, "IMPL_VERSION", "unknown")}', flush=True)

layers = cap_calib.layer_stack(Recmodel)
g_grid, e_grid, l_grid, s_grid = cap_calib.default_grids(
    world.config['cap_grid_gamma'], world.config['cap_grid_eta'],
    world.config['cap_grid_lam'], world.config['cap_grid_side'])
n_probe = int(world.config['cap_probe_users'])
val_users = cap_calib._users_subset(dataset, 'valid', n_probe)
test_users = cap_calib._users_subset(dataset, 'test', n_probe)
K = 20
metric = world.config['cap_metric']
print(f'[cap_probe] grids: gamma={g_grid} eta={e_grid} lam={l_grid} '
      f'side={s_grid} -> {len(g_grid)*len(e_grid)*len(l_grid)*len(s_grid)} points; '
      f'val_users={len(val_users)} metric={metric}', flush=True)

rows = []
with torch.no_grad():
    for g in g_grid:
        for e in e_grid:
            for l in l_grid:
                for d in s_grid:
                    a = cap_calib.alpha_of(Recmodel, g, e, lam=l, side_delta=d)
                    out = cap_calib.pooled_embeddings(layers, a)
                    vr, vn = cap_calib.rank_metrics(Recmodel, dataset, out,
                                                    val_users, dataset.validDict,
                                                    k=K, batch=512)
                    sc = vr if metric == 'recall' else (
                        vn if metric == 'ndcg' else vr + vn)
                    rows.append((sc, g, e, l, d, vr, vn))

rows.sort(key=lambda x: -x[0])
print(f'\n[cap_probe] validation grid ({len(rows)} points, {len(val_users)} users) '
      f'-- top 15')
print('  gamma   eta    lam    side   val_recall@20  val_ndcg@20')
for sc, g, e, l, d, vr, vn in rows[:15]:
    print(f'  {g:5.2f}  {e:+5.2f}  {l:+5.2f}  {d:+6.3f}   {vr:.5f}       {vn:.5f}')

base = min(rows, key=lambda r: abs(r[1] - world.config['gamma'])
           + abs(r[2]) + abs(r[3]) + abs(r[4]))
print(f'\n[cap_probe] baseline point gamma={base[1]:.2f}, eta={base[2]:+.2f}, '
      f'lam={base[3]:+.2f}, side={base[4]:+.3f}: '
      f'val recall@20={base[5]:.5f} ndcg@20={base[6]:.5f}')

print(f'\n[cap_probe] TEST headroom of top-8 validation candidates '
      f'(selection is validation-only; test is diagnostic)')
print('  gamma   eta    lam    side   val_recall@20  TEST_recall@20  TEST_ndcg@20')
with torch.no_grad():
    for sc, g, e, l, d, vr, vn in rows[:8]:
        a = cap_calib.alpha_of(Recmodel, g, e, lam=l, side_delta=d)
        out = cap_calib.pooled_embeddings(layers, a)
        tr, tn = cap_calib.rank_metrics(Recmodel, dataset, out, test_users,
                                        dataset.testDict, k=K, batch=512)
        print(f'  {g:5.2f}  {e:+5.2f}  {l:+5.2f}  {d:+6.3f}   {vr:.5f}'
              f'       {tr:.5f}        {tn:.5f}')
        if tr >= world.config.get('cap_target_recall', 0.18) or \
                tn >= world.config.get('cap_target_ndcg', 0.15):
            print(f'    >>> TARGET MET at gamma={g:.2f}, eta={e:+.2f}, '
                  f'lam={l:+.2f}, side={d:+.3f}')
print('\n[cap_probe] done')
