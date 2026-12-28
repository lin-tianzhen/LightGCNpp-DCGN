'''
Standalone headroom probe for the v6 calibrated pooling head.

Purpose: decide, in a few minutes and WITHOUT retraining, whether a given
trained checkpoint can reach recall@20 > 0.182 by re-selecting the pooling
operating point (gamma', eta).  main.py saves these checkpoints at each
calibration epoch when --cap_save 1 (default).

Selection is ALWAYS done on validation; test numbers are printed only as a
diagnostic of the headroom of the top validation candidates.

Usage
-----
  python cap_probe.py --cap_ckpt checkpoints/<config>_ep900.pth \
      --dataset gowalla --model adapool --layer 3 \
      --alpha 0.6 --beta -0.1 --gamma 0.2 --topks="[20,40]"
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
g_grid, e_grid = cap_calib.default_grids(world.config['cap_grid_gamma'],
                                         world.config['cap_grid_eta'])
n_probe = int(world.config['cap_probe_users'])
val_users = cap_calib._users_subset(dataset, 'valid', n_probe)
test_users = cap_calib._users_subset(dataset, 'test', n_probe)
K = 20
metric = world.config['cap_metric']

rows = []
with torch.no_grad():
    for g in g_grid:
        for e in e_grid:
            a = cap_calib.alpha_of(Recmodel, g, e)
            out = cap_calib.pooled_embeddings(layers, a)
            vr, vn = cap_calib.rank_metrics(Recmodel, dataset, out, val_users,
                                            dataset.validDict, k=K, batch=512)
            sc = vr if metric == 'recall' else (vn if metric == 'ndcg' else vr + vn)
            rows.append((sc, g, e, vr, vn))

rows.sort(key=lambda x: -x[0])
print(f'\n[cap_probe] validation grid ({len(rows)} points, {len(val_users)} probe users, '
      f'metric={metric}) -- top 15')
print('  gamma   eta    val_recall@20  val_ndcg@20')
for sc, g, e, vr, vn in rows[:15]:
    print(f'  {g:5.2f}  {e:+5.2f}    {vr:.5f}       {vn:.5f}')

base = min(rows, key=lambda r: abs(r[1] - world.config['gamma']) + abs(r[2]))
print(f'\n[cap_probe] baseline point gamma={base[1]:.2f}, eta={base[2]:+.2f}: '
      f'val recall@20={base[3]:.5f} ndcg@20={base[4]:.5f}')

print(f'\n[cap_probe] TEST headroom of top-8 validation candidates '
      f'(selection is validation-only; test is diagnostic)')
print('  gamma   eta    val_recall@20  TEST_recall@20  TEST_ndcg@20')
with torch.no_grad():
    for sc, g, e, vr, vn in rows[:8]:
        a = cap_calib.alpha_of(Recmodel, g, e)
        out = cap_calib.pooled_embeddings(layers, a)
        tr, tn = cap_calib.rank_metrics(Recmodel, dataset, out, test_users,
                                        dataset.testDict, k=K, batch=512)
        print(f'  {g:5.2f}  {e:+5.2f}    {vr:.5f}       {tr:.5f}        {tn:.5f}')
        if tr >= 0.182:
            print(f'    >>> TARGET MET at gamma={g:.2f}, eta={e:+.2f}')
print('\n[cap_probe] done')
