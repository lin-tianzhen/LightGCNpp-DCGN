'''
Norm-temperature probe (v9 diagnostic, read-only w.r.t. training).

Question answered WITHOUT retraining: is a trained model's ranking hurt by
its ITEM-NORM (popularity) channel, i.e. by ||e_i||, rather than by its
direction?  The score is re-parameterised as

    s_tau(u, i) = cos(u, i) * ||e_i||^tau          (user norm is a per-user constant)

  tau = 1   -> raw inner product (what training / Test use)
  tau = 0   -> pure cosine (norm channel removed)
  0<tau<1   -> damped popularity channel
  tau < 0   -> inverted (anti-popular)

If a model's best tau is far below 1, its norms are miscalibrated and the
*direction* is better than the reported metric suggests.  tau is selected on
VALIDATION; TEST is printed for every tau as a diagnostic only.

Usage
-----
  python norm_probe.py --emb /path/to/embs.pkl [--tau "1,0.75,0.5,0.25,0,-0.5"] \
      --dataset gowalla --model adapool --layer 3 --alpha 0.6 --beta -0.1 \
      --gamma 0.2 --topks="[20,40]"
'''
import argparse
import os
import pickle
import sys
import numpy as np
import torch

_ap = argparse.ArgumentParser()
_ap.add_argument('--emb', type=str, required=True, help='embs/*.pkl = [all_users, all_items]')
_ap.add_argument('--tau', type=str, default='1.0,0.75,0.5,0.25,0.0,-0.5')
args_probe, _ = _ap.parse_known_args()
_keep, _skip = [], False
for a in sys.argv:
    if _skip:
        _skip = False
        continue
    if a in ('--emb', '--tau'):
        _skip = True
        continue
    if a.startswith('--emb=') or a.startswith('--tau='):
        continue
    _keep.append(a)
sys.argv = _keep

import world
import register
from register import dataset
import utils

taus = [float(x) for x in args_probe.tau.split(',')]
path = args_probe.emb
if not os.path.isabs(path):
    path = os.path.join(world.CODE_PATH, path)
with open(path, 'rb') as f:
    obj = pickle.load(f)
U, I = obj[0], obj[1]
U, I = U.detach().float(), I.detach().float()
print(f'[norm_probe] {os.path.basename(path)}')
print(f'[norm_probe] U{tuple(U.shape)} I{tuple(I.shape)} '
      f'n_users={dataset.n_users} m_items={dataset.m_items}', flush=True)


def evaluate(score_fn, which, k=20, batch=512):
    gt_dict = dataset.validDict if which == 'valid' else dataset.testDict
    users = np.array(sorted(gt_dict.keys()), dtype=np.int64)
    rec_sum, nd_sum = 0.0, 0.0
    with torch.no_grad():
        for st in range(0, len(users), batch):
            bu = users[st:st + batch]
            rating = score_fn(torch.as_tensor(bu, dtype=torch.long))
            all_pos = dataset.getUserPosItems(list(bu))
            ri, ii = [], []
            for j, items in enumerate(all_pos):
                if len(items):
                    ri.extend([j] * len(items))
                    ii.extend(items.tolist() if hasattr(items, 'tolist') else list(items))
            if ri:
                rating[np.asarray(ri), np.asarray(ii)] = -(1 << 10)
            _, topk = torch.topk(rating, k=k)
            pred = topk.numpy()
            gt = [gt_dict[int(u)] for u in bu]
            r = utils.getLabel(gt, pred)
            rec_sum += utils.RecallPrecision_ATk(gt, r, k)['recall']
            nd_sum += utils.NDCGatK_r(gt, r, k)
    n = float(len(users))
    return rec_sum / n, nd_sum / n


# ---------------- norm statistics ---------------------------------------- #
R = dataset.UserItemNet
R = R.tocsr() if hasattr(R, 'tocsr') else R
deg_i = np.asarray((R > 0).sum(axis=0)).ravel().astype(np.float64)
deg_u = np.asarray((R > 0).sum(axis=1)).ravel().astype(np.float64)
ni = I.norm(dim=1).numpy()
nu = U.norm(dim=1).numpy()


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


print(f'[norm] item: median={np.median(ni):.3f} mean={ni.mean():.3f} '
      f'q10/50/90/99={np.percentile(ni, 10):.3f}/{np.percentile(ni, 50):.3f}/'
      f'{np.percentile(ni, 90):.3f}/{np.percentile(ni, 99):.3f}')
print(f'[norm] user: median={np.median(nu):.3f} q10/90={np.percentile(nu, 10):.3f}/'
      f'{np.percentile(nu, 90):.3f}')
print(f'[norm] spearman(log||e_i||, log deg_i)={spearman(np.log(ni + 1e-9), np.log1p(deg_i)):+.3f}')
print(f'[norm] spearman(log||e_u||, log deg_u)={spearman(np.log(nu + 1e-9), np.log1p(deg_u)):+.3f}')
# degree-conditional norms
edges = np.quantile(deg_i, [0.25, 0.5, 0.75, 0.9])
bid = np.digitize(deg_i, edges)
for b in range(5):
    m = bid == b
    if m.any():
        print(f'[norm] item degree bin {b + 1}: n={int(m.sum()):6d} '
              f'deg[min={deg_i[m].min():.0f},max={deg_i[m].max():.0f}] '
              f'median||e_i||={np.median(ni[m]):.3f}')
# popularity of the held-out items
test_items = np.concatenate([np.asarray(v) for v in dataset.testDict.values()])
print(f'[data] test interactions={len(test_items)} distinct items={len(np.unique(test_items))} '
      f'frac of test interactions on top-1% popular items='
      f'{(deg_i[test_items] >= np.percentile(deg_i[deg_i > 0], 99)).mean():.3f} '
      f'on items with train deg<=5: {(deg_i[test_items] <= 5).mean():.3f}', flush=True)

# ---------------- tau sweep --------------------------------------------- #
Ihat = I / (I.norm(dim=1, keepdim=True) + 1e-12)
logn_i = torch.log(I.norm(dim=1) + 1e-12)
print(f'\n{"tau":>6} | {"val R@20":>9} {"val N@20":>9} | {"test R@20":>9} {"test N@20":>9}', flush=True)
best = None
for tau in taus:
    w = (tau * logn_i).exp()

    def score_fn(bu, _w=w):
        return (U[bu] @ Ihat.t()) * _w.unsqueeze(0)

    vr, vn = evaluate(score_fn, 'valid')
    tr, tn = evaluate(score_fn, 'test')
    print(f'{tau:6.2f} | {vr:9.5f} {vn:9.5f} | {tr:9.5f} {tn:9.5f}', flush=True)
    key = vr + vn
    if best is None or key > best[0]:
        best = (key, tau, vr, vn, tr, tn)
print(f'\n[norm_probe] best-on-validation tau={best[1]:.2f}: '
      f'val {best[2]:.5f}/{best[3]:.5f}  test {best[4]:.5f}/{best[5]:.5f}', flush=True)
