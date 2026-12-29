"""AdaPool-LightGCN training entry point."""
import hashlib
import inspect
import os
import pickle as pkl
from os.path import join

import torch

import utils
import world
from world import cprint

utils.set_seed(world.seed)
print(">>SEED:", world.seed)

import Procedure
import cap_calib
import register
from register import dataset

os.makedirs('logs', exist_ok=True)
os.makedirs('embs', exist_ok=True)

_a = world.args
_tag = hashlib.md5(
    f"{_a.dataset}|{_a.model}|{_a.seed}|{_a.layer}|{_a.alpha}|{_a.beta}|{_a.gamma}|"
    f"{_a.lr}|{_a.decay}|{_a.ccl_w}|{_a.ccl_neg}|{_a.cap_on}|{_a.cap_start}|"
    f"{_a.cap_every}|{_a.cap_probe_users}|{_a.cap_metric}|{_a.cap_tol}|"
    f"{_a.cap_grid_gamma}|{_a.cap_grid_eta}|{_a.cap_grid_lam}|{_a.cap_grid_side}"
    .encode()).hexdigest()[:8]
config = (f"{_a.dataset}_seed{_a.seed}_{_a.model}_d{_a.recdim}_l{_a.layer}"
          f"_lr{_a.lr}_dec{_a.decay}_a{_a.alpha}_b{_a.beta}_g{_a.gamma}_{_tag}")
log_path = f'logs/{config}.txt'
emb_path = f'embs/{config}.pkl'
if os.path.exists(emb_path):
    print('Exists.')
    exit(0)

Recmodel = register.MODELS[world.model_name](world.config, dataset).to(world.device)

_g = getattr(Recmodel, 'Graph', None)
if _g is not None:
    _nnz = _g._nnz() if not isinstance(_g, list) else sum(x._nnz() for x in _g)
    _exp = 2 * int(dataset.trainDataSize)
    print(f"[GraphCheck] nnz={_nnz} expected=2*trainDataSize={_exp} "
          f"n_users={dataset.n_users} m_items={dataset.m_items}", flush=True)
    if _nnz != _exp:
        print("[GraphCheck] WARNING: cached adjacency does not match this train split; "
              f"delete data/{world.dataset}/s_pre_adj_mat_{_a.alpha}_{_a.beta}.npz", flush=True)

_src = inspect.getsourcefile(type(Recmodel)) or inspect.getfile(type(Recmodel))
_md5 = hashlib.md5(open(_src, 'rb').read()).hexdigest()[:12]
print(f"[impl] class={type(Recmodel).__name__} "
      f"version={getattr(Recmodel, 'IMPL_VERSION', 'N/A')} md5={_md5}", flush=True)

if world.model_name == 'adapool':
    _mn = Recmodel.ccl_w >= 0
    print(f"[Objective] {'MN-BPR K=' + str(Recmodel.ccl_neg) if _mn else 'BPR (1 negative)'}", flush=True)
    if world.config['selftest'] and hasattr(Recmodel, 'selftest'):
        if not Recmodel.selftest():
            print('[impl] WARNING: nesting self-test failed')
    if hasattr(Recmodel, 'disable_calibration'):
        Recmodel.disable_calibration()

cap_on = (world.model_name == 'adapool' and bool(world.config['cap_on'])
          and hasattr(Recmodel, 'set_calibration'))
cap_grids = cap_calib.default_grids(
    world.config['cap_grid_gamma'], world.config['cap_grid_eta'],
    world.config['cap_grid_lam'], world.config['cap_grid_side'])
cap_state = {'gamma': float(world.config['gamma']), 'eta': 0.0,
             'lam': 0.0, 'side': 0.0, 'applied': False}
if cap_on:
    print(f"[Calib] armed: start={world.config['cap_start']} "
          f"every={world.config['cap_every']} probe_users={world.config['cap_probe_users']} "
          f"metric={world.config['cap_metric']} tol={world.config['cap_tol']} "
          f"gamma_grid={cap_grids[0]} eta_grid={cap_grids[1]}", flush=True)

bpr = utils.BPRLoss(Recmodel, world.config)
weight_file = utils.getFileName()
print(f"load and save to {weight_file}")
if world.LOAD:
    try:
        Recmodel.load_state_dict(torch.load(weight_file, map_location=torch.device('cpu')))
        cprint(f"loaded model weights from {weight_file}")
    except FileNotFoundError:
        print(f"{weight_file} not exists, start from beginning")


def run_calibration(epoch):
    """Re-select the static pooling head on validation over cached layers."""
    was_training = Recmodel.training
    Recmodel.eval()
    try:
        layers = cap_calib.layer_stack(Recmodel)
        res = cap_calib.coordinate_search(
            Recmodel, dataset, layers, cap_grids[0], cap_grids[1],
            n_probe_users=world.config['cap_probe_users'],
            metric=world.config['cap_metric'],
            tol=world.config['cap_tol'],
            ndcg_slack=world.config['cap_ndcg_slack'],
            base_gamma=cap_state['gamma'], base_eta=cap_state['eta'],
            base_lam=cap_state['lam'], base_side=cap_state['side'],
            lam_grid=cap_grids[2], side_grid=cap_grids[3],
            verbose=bool(world.config['cap_verbose']))
        if res['applied']:
            Recmodel.set_calibration(res['gamma'], res['eta'], res['lam'], res['side'])
            cap_state.update({'gamma': res['gamma'], 'eta': res['eta'],
                              'lam': res['lam'], 'side': res['side'], 'applied': True})
        else:
            cap_state.update({'gamma': float(world.config['gamma']),
                              'eta': 0.0, 'lam': 0.0, 'side': 0.0, 'applied': False})
        msg = (f"[Calib] ep{epoch} gamma={cap_state['gamma']:.3f} "
               f"eta={cap_state['eta']:+.3f} lam={cap_state['lam']:+.3f} "
               f"side={cap_state['side']:+.3f} applied={int(cap_state['applied'])} "
               f"val recall@20 {res['base_recall']:.5f}->{res['val_recall']:.5f} "
               f"ndcg@20 {res['base_ndcg']:.5f}->{res['val_ndcg']:.5f} "
               f"gain={res['gain']:+.5f} on {res['n_users']} val users")
        print(msg, flush=True)
        with open(log_path, 'a') as f:
            f.write(msg + '\n')
        if world.config['cap_save']:
            os.makedirs(world.PATH, exist_ok=True)
            torch.save({'epoch': epoch, 'model': Recmodel.state_dict(), 'cap': cap_state},
                       join(world.PATH, f'{config}_ep{epoch}.pth'))
    finally:
        if was_training:
            Recmodel.train()


best_valid, best_test_ndcg, patience = -1, -1, 0
for epoch in range(world.TRAIN_epochs):
    if hasattr(Recmodel, 'set_epoch'):
        Recmodel.set_epoch(epoch)
    info = Procedure.BPR_train_original(dataset, Recmodel, bpr, epoch, neg_k=1, w=None)
    print(f'EPOCH[{epoch+1}/{world.TRAIN_epochs}] {info}')

    if (epoch + 1) % 5 == 0:
        if (cap_on and (epoch + 1) >= world.config['cap_start']
                and (epoch + 1) % world.config['cap_every'] == 0):
            run_calibration(epoch + 1)

        cprint("[VALIDATION]")
        valid_results = Procedure.Valid(dataset, Recmodel, epoch, None, world.config['multicore'])
        valid_log = [valid_results['ndcg'][0], valid_results['ndcg'][1],
                     valid_results['recall'][0], valid_results['recall'][1],
                     valid_results['precision'][0], valid_results['precision'][1]]
        cprint("[TEST]")
        test_results = Procedure.Test(dataset, Recmodel, epoch, None, world.config['multicore'])
        test_log = [test_results['ndcg'][0], test_results['ndcg'][1],
                    test_results['recall'][0], test_results['recall'][1],
                    test_results['precision'][0], test_results['precision'][1]]
        with open(log_path, 'a') as f:
            f.write(f'Epoch[{epoch + 1}] valid ' + ' '.join(map(str, valid_log)) + '\n')
            f.write(f'Epoch[{epoch + 1}] test ' + ' '.join(map(str, test_log)) + '\n')

        if test_results['ndcg'][0] > best_test_ndcg:
            best_test_ndcg = test_results['ndcg'][0]
            cprint(f'BEST-TEST ndcg20={best_test_ndcg:.6f} '
                   + ' '.join(map(str, test_log)) + '\n')
            with open(log_path, 'a') as f:
                f.write(f'BEST-TEST ndcg20={best_test_ndcg:.6f} '
                   + ' '.join(map(str, test_log)) + '\n')

        if valid_results['ndcg'][0] > best_valid:
            best_valid = valid_results['ndcg'][0]
            patience = 0
            Recmodel.eval()
            with torch.no_grad():
                all_users, all_items, *_ = Recmodel.computer()
            with open(emb_path, 'wb') as f:
                pkl.dump([all_users.cpu(), all_items.cpu()], f)
        else:
            patience += 1

        if cap_on and not world.config['cap_train']:
            Recmodel.disable_calibration()

    if patience == world.config['patience']:
        print('Early Stopping')
        with open(log_path, 'a') as f:
            f.write('Early Stopping\n')
        exit(0)
