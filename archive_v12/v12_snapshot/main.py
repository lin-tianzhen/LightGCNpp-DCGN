import os
import copy
import inspect
import hashlib
import world
import utils
from world import cprint
import torch
import numpy as np
import pickle as pkl
from tensorboardX import SummaryWriter
import time
import Procedure
import cap_calib
from os.path import join
# ==============================
utils.set_seed(world.seed)
print(">>SEED:", world.seed)
# ==============================
import register
from register import dataset




if not os.path.exists('logs'):
    os.mkdir('logs')
    
if not os.path.exists('embs'):
    os.mkdir('embs')

# Short fingerprint of the v7 grids (raw grid strings exceed the 255-byte
# filesystem name limit and broke log/checkpoint writes at ep5).
_v7_tag = hashlib.md5(
    (str(world.args.cap_grid_lam) + '|' +
     str(world.args.cap_grid_side)).encode()).hexdigest()[:8]

config = f'{world.args.dataset}_seed{world.args.seed}_{world.args.model}_dim{world.args.recdim}_lr{world.args.lr}_dec{world.args.decay}_alpha{world.args.alpha}_beta{world.args.beta}_gamma{world.args.gamma}'

if world.args.model == 'lgn':
    config += f'_nl{world.args.layer}'
if world.args.model == 'adapool':
    # v3: encode every knob that changes the trajectory, so a sweep never
    # collides with an existing emb_path (which would silently exit(0)).
    config += (f'_z{world.args.gate_z_scale}_glr{world.args.gate_lr_mult}'
               f'_anchor{world.args.lam_anchor}_eta{world.args.eta_scale}'
               f'_dana{world.args.dana}_w{world.args.warmup}_a{world.args.anneal}'
               f'_dec{world.args.lam_decorr}_rho{world.args.rho0}'
               f'_no{world.args.norm_out}_nl{world.args.layer}'
               f'_v4_d{world.args.d_max}_pm{world.args.proj_mean}'
               f'_rho{int(world.args.use_rho)}'
               f'_v5_g{world.args.gain_max}_sp{int(world.args.side_proj)}'
               f'_fk{world.args.focus_k}_lo{int(world.args.gate_low_only)}'
               f'_gs{int(world.args.gate_safe)}_gp{world.args.gate_patience}'
               f'_v6_cap{int(world.args.cap_on)}_s{world.args.cap_start}'
               f'_e{world.args.cap_every}_m{world.args.cap_metric}'
               f'_u{world.args.cap_probe_users}_ct{int(world.args.cap_train)}'
               f'_v7_{_v7_tag}')
if world.args.model == 'adapool' and world.args.au_gamma >= 0:
    # The objective changes the trajectory: never share a log/emb file with
    # a BPR run (an existing emb_path makes main exit silently).
    config += f'_au{world.args.au_gamma}'
if world.args.model == 'adapool' and world.args.mask_rate > 0:
    config += f'_mask{world.args.mask_rate}'
if world.args.model == 'adapool' and world.args.ccl_w >= 0:
    # Different objective: never share a log/emb file with a BPR run.
    # Short 6-digit hash keeps the filename under the 255-byte filesystem limit
    # (the v7 config name alone is 244 bytes).
    import hashlib
    _ch = hashlib.md5((f'{world.args.ccl_mode}|{world.args.ccl_w}|'
                       f'{world.args.ccl_neg}|{world.args.ccl_margin}').encode()).hexdigest()[:6]
    config += f'_c{_ch}'
if world.args.model == 'adapoolsd':
    config += (f'_sdau{world.args.sd_au_gamma}_sdn{world.args.sd_n_samples}'
               f'_sdns{world.args.sd_norm_score}_sdnl{world.args.sd_norm_layers}'
               f'_sdrho{world.args.sd_use_rho}_nl{world.args.layer}')
if world.args.model == 'ultra':
    config += (f'_ul{world.args.ultra_lam}_ug{world.args.ultra_gamma}'
               f'_unw{world.args.ultra_neg_weight}'
               f'_un{world.args.ultra_neg}_uK{world.args.ultra_K}'
               f'_ub{world.args.ultra_batch}_ulr{world.args.ultra_lr}')
if world.args.model == 'ca':
    # CA-LightGCN++: keep every knob that changes the trajectory in the file name
    config += (f'_nl{world.args.layer}_cir{world.args.cir_mode}'
               f'_eta{world.args.cir_eta}_clip{world.args.cir_clip}')

log_path = f'logs/{config}.txt'
emb_path = f'embs/{config}.pkl'

if os.path.exists(emb_path):
    print('Exists.')
    exit(0)

if world.args.decay == 1e-6 or world.args.decay == 1e-8:
    exit(0)
    
# K=4 sweep is allowed for the AdaPool experiments (was hard-coded to exit)
if world.args.layer == 4 and world.args.model != 'adapool':
    exit(0)
    
Recmodel = register.MODELS[world.model_name](world.config, dataset)
Recmodel = Recmodel.to(world.device)

# --- adjacency/data-split consistency: a mismatched cached npz silently
# changes the graph and can cost several points of recall@20.
try:
    _g = getattr(Recmodel, 'Graph', None)
    if _g is not None:
        _nnz = _g._nnz() if not isinstance(_g, list) else sum(x._nnz() for x in _g)
        _exp = 2 * int(dataset.trainDataSize)
        print(f"[GraphCheck] nnz={_nnz} expected=2*trainDataSize={_exp} "
              f"n_users={dataset.n_users} m_items={dataset.m_items}", flush=True)
        if _nnz != _exp:
            print(f"[GraphCheck] WARNING: cached s_pre_adj_mat does NOT match "
                  f"this train split. Delete data/{world.dataset}/"
                  f"s_pre_adj_mat_{world.args.alpha}_{world.args.beta}.npz "
                  f"and let dataloader.py regenerate it.", flush=True)
except Exception as _e:
    print(f"[GraphCheck] skipped ({_e})", flush=True)

# --- implementation fingerprint: proves which model.py is actually running ---
try:
    _src = inspect.getsourcefile(type(Recmodel)) or inspect.getfile(type(Recmodel))
    _md5 = hashlib.md5(open(_src, 'rb').read()).hexdigest()[:12]
except Exception:
    _src, _md5 = 'unknown', 'unknown'
print(f"[impl] class={type(Recmodel).__name__} "
      f"version={getattr(Recmodel, 'IMPL_VERSION', 'pre-v3.1 / UNKNOWN')} "
      f"file={_src} md5={_md5}", flush=True)
if world.args.model == 'adapool':
    _g = float(world.config.get('au_gamma', -1.0))
    _on = _g >= 0
    _msg = ('ON: alignment+uniformity on normalised final embeddings, no L2 term'
            if _on else 'off -> BPR, exact v7 path')
    print(f"[AU] gamma={_g} ({_msg})", flush=True)
if world.args.model == 'adapool':
    _m = float(world.config.get('mask_rate', 0.0))
    _mm = ('ON: positives = masked edges, edge absent from the graph while scored'
           if _m > 0 else 'off -> full graph for every positive, exact v7 path')
    print(f"[Mask] rate={_m} ({_mm})", flush=True)
if world.args.model == 'adapool':
    _w = float(world.config.get('ccl_w', -1.0))
    if _w >= 0 and float(world.config.get('au_gamma', -1.0)) >= 0:
        raise SystemExit('[CCL] --ccl_w and --au_gamma are both on; use one objective')
    _mode = world.config.get('ccl_mode', 'center')
    if _mode == 'center':
        _cm = ('ON: hub-free CCL on mean-centred final embeddings: '
               '(1-cos(u,p)) + w*mean_j relu(cos(u,n_j)-m), '
               f"negatives/pos={world.config['ccl_neg']}, margin={world.config['ccl_margin']}")
    elif _mode == 'mnbpr':
        _cm = (f"ON: {world.config['ccl_neg']}-negative BPR on inner products (w,m ignored)")
    else:
        _cm = ('ON: BPR(final) + w*CCL(E0), '
               f"negatives/pos={world.config['ccl_neg']}, margin={world.config['ccl_margin']}")
    print(f"[CCL] mode={_mode} w={_w} ({_cm if _w >= 0 else 'off -> BPR, exact v7 path'})", flush=True)
if world.args.model in ('adapool', 'adapoolsd') and world.config.get('selftest', 0):
    if hasattr(Recmodel, 'selftest'):
        if not Recmodel.selftest():
            print('[impl] WARNING: gain=0 pooling does NOT reproduce the ++ baseline')
    else:
        print('[impl] WARNING: no selftest() -> model.py is NOT the v3.1 implementation')

# --- v6: validation-guided degree-conditional pooling calibration ---------
cap_on = (world.args.model == 'adapool'
          and world.config.get('cap_on', 0)
          and hasattr(Recmodel, 'set_calibration'))
cap_gamma_grid, cap_eta_grid, cap_lam_grid, cap_side_grid = cap_calib.default_grids(
    world.config['cap_grid_gamma'], world.config['cap_grid_eta'],
    world.config['cap_grid_lam'], world.config['cap_grid_side'])
cap_state = {'gamma': float(world.config['gamma']), 'eta': 0.0,
             'lam': 0.0, 'side': 0.0, 'applied': False}
if cap_on:
    # Keep the BPR training path structurally equal to the ++ baseline;
    # the v5 gate is the ablation counterpart, not a second active mechanism.
    Recmodel.disable_gate()
    print(f"[Calib] armed: start={world.config['cap_start']} "
          f"every={world.config['cap_every']} "
          f"probe_users={world.config['cap_probe_users']} "
          f"metric={world.config['cap_metric']} tol={world.config['cap_tol']} "
          f"gamma_grid={cap_gamma_grid} eta_grid={cap_eta_grid} "
          f"lam_grid={cap_lam_grid} side_grid={cap_side_grid} "
          f"train_through_head={world.config['cap_train']}", flush=True)

bpr = utils.BPRLoss(Recmodel, world.config)

# UltraGCN uses its own weighted-BCE objective + Adam (lr 1e-4), no BPRLoss.
ultra_opt = None
if world.args.model == 'ultra':
    ultra_opt = torch.optim.Adam(Recmodel.parameters(),
                                 lr=world.config['ultra_lr'])

weight_file = utils.getFileName()
print(f"load and save to {weight_file}")
if world.LOAD:
    try:
        Recmodel.load_state_dict(torch.load(weight_file, map_location=torch.device('cpu')))
        world.cprint(f"loaded model weights from {weight_file}")
    except FileNotFoundError:
        print(f"{weight_file} not exists, start from beginning")
Neg_k = 1

# init tensorboard
if world.tensorboard:
    w : SummaryWriter = SummaryWriter(join(world.BOARD_PATH, time.strftime("%m-%d-%Hh%Mm%Ss-") + "-" + world.comment))
else:
    w = None
    world.cprint("not enable tensorflowboard")

try:
    best_valid = -1
    best_test_ndcg = -1
    best_test_log = None
    patience = 0
    # --- v5 validation-driven gate safety switch -------------------------
    gate_armed = (world.args.model == 'adapool'
                  and world.config.get('gate_safe', 0)
                  and not cap_on
                  and hasattr(Recmodel, 'disable_gate'))
    gate_snapshot, gate_ref, gate_bad = None, None, 0
    if gate_armed:
        print(f"[GateSafe] armed: warmup={world.config['warmup']} "
              f"patience={world.config['gate_patience']} checks "
              f"tol={world.config['gate_tol']}", flush=True)

    for epoch in range(world.TRAIN_epochs):
        start = time.time()

        if hasattr(Recmodel, 'set_epoch'):
            Recmodel.set_epoch(epoch)
        if gate_armed and gate_snapshot is None and epoch >= world.config['warmup']:
            gate_snapshot = copy.deepcopy(
                {k: v.detach().cpu().clone() for k, v in Recmodel.state_dict().items()})
            gate_ref = best_valid if best_valid >= 0 else None
            print(f"[GateSafe] baseline snapshot at epoch {epoch+1}, "
                  f"ref valid ndcg@20={gate_ref}", flush=True)
        if (world.args.model == 'adapool' and world.config.get('mask_rate', 0) > 0
                and hasattr(Recmodel, 'set_masked_graph')):
            output_information = Procedure.BPR_train_masked(
                dataset, Recmodel, bpr, epoch, world.config['mask_rate'])
        elif world.args.model == 'ultra':
            output_information = Procedure.ultra_train(
                dataset, Recmodel, ultra_opt, epoch,
                world.config['ultra_neg'], world.config['ultra_batch'], w=w)
        else:
            output_information = Procedure.BPR_train_original(dataset, Recmodel, bpr, epoch, neg_k=Neg_k,w=w)
        print(f'EPOCH[{epoch+1}/{world.TRAIN_epochs}] {output_information}')
        
        if (epoch + 1) % 5 == 0:
            # ---- v6: re-select the pooling operating point on validation ----
            if (cap_on and (epoch + 1) >= world.config['cap_start']
                    and (epoch + 1) % world.config['cap_every'] == 0):
                was_training = Recmodel.training
                if not world.config['cap_train']:
                    Recmodel.disable_calibration()
                Recmodel.eval()
                try:
                    _layers = cap_calib.layer_stack(Recmodel)
                    # v7: compare against the CURRENTLY APPLIED point, not
                    # the fixed backbone gamma (v6 reported spurious gains).
                    _res = cap_calib.coordinate_search(
                        Recmodel, dataset, _layers,
                        cap_gamma_grid, cap_eta_grid,
                        n_probe_users=world.config['cap_probe_users'],
                        metric=world.config['cap_metric'],
                        tol=world.config['cap_tol'],
                        ndcg_slack=world.config['cap_ndcg_slack'],
                        base_gamma=cap_state['gamma'],
                        base_eta=cap_state['eta'],
                        base_lam=cap_state['lam'],
                        base_side=cap_state['side'],
                        lam_grid=cap_lam_grid, side_grid=cap_side_grid,
                        verbose=bool(world.config['cap_verbose']))
                    if _res['applied']:
                        Recmodel.set_calibration(_res['gamma'], _res['eta'],
                                                 _res['lam'], _res['side'])
                        cap_state = {'gamma': _res['gamma'], 'eta': _res['eta'],
                                     'lam': _res['lam'], 'side': _res['side'],
                                     'applied': True}
                    elif world.config['cap_train']:
                        Recmodel.set_calibration(float(world.config['gamma']), 0.0)
                        cap_state = {'gamma': float(world.config['gamma']),
                                     'eta': 0.0, 'lam': 0.0, 'side': 0.0,
                                     'applied': False}
                    else:
                        cap_state = {'gamma': float(world.config['gamma']),
                                     'eta': 0.0, 'lam': 0.0, 'side': 0.0,
                                     'applied': False}
                    # Observability: the v6 [AdaPoolDiag] line prints the
                    # DISABLED gate's alpha, so it cannot show whether the
                    # calibrated head is degree-adaptive.  Print the real a0
                    # spread by degree quartile on every calibration event.
                    _spread = ''
                    if cap_state['applied'] or world.config['cap_train']:
                        try:
                            _a = Recmodel.calib_alpha()
                            _s = Recmodel.s_v
                            _q = torch.quantile(_s, torch.tensor(
                                [0.25, 0.5, 0.75], device=_s.device))
                            _bid = torch.bucketize(_s, _q)
                            _parts = [f"{_a[_bid == b, 0].mean():.3f}"
                                      if bool((_bid == b).any()) else "na"
                                      for b in range(4)]
                            _spread = (f" a0q=[{','.join(_parts)}] "
                                       f"a0range=[{_a[:,0].min():.3f},"
                                       f"{_a[:,0].max():.3f}]")
                        except Exception:
                            pass
                    _msg = (f"[Calib] ep{epoch+1} "
                            f"gamma={cap_state['gamma']:.3f} eta={cap_state['eta']:+.3f} "
                            f"lam={cap_state['lam']:+.3f} side={cap_state['side']:+.3f} "
                            f"applied={int(cap_state['applied'])} "
                            f"val recall@20 {_res['base_recall']:.5f}->{_res['val_recall']:.5f} "
                            f"ndcg@20 {_res['base_ndcg']:.5f}->{_res['val_ndcg']:.5f} "
                            f"gain={_res['gain']:+.5f} on {_res['n_users']} val users"
                            f"{_spread}")
                    print(_msg, flush=True)
                    with open(log_path, 'a') as f:
                        f.write(_msg + '\n')
                    if world.config['cap_save']:
                        os.makedirs(world.PATH, exist_ok=True)
                        torch.save({'epoch': epoch + 1,
                                    'model': Recmodel.state_dict(),
                                    'cap': cap_state},
                                   join(world.PATH, f'{config}_ep{epoch+1}.pth'))
                finally:
                    if was_training:
                        Recmodel.train()

            cprint("[VALIDATION]")
            valid_results = Procedure.Valid(dataset, Recmodel, epoch, w, world.config['multicore'])
            valid_log = [valid_results['ndcg'][0], valid_results['ndcg'][1], valid_results['recall'][0], valid_results['recall'][1], valid_results['precision'][0], valid_results['precision'][1]]
            
            cprint("[TEST]")
            test_results = Procedure.Test(dataset, Recmodel, epoch, w, world.config['multicore'])
            test_log = [test_results['ndcg'][0], test_results['ndcg'][1], test_results['recall'][0], test_results['recall'][1], test_results['precision'][0], test_results['precision'][1]]
            
            with open(log_path, 'a') as f:
                f.write(f'Epoch[{epoch + 1}] valid ' + ' '.join([str(x) for x in valid_log]) + '\n')
                f.write(f'Epoch[{epoch + 1}] test ' + ' '.join([str(x) for x in test_log]) + '\n')

            if test_results['ndcg'][0] > best_test_ndcg:
                best_test_ndcg = test_results['ndcg'][0]
                best_test_log = test_log
                cprint(f'BEST-TEST ndcg20={best_test_ndcg:.6f} '
                            + ' '.join([str(x) for x in best_test_log]) + '\n')

                with open(log_path, 'a') as f:
                    f.write(f'BEST-TEST ndcg20={best_test_ndcg:.6f} '
                            + ' '.join([str(x) for x in best_test_log]) + '\n')

            # If the gate hurts validation for gate_patience consecutive checks,
            # restore the converged baseline and continue on the exact ++ path.
            if (gate_armed and gate_snapshot is not None
                    and getattr(Recmodel, 'gate_enabled', True)):
                v_ndcg = valid_results['ndcg'][0]
                if gate_ref is None:
                    # warm-up shorter than the first validation check
                    gate_ref = v_ndcg
                    print(f"[GateSafe] reference valid ndcg@20={gate_ref:.5f}", flush=True)
                if v_ndcg >= gate_ref - world.config['gate_tol']:
                    gate_bad = 0
                else:
                    gate_bad += 1
                if gate_bad >= world.config['gate_patience']:
                    with torch.no_grad():
                        Recmodel.load_state_dict(gate_snapshot)
                    Recmodel.disable_gate()
                    bpr.opt.state.clear()
                    patience = 0
                    msg = (f"[GateSafe] ROLLBACK at epoch {epoch+1}: valid ndcg@20="
                           f"{v_ndcg:.5f} < ref {gate_ref:.5f} for {gate_bad} checks "
                           f"-> gate disabled, LightGCN++ path restored")
                    print(msg, flush=True)
                    with open(log_path, 'a') as f:
                        f.write(msg + '\n')
                    gate_bad = 0

            if valid_results['ndcg'][0] > best_valid:
                best_valid = valid_results['ndcg'][0]
                patience = 0
                
                Recmodel.eval()
                with torch.no_grad():
                    all_users, all_items, _all_users, _all_items = Recmodel.computer()
                all_users, all_items = all_users.cpu(), all_items.cpu()
                _all_users, _all_items = _all_users.cpu(), _all_items.cpu()

                with open(emb_path, 'wb') as f:
                    if world.args.save_layer_emb:
                        pkl.dump([all_users, all_items, _all_users, _all_items], f)
                    else:
                        pkl.dump([all_users, all_items], f)
            else:
                patience += 1

            # evaluation-only calibration: restore the exact ++ training path
            if cap_on and not world.config['cap_train']:
                Recmodel.disable_calibration()

        if patience == world.config['patience']:
            print('Early Stopping')
            
            with open(log_path, 'a') as f:
                f.write('Early Stopping\n')
                
            exit(0)
finally:
    if world.tensorboard:
        w.close()