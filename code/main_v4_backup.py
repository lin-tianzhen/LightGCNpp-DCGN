import os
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
               f'_rho{int(world.args.use_rho)}')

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

# --- implementation fingerprint: proves which model.py is actually running ---
try:
    _src = inspect.getsourcefile(type(Recmodel)) or inspect.getfile(type(Recmodel))
    _md5 = hashlib.md5(open(_src, 'rb').read()).hexdigest()[:12]
except Exception:
    _src, _md5 = 'unknown', 'unknown'
print(f"[impl] class={type(Recmodel).__name__} "
      f"version={getattr(Recmodel, 'IMPL_VERSION', 'pre-v3.1 / UNKNOWN')} "
      f"file={_src} md5={_md5}", flush=True)
if world.args.model == 'adapool' and world.config.get('selftest', 0):
    if hasattr(Recmodel, 'selftest'):
        if not Recmodel.selftest():
            print('[impl] WARNING: gain=0 pooling does NOT reproduce the ++ baseline')
    else:
        print('[impl] WARNING: no selftest() -> model.py is NOT the v3.1 implementation')

bpr = utils.BPRLoss(Recmodel, world.config)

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
    patience = 0
    
    for epoch in range(world.TRAIN_epochs):
        start = time.time()

        if hasattr(Recmodel, 'set_epoch'):
            Recmodel.set_epoch(epoch)
        output_information = Procedure.BPR_train_original(dataset, Recmodel, bpr, epoch, neg_k=Neg_k,w=w)
        print(f'EPOCH[{epoch+1}/{world.TRAIN_epochs}] {output_information}')
        
        if (epoch + 1) % 5 == 0:
            cprint("[VALIDATION]")
            valid_results = Procedure.Valid(dataset, Recmodel, epoch, w, world.config['multicore'])
            valid_log = [valid_results['ndcg'][0], valid_results['ndcg'][1], valid_results['recall'][0], valid_results['recall'][1], valid_results['precision'][0], valid_results['precision'][1]]
            
            cprint("[TEST]")
            test_results = Procedure.Test(dataset, Recmodel, epoch, w, world.config['multicore'])
            test_log = [test_results['ndcg'][0], test_results['ndcg'][1], test_results['recall'][0], test_results['recall'][1], test_results['precision'][0], test_results['precision'][1]]
            
            with open(log_path, 'a') as f:
                f.write(f'valid ' + ' '.join([str(x) for x in valid_log]) + '\n')
                f.write(f'test ' + ' '.join([str(x) for x in test_log]) + '\n')
            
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

        if patience == world.config['patience']:
            print('Early Stopping')
            
            with open(log_path, 'a') as f:
                f.write('Early Stopping\n')
                
            exit(0)
finally:
    if world.tensorboard:
        w.close()