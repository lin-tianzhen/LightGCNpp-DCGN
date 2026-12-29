'''
Created on Mar 1, 2020
Pytorch Implementation of LightGCN in
Xiangnan He et al. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation
@author: Jianbai Ye (gusye@mail.ustc.edu.cn)

Design training and test process
'''
import world
import numpy as np
import torch
from torch import nn
import utils
import dataloader
from pprint import pprint
from utils import timer
from time import time
from tqdm import tqdm
import model
import multiprocessing
from sklearn.metrics import roc_auc_score


CORES = multiprocessing.cpu_count() // 2


def BPR_train_original(dataset, recommend_model, loss_class, epoch, neg_k=1, w=None):
    Recmodel = recommend_model
    Recmodel.train()
    bpr: utils.BPRLoss = loss_class
    
    with timer(name="Sample"):
        S = utils.UniformSample_original(dataset)
    users = torch.Tensor(S[:, 0]).long()
    posItems = torch.Tensor(S[:, 1]).long()
    negItems = torch.Tensor(S[:, 2]).long()

    users = users.to(world.device)
    posItems = posItems.to(world.device)
    negItems = negItems.to(world.device)
    users, posItems, negItems = utils.shuffle(users, posItems, negItems)
    total_batch = len(users) // world.config['bpr_batch_size'] + 1
    aver_loss = 0.
    for (batch_i,
         (batch_users,
          batch_pos,
          batch_neg)) in enumerate(utils.minibatch(users,
                                                   posItems,
                                                   negItems,
                                                   batch_size=world.config['bpr_batch_size'])):
        cri = bpr.stageOne(batch_users, batch_pos, batch_neg)
        aver_loss += cri
        if world.tensorboard:
            w.add_scalar(f'BPRLoss/BPR', cri, epoch * int(len(users) / world.config['bpr_batch_size']) + batch_i)
    aver_loss = aver_loss / total_batch
    time_info = timer.dict()
    timer.zero()
    st = getattr(Recmodel, 'ccl_stat', None)
    if st is not None and getattr(Recmodel, 'ccl_w', -1.0) >= 0:
        return (f"loss{aver_loss:.3f}-|ccl pos={st[0]:.3f} act-neg={st[1]:.3f} "
                f"hub={st[2]:.3f}|-{time_info}")
    return f"loss{aver_loss:.3f}-{time_info}"


_NEG_SETS = None


def _masked_negatives(rng, dataset, users):
    """One uniform negative per edge, rejected if it is a train item of the
    user -- the same rule as UniformSample_original_python, vectorised."""
    global _NEG_SETS
    if _NEG_SETS is None:
        _NEG_SETS = [set(np.asarray(p).tolist()) for p in dataset.allPos]
    neg = rng.randint(0, dataset.m_items, size=len(users))
    sets = [_NEG_SETS[int(u)] for u in users]
    bad = np.fromiter((int(j in s) for j, s in zip(neg, sets)), dtype=bool,
                      count=len(users))
    while bad.any():
        idx = np.nonzero(bad)[0]
        neg[idx] = rng.randint(0, dataset.m_items, size=len(idx))
        for k in idx:
            bad[k] = int(neg[k]) in sets[k]
    return neg


def BPR_train_masked(dataset, recommend_model, loss_class, epoch, mask_rate):
    """v10 masked-edge BPR.

    Each round removes a random `mask_rate` share of the training edges from
    the propagation graph and uses EXACTLY those edges as the BPR positives.
    A positive is therefore ranked under the test condition: its own edge is
    missing from the graph.  ceil(1/mask_rate) rounds per epoch keep the
    number of triples per epoch equal to the baseline's.  Keep mask_rate
    small (0.05): it approximates leave-one-edge-out; a large rate also thins
    the rest of the graph, which the evaluation graph never is.  The full
    graph is restored for evaluation.
    """
    import math
    Recmodel = recommend_model
    Recmodel.train()
    bpr: utils.BPRLoss = loss_class
    users_all, pos_all = Recmodel.mask_edges()
    n = len(users_all)
    m = max(1, int(round(mask_rate * n)))
    rounds = int(math.ceil(1.0 / mask_rate))
    # private RNG: the global numpy RNG (baseline sampler) is never touched
    rng = np.random.RandomState((int(world.seed) * 1000003 + int(epoch)) % (2 ** 31 - 1))
    all_loss, all_batch = 0.0, 0
    try:
        for r in range(rounds):
            with timer(name="Sample"):
                sel = rng.choice(n, size=m, replace=False)
                users_np = users_all[sel]
                pos_np = pos_all[sel]
                neg_np = _masked_negatives(rng, dataset, users_np)
            Recmodel.set_masked_graph(users_np, pos_np)
            perm = rng.permutation(m)
            users_np, pos_np, neg_np = users_np[perm], pos_np[perm], neg_np[perm]
            users = torch.from_numpy(users_np).long().to(world.device)
            posItems = torch.from_numpy(pos_np).long().to(world.device)
            negItems = torch.from_numpy(neg_np).long().to(world.device)
            for (batch_users, batch_pos, batch_neg) in utils.minibatch(
                    users, posItems, negItems, batch_size=world.config['bpr_batch_size']):
                cri = bpr.stageOne(batch_users, batch_pos, batch_neg)
                all_loss += cri
                all_batch += 1
    finally:
        Recmodel.restore_graph()
    aver_loss = all_loss / max(1, all_batch)
    time_info = timer.dict()
    timer.zero()
    return f"loss{aver_loss:.3f}-{time_info}|mask x{rounds}"
    
    
def ultra_train(dataset, recommend_model, optimizer, epoch, neg_num, batch_size, w=None):
    """One epoch of UltraGCN training (weighted-BCE + item-item constraint).

    Samples positive edges uniformly (one full pass over the train edges per
    epoch), then `neg_num` popularity-weighted negatives per positive edge.
    """
    Recmodel = recommend_model
    Recmodel.train()
    total = int(dataset.trainDataSize)
    users_np = dataset.trainUser
    items_np = dataset.trainItem

    with timer(name="Sample"):
        idx = np.arange(total)
        np.random.shuffle(idx)

    aver_loss = aver_lo = aver_lc = aver_li = aver_reg = 0.0
    n_batch = 0
    for s in range(0, total, batch_size):
        e = min(s + batch_size, total)
        bidx = idx[s:e]
        users = torch.from_numpy(users_np[bidx]).long().to(world.device)
        pos = torch.from_numpy(items_np[bidx]).long().to(world.device)
        neg = Recmodel.sample_neg(len(bidx), neg_num)          # [B, R]
        loss, parts = Recmodel.ultra_loss(users, pos, neg)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        aver_loss += loss.item()
        aver_lo += parts['lo']
        aver_lc += parts['lc']
        aver_li += parts['li']
        aver_reg += parts['reg']
        n_batch += 1

    time_info = timer.dict()
    timer.zero()
    return (f"loss{aver_loss / n_batch:.4f}-"
            f"Pos{aver_lo / n_batch:.4f}-Neg{aver_lc / n_batch:.4f}-"
            f"II{aver_li / n_batch:.4f}-L2{aver_reg / n_batch:.4f}-{time_info}")


def test_one_batch(X):
    sorted_items = X[0].numpy()
    groundTrue = X[1]
    r = utils.getLabel(groundTrue, sorted_items)
    pre, recall, ndcg = [], [], []
    for k in world.topks:
        ret = utils.RecallPrecision_ATk(groundTrue, r, k)
        pre.append(ret['precision'])
        recall.append(ret['recall'])
        ndcg.append(utils.NDCGatK_r(groundTrue,r,k))
    return {'recall':np.array(recall), 
            'precision':np.array(pre), 
            'ndcg':np.array(ndcg)}
        
            
def Test(dataset, Recmodel, epoch, w=None, multicore=0):
    u_batch_size = world.config['test_u_batch_size']
    dataset: utils.BasicDataset
    testDict: dict = dataset.testDict
    Recmodel: model.LightGCN
    # eval mode with no dropout
    Recmodel = Recmodel.eval()
    max_K = max(world.topks)
    
    if multicore == 1:
        pool = multiprocessing.Pool(CORES)
    results = {'precision': np.zeros(len(world.topks)),
               'recall': np.zeros(len(world.topks)),
               'ndcg': np.zeros(len(world.topks))}
    
    with torch.no_grad():
        users = list(testDict.keys())
        try:
            assert u_batch_size <= len(users) / 10
        except AssertionError:
            print(f"test_u_batch_size is too big for this dataset, try a small one {len(users) // 10}")
            
        users_list = []
        rating_list = []
        groundTrue_list = []

        total_batch = len(users) // u_batch_size + 1
        for batch_users in utils.minibatch(users, batch_size=u_batch_size):
            allPos = dataset.getUserPosItems(batch_users)
            groundTrue = [testDict[u] for u in batch_users]
            batch_users_gpu = torch.Tensor(batch_users).long()
            batch_users_gpu = batch_users_gpu.to(world.device)

            rating = Recmodel.getUsersRating(batch_users_gpu)

            exclude_index = []
            exclude_items = []
            for range_i, items in enumerate(allPos):
                exclude_index.extend([range_i] * len(items))
                exclude_items.extend(items)
            rating[exclude_index, exclude_items] = -(1<<10)
            _, rating_K = torch.topk(rating, k=max_K)
            rating = rating.cpu().numpy()

            del rating
            users_list.append(batch_users)
            rating_list.append(rating_K.cpu())
            groundTrue_list.append(groundTrue)

        assert total_batch == len(users_list)
        X = zip(rating_list, groundTrue_list)
        
        if multicore == 1:
            pre_results = pool.map(test_one_batch, X)
        else:
            pre_results = []
            for x in X:
                pre_results.append(test_one_batch(x))
        
        scale = float(u_batch_size/len(users))
        for result in pre_results:
            results['recall'] += result['recall']
            results['precision'] += result['precision']
            results['ndcg'] += result['ndcg']
        results['recall'] /= float(len(users))
        results['precision'] /= float(len(users))
        results['ndcg'] /= float(len(users))
        # results['auc'] = np.mean(auc_record)
        if world.tensorboard:
            w.add_scalars(f'Test/Recall@{world.topks}',
                          {str(world.topks[i]): results['recall'][i] for i in range(len(world.topks))}, epoch)
            w.add_scalars(f'Test/Precision@{world.topks}',
                          {str(world.topks[i]): results['precision'][i] for i in range(len(world.topks))}, epoch)
            w.add_scalars(f'Test/NDCG@{world.topks}',
                          {str(world.topks[i]): results['ndcg'][i] for i in range(len(world.topks))}, epoch)
        if multicore == 1:
            pool.close()
        print(results)
        return results

def Valid(dataset, Recmodel, epoch, w=None, multicore=0):
    u_batch_size = world.config['test_u_batch_size']
    dataset: utils.BasicDataset
    validDict: dict = dataset.validDict
    Recmodel: model.LightGCN
    # eval mode with no dropout
    Recmodel = Recmodel.eval()
    max_K = max(world.topks)
    
    if multicore == 1:
        pool = multiprocessing.Pool(CORES)
    results = {'precision': np.zeros(len(world.topks)),
               'recall': np.zeros(len(world.topks)),
               'ndcg': np.zeros(len(world.topks))}
    
    with torch.no_grad():
        users = list(validDict.keys())
        try:
            assert u_batch_size <= len(users) / 10
        except AssertionError:
            print(f"test_u_batch_size is too big for this dataset, try a small one {len(users) // 10}")
            
        users_list = []
        rating_list = []
        groundTrue_list = []

        total_batch = len(users) // u_batch_size + 1
        for batch_users in utils.minibatch(users, batch_size=u_batch_size):
            allPos = dataset.getUserPosItems(batch_users)
            groundTrue = [validDict[u] for u in batch_users]
            batch_users_gpu = torch.Tensor(batch_users).long()
            batch_users_gpu = batch_users_gpu.to(world.device)

            rating = Recmodel.getUsersRating(batch_users_gpu)

            exclude_index = []
            exclude_items = []
            for range_i, items in enumerate(allPos):
                exclude_index.extend([range_i] * len(items))
                exclude_items.extend(items)
            rating[exclude_index, exclude_items] = -(1<<10)
            _, rating_K = torch.topk(rating, k=max_K)
            rating = rating.cpu().numpy()

            del rating
            users_list.append(batch_users)
            rating_list.append(rating_K.cpu())
            groundTrue_list.append(groundTrue)

        assert total_batch == len(users_list)
        X = zip(rating_list, groundTrue_list)
        
        if multicore == 1:
            pre_results = pool.map(test_one_batch, X)
        else:
            pre_results = []
            for x in X:
                pre_results.append(test_one_batch(x))
        
        scale = float(u_batch_size/len(users))
        for result in pre_results:
            results['recall'] += result['recall']
            results['precision'] += result['precision']
            results['ndcg'] += result['ndcg']
        results['recall'] /= float(len(users))
        results['precision'] /= float(len(users))
        results['ndcg'] /= float(len(users))
        # results['auc'] = np.mean(auc_record)
        if world.tensorboard:
            w.add_scalars(f'Valid/Recall@{world.topks}',
                          {str(world.topks[i]): results['recall'][i] for i in range(len(world.topks))}, epoch)
            w.add_scalars(f'Valid/Precision@{world.topks}',
                          {str(world.topks[i]): results['precision'][i] for i in range(len(world.topks))}, epoch)
            w.add_scalars(f'Valid/NDCG@{world.topks}',
                          {str(world.topks[i]): results['ndcg'][i] for i in range(len(world.topks))}, epoch)
        if multicore == 1:
            pool.close()
        print(results)
        return results

    
def getUsersRating(users, all_users, all_items):
    users_emb = all_users[users.long()]
    items_emb = all_items
    rating = nn.Sigmoid()(torch.matmul(users_emb, items_emb.t()))
    return rating   
    
def Test_Offline(dataset, all_users, all_items, w=None, multicore=0):
    u_batch_size = world.config['test_u_batch_size']
    dataset: utils.BasicDataset
    testDict: dict = dataset.testDict

    max_K = max(world.topks)
    
    if multicore == 1:
        pool = multiprocessing.Pool(CORES)
    results = {'precision': np.zeros(len(world.topks)),
               'recall': np.zeros(len(world.topks)),
               'ndcg': np.zeros(len(world.topks))}
    
    with torch.no_grad():
        users = list(testDict.keys())
        try:
            assert u_batch_size <= len(users) / 10
        except AssertionError:
            print(f"test_u_batch_size is too big for this dataset, try a small one {len(users) // 10}")
            
        users_list = []
        rating_list = []
        groundTrue_list = []

        total_batch = len(users) // u_batch_size + 1
        for batch_users in utils.minibatch(users, batch_size=u_batch_size):
            allPos = dataset.getUserPosItems(batch_users)
            groundTrue = [testDict[u] for u in batch_users]
            batch_users_gpu = torch.Tensor(batch_users).long()
            batch_users_gpu = batch_users_gpu.to(world.device)

            rating = getUsersRating(batch_users_gpu, all_users, all_items)

            exclude_index = []
            exclude_items = []
            for range_i, items in enumerate(allPos):
                exclude_index.extend([range_i] * len(items))
                exclude_items.extend(items)
            rating[exclude_index, exclude_items] = -(1<<10)
            _, rating_K = torch.topk(rating, k=max_K)
            rating = rating.cpu().numpy()

            del rating
            users_list.append(batch_users)
            rating_list.append(rating_K.cpu())
            groundTrue_list.append(groundTrue)

        assert total_batch == len(users_list)
        X = zip(rating_list, groundTrue_list)
        
        if multicore == 1:
            pre_results = pool.map(test_one_batch, X)
        else:
            pre_results = []
            for x in X:
                pre_results.append(test_one_batch(x))
        
        scale = float(u_batch_size/len(users))
        for result in pre_results:
            results['recall'] += result['recall']
            results['precision'] += result['precision']
            results['ndcg'] += result['ndcg']
        results['recall'] /= float(len(users))
        results['precision'] /= float(len(users))
        results['ndcg'] /= float(len(users))
        
        if multicore == 1:
            pool.close()
        
        return results