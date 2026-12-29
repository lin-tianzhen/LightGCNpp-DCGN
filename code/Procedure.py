"""Training, validation and test loops."""
import multiprocessing

import numpy as np
import torch

import world
import utils
from utils import timer


CORES = multiprocessing.cpu_count() // 2


def BPR_train_original(dataset, recommend_model, loss_class, epoch, neg_k=1, w=None):
    Recmodel = recommend_model
    Recmodel.train()
    bpr: utils.BPRLoss = loss_class

    with timer(name="Sample"):
        S = utils.UniformSample_original(dataset)
    users = torch.Tensor(S[:, 0]).long().to(world.device)
    posItems = torch.Tensor(S[:, 1]).long().to(world.device)
    negItems = torch.Tensor(S[:, 2]).long().to(world.device)
    users, posItems, negItems = utils.shuffle(users, posItems, negItems)

    total_batch = len(users) // world.config['bpr_batch_size'] + 1
    aver_loss = 0.
    for batch_i, (bu, bp, bn) in enumerate(utils.minibatch(
            users, posItems, negItems, batch_size=world.config['bpr_batch_size'])):
        cri = bpr.stageOne(bu, bp, bn)
        aver_loss += cri
        if world.tensorboard:
            w.add_scalar('BPRLoss/BPR', cri,
                         epoch * int(len(users) / world.config['bpr_batch_size']) + batch_i)
    aver_loss /= total_batch
    time_info = timer.dict()
    timer.zero()
    st = getattr(Recmodel, 'ccl_stat', None)
    if st is not None and getattr(Recmodel, 'ccl_w', -1.0) >= 0:
        return (f"loss{aver_loss:.3f}-|ccl pos={st[0]:.3f} act-neg={st[1]:.3f} "
                f"hub={st[2]:.3f}|-{time_info}")
    return f"loss{aver_loss:.3f}-{time_info}"


def test_one_batch(X):
    sorted_items, groundTrue = X[0].numpy(), X[1]
    r = utils.getLabel(groundTrue, sorted_items)
    pre, recall, ndcg = [], [], []
    for k in world.topks:
        ret = utils.RecallPrecision_ATk(groundTrue, r, k)
        pre.append(ret['precision'])
        recall.append(ret['recall'])
        ndcg.append(utils.NDCGatK_r(groundTrue, r, k))
    return {'precision': np.array(pre), 'recall': np.array(recall), 'ndcg': np.array(ndcg)}


def _evaluate(dataset, Recmodel, which, w, multicore):
    u_batch_size = world.config['test_u_batch_size']
    Recmodel.eval()
    gt_dict = dataset.validDict if which == 'valid' else dataset.testDict
    if multicore == 1:
        pool = multiprocessing.Pool(CORES)
    results = {'precision': np.zeros(len(world.topks)),
               'recall': np.zeros(len(world.topks)),
               'ndcg': np.zeros(len(world.topks))}
    with torch.no_grad():
        users = list(gt_dict.keys())
        assert u_batch_size <= len(users) / 10, \
            f"test_u_batch_size too big; try {len(users) // 10}"
        rating_list, groundTrue_list = [], []
        for batch_users in utils.minibatch(users, batch_size=u_batch_size):
            rating = Recmodel.getUsersRating(
                torch.Tensor(batch_users).long().to(world.device))
            exclude_index, exclude_items = [], []
            for range_i, items in enumerate(dataset.getUserPosItems(batch_users)):
                exclude_index.extend([range_i] * len(items))
                exclude_items.extend(items)
            rating[exclude_index, exclude_items] = -(1 << 10)
            _, rating_K = torch.topk(rating, k=max(world.topks))
            rating_list.append(rating_K.cpu())
            groundTrue_list.append([gt_dict[u] for u in batch_users])
        X = zip(rating_list, groundTrue_list)
        pre_results = pool.map(test_one_batch, X) if multicore == 1 else \
            [test_one_batch(x) for x in X]
        for result in pre_results:
            results['recall'] += result['recall']
            results['precision'] += result['precision']
            results['ndcg'] += result['ndcg']
        results['recall'] /= float(len(users))
        results['precision'] /= float(len(users))
        results['ndcg'] /= float(len(users))
        if world.tensorboard:
            for key in ('Recall', 'Precision', 'NDCG'):
                w.add_scalars(f'{which.title()}/{key}@{world.topks}',
                              {str(world.topks[i]): results[key.lower()][i]
                               for i in range(len(world.topks))}, epoch)
        if multicore == 1:
            pool.close()
    print(results)
    return results


def Valid(dataset, Recmodel, epoch, w=None, multicore=0):
    return _evaluate(dataset, Recmodel, 'valid', w, multicore)


def Test(dataset, Recmodel, epoch, w=None, multicore=0):
    return _evaluate(dataset, Recmodel, 'test', w, multicore)
