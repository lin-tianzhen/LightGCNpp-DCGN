"""Sampling, optimiser wrapper, timing and evaluation metrics."""
import os
import random
from time import time

import numpy as np
import torch
from torch import nn, optim

import world
from dataloader import BasicDataset
from model import PairWiseModel

try:
    from cppimport import imp_from_filepath
    path = os.path.join(os.path.dirname(__file__), "sources/sampling.cpp")
    sampling = imp_from_filepath(path)
    sampling.seed(world.seed)
    sample_ext = True
except Exception:
    world.cprint("Cpp extension not loaded")
    sample_ext = False


class BPRLoss:
    def __init__(self, recmodel: PairWiseModel, config: dict):
        self.model = recmodel
        self.weight_decay = config['decay']
        self.lr = config['lr']
        self.opt = optim.Adam(recmodel.parameters(), lr=self.lr)

    def stageOne(self, users, pos, neg):
        loss, reg_loss = self.model.bpr_loss(users, pos, neg)
        loss = loss + reg_loss * self.weight_decay
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return loss.cpu().item()


def UniformSample_original(dataset, neg_ratio=1):
    if sample_ext:
        return sampling.sample_negative(dataset.n_users, dataset.m_items,
                                        dataset.trainDataSize, dataset.allPos, neg_ratio)
    return UniformSample_original_python(dataset)


def UniformSample_original_python(dataset):
    users = np.random.randint(0, dataset.n_users, dataset.trainDataSize)
    allPos = dataset.allPos
    S = []
    for user in users:
        posItem = allPos[user][np.random.randint(0, len(allPos[user]))]
        while True:
            negItem = np.random.randint(0, dataset.m_items)
            if negItem not in allPos[user]:
                break
        S.append([user, posItem, negItem])
    return np.array(S)


def set_seed(seed):
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)


def getFileName():
    if world.model_name == 'mf':
        return os.path.join(world.FILE_PATH, f"mf-{world.dataset}-{world.config['latent_dim_rec']}.pth.tar")
    return os.path.join(world.FILE_PATH,
                        f"{world.model_name}-{world.dataset}-{world.config['lightGCN_n_layers']}"
                        f"-{world.config['latent_dim_rec']}.pth.tar")


def minibatch(*tensors, **kwargs):
    batch_size = kwargs.get('batch_size', world.config['bpr_batch_size'])
    if len(tensors) == 1:
        for i in range(0, len(tensors[0]), batch_size):
            yield tensors[0][i:i + batch_size]
    else:
        for i in range(0, len(tensors[0]), batch_size):
            yield tuple(x[i:i + batch_size] for x in tensors)


def shuffle(*arrays, **kwargs):
    if len(set(len(x) for x in arrays)) != 1:
        raise ValueError('All inputs to shuffle must have the same length.')
    idx = np.arange(len(arrays[0]))
    np.random.shuffle(idx)
    result = arrays[0][idx] if len(arrays) == 1 else tuple(x[idx] for x in arrays)
    return (result, idx) if kwargs.get('indices', False) else result


class timer:
    TAPE = [-1]
    NAMED_TAPE = {}

    @staticmethod
    def get():
        return timer.TAPE.pop() if len(timer.TAPE) > 1 else -1

    @staticmethod
    def dict(select_keys=None):
        keys = timer.NAMED_TAPE if select_keys is None else select_keys
        return "|" + "".join(f"{k}:{timer.NAMED_TAPE[k]:.2f}|" for k in keys)

    @staticmethod
    def zero(select_keys=None):
        keys = timer.NAMED_TAPE if select_keys is None else select_keys
        for k in keys:
            timer.NAMED_TAPE[k] = 0

    def __init__(self, tape=None, **kwargs):
        if kwargs.get('name'):
            self.named = kwargs['name']
            timer.NAMED_TAPE.setdefault(self.named, 0.)
        else:
            self.named = False
            self.tape = tape or timer.TAPE

    def __enter__(self):
        self.start = time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.named:
            timer.NAMED_TAPE[self.named] += time() - self.start
        else:
            self.tape.append(time() - self.start)


def RecallPrecision_ATk(test_data, r, k):
    right_pred = r[:, :k].sum(1)
    recall_n = np.array([len(test_data[i]) for i in range(len(test_data))])
    return {'recall': np.sum(right_pred / recall_n),
            'precision': np.sum(right_pred) / k}


def NDCGatK_r(test_data, r, k):
    pred_data = r[:, :k]
    test_matrix = np.zeros((len(pred_data), k))
    for i, items in enumerate(test_data):
        test_matrix[i, :min(k, len(items))] = 1
    discounts = 1. / np.log2(np.arange(2, k + 2))
    idcg = np.sum(test_matrix * discounts, axis=1)
    dcg = np.sum(pred_data * discounts, axis=1)
    idcg[idcg == 0.] = 1.
    ndcg = dcg / idcg
    ndcg[np.isnan(ndcg)] = 0.
    return np.sum(ndcg)


def getLabel(test_data, pred_data):
    return np.array([[float(x in test_data[i]) for x in pred_data[i]]
                     for i in range(len(test_data))], dtype='float')
