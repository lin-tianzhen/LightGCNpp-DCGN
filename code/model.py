"""LightGCN / LightGCN++ and AdaPool-LightGCN (v12).

AdaPool-LightGCN adds two nested modules on top of the LightGCN++ backbone:
  1. Multi-negative BPR (MN-BPR): K uniform negatives per positive, keeping
     the inner-product geometry and the L2 penalty on the raw ID embeddings.
  2. Validation-guided static degree-conditional pooling: a mean-preserving
     pooling head alpha_v in simplex selected on validation over cached layers.
"""
import math
import numpy as np
import torch
from torch import nn

import world
from dataloader import BasicDataset


class BasicModel(nn.Module):
    def __init__(self):
        super(BasicModel, self).__init__()

    def getUsersRating(self, users):
        raise NotImplementedError


class PairWiseModel(BasicModel):
    def __init__(self):
        super(PairWiseModel, self).__init__()

    def bpr_loss(self, users, pos, neg):
        raise NotImplementedError


class PureMF(BasicModel):
    def __init__(self, config: dict, dataset: BasicDataset):
        super(PureMF, self).__init__()
        self.num_users = dataset.n_users
        self.num_items = dataset.m_items
        self.latent_dim = config['latent_dim_rec']
        self.f = nn.Sigmoid()
        self.embedding_user = nn.Embedding(self.num_users, self.latent_dim)
        self.embedding_item = nn.Embedding(self.num_items, self.latent_dim)
        if config['pretrain'] == 0:
            nn.init.normal_(self.embedding_user.weight, std=0.1)
            nn.init.normal_(self.embedding_item.weight, std=0.1)
        else:
            self.embedding_user.weight.data.copy_(torch.from_numpy(config['user_emb']))
            self.embedding_item.weight.data.copy_(torch.from_numpy(config['item_emb']))

    def getUsersRating(self, users):
        return self.f(torch.matmul(self.embedding_user(users.long()),
                                   self.embedding_item.weight.t()))

    def computer(self):
        return self.embedding_user.weight, self.embedding_item.weight

    def bpr_loss(self, users, pos, neg):
        u = self.embedding_user(users.long())
        p = self.embedding_item(pos.long())
        n = self.embedding_item(neg.long())
        loss = torch.mean(nn.functional.softplus((u * n).sum(1) - (u * p).sum(1)))
        reg = 0.5 * (u.norm(2).pow(2) + p.norm(2).pow(2) + n.norm(2).pow(2)) / len(users)
        return loss, reg

    def forward(self, users, items):
        return self.f((self.embedding_user(users.long()) *
                       self.embedding_item(items.long())).sum(1))


class LightGCN(BasicModel):
    """LightGCN++ backbone: row-normalised propagation, D^-alpha A D^-beta."""

    def __init__(self, config: dict, dataset: BasicDataset):
        super(LightGCN, self).__init__()
        self.config = config
        self.dataset = dataset
        self.num_users = dataset.n_users
        self.num_items = dataset.m_items
        self.latent_dim = config['latent_dim_rec']
        self.n_layers = config['lightGCN_n_layers']
        self.keep_prob = config['keep_prob']
        self.A_split = config['A_split']
        self.gamma = config['gamma']
        self.embedding_user = nn.Embedding(self.num_users, self.latent_dim)
        self.embedding_item = nn.Embedding(self.num_items, self.latent_dim)

        if config['pretrain'] == 0:
            nn.init.normal_(self.embedding_user.weight, std=0.1)
            nn.init.normal_(self.embedding_item.weight, std=0.1)
            world.cprint('use NORMAL distribution initilizer')
        else:
            self.embedding_user.weight.data.copy_(torch.from_numpy(config['user_emb']))
            self.embedding_item.weight.data.copy_(torch.from_numpy(config['item_emb']))
            print('use pretrained data')

        self.f = nn.Sigmoid()
        self.Graph = dataset.getSparseGraph()
        print(f"lgn is already to go(dropout:{config['dropout']})")

    def __dropout_x(self, x, keep_prob):
        size = x.size()
        index = x.indices().t()
        values = x.values()
        keep = (torch.rand(len(values)) + keep_prob).int().bool()
        return torch.sparse.FloatTensor(index[keep].t(), values[keep] / keep_prob, size)

    def __dropout(self, keep_prob):
        if self.A_split:
            return [self.__dropout_x(g, keep_prob) for g in self.Graph]
        return self.__dropout_x(self.Graph, keep_prob)

    def computer(self):
        E0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
        embs = [E0]
        g_droped = self._graph_for_forward()
        for _ in range(self.n_layers):
            E0 = E0 / (torch.norm(E0, dim=1) + 1e-12)[:, None]
            if self.A_split:
                E0 = torch.cat([torch.sparse.mm(g, E0) for g in g_droped], dim=0)
            else:
                E0 = torch.sparse.mm(g_droped, E0)
            embs.append(E0)
        out = self.gamma * embs[0] + (1.0 - self.gamma) * torch.mean(torch.stack(embs[1:], dim=1), dim=1)
        _layers = torch.split(torch.stack(embs, dim=1), [self.num_users, self.num_items])
        users, items = torch.split(out, [self.num_users, self.num_items])
        return users, items, _layers[0], _layers[1]

    def _graph_for_forward(self):
        if self.config['dropout'] and self.training:
            return self._LightGCN__dropout(self.keep_prob)
        return self.Graph

    def getUsersRating(self, users, all_users=None, all_items=None):
        if all_users is None or all_items is None:
            all_users, all_items, _, _ = self.computer()
        return self.f(torch.matmul(all_users[users.long()], all_items.t()))

    def getEmbedding(self, users, pos_items, neg_items):
        all_users, all_items, _, _ = self.computer()
        return (all_users[users], all_items[pos_items], all_items[neg_items],
                self.embedding_user(users), self.embedding_item(pos_items),
                self.embedding_item(neg_items))

    def bpr_loss(self, users, pos, neg):
        ue, pe, ne, u0, p0, n0 = self.getEmbedding(users.long(), pos.long(), neg.long())
        reg = 0.5 * (u0.norm(2).pow(2) + p0.norm(2).pow(2) + n0.norm(2).pow(2)) / len(users)
        loss = torch.mean(nn.functional.softplus((ue * ne).sum(1) - (ue * pe).sum(1)))
        return loss, reg

    def forward(self, users, items):
        all_users, all_items, _, _ = self.computer()
        return (all_users[users] * all_items[items]).sum(1)


class AdaPoolLightGCN(LightGCN):
    IMPL_VERSION = 'v12'

    def __init__(self, config: dict, dataset: BasicDataset):
        super(AdaPoolLightGCN, self).__init__(config, dataset)
        cfg = lambda k, v: config.get(k, v)
        self.n_nodes = self.num_users + self.num_items
        self.K = self.n_layers
        self.L = self.K + 1
        self.norm_each_layer = bool(cfg('ada_norm_each_layer', 1))
        self.diag = bool(cfg('diag', 0))

        # Multi-negative BPR
        self.ccl_w = float(cfg('ccl_w', 1.0))
        self.ccl_neg = int(cfg('ccl_neg', 64))
        self._ccl_keys = None
        self.ccl_stat = None

        # Static degree-conditional pooling head
        self.calib_on = False
        self.calib_gamma = float(config['gamma'])
        self.calib_eta = 0.0
        self.calib_lam = 0.0
        self.calib_side = 0.0
        self.calib_clip = float(cfg('cap_clip', 1.0))

        g = float(config['gamma'])
        a_base = torch.tensor([g] + [(1.0 - g) / float(self.K)] * self.K,
                              dtype=torch.float32).clamp(min=1e-4)
        a_base = a_base / a_base.sum()
        self.register_buffer('a_base', a_base)
        self.register_buffer('log_a_base', a_base.log())

        # Standardised log-degree of the training graph (fixed, stop-grad)
        R = dataset.UserItemNet
        R = R.tocsr() if hasattr(R, 'tocsr') else R
        R_bin = (R > 0).astype(np.float32).tocsr()
        d_u = np.asarray(R_bin.sum(axis=1)).ravel().astype(np.float32)
        d_i = np.asarray(R_bin.sum(axis=0)).ravel().astype(np.float32)
        ell = np.log1p(np.concatenate([d_u, d_i]))
        s = (ell - ell.mean()) / (ell.std() + 1e-8)
        self.register_buffer('s_v', torch.from_numpy(s.astype(np.float32)))
        side = torch.zeros(self.n_nodes, dtype=torch.bool)
        side[self.num_users:] = True
        self.register_buffer('item_mask', side)
        self.register_buffer('user_mask', ~side)
        self._diag_epoch = -1
        self._epoch = 0

        print(f"[AdaPool] impl={self.IMPL_VERSION} mn_bpr={int(self.ccl_w >= 0)} "
              f"K_neg={self.ccl_neg} cap_on={int(bool(cfg('cap_on', 1)))}", flush=True)

    # ---- static pooling head ------------------------------------------- #
    def set_calibration(self, gamma, eta, lam=0.0, side_delta=0.0):
        self.calib_gamma = float(gamma)
        self.calib_eta = float(eta)
        self.calib_lam = float(lam)
        self.calib_side = float(side_delta)
        self.calib_on = True

    def disable_calibration(self):
        self.calib_on = False

    def calib_alpha(self):
        """Mean-preserving (N, K+1) node-adaptive pooling weights."""
        with torch.no_grad():
            s = self.s_v
            r = torch.exp(torch.clamp(self.calib_eta * s, -self.calib_clip, self.calib_clip))
            r = r / r.mean()
            g = self.calib_gamma
            a0 = (g * r).clamp(min=1e-4, max=0.95)
            for _ in range(3):
                a0 = (a0 - a0.mean() + g).clamp(min=1e-4, max=0.95)

            lam, sd = self.calib_lam, self.calib_side
            if sd != 0.0:
                nu, ni = self.num_users, self.num_items
                du, di = sd, -sd * nu / float(ni)
                gu, gi = g + du, g + di
                for _ in range(3):
                    u = (a0[:nu] - a0[:nu].mean() + gu).clamp(min=1e-4, max=0.95)
                    i = (a0[nu:] - a0[nu:].mean() + gi).clamp(min=1e-4, max=0.95)
                    a0 = torch.cat([u, i], dim=0)

            if lam == 0.0 and sd == 0.0:
                ak = (1.0 - a0) / float(self.K)
                return torch.stack([a0] + [ak] * self.K, dim=1)

            t = torch.linspace(-1.0, 1.0, self.K, device=s.device, dtype=s.dtype)
            w = torch.softmax(lam * s.unsqueeze(1) * t.unsqueeze(0), dim=1)
            mass = (1.0 - a0).unsqueeze(1)
            ak = mass * w
            target_k = (1.0 - a0.mean()) / float(self.K)
            for _ in range(3):
                ak = (ak - ak.mean(dim=0, keepdim=True) + target_k).clamp(min=1e-4)
                ak = ak / ak.sum(dim=1, keepdim=True) * mass
            return torch.cat([a0.unsqueeze(1), ak], dim=1)

    def _propagate_layers(self, E0):
        """(N, K+1, d) layer stack, numerically identical to LightGCN.computer."""
        embs = [E0]
        g = self._graph_for_forward()
        for _ in range(self.n_layers):
            cur = embs[-1]
            if self.norm_each_layer:
                cur = cur / (cur.norm(dim=1, keepdim=True) + 1e-12)
            if isinstance(g, list):
                cur = torch.cat([torch.sparse.mm(f, cur) for f in g], dim=0)
            else:
                cur = torch.sparse.mm(g, cur)
            embs.append(cur)
        return torch.stack(embs, dim=1)

    def computer(self):
        if self.calib_on:
            E0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
            layers = self._propagate_layers(E0)
            alpha = self.calib_alpha()
            out = torch.einsum('nl,nld->nd', alpha, layers)
            _users, _items = torch.split(layers, [self.num_users, self.num_items])
            users, items = torch.split(out, [self.num_users, self.num_items])
            self._diag_once(out)
            return users, items, _users, _items
        return super(AdaPoolLightGCN, self).computer()

    # ---- multi-negative sampling --------------------------------------- #
    def _ccl_train_keys(self):
        if self._ccl_keys is None:
            g = self.Graph
            idx = torch.cat([x.coalesce().indices() for x in g], dim=1) \
                if isinstance(g, (list, tuple)) else g.coalesce().indices()
            m = idx[0] < self.num_users
            keys = idx[0][m].long() * self.num_items + (idx[1][m] - self.num_users)
            self._ccl_keys = torch.unique(keys)
        return self._ccl_keys

    def _ccl_negatives(self, users, k):
        """K uniform negatives per user, rejected if they are train positives."""
        keys = self._ccl_train_keys()
        neg = torch.randint(0, self.num_items, (len(users), k), device=users.device)
        u = users.unsqueeze(1)
        for _ in range(50):
            key = (u * self.num_items + neg).reshape(-1)
            p = torch.searchsorted(keys, key).clamp(max=len(keys) - 1)
            hit = (keys[p] == key).view(neg.shape)
            if not bool(hit.any()):
                break
            neg = torch.where(hit, torch.randint(0, self.num_items, neg.shape,
                                                 device=neg.device), neg)
        return neg

    def bpr_loss(self, users, pos, neg):
        device = self.embedding_item.weight.device
        users, pos, neg = users.long().to(device), pos.long().to(device), neg.long().to(device)
        e0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
        if self.ccl_w >= 0:
            all_users, all_items, _, _ = self.computer()
            n_idx = self._ccl_negatives(users, self.ccl_neg)
            s = (all_users[users] * all_items[pos]).sum(dim=1, keepdim=True)
            sn = (all_users[users].unsqueeze(1) * all_items[n_idx]).sum(dim=2)
            loss = (-torch.nn.functional.logsigmoid(s - sn)).mean()
            self.ccl_stat = (float(s.mean()),
                             float((sn > s).float().mean()),
                             float(torch.nn.functional.normalize(all_items, dim=1).mean(0).norm()))
            n0 = e0[self.num_users + n_idx]
            reg = 0.5 * (e0[users].norm(2).pow(2) + e0[self.num_users + pos].norm(2).pow(2) +
                         n0.norm(dim=2).pow(2).mean()) / len(users)
            self._diag_once()
            return loss, reg

        ue, pe, ne, u0, p0, n0 = self.getEmbedding(users, pos, neg)
        reg = 0.5 * (u0.norm(2).pow(2) + p0.norm(2).pow(2) + n0.norm(2).pow(2)) / len(users)
        loss = torch.mean(torch.nn.functional.softplus((ue * ne).sum(1) - (ue * pe).sum(1)))
        return loss, reg

    # ---- diagnostics & nesting self-test -------------------------------- #
    def _diag_once(self, out=None):
        if not self.diag or not self.training:
            return
        if self._epoch % 50 != 0 or self._diag_epoch == self._epoch:
            return
        self._diag_epoch = self._epoch
        with torch.no_grad():
            a = self.calib_alpha() if self.calib_on else self.a_base.expand(self.n_nodes, -1)
            s = self.s_v
            edges = torch.quantile(s, torch.tensor([0.25, 0.5, 0.75], device=s.device))
            bid = torch.bucketize(s, edges)
            parts = [f"Q{b+1}:a0={a[bid == b, 0].mean():.3f}" for b in range(4)
                     if bool((bid == b).any())]
            e0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
            out_info = (f"||out||={torch.median(out.norm(dim=1)):.3f} "
                        f"hub={float(torch.nn.functional.normalize(out, dim=1).mean(0).norm()):.3f} "
                        if out is not None else "")
            print(f"[AdaPoolDiag ep{self._epoch + 1}] "
                  f"calib={int(self.calib_on)}(g={self.calib_gamma:.3f},"
                  f"eta={self.calib_eta:+.2f},lam={self.calib_lam:+.2f},"
                  f"side={self.calib_side:+.3f}) "
                  f"meanA={a.mean(0).cpu().numpy().round(3)} "
                  f"||E0||={torch.median(e0.norm(dim=1)):.3f} "
                  f"{out_info}" + ' '.join(parts), flush=True)

    def set_epoch(self, epoch):
        self._epoch = int(epoch)

    def selftest(self):
        """Verify baseline nesting, mean preservation, and head expressiveness."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            E0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
            layers = self._propagate_layers(E0)
            base = self.gamma * layers[:, 0] + (1.0 - self.gamma) * layers[:, 1:].mean(1)
            self.set_calibration(self.gamma, 0.0)
            a0 = self.calib_alpha()
            out0 = torch.einsum('nl,nld->nd', a0, layers)
            nest_err = float((out0 - base).abs().max())
            mean_err = float((a0.mean(0) - self.a_base).abs().max())
            self.set_calibration(self.gamma, 0.4, 0.4, 0.05)
            a1 = self.calib_alpha()
            spread = float((a1 - self.a_base.expand(self.n_nodes, -1)).abs().max())
            simplex_err = float((a1.sum(1) - 1.0).abs().max())
            mean1_err = float((a1.mean(0) - self.a_base).abs().max())
            self.disable_calibration()
        if was_training:
            self.train()
        oks = (nest_err < 1e-5, mean_err < 1e-5,
               spread > 1e-3 and simplex_err < 1e-5 and mean1_err < 5e-3)
        print(f"[AdaPool] self-test nesting: max|diff|={nest_err:.3e} -> {'PASS' if oks[0] else 'FAIL'}", flush=True)
        print(f"[AdaPool] self-test mean-preserving: max|mean(a)-a_base|={mean_err:.3e} -> {'PASS' if oks[1] else 'FAIL'}", flush=True)
        print(f"[AdaPool] self-test head degrees: spread={spread:.3e} "
              f"simplex_err={simplex_err:.3e} mean_err={mean1_err:.3e} "
              f"-> {'PASS' if oks[2] else 'FAIL'}", flush=True)
        return all(oks)
