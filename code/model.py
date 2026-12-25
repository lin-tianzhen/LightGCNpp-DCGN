"""
Created on Mar 1, 2020
Pytorch Implementation of LightGCN in
Xiangnan He et al. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation

@author: Jianbai Ye (gusye@mail.ustc.edu.cn)

Define models here
"""
import world
try:
    import world_gaudi
except ImportError:
    world_gaudi = None
import torch
from dataloader import BasicDataset
from torch import nn
import numpy as np
import math


class BasicModel(nn.Module):    
    def __init__(self):
        super(BasicModel, self).__init__()
    
    def getUsersRating(self, users):
        raise NotImplementedError
    
class PairWiseModel(BasicModel):
    def __init__(self):
        super(PairWiseModel, self).__init__()
    def bpr_loss(self, users, pos, neg):
        """
        Parameters:
            users: users list 
            pos: positive items for corresponding users
            neg: negative items for corresponding users
        Return:
            (log-loss, l2-loss)
        """
        raise NotImplementedError
    
class PureMF(BasicModel):
    def __init__(self, 
                 config:dict, 
                 dataset:BasicDataset):
        super(PureMF, self).__init__()
        self.num_users  = dataset.n_users
        self.num_items  = dataset.m_items
        self.latent_dim = config['latent_dim_rec']
        self.f = nn.Sigmoid()
        self.__init_weight()
        
    def __init_weight(self):
        self.embedding_user = torch.nn.Embedding(
            num_embeddings=self.num_users, embedding_dim=self.latent_dim)
        self.embedding_item = torch.nn.Embedding(
            num_embeddings=self.num_items, embedding_dim=self.latent_dim)
        print("using Normal distribution N(0,1) initialization for PureMF")
        
    def getUsersRating(self, users):
        users = users.long()
        users_emb = self.embedding_user(users)
        items_emb = self.embedding_item.weight
        scores = torch.matmul(users_emb, items_emb.t())
        return self.f(scores)
    
    def computer(self):
        return self.embedding_user.weight, self.embedding_item.weight
    
    def bpr_loss(self, users, pos, neg):
        users_emb = self.embedding_user(users.long())
        pos_emb   = self.embedding_item(pos.long())
        neg_emb   = self.embedding_item(neg.long())
        pos_scores= torch.sum(users_emb*pos_emb, dim=1)
        neg_scores= torch.sum(users_emb*neg_emb, dim=1)
        loss = torch.mean(nn.functional.softplus(neg_scores - pos_scores))
        reg_loss = (1/2)*(users_emb.norm(2).pow(2) + 
                          pos_emb.norm(2).pow(2) + 
                          neg_emb.norm(2).pow(2))/float(len(users))
        return loss, reg_loss
        
    def forward(self, users, items):
        users = users.long()
        items = items.long()
        users_emb = self.embedding_user(users)
        items_emb = self.embedding_item(items)
        scores = torch.sum(users_emb*items_emb, dim=1)
        return self.f(scores)

class LightGCN(BasicModel):
    def __init__(self, 
                 config:dict, 
                 dataset:BasicDataset):
        super(LightGCN, self).__init__()
        self.config = config
        self.dataset : BasicDataset = dataset
        self.__init_weight()

    def __init_weight(self):
        self.num_users  = self.dataset.n_users
        self.num_items  = self.dataset.m_items
        self.latent_dim = self.config['latent_dim_rec']
        self.n_layers = self.config['lightGCN_n_layers']
        self.keep_prob = self.config['keep_prob']
        self.A_split = self.config['A_split']
        self.gamma = self.config['gamma']
        self.embedding_user = torch.nn.Embedding(num_embeddings=self.num_users, embedding_dim=self.latent_dim)
        self.embedding_item = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)
        
        if self.config['pretrain'] == 0:
            nn.init.normal_(self.embedding_user.weight, std=0.1)
            nn.init.normal_(self.embedding_item.weight, std=0.1)
            world.cprint('use NORMAL distribution initilizer')
        else:
            self.embedding_user.weight.data.copy_(torch.from_numpy(self.config['user_emb']))
            self.embedding_item.weight.data.copy_(torch.from_numpy(self.config['item_emb']))
            print('use pretarined data')
        
        self.f = nn.Sigmoid()
        self.Graph = self.dataset.getSparseGraph()
        print(f"lgn is already to go(dropout:{self.config['dropout']})")

    def __dropout_x(self, x, keep_prob):
        size = x.size()
        index = x.indices().t()
        values = x.values()
        random_index = torch.rand(len(values)) + keep_prob
        random_index = random_index.int().bool()
        index = index[random_index]
        values = values[random_index]/keep_prob
        g = torch.sparse.FloatTensor(index.t(), values, size)
        return g
    
    def __dropout(self, keep_prob):
        if self.A_split:
            graph = []
            for g in self.Graph:
                graph.append(self.__dropout_x(g, keep_prob))
        else:
            graph = self.__dropout_x(self.Graph, keep_prob)
        return graph
    
    def computer(self):
        """
        propagate methods for lightGCN
        """       
        users_emb = self.embedding_user.weight
        items_emb = self.embedding_item.weight
        all_emb = torch.cat([users_emb, items_emb])
        
        embs = [all_emb]
        if self.config['dropout']:
            if self.training:
                print("droping")
                g_droped = self.__dropout(self.keep_prob)
            else:
                g_droped = self.Graph        
        else:
            g_droped = self.Graph    
        
        for layer in range(self.n_layers):
            norm = torch.norm(all_emb, dim=1) + 1e-12
            all_emb = all_emb / norm[:,None]
            
            if self.A_split:
                temp_emb = []
                for f in range(len(g_droped)):
                    temp_emb.append(torch.sparse.mm(g_droped[f], all_emb))
                side_emb = torch.cat(temp_emb, dim=0)
                all_emb = side_emb
            else:
                all_emb = torch.sparse.mm(g_droped, all_emb)
            
            embs.append(all_emb)

        embs_zero = embs[0]
        embs_prop = torch.mean(torch.stack(embs[1:], dim=1), dim=1)

        light_out = (self.gamma * embs_zero) + ((1 - self.gamma) * embs_prop)

        _users, _items = torch.split(torch.stack(embs, dim=1), [self.num_users, self.num_items])
        users, items = torch.split(light_out, [self.num_users, self.num_items])
        
        return users, items, _users, _items
    
    def getUsersRating(self, users, all_users=None, all_items=None):
        if all_users is None or all_items is None:
            all_users, all_items, _, _ = self.computer()
        users_emb = all_users[users.long()]
        items_emb = all_items
        rating = self.f(torch.matmul(users_emb, items_emb.t()))
        return rating
    
    def getEmbedding(self, users, pos_items, neg_items):
        all_users, all_items, _, _ = self.computer()        
        users_emb = all_users[users]
        pos_emb = all_items[pos_items]
        neg_emb = all_items[neg_items]
        users_emb_ego = self.embedding_user(users)
        pos_emb_ego = self.embedding_item(pos_items)
        neg_emb_ego = self.embedding_item(neg_items)
        return users_emb, pos_emb, neg_emb, users_emb_ego, pos_emb_ego, neg_emb_ego
    
    def bpr_loss(self, users, pos, neg):
        (users_emb, pos_emb, neg_emb, 
        userEmb0,  posEmb0, negEmb0) = self.getEmbedding(users.long(), pos.long(), neg.long())
        reg_loss = (1/2)*(userEmb0.norm(2).pow(2) + 
                         posEmb0.norm(2).pow(2)  +
                         negEmb0.norm(2).pow(2))/float(len(users))
        pos_scores = torch.mul(users_emb, pos_emb)
        pos_scores = torch.sum(pos_scores, dim=1)
        neg_scores = torch.mul(users_emb, neg_emb)
        neg_scores = torch.sum(neg_scores, dim=1)
        
        loss = torch.mean(torch.nn.functional.softplus(neg_scores - pos_scores))
        
        return loss, reg_loss
       
    def forward(self, users, items):
        # compute embedding
        all_users, all_items, _, _ = self.computer()
        users_emb = all_users[users]
        items_emb = all_items[items]
        inner_pro = torch.mul(users_emb, items_emb)
        gamma     = torch.sum(inner_pro, dim=1)
        return gamma

def _snorm(layer):
    try:
        return torch.nn.utils.parametrizations.spectral_norm(layer)
    except AttributeError:
        return torch.nn.utils.spectral_norm(layer)

class AdaPoolLightGCN(LightGCN):
    def __init__(self, config: dict, dataset: BasicDataset):
        super(AdaPoolLightGCN, self).__init__(config, dataset)
        self.n_nodes = self.num_users + self.num_items
        self.K = self.n_layers
        self.gate_m = config['gate_m']
        self.warmup = config['warmup']
        self.anneal = config['anneal']
        self.pi_min = config['pi_min']
        self.tau_min = config['tau_min']
        self.lam_s = config['lam_smooth']
        self.mu_g = config['mu_graph']
        self.lam_d = config['lam_decorr']
        self.rho0 = config['rho0']
        self.lam_e = config['lam_ent']
        self.ent_nu = config['ent_nu']
        self.feat_drop = config['feat_drop']
        self.r_min = config['r_min']
        self.r_max = config['r_max']
        self.rbar_mom = config['rbar_mom']
        self.norm_each_layer = bool(config['ada_norm_each_layer'])
        self._epoch = 0
        self._update_rbar = False
        self._rbar_pending = None
        self._e0_tilde = None
        self._alpha = None

        x_static, s_v = self._build_structure_features(dataset, config)
        self.register_buffer('x_static', x_static)
        self.register_buffer('s_v', s_v)
        self.feat_dim = x_static.size(1) + 1
        sigma_s = float(s_v.std().item()) if s_v.numel() > 1 else 1.0
        self.eta = nn.Parameter(torch.tensor([-(1.0 - config['alpha']) * sigma_s]))
        self.register_buffer('r_bar', torch.ones(1))
        self.gate = nn.Sequential(
            nn.Dropout(self.feat_drop),
            _snorm(nn.Linear(self.feat_dim, self.gate_m)),
            nn.GELU(),
            nn.Linear(self.gate_m, self.K )
        )
        nn.init.zeros__(self.gate[-1].weight)
        nn.init.zeros__(self.gate[-1].bias)

    @staticmethod
    def _twohop_counts(B, block=1024):
        Bt = B.T.tocsr()
        out = np.zeros(B.shape[0], dtype=np.float32)
        for st in range(0, B.shape[0], block):
            prod = (B[st:st + block] @ Bt).tocsr()
            out[st:st + block] = np.asarray((prod > 0).sum(axis=1)).ravel()
        return np.maximum(out - 1.0, 0.0)

    def _build_structure_features(self, dataset, config):
        R = dataset.UserItemNet
        R = R.tocsr() if hasattr(R, 'tocsr') else R
        R_bin = (R > 0).astype(np.float32).tocsr()
        n_u, n_i = self.num_users, self.num_items
        d_u = np.asarray(R_bin.sum(axis=1)).ravel().astype(np.float32)
        d_i = np.asarray(R_bin.sum(axis=0)).ravel().astype(np.float32)
        d = np.concatenate([d_u, d_i])
        ell = np.log1p(d)
        s = (ell - ell.mean()) / (ell.std() + 1e-8)
        side = np.concatenate([np.zeros(n_u, np.float32), np.ones(n_i, np.float32)])
        s_u, s_i = s[:n_u], s[n_u:]
        nb_u = np.asarray(R_bin @ s_i).ravel() / np.maximum(d_u, 1.0)
        nb_i = np.asarray(R_bin.T @ s_u).ravel() / np.maximum(d_i, 1.0)
        nb = np.concatenate([nb_u, nb_i]).astype(np.float32)
        delta = (s - nb).astype(np.float32)
        if config['use_2hop']:
            c = np.concatenate([self._twohop_counts(R_bin), self._twohop_counts(R_bin.T.tocsr())])
            c = np.log1p(c)
        else:
            c = np.zeros(n_u + n_i, dtype=np.float32)
        c = (c - c.mean()) / (c.std() + 1e-8)
        x = np.stack([s, side,  delta, c], axis=1).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(s.astype(np.float32))

    def _schedules(self):
        if self._epoch < self.warmup:
            lam = min(1.0, (self._epoch + 1) / float(max(1, self.warmup)))
            return lam, 1.0, 1.0
        t = min(1.0, (self._epoch - self.warmup + 1) / float(max(1, self.anneal)))
        return 1.0, 1.0 - (1.0 - self.pi_min) * t, 1.0 - (1.0 - self.tau_min) * t

    def set_epoch(self, epoch):
        self._epoch = int(epoch)
        self._update_rbar = True

    def _graph_for_forward(self):
        if self.config['dropout'] and self.training:
            return self._LightGCN__dropout(self.keep_prob)
        return self.Graph

    def _gate_alpha(self, e0_tilde, e1):
        n1 = e1.norm(dim=1, keepdim=True)
        n0 = e0_tilde.norm(dim=1, keepdim=True)
        rho = torch.log((n1 + 1e-6) / (n0 + 1e-6)).detach()
        x = torch.cat([self.x_static, rho], dim=1)
        z = self.gate(x)
        _, pi, tau = self._schedules()
        u = 1.0 / self.K 
        return (1.0 - pi) * torch.softmax(z / tau, dim=1) + pi * u

    def computer(self):
        if self._rbar_pending is not None:
            val = self.rbar_mom * float(self.r_bar.item()) + (1.0 - self.rbar_mom) * self._rbar_pending
            self.r_bar = torch.full_like(self.r_bar, val)
            self._rbar_pending = None

        all_emb = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
        lam, _, _ = self._schedules()
        e0_hat = all_emb / (all_emb.norm(dim=1, keepdim=True) + 1e-12)
        r = torch.clamp(self.r_bar * torch.exp(-self.eta * self.s_v), self.r_min, self.r_max).unsqueeze(1)
        e0_tilde = (1.0 - lam) * all_emb + lam * (r * e0_hat)

        embs = [e0_tilde]
        g = self._graph_for_forward()
        for layer in range(self.n_layers):
            cur = embs[-1]
            if self.norm_each_layer:
                cur = cur / (cur.norm(dim=1, keepdim=True) + 1e-12)
            if isinstance(g, list):
                cur = torch.cat([torch.sparse.mm(f, cur) for f in g], dim=0)
            else:
                cur = torch.sparse.mm(g, cur)
            embs.append(cur)

        if self.training and self._update_rbar and lam > 0.999:
            with torch.no_grad():
                est = (embs[1].norm(dim=1) / (r.squeeze(1) + 1e-8)).median().item()
            self._rbar_pending = float(est)
            self._update_rbar = False

        prop = torch.stack(embs[1:], dim=1)
        prop = prop / (prop.norm(dim=2, keepdim=True) + 1e-12)
        alpha = self._gate_alpha(e0_tilde, embs[1])
        out = self.gamma * e0_tilde + (1.0 - self.gamma) * torch.einsum('nk,nkd->nd', alpha, prop)

        self._e0_tilde = e0_tilde
        self._alpha = alpha
        _users, _items = torch.split(torch.stack(embs, dim=1), [self.num_users, self.num_items])
        users, items = torch.split(out, [self.num_users, self.num_items])
        return users, items, _users, _items
    
    def bpr_loss(self, users, pos, neg):
        device = self.embedding_item.weight.device
        users = users.long().to(device)
        pos = pos.long().to(device)
        neg = neg.long().to(device)
        users_emb, pos_emb, neg_emb, u0, p0, n0 = self.getEmbedding(users, pos, neg)
        reg_loss = (1 / 2) * (u0.norm(2).pow(2) + p0.norm(2).pow(2) + n0.norm(2).pow(2)) / float(len(users))
        pos_scores = torch.sum(torch.mul(users_emb, pos_emb), dim=1)
        neg_scores = torch.sum(torch.mul(users_emb, neg_emb), dim=1)
        loss = torch.mean(torch.nn.functional.softplus(neg_scores - pos_scores))
        gate_reg = self._gate_regularizers(users, pos, neg)
        return loss, reg_loss, gate_reg
    def _gate_regularizers(self, users, pos, neg):
        alpha = self._alpha
        zero = torch.zeros((), device=alpha.device)
        if self._epoch < self.warmup:
            return zero
        idx = torch.unique(torch.cat([users, pos, neg]))
        a = alpha[idx]
        s = self.s_v[idx]
        reg = zero
        if self.lam_s > 0:
            if self.K >= 2:
                d2 = a[:, 2:] - 2.0 * a[:, 1:-1] + a[:, :-2]
                reg = reg + self.lam_s * d2.pow(2).mean()
            else:
                reg = reg + self.lam_s * (a[:, 1:] - a[:, :-1]).pow(2).mean()
        if self.lam_d > 0 and a.size(0) > 2:
            sm = s - s.mean()
            sd = sm.norm() + 1e-8
            am = a - a.mean(dim=0, keepdim=True)
            rho_k = (am * sm.unsqueeze(1)).sum(dim=0) / ((am.norm(dim=0) + 1e-8) * sd)
            reg = reg + self.lam_d * torch.clamp(rho_k.abs() - self.rho0, min=0.0).pow(2).sum()
        if self.lam_e > 0:
            ent = -(a * torch.log(a + 1e-12)).sum(dim=1)
            h_min = self.ent_nu * math.log(self.K + 1)
            reg = reg + self.lam_e * torch.clamp(h_min - ent, min=0.0).pow(2).mean()
        return reg

class LightGCNGaudi(LightGCN):
    def __init__(self, 
                 config:dict, 
                 dataset:BasicDataset):
        super(LightGCNGaudi, self).__init__(config, dataset)
        self.Graph_dense = self.Graph.to_dense().to(world_gaudi.device if world_gaudi is not None else world.device)
            
    def __dropout_x(self, x, keep_prob):
        size = x.size()
        index = x.indices().t()
        values = x.values()
        random_index = torch.rand(len(values)) + keep_prob
        random_index = random_index.int().bool()
        index = index[random_index]
        values = values[random_index]/keep_prob
        g = torch.sparse.FloatTensor(index.t(), values, size)
        return g
    
    def __dropout(self, keep_prob):
        if self.A_split:
            graph = []
            for g in self.Graph:
                graph.append(self.__dropout_x(g, keep_prob))
        else:
            graph = self.__dropout_x(self.Graph, keep_prob)
        return graph    
    
    def computer(self):
        """
        propagate methods for lightGCN
        """
        users_emb = self.embedding_user.weight
        items_emb = self.embedding_item.weight
        all_emb = torch.cat([users_emb, items_emb])
        
        embs = [all_emb]
        if self.config['dropout']:
            if self.training:
                print("droping")
                g_droped = self.__dropout(self.keep_prob)
            else:
                g_droped = self.Graph_dense
        else:
            g_droped = self.Graph_dense        
        
        for layer in range(self.n_layers):
            norm = torch.norm(all_emb, dim=1) + 1e-12
            all_emb = all_emb / norm[:,None]
            
            if self.A_split:
                temp_emb = []
                for f in range(len(g_droped)):
                    # temp_emb.append(torch.sparse.mm(g_droped[f], all_emb))
                    # Gaudi does not support sparse for now, use dense mm instead
                    temp_emb.append(torch.mm(g_droped[f], all_emb))
                side_emb = torch.cat(temp_emb, dim=0)
                all_emb = side_emb
            else:
                # all_emb = torch.sparse.mm(g_droped, all_emb)
                # Gaudi does not support sparse for now, use dense mm instead
                all_emb = torch.mm(g_droped, all_emb)
            embs.append(all_emb)

        embs_zero = embs[0]
        embs_prop = torch.mean(torch.stack(embs[1:], dim=1), dim=1)

        light_out = (self.gamma * embs_zero) + ((1 - self.gamma) * embs_prop)

        _users, _items = torch.split(torch.stack(embs, dim=1), [self.num_users, self.num_items])
        users, items = torch.split(light_out, [self.num_users, self.num_items])
        
        return users, items, _users, _items
    
    def getEmbedding(self, users, pos_items, neg_items):
        all_users, all_items, _, _ = self.computer()        
        users_emb = all_users[users]
        pos_emb = all_items[pos_items]
        neg_emb = all_items[neg_items]        
        users_emb_ego = self.embedding_user(users)
        pos_emb_ego = self.embedding_item(pos_items)
        neg_emb_ego = self.embedding_item(neg_items)
        return users_emb, pos_emb, neg_emb, users_emb_ego, pos_emb_ego, neg_emb_ego
    
    def bpr_loss(self, users, pos, neg):
        device = self.embedding_item.weight.device
        users = users.long().to(device)
        pos = pos.long().to(device)
        neg = neg.long().to(device)
        
        (users_emb, pos_emb, neg_emb, 
        userEmb0,  posEmb0, negEmb0) = self.getEmbedding(users, pos, neg)
        reg_loss = (1/2)*(userEmb0.norm(2).pow(2) + 
                         posEmb0.norm(2).pow(2)  +
                         negEmb0.norm(2).pow(2))/float(len(users))
        pos_scores = torch.mul(users_emb, pos_emb)
        pos_scores = torch.sum(pos_scores, dim=1)
        neg_scores = torch.mul(users_emb, neg_emb)
        neg_scores = torch.sum(neg_scores, dim=1)
        
        loss = torch.mean(torch.nn.functional.softplus(neg_scores - pos_scores))
        
        return loss, reg_loss
       
    def forward(self, users, items):
        # compute embedding
        all_users, all_items, _, _ = self.computer()
        users_emb = all_users[users]
        items_emb = all_items[items]
        inner_pro = torch.mul(users_emb, items_emb)
        gamma     = torch.sum(inner_pro, dim=1)
        return gamma