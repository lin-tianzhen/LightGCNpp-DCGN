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

def _snorm(layer, n_power_iterations=1):
    """Spectral normalization with a conservative fallback across PyTorch versions."""
    try:
        return torch.nn.utils.parametrizations.spectral_norm(
            layer, n_power_iterations=n_power_iterations)
    except (AttributeError, TypeError):
        return torch.nn.utils.spectral_norm(
            layer, n_power_iterations=n_power_iterations)


class AdaPoolLightGCN(LightGCN):
    """Degree-conditional gated node-adaptive layer pooling (v2).

    Design contract (see AdaPool-LightGCN method document, Sec. 2 and 4):
      * DANA:  e0_tilde = (1-lam)*E0 + lam*r_v*normalize(E0),
               r_v = r_bar * exp(eta*s_v)/mean(exp(eta*s_v)), eta0=(1-alpha_L)*sigma_ell,
               r_bar = EMA(median ||e^(1)||), updated once per epoch under no_grad.
               The scale is applied ONLY to layer 0; propagation layers inherit it
               linearly (with per-layer L2 normalization of the ++ backbone).
      * DCGH:  alpha_v = softmax(log(a_base) + gain*z_scale*(z_v - mean(z_v))),
               a_base = [gamma, (1-gamma)/K, ..., (1-gamma)/K] (LightGCN++ Eq. 7),
               so gain=0 recovers the baseline EXACTLY (nesting, Proposition 2).
      * Pool:  e_v = sum_{k=0}^{K} alpha_{v,k} * e_v^(k)  (K+1 terms, NOT K).
      * Reg:   layer-axis 2nd difference, degree decorrelation (side-wise, full-graph),
               entropy floor, trust-region anchor, optional graph-axis smoothing.
      * Opt:   separate lr group for the gate and eta (parameter_groups()).
    """

    def __init__(self, config: dict, dataset: BasicDataset):
        super(AdaPoolLightGCN, self).__init__(config, dataset)
        cfg = lambda k, v: config.get(k, v)
        self.n_nodes = self.num_users + self.num_items
        self.K = self.n_layers
        self.L = self.K + 1

        self.gate_m = cfg('gate_m', 16)
        self.warmup = cfg('warmup', 10)
        self.anneal = cfg('anneal', 20)
        self.eta_max = cfg('eta_max', 1.0)
        self.z_scale = cfg('gate_z_scale', 1.0)
        self.feat_drop = cfg('feat_drop', 0.0)
        self.rbar_mom = cfg('rbar_mom', 0.9)
        self.lam_s = cfg('lam_smooth', 1e-3)
        self.mu_g = cfg('mu_graph', 0.0)
        self.lam_d = cfg('lam_decorr', 0.05)
        self.rho0 = cfg('rho0', 0.25)
        self.item_decorr_w = cfg('item_decorr_w', 2.0)
        self.lam_e = cfg('lam_ent', 1e-3)
        self.ent_nu = cfg('ent_nu', 0.5)
        self.lam_anchor = cfg('lam_anchor', 1e-2)
        self.gate_lr_mult = cfg('gate_lr_mult', 5.0)
        self.norm_each_layer = bool(cfg('ada_norm_each_layer', 1))
        self.fix_eta = bool(cfg('fix_eta', 1))
        self.eta_scale = cfg('eta_scale', 1.0)
        self.use_snorm = bool(cfg('gate_spectral_norm', 0))
        self.r_min, self.r_max = cfg('r_min', 0.5), cfg('r_max', 5.0)
        self.lr_clip = min(math.log(self.r_max), math.log(1.0 / self.r_min))

        self._epoch = 0
        self._update_rbar = False
        self._e0_tilde = None
        self._alpha = None

        x_static, s_v, sigma_ell = self._build_structure_features(dataset, config)
        self.register_buffer('x_static', x_static)
        self.register_buffer('s_v', s_v)
        self.feat_dim = x_static.size(1) + self.K

        # eta0 = (1 - alpha_L) * sigma_ell  (sigma_ell = std of log(1+d), NOT of s_v)
        alpha_L = float(config.get('alpha', 0.5))
        eta0 = float(np.clip(self.eta_scale * (1.0 - alpha_L) * sigma_ell,
                             0.0, 0.9 * self.eta_max))
        self.eta0 = eta0
        eta_raw_init = float(np.arctanh(np.clip(eta0 / self.eta_max, -0.9, 0.9)))
        self.eta_raw = nn.Parameter(torch.tensor([eta_raw_init], dtype=torch.float32),
                                    requires_grad=not self.fix_eta)
        self.register_buffer('r_bar', torch.ones(1))

        # LightGCN++ pooling as the exact starting point / trust-region centre
        g = float(config.get('gamma', 0.2))
        a_base = torch.tensor([g] + [(1.0 - g) / float(self.K)] * self.K,
                              dtype=torch.float32)
        a_base = torch.clamp(a_base, min=1e-4)
        a_base = a_base / a_base.sum()
        self.register_buffer('a_base', a_base)
        self.register_buffer('log_a_base', a_base.log())

        hidden = _snorm(nn.Linear(self.feat_dim, self.gate_m)) if self.use_snorm \
            else nn.Linear(self.feat_dim, self.gate_m)
        self.gate = nn.Sequential(
            nn.Dropout(self.feat_drop),
            hidden,
            nn.GELU(),
            nn.Linear(self.gate_m, self.L),
        )
        nn.init.normal_(self.gate[-1].weight, std=0.01)
        nn.init.zeros_(self.gate[-1].bias)

        # side masks for degree decorrelation (full-graph estimate)
        side = torch.zeros(self.n_nodes, dtype=torch.bool)
        side[self.num_users:] = True
        self.register_buffer('item_mask', side)
        self.register_buffer('user_mask', ~side)

        # sampled edge set for optional graph-axis smoothing
        self._edge_index = None
        try:
            gph = self.Graph
            if not isinstance(gph, list):
                self._edge_index = gph.indices().detach()
        except Exception:
            self._edge_index = None

    # ------------------------------------------------------------------ #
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
        sigma_ell = float(ell.std())
        s = (ell - ell.mean()) / (ell.std() + 1e-8)
        side = np.concatenate([np.zeros(n_u, np.float32), np.ones(n_i, np.float32)])
        s_u, s_i = s[:n_u], s[n_u:]
        nb_u = np.asarray(R_bin @ s_i).ravel() / np.maximum(d_u, 1.0)
        nb_i = np.asarray(R_bin.T @ s_u).ravel() / np.maximum(d_i, 1.0)
        nb = np.concatenate([nb_u, nb_i]).astype(np.float32)
        delta = (s - nb).astype(np.float32)
        if config.get('use_2hop', 1):
            c = np.concatenate([self._twohop_counts(R_bin),
                                self._twohop_counts(R_bin.T.tocsr())])
            c = np.log1p(c)
        else:
            c = np.zeros(n_u + n_i, dtype=np.float32)
        c = (c - c.mean()) / (c.std() + 1e-8)
        x = np.stack([s, side, delta, c], axis=1).astype(np.float32)
        return (torch.from_numpy(x),
                torch.from_numpy(s.astype(np.float32)),
                sigma_ell)

    # ------------------------------------------------------------------ #
    def _schedules(self):
        """Return (lambda_DANA, gate_gain). Baseline is exact during warm-up."""
        if self._epoch < self.warmup:
            return min(1.0, (self._epoch + 1) / float(max(1, self.warmup))), 0.0
        t = min(1.0, (self._epoch - self.warmup + 1) / float(max(1, self.anneal)))
        return 1.0, t

    def set_epoch(self, epoch):
        self._epoch = int(epoch)
        self._update_rbar = True

    def parameter_groups(self, lr, weight_decay=0.0):
        """Gate/eta need a larger lr: their gradients are amortized over N nodes."""
        gate_ids = {id(p) for p in self.gate.parameters()} | {id(self.eta_raw)}
        base, gate = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            (gate if id(p) in gate_ids else base).append(p)
        groups = [{'params': base, 'lr': lr}]
        if gate:
            groups.append({'params': gate, 'lr': lr * self.gate_lr_mult,
                           'weight_decay': weight_decay})
        return groups

    def _graph_for_forward(self):
        if self.config['dropout'] and self.training:
            return self._LightGCN__dropout(self.keep_prob)
        return self.Graph

    # ------------------------------------------------------------------ #
    def _gate_alpha(self, e0_tilde, prop):
        n0 = e0_tilde.norm(dim=1, keepdim=True)
        nk = prop.norm(dim=2)
        rho = torch.log((nk + 1e-6) / (n0 + 1e-6)).detach()
        rho = torch.clamp(rho, -5.0, 5.0)
        x = torch.cat([self.x_static, rho], dim=1)       # (N, 4+K), stop-grad
        z = self.gate(x)
        z = z - z.mean(dim=1, keepdim=True)               # remove logit shift
        _, gain = self._schedules()
        return torch.softmax(self.log_a_base + gain * self.z_scale * z, dim=1)

    def computer(self):
        E0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
        lam, _ = self._schedules()

        # ---- DANA: degree-aware norm alignment of layer 0 only ----
        eta = self.eta_max * torch.tanh(self.eta_raw)
        r = torch.exp(torch.clamp(eta * self.s_v, -self.lr_clip, self.lr_clip))
        r = self.r_bar * r / r.mean()
        e0_hat = E0 / (E0.norm(dim=1, keepdim=True) + 1e-12)
        e0_tilde = (1.0 - lam) * E0 + lam * (r.unsqueeze(1) * e0_hat)

        embs = [e0_tilde]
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

        prop = torch.stack(embs[1:], dim=1)               # (N, K, d), NO extra scale
        layers = torch.stack(embs, dim=1)                 # (N, K+1, d)
        alpha = self._gate_alpha(e0_tilde, prop)
        out = torch.einsum('nl,nld->nd', alpha, layers)

        # r_bar anchored by stop-grad EMA of median ||e^(1)||, once per epoch
        if self.training and self._update_rbar:
            with torch.no_grad():
                target = torch.median(prop[:, 0].norm(dim=1)).detach()
                self.r_bar.mul_(self.rbar_mom).add_((1.0 - self.rbar_mom) * target)
                self._update_rbar = False

        self._e0_tilde = e0_tilde
        self._alpha = alpha
        _users, _items = torch.split(layers, [self.num_users, self.num_items])
        users, items = torch.split(out, [self.num_users, self.num_items])
        return users, items, _users, _items

    # ------------------------------------------------------------------ #
    def bpr_loss(self, users, pos, neg):
        device = self.embedding_item.weight.device
        users = users.long().to(device)
        pos = pos.long().to(device)
        neg = neg.long().to(device)
        users_emb, pos_emb, neg_emb, _, _, _ = self.getEmbedding(users, pos, neg)
        # L2 on the aligned embedding (method doc Sec. 2.1): once lam=1,
        # ||E0|| is no longer identified by BPR and would otherwise collapse.
        e0 = self._e0_tilde
        u0 = e0[users]
        p0 = e0[self.num_users + pos]
        n0 = e0[self.num_users + neg]
        reg_loss = (1 / 2) * (u0.norm(2).pow(2) + p0.norm(2).pow(2) +
                              n0.norm(2).pow(2)) / float(len(users))
        pos_scores = torch.sum(torch.mul(users_emb, pos_emb), dim=1)
        neg_scores = torch.sum(torch.mul(users_emb, neg_emb), dim=1)
        loss = torch.mean(torch.nn.functional.softplus(neg_scores - pos_scores))
        return loss, reg_loss, self._gate_regularizers()

    def _decorr(self, mask):
        a = self._alpha[mask]
        s = self.s_v[mask]
        sm = s - s.mean()
        am = a - a.mean(dim=0, keepdim=True)
        rho_k = (am * sm.unsqueeze(1)).sum(dim=0) / \
                ((am.norm(dim=0) + 1e-8) * (sm.norm() + 1e-8))
        return torch.clamp(rho_k.abs() - self.rho0, min=0.0).pow(2).mean()

    def _gate_regularizers(self):
        alpha = self._alpha
        zero = torch.zeros((), device=alpha.device)
        if self._epoch < self.warmup:
            return zero
        reg = zero
        # (a) layer-axis 2nd difference
        if self.lam_s > 0:
            if self.L >= 3:
                d2 = alpha[:, 2:] - 2.0 * alpha[:, 1:-1] + alpha[:, :-2]
                reg = reg + self.lam_s * d2.pow(2).mean()
            elif self.L == 2:
                reg = reg + self.lam_s * (alpha[:, 1:] - alpha[:, :-1]).pow(2).mean()
        # (b) degree decorrelation, full-graph and side-wise (item side weighted)
        if self.lam_d > 0:
            reg = reg + self.lam_d * (self._decorr(self.user_mask) +
                                     self.item_decorr_w * self._decorr(self.item_mask))
        # (c) entropy floor
        if self.lam_e > 0:
            ent = -(alpha * torch.log(alpha + 1e-12)).sum(dim=1)
            h_min = self.ent_nu * math.log(self.L)
            reg = reg + self.lam_e * torch.clamp(h_min - ent, min=0.0).pow(2).mean()
        # (d) trust region around the tuned global pooling
        if self.lam_anchor > 0:
            reg = reg + self.lam_anchor * (alpha - self.a_base).pow(2).mean()
        # (e) optional graph-axis smoothing on sampled edges
        if self.mu_g > 0 and self.lam_s > 0 and self._edge_index is not None:
            idx = self._edge_index
            n_edges = idx.size(1)
            take = min(4096, n_edges)
            sel = torch.randint(0, n_edges, (take,), device=idx.device)
            src, dst = idx[0, sel], idx[1, sel]
            reg = reg + self.lam_s * self.mu_g * \
                (alpha[src] - alpha[dst]).pow(2).sum(dim=1).mean()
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