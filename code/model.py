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
    """Degree-conditional gated node-adaptive layer pooling (v6).

    ==========================  v6 addendum  ==============================
    v5 log (Gowalla, 1600 epochs, warmup=900) proves two things:
      (1) epochs 1..900 use the exact LightGCN++ code path (5 self-tests PASS,
          [impl] md5 fingerprint present), yet plateau at recall@20=0.1755
          while the same configuration on the reference machine reaches
          0.18250.  The remaining 0.0065 gap is a *backbone operating point /
          platform* gap, established before the gate is ever active.
      (2) the BPR-trained gate is inert (a0range=[0.186,0.202], meanA pinned,
          ||out||/||ref||=0.999) and is rolled back by GateSafe.  Tuning it
          further cannot reach 0.182.
    v6 therefore adds a SECOND, orthogonal route to node-adaptive pooling:
    a static, two-parameter (gamma', eta) pooling family calibrated on the
    VALIDATION set from a cached layer stack (see cap_calib.py).  It is
    strictly nested (gamma'=gamma, eta=0 => baseline), cannot play the BPR
    scale game (no gradient through the pooling head), and costs no extra
    propagation.  The v5 gate/BPR path is untouched and fully preserved for
    ablations.
    ======================================================================

    v5 design contract (calibrated against the Gowalla LightGCN++ baseline).

    =====================  v5 design contract  ===========================
    v4 evidence (Gowalla, 1200 epochs, warmup=400): epochs 1..400 reproduce
    the ++ baseline, recall@20 peaks at 0.17594 (ep355), then the gate is
    unfrozen and the metric *drops* to a 0.171 plateau while the baseline of
    the SAME configuration keeps climbing to 0.18250 (ep950).  The mean-
    preserving projection and the trust region did stop the v3.1 collapse
    (meanA stays [0.2,0.267,...], ||out|| is stable), so the remaining loss
    is NOT a scale game: it is the optimisation disturbance caused by
    jointly re-training a converged embedding with a full-strength gate.

    v5 therefore makes the gate a LOW-DISTURBANCE, VERIFIABLY SAFE residual:
      * gain_max: the gate is annealed to at most gain_max (<1), i.e. a small
        perturbation on top of the converged baseline operating point.
      * side_proj: mean-preserving projection is applied per side (users /
        items), so the degree-distribution gap between the two sides cannot
        silently re-introduce a global pooling drift.
      * low-degree focus: delta is multiplied by sigmoid(-focus_k * s_v),
        concentrating the adaptive freedom on low-degree (cold) nodes and
        leaving the many-interaction nodes -- which dominate recall@20 --
        essentially at a_base.  MPP still pins the (side) mean afterwards.
      * disable_gate(): structurally returns computer() to the LightGCN++
        code path.  main.py uses it as a validation-driven safety switch that
        restores a warm-up snapshot whenever the gate hurts the metric.
      * Everything is still STRICTLY NESTED: at gain=0 and with the gate
        disabled, forward and bpr_loss are the baseline (bitwise).
    ======================================================================

    Diagnosis of v3.1 (Gowalla, 1200 epochs): the gate drifted the *global*
    pooling ratio from gamma=0.2 to a0~0.865 while ||out|| grew 3.6x, i.e. the
    model collapsed to a scaled MF and lost the graph-smoothing signal
    (recall@20 0.157 vs baseline 0.1825). Root cause: BPR is not scale
    invariant and e^(0)=E0 is the only freely scalable layer, so an unbounded
    gate logit is always pushed towards k=0 by a self-reinforcing gradient.

    v4 contract -- STRICT NESTING FOR THE WHOLE TRAINING RUN, not just at gain=0:
      * MEAN-PRESERVING PROJECTION (MPP): the graph average of alpha is pinned
        to a_base = [gamma, (1-gamma)/K, ...]. The gate may only *redistribute*
        weights between nodes; it can never change the grid-searched gamma of
        the LightGCN++ backbone.
      * LOGIT TRUST REGION: delta = d_max*tanh(gain*z_scale*z/d_max), so
        |log(alpha_v,k / a_base_k)| <= d_max. On Gowalla with d_max=0.5 this
        bounds a0 in [0.137, 0.405] around the tuned 0.2.
      * The degree prior is layer-axis centred, so it carries no global
        component either; MPP removes any residual softmax (Jensen) bias.
      * Dynamic rho = log(||e^(k)||/||e^(0)||) is OFF by default: it depends on
        the live E0 scale and makes the gate input distribution non-stationary.
        The static degree/assortativity/2-hop features are the intended inputs.
      * DANA OFF by default; L2 always on the RAW E0; warm-up delegates to
        LightGCN.computer() so epochs 0..warmup are bitwise the baseline.
      * Optional output-norm guard is *annealed in*, so the warm-up boundary
        stays continuous.
    """

    IMPL_VERSION = 'v7'

    def __init__(self, config: dict, dataset: BasicDataset):
        super(AdaPoolLightGCN, self).__init__(config, dataset)
        cfg = lambda k, v: config.get(k, v)
        self.n_nodes = self.num_users + self.num_items
        self.K = self.n_layers
        self.L = self.K + 1

        # ---- capacity / schedules ----
        self.warmup = cfg('warmup', 400)
        self.anneal = cfg('anneal', 100)
        self.z_scale = cfg('gate_z_scale', 0.3)
        self.d_max = float(cfg('d_max', 0.5))
        self.proj_mean = bool(cfg('proj_mean', 1))
        self.side_proj = bool(cfg('side_proj', 1))
        self.use_rho = bool(cfg('use_rho', 0))
        # v5: low-disturbance, validation-safe residual gate
        self.gain_max = float(cfg('gain_max', 0.3))
        self.focus_k = float(cfg('focus_k', 1.0))
        self.gate_low_only = bool(cfg('gate_low_only', 1))
        self.gate_enabled = True

        # ---- v6: static validation-calibrated pooling head ----
        # Python floats (NOT nn.Parameter): no BPR gradient through the head.
        self.calib_on = False
        self.calib_gamma = float(config.get('gamma', 0.2))
        self.calib_eta = 0.0
        # v7: degree-conditional layer tilt and user/item side offset.
        # Both default to 0 -> bitwise the v6 head -> bitwise LightGCN++.
        self.calib_lam = 0.0
        self.calib_side = 0.0
        self.calib_clip = float(cfg('cap_clip', 1.0))
        self.gate_m = cfg('gate_m', 16)
        # <0: BPR (default, exact v7 path). >=0: DirectAU-style objective.
        self.au_gamma = float(cfg('au_gamma', -1.0))
        # v10: masked-edge BPR. rate<=0 -> exact v7 path (nothing below runs).
        # rate>0: every training positive is an edge that is REMOVED from the
        # propagation graph while it is scored, so the training condition
        # matches the test condition (the test edge is absent from the graph).
        # rate must stay SMALL: it is the leave-one-edge-out approximation, not
        # the held-out ratio (the held-out edges are already outside the graph).
        # A large rate thins every user's whole neighbourhood during training
        # while evaluation uses the full training graph (density mismatch).
        self.mask_rate = float(cfg('mask_rate', 0.0))
        self._mask_ready = False
        if self.mask_rate > 0:
            self._init_mask_index(dataset)
        # v12: multi-negative contrastive objectives. ccl_w < 0: OFF, exact v7
        # path. ccl_w >= 0 selects one of three modes (ccl_mode):
        #   'mnbpr' (default): K-negative BPR on inner products (recommended).
        #     Plain CCL on the final embeddings of a row-normalised
        #     LightGCN++ backbone collapses: the per-layer L2 normalisation
        #     injects a dominant Perron/hub direction into every propagated
        #     vector (cos(u,p) is already ~0.49 at init), so the positive term
        #     drives all embeddings into one cone and test recall falls to 0.01.
        #     Subtracting the global user/item mean before cosine removes that
        #     rank-1 hub and restores healthy separation, while evaluating with
        #     the original inner product (no change to inference).
        #   'center': mean-centred cosine contrastive loss (ablation only;
        #     still develops a hub slowly and is not recommended).
        #   'e0': BPR on the final embeddings + ccl_w * CCL on the L2-normalised
        #     raw ID embeddings E0 (no graph hub in E0).
        # The L2 term on the raw embeddings is kept from the BPR path in all
        # modes.
        self.ccl_w = float(cfg('ccl_w', -1.0))
        self.ccl_mode = str(cfg('ccl_mode', 'mnbpr')).lower()
        self.ccl_margin = float(cfg('ccl_margin', 0.9))
        self.ccl_neg = int(cfg('ccl_neg', 64))
        self._ccl_keys = None
        self.ccl_stat = None
        self.gate_lr_mult = cfg('gate_lr_mult', 1.0)
        self.feat_drop = cfg('feat_drop', 0.0)
        self.norm_each_layer = bool(cfg('ada_norm_each_layer', 1))
        self.use_snorm = bool(cfg('gate_spectral_norm', 0))
        self.diag = bool(cfg('diag', 0))
        self.norm_out = bool(cfg('norm_out', 0))

        # ---- DANA (off by default; strictly nested when on) ----
        self.use_dana = bool(cfg('dana', 0))
        self.fix_eta = bool(cfg('fix_eta', 0))
        self.eta_max = cfg('eta_max', 1.0)
        self.eta_scale = cfg('eta_scale', 0.0)
        self.r_min, self.r_max = cfg('r_min', 0.5), cfg('r_max', 5.0)
        self.lr_clip = min(math.log(self.r_max), math.log(1.0 / self.r_min))

        # ---- regularizers: small relative to the BPR loss (~0.017) ----
        self.lam_s = cfg('lam_smooth', 1e-4)
        self.mu_g = cfg('mu_graph', 0.0)
        self.lam_d = cfg('lam_decorr', 1e-3)
        self.rho0 = cfg('rho0', 0.8)
        self.item_decorr_w = cfg('item_decorr_w', 1.0)
        self.lam_e = cfg('lam_ent', 1e-4)
        self.ent_nu = cfg('ent_nu', 0.5)
        self.lam_anchor = cfg('lam_anchor', 1e-2)

        self._epoch = 0
        self._alpha = None
        self._diag_epoch = -1
        self.register_buffer('out_anchor', torch.ones(1))

        x_static, s_v, sigma_ell = self._build_structure_features(dataset, config)
        self.register_buffer('x_static', x_static)
        self.register_buffer('s_v', s_v)
        self.feat_dim = x_static.size(1) + (self.K if self.use_rho else 0)

        # eta0 = eta_scale*(1-alpha_L)*sigma_ell; default 0 -> identity DANA
        alpha_L = float(config.get('alpha', 0.5))
        eta0 = float(np.clip(self.eta_scale * (1.0 - alpha_L) * sigma_ell,
                             0.0, 0.9 * self.eta_max))
        self.eta0 = eta0
        eta_raw_init = float(np.arctanh(np.clip(eta0 / self.eta_max, -0.9, 0.9)))
        self.eta_raw = nn.Parameter(torch.tensor([eta_raw_init], dtype=torch.float32),
                                    requires_grad=(self.use_dana and not self.fix_eta))

        # LightGCN++ pooling is the exact, FROZEN global operating point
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
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        # rank-1 degree-conditioned slope, layer-axis centred (no global bias)
        self.degree_slope = nn.Parameter(torch.zeros(self.L))
        # single global temperature, used only when --norm_out 1
        self.log_temp = nn.Parameter(torch.zeros(1))

        side = torch.zeros(self.n_nodes, dtype=torch.bool)
        side[self.num_users:] = True
        self.register_buffer('item_mask', side)
        self.register_buffer('user_mask', ~side)
        # Low-degree focus is shared by the gate residual AND the mean-preserving
        # projection: the MPP correction is distributed with the same weights,
        # so high-degree nodes stay near a_base instead of absorbing a uniform
        # correction that cancels the intended focus.
        if self.gate_low_only and self.focus_k > 0:
            self.register_buffer('focus', torch.sigmoid(-self.focus_k * self.s_v))
        else:
            self.register_buffer('focus', torch.ones_like(self.s_v))

        self._edge_index = None
        try:
            gph = self.Graph
            if not isinstance(gph, list):
                self._edge_index = gph.indices().detach()
        except Exception:
            self._edge_index = None

        print(f"[AdaPool] impl={self.IMPL_VERSION} warmup={self.warmup} "
              f"anneal={self.anneal} dana={int(self.use_dana)} "
              f"z_scale={self.z_scale} d_max={self.d_max} "
              f"proj_mean={int(self.proj_mean)} side_proj={int(self.side_proj)} "
              f"use_rho={int(self.use_rho)} gain_max={self.gain_max} "
              f"focus_k={self.focus_k} low_only={int(self.gate_low_only)} "
              f"gate_lr_mult={self.gate_lr_mult} lam_decorr={self.lam_d} "
              f"rho0={self.rho0} norm_out={int(self.norm_out)}", flush=True)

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
        """Return (lambda_DANA, gate_gain). gain=0 => exact LightGCN++."""
        if not self.gate_enabled or self._epoch < self.warmup:
            return 0.0, 0.0
        t = min(1.0, (self._epoch - self.warmup + 1) / float(max(1, self.anneal)))
        return (t if self.use_dana else 0.0), self.gain_max * t

    def set_epoch(self, epoch):
        self._epoch = int(epoch)

    def disable_gate(self):
        """Safety switch: return to the exact LightGCN++ code path."""
        self.gate_enabled = False
        self._alpha = None

    def enable_gate(self):
        self.gate_enabled = True

    # ---- v6 validation-calibrated pooling head --------------------------
    def set_calibration(self, gamma, eta, lam=0.0, side_delta=0.0):
        """Select the static degree-conditional pooling operating point.

        `lam` (layer tilt) and `side_delta` (user/item offset) are v7 knobs;
        both default to zero for strict v6 nesting.
        """
        self.calib_gamma = float(gamma)
        self.calib_eta = float(eta)
        self.calib_lam = float(lam)
        self.calib_side = float(side_delta)
        self.calib_on = True

    def disable_calibration(self):
        self.calib_on = False

    def calib_alpha(self):
        """(N, K+1) mean-preserving node-adaptive pooling weights.

        Identical to cap_calib.alpha_of (verified by work/verify_v7.py), kept
        here so computer() can use the head during an optional calibrated
        fine-tuning phase as well.  With calib_lam=calib_side=0 this is exactly
        the v6 head.
        """
        with torch.no_grad():
            s = self.s_v
            r = torch.exp(torch.clamp(self.calib_eta * s,
                                      -self.calib_clip, self.calib_clip))
            r = r / r.mean()
            g = self.calib_gamma
            a0 = (g * r).clamp(min=1e-4, max=0.95)
            for _ in range(3):   # mean-preserving projection, see cap_calib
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
                ak = (ak - ak.mean(dim=0, keepdim=True)
                      + target_k).clamp(min=1e-4)
                ak = ak / ak.sum(dim=1, keepdim=True) * mass
            return torch.cat([a0.unsqueeze(1), ak], dim=1)

    def _mean_project(self, alpha):
        """Pin the (side-wise) average pooling vector to a_base.

        side_proj=False keeps the v4 global projection; side_proj=True runs
        two fixed-point sweeps on users and items separately, which prevents
        a user/item side drift when their degree distributions differ.
        """
        for _ in range(3 if self.side_proj else 2):
            if self.side_proj:
                u, i = alpha[:self.num_users], alpha[self.num_users:]
                wu, wi = self.focus[:self.num_users], self.focus[self.num_users:]
                wu = wu / (wu.mean() + 1e-8)
                wi = wi / (wi.mean() + 1e-8)
                u = u - wu.unsqueeze(1) * (u.mean(dim=0, keepdim=True) - self.a_base)
                i = i - wi.unsqueeze(1) * (i.mean(dim=0, keepdim=True) - self.a_base)
                alpha = torch.cat([u, i], dim=0)
            else:
                wg = self.focus / (self.focus.mean() + 1e-8)
                alpha = alpha - wg.unsqueeze(1) * \
                    (alpha.mean(dim=0, keepdim=True) - self.a_base)
            alpha = alpha.clamp(min=1e-4)
            alpha = alpha / alpha.sum(dim=1, keepdim=True)
        return alpha

    def selftest(self):
        """Verify baseline nesting, mean projection and a continuous warm-up boundary."""
        was_training = self.training
        self.eval()
        saved_epoch = self._epoch
        with torch.no_grad():
            E0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
            embs = [E0]
            g = self.Graph
            cur = E0
            for _ in range(self.n_layers):
                cur = cur / (cur.norm(dim=1, keepdim=True) + 1e-12)
                if isinstance(g, list):
                    cur = torch.cat([torch.sparse.mm(f, cur) for f in g], dim=0)
                else:
                    cur = torch.sparse.mm(g, cur)
                embs.append(cur)
            layers = torch.stack(embs, dim=1)
            base = self.gamma * E0 + (1.0 - self.gamma) * layers[:, 1:].mean(dim=1)
            v = torch.einsum('nl,nld->nd',
                             self.a_base.expand(self.n_nodes, -1), layers)
            err = float((v - base).abs().max())
            self.out_anchor.fill_(torch.median(base.norm(dim=1)))

            # MPP must hold even for a large, saturating gate perturbation.
            # Deterministic (no RNG consumption -> training trajectory stable).
            t = torch.linspace(-1.0, 1.0, self.n_nodes * self.L,
                               device=self.a_base.device).reshape(self.n_nodes, self.L)
            a = torch.softmax(self.log_a_base + (self.d_max if self.d_max > 0 else 1.0) * t,
                              dim=1)
            a = self._mean_project(a) if self.proj_mean else a
            if self.proj_mean and self.side_proj:
                proj_err = max(float((a[:self.num_users].mean(0) - self.a_base).abs().max()),
                               float((a[self.num_users:].mean(0) - self.a_base).abs().max()))
            else:
                proj_err = float((a.mean(0) - self.a_base).abs().max())

            # epoch == warmup must not produce a forward jump
            self._epoch = self.warmup
            u, i, _, _ = self.computer()
            boundary_err = float((torch.cat([u, i], dim=0) - base).abs().max())

            # v6: the calibrated head must be the baseline at (gamma, eta=0),
            # and must pin the graph-average pooling vector to a_base.
            self.set_calibration(self.gamma, 0.0)
            u, i, _, _ = self.computer()
            calib_err = float((torch.cat([u, i], dim=0) - base).abs().max())
            calib_mean_err = float((self.calib_alpha().mean(0) - self.a_base).abs().max())
            # v7: the two new degrees of freedom must be genuinely wired in,
            # while keeping every row on the simplex and the layer-axis mean
            # pinned to a_base (no global layer preference introduced).
            self.set_calibration(self.gamma, 0.0, 0.4, 0.05)
            a7 = self.calib_alpha()
            tilt_err = float((a7 - self.a_base.expand(self.n_nodes, -1)).abs().max())
            simplex_err = float((a7.sum(1) - 1.0).abs().max())
            mean7_err = float((a7.mean(0) - self.a_base).abs().max())
            self.disable_calibration()
            # Reset the stored point: [AdaPoolDiag] prints it even when the
            # head is off, and must not show the self-test's probe values.
            self.calib_gamma = self.gamma
            self.calib_eta = 0.0
            self.calib_lam = 0.0
            self.calib_side = 0.0

            # safety switch must return to the exact baseline code path even
            # at an epoch where the gate would be fully annealed
            self._epoch = self.warmup + self.anneal + 10
            lam_off, gain_off = self._schedules()
            self.disable_gate()
            u, i, _, _ = self.computer()
            off_err = float((torch.cat([u, i], dim=0) - base).abs().max())
            self.enable_gate()
            self._epoch = saved_epoch
        mask_ok = self._selftest_mask()
        if was_training:
            self.train()
        self._alpha = None
        oks = (err < 1e-5,
               proj_err < (1e-4 if self.proj_mean else 1.0),
               boundary_err < 1e-3,
               off_err < 1e-5 and lam_off == 0.0,
               abs(gain_off - self.gain_max) < 1e-6,
               calib_err < 1e-5,
               calib_mean_err < 1e-5,
               tilt_err > 1e-3 and simplex_err < 1e-5 and mean7_err < 5e-3,
               mask_ok)
        print(f"[AdaPool] self-test gain=0 vs ++ : max|diff|={err:.3e} "
              f"-> {'PASS' if oks[0] else 'FAIL'}", flush=True)
        print(f"[AdaPool] self-test mean-projection: max|mean(a)-a_base|={proj_err:.3e} "
              f"-> {'PASS' if oks[1] else 'FAIL'}", flush=True)
        print(f"[AdaPool] self-test warmup-boundary: max|diff|={boundary_err:.3e} "
              f"-> {'PASS' if oks[2] else 'FAIL'}", flush=True)
        print(f"[AdaPool] self-test safety-switch: max|diff|={off_err:.3e} "
              f"-> {'PASS' if oks[3] else 'FAIL'}", flush=True)
        print(f"[AdaPool] self-test gain-cap: {gain_off:.3f} (cap={self.gain_max:.3f}) "
              f"-> {'PASS' if oks[4] else 'FAIL'}", flush=True)
        print(f"[AdaPool] self-test v6-calib nesting: max|diff|={calib_err:.3e} "
              f"-> {'PASS' if oks[5] else 'FAIL'}", flush=True)
        print(f"[AdaPool] self-test v6-calib mean: max|mean(a)-a_base|={calib_mean_err:.3e} "
              f"-> {'PASS' if oks[6] else 'FAIL'}", flush=True)
        print(f"[AdaPool] self-test v7-tilt: spread={tilt_err:.3e} "
              f"simplex_err={simplex_err:.3e} mean_err={mean7_err:.3e} "
              f"-> {'PASS' if oks[7] else 'FAIL'}", flush=True)
        return all(oks)

    def _diag_once(self, out=None, layers=None):
        if not (self.diag and self.training):
            return
        if self._epoch % 50 != 0 or self._diag_epoch == self._epoch:
            return
        self._diag_epoch = self._epoch
        self._print_diag(out, layers)

    def parameter_groups(self, lr, weight_decay=0.0):
        gate_ids = {id(p) for p in self.gate.parameters()} \
            | {id(self.degree_slope), id(self.eta_raw), id(self.log_temp)}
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
        if self.use_rho:
            n0 = e0_tilde.norm(dim=1, keepdim=True)
            nk = prop.norm(dim=2)
            rho = torch.log((nk + 1e-6) / (n0 + 1e-6)).detach()
            rho = torch.clamp(rho, -5.0, 5.0)
            x = torch.cat([self.x_static, rho], dim=1)
        else:
            x = self.x_static                       # static, stop-grad by construction
        z = self.gate(x)
        z = z - z.mean(dim=1, keepdim=True)         # no per-node logit shift
        theta = self.degree_slope - self.degree_slope.mean()  # no global component
        z = z + self.s_v.unsqueeze(1) * theta.unsqueeze(0)
        _, gain = self._schedules()
        delta = gain * self.z_scale * z
        if self.d_max > 0:
            delta = self.d_max * torch.tanh(delta / self.d_max)  # smooth trust region
        if self.gate_low_only and self.focus_k > 0:
            # concentrate the (small) residual freedom on low-degree nodes;
            # high-degree nodes dominate recall@20 and should stay near a_base
            delta = delta * self.focus.unsqueeze(1)
        alpha = torch.softmax(self.log_a_base + delta, dim=1)
        if self.proj_mean:
            alpha = self._mean_project(alpha)
        return alpha

    def _propagate_layers(self, E0):
        """(N, K+1, d) layer stack; numerically identical to LightGCN.computer."""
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
        # ---- v6: static, validation-calibrated pooling head (top priority) ----
        if self.calib_on:
            E0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
            layers = self._propagate_layers(E0)
            alpha = self.calib_alpha()
            out = torch.einsum('nl,nld->nd', alpha, layers)
            self._alpha = alpha
            _users, _items = torch.split(layers, [self.num_users, self.num_items])
            users, items = torch.split(out, [self.num_users, self.num_items])
            self._diag_once(out, layers)
            return users, items, _users, _items

        # ---- structural baseline equivalence during warm-up / after rollback ----
        if not self.gate_enabled or self._epoch < self.warmup:
            self._alpha = None
            self._diag_once()
            return super(AdaPoolLightGCN, self).computer()

        E0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
        lam, _ = self._schedules()

        # ---- DANA as a RELATIVE per-node rescale (identity when eta=0) ----
        if self.use_dana and lam > 0:
            eta = self.eta_max * torch.tanh(self.eta_raw)
            rr = torch.exp(torch.clamp(eta * self.s_v, -self.lr_clip, self.lr_clip))
            rr = rr / rr.mean()
            e0_tilde = E0 * (1.0 + lam * (rr - 1.0)).unsqueeze(1)
        else:
            e0_tilde = E0

        layers = self._propagate_layers(e0_tilde)         # (N, K+1, d)
        prop = layers[:, 1:, :]                           # (N, K, d)
        alpha = self._gate_alpha(e0_tilde, prop)
        out = torch.einsum('nl,nld->nd', alpha, layers)
        # Optional anti-scale-game guard, annealed in to keep the boundary continuous.
        if self.norm_out:
            _, gain = self._schedules()
            target = self.out_anchor * torch.exp(self.log_temp.clamp(-0.7, 0.7))
            # clamp the denominator: near-zero-norm nodes would otherwise be
            # amplified by orders of magnitude at the warm-up boundary.
            den = out.norm(dim=1, keepdim=True).detach().clamp(
                min=0.2 * float(self.out_anchor.item()))
            unit = out / den * target
            out = (1.0 - gain) * out + gain * unit

        self._alpha = alpha
        _users, _items = torch.split(layers, [self.num_users, self.num_items])
        users, items = torch.split(out, [self.num_users, self.num_items])
        self._diag_once(out, layers)
        return users, items, _users, _items

    def _print_diag(self, out=None, layers=None):
        with torch.no_grad():
            a = self._alpha.detach() if self._alpha is not None \
                else self.a_base.expand(self.n_nodes, -1)
            s = self.s_v
            edges = torch.quantile(s, torch.tensor([0.25, 0.5, 0.75], device=s.device))
            bid = torch.bucketize(s, edges)
            parts = []
            for b in range(4):
                m = bid == b
                if m.any():
                    parts.append(f"Q{b+1}:a0={a[m, 0].mean():.3f},aK={a[m, -1].mean():.3f}")
            sm = s - s.mean()
            am = a - a.mean(dim=0, keepdim=True)
            rho = (am * sm.unsqueeze(1)).sum(0) / ((am.norm(dim=0) + 1e-8) * (sm.norm() + 1e-8))
            e0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
            scale = ''
            if out is not None:
                scale = f"||out||={torch.median(out.norm(dim=1)):.3f} "
                if layers is not None:
                    ref = torch.einsum('l,nld->nd', self.a_base, layers)
                    rn = torch.median(ref.norm(dim=1))
                    scale += f"||ref||={rn:.3f} ratio={torch.median(out.norm(dim=1))/rn:.3f} "
            mu = a[:self.num_users].mean(0).cpu().numpy().round(3)
            mi = a[self.num_users:].mean(0).cpu().numpy().round(3)
            print(f"[AdaPoolDiag ep{self._epoch + 1}] gain={self._schedules()[1]:.2f} "
                  f"calib={int(self.calib_on)}(g={self.calib_gamma:.3f},"
                  f"eta={self.calib_eta:+.2f},lam={self.calib_lam:+.2f},"
                  f"side={self.calib_side:+.3f}) "
                  f"meanA={a.mean(0).cpu().numpy().round(3)} "
                  f"meanU={mu} meanI={mi} "
                  f"slope={self.degree_slope.detach().cpu().numpy().round(3)} "
                  f"rho={rho.cpu().numpy().round(2)} "
                  f"||E0||={torch.median(e0.norm(dim=1)):.3f} {scale}"
                  f"a0range=[{a[:,0].min():.3f},{a[:,0].max():.3f}] " + ' '.join(parts),
                  flush=True)

        # ------------------------------------------------------------------ #
    # ---- v10: masked-edge graph (training objective / protocol match) ----
    def _init_mask_index(self, dataset):
        """Index the cached D^-a A D^-b adjacency so selected train edges can
        be zeroed (both directions) in O(log nnz) each and restored exactly."""
        g = self.Graph
        if isinstance(g, list):
            raise NotImplementedError('[Mask] A_split=True is not supported')
        idx = g._indices() if hasattr(g, '_indices') else g.indices()
        idx_cpu = idx.detach().cpu().long()
        N = self.n_nodes
        keys = (idx_cpu[0].numpy().astype(np.int64) * N + idx_cpu[1].numpy().astype(np.int64))
        order = np.argsort(keys, kind='stable')
        self._mask_keys = keys[order]
        self._mask_pos = order
        self._g_idx = idx.detach().long()
        self._g_val = g._values().detach().clone() \
            if hasattr(g, '_values') else g.values().detach().clone()
        self._g_shape = torch.Size(g.shape)
        self._train_u = np.asarray(dataset.trainUser, dtype=np.int64)
        self._train_i = np.asarray(dataset.trainItem, dtype=np.int64)
        self._mask_ready = True
        print(f"[Mask] index ready: nnz={len(self._mask_keys)} train_edges={len(self._train_u)}",
              flush=True)

    def mask_edges(self):
        """(users, items) of ALL training edges; a caller selects a subset."""
        return self._train_u, self._train_i

    def set_masked_graph(self, users, items):
        """Remove the given train edges (both directions) from self.Graph."""
        if not self._mask_ready:
            return
        users = np.asarray(users, dtype=np.int64)
        items = np.asarray(items, dtype=np.int64)
        N, nu = self.n_nodes, self.num_users
        k1 = users * N + (nu + items)
        k2 = (nu + items) * N + users
        keys = np.concatenate([k1, k2])
        p = np.searchsorted(self._mask_keys, keys)
        p = np.clip(p, 0, len(self._mask_keys) - 1)
        hit = self._mask_keys[p] == keys
        if not hit.all():
            raise RuntimeError(f'[Mask] {int((~hit).sum())} edge entries not found in the graph')
        val = self._g_val.clone()
        pos_idx = torch.as_tensor(self._mask_pos[p], dtype=torch.long, device=val.device)
        val[pos_idx] = 0.0
        self.Graph = torch.sparse_coo_tensor(self._g_idx, val, self._g_shape)

    def restore_graph(self):
        if not self._mask_ready:
            return
        self.Graph = torch.sparse_coo_tensor(self._g_idx, self._g_val, self._g_shape)

    def _selftest_mask(self):
        """Masking must remove exactly the selected edges and restore exactly."""
        if not self._mask_ready:
            return True
        g0 = self.Graph
        n = len(self._train_u)
        rng = np.random.RandomState(0)
        sel = rng.choice(n, size=max(1, n // 10), replace=False)
        u, i = self._train_u[sel], self._train_i[sel]
        nz0 = int((g0._values() != 0).sum())
        self.set_masked_graph(u, i)
        nz1 = int((self.Graph._values() != 0).sum())
        same_idx = bool(torch.equal(self.Graph._indices(), g0._indices()))
        # the masked entries must really be the (u,i)/(i,u) ones
        vm = self.Graph._values().clone()
        self.restore_graph()
        same_val = bool(torch.equal(self.Graph._values(), g0._values())) and \
            bool(torch.equal(self.Graph._indices(), g0._indices()))
        ok = (nz0 - nz1 == 2 * len(sel)) and same_idx and same_val and \
            bool((vm == 0).sum() == len(self._g_val) - nz1)
        print(f"[AdaPool] self-test v10-mask: removed {nz0 - nz1} entries "
              f"(expect {2 * len(sel)}) idx_kept={int(same_idx)} "
              f"restore_exact={int(same_val)} -> {'PASS' if ok else 'FAIL'}", flush=True)
        return ok

    # ------------------------------------------------------------------ #
    @staticmethod
    def _uniformity(x, t=2.0):
        """log E_j exp(-t ||x_i - x_j||^2) on unit vectors (Wang & Isola)."""
        d2 = torch.cdist(x, x, p=2).pow(2)
        return torch.logsumexp(-t * d2, dim=1).mean() - math.log(x.shape[0])

    def _ccl_train_keys(self):
        """Sorted keys u * m_items + i of every training edge (for rejection)."""
        if self._ccl_keys is None:
            g = self.Graph
            if isinstance(g, (list, tuple)):
                idx = torch.cat([x.coalesce().indices() for x in g], dim=1)
            else:
                idx = g.coalesce().indices()
            m = idx[0] < self.num_users
            keys = idx[0][m].long() * self.num_items + (idx[1][m] - self.num_users)
            self._ccl_keys = torch.unique(keys)
        return self._ccl_keys

    def _ccl_negatives(self, users, k):
        """k uniform item negatives per user, rejected while they are train
        items of that user (the same rule as the BPR sampler)."""
        keys = self._ccl_train_keys()
        dev = users.device
        neg = torch.randint(0, self.num_items, (len(users), k), device=dev)
        u = users.unsqueeze(1)
        for _ in range(50):
            key = (u * self.num_items + neg).reshape(-1)
            p = torch.searchsorted(keys, key)
            p = torch.clamp(p, max=len(keys) - 1)
            hit = (keys[p] == key).view(neg.shape)
            if not bool(hit.any()):
                break
            neg = torch.where(hit, torch.randint(0, self.num_items, neg.shape, device=dev), neg)
        return neg

    def bpr_loss(self, users, pos, neg):
        device = self.embedding_item.weight.device
        users = users.long().to(device)
        pos = pos.long().to(device)
        neg = neg.long().to(device)
        if self.ccl_w >= 0:
            # v12: multi-negative contrastive objective, L2 on the raw E0.
            F = torch.nn.functional
            all_users, all_items, _, _ = self.computer()
            e0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
            n_idx = self._ccl_negatives(users, self.ccl_neg)
            if self.ccl_mode == 'center':
                # Hub-free CCL: centre each population by its global mean
                # (rank-1 Perron direction) before taking cosines.
                Uc = all_users - all_users.mean(0, keepdim=True)
                Ic = all_items - all_items.mean(0, keepdim=True)
                u = F.normalize(Uc[users], dim=1)
                p = F.normalize(Ic[pos], dim=1)
                n = F.normalize(Ic[n_idx], dim=2)                    # [B, k, d]
                pos_sim = (u * p).sum(dim=1)
                neg_sim = (u.unsqueeze(1) * n).sum(dim=2)            # [B, k]
                neg_term = torch.clamp(neg_sim - self.ccl_margin, min=0.0).mean(1)
                loss = ((1.0 - pos_sim) + self.ccl_w * neg_term).mean()
                hub = float(F.normalize(all_items, dim=1).mean(0).norm())
                self.ccl_stat = (float(pos_sim.mean()),
                                 float((neg_sim > self.ccl_margin).float().mean()),
                                 hub)
            elif self.ccl_mode == 'mnbpr':
                # K-negative BPR: same inner-product geometry as BPR, K uniform
                # negatives per positive instead of 1.
                s = (all_users[users] * all_items[pos]).sum(dim=1, keepdim=True)
                sn = (all_users[users].unsqueeze(1) * all_items[n_idx]).sum(dim=2)
                loss = (-F.logsigmoid(s - sn)).mean()
                self.ccl_stat = (float(s.mean()),
                                 float((sn > s).float().mean()),
                                 float(F.normalize(all_items, dim=1).mean(0).norm()))
            elif self.ccl_mode == 'e0':
                # BPR on final embeddings + CCL on the raw ID embeddings E0.
                u0n = F.normalize(e0[users], dim=1)
                p0n = F.normalize(e0[self.num_users + pos], dim=1)
                n0n = F.normalize(e0[self.num_users + n_idx], dim=2)
                pos_sim = (u0n * p0n).sum(dim=1)
                neg_sim = (u0n.unsqueeze(1) * n0n).sum(dim=2)
                neg_term = torch.clamp(neg_sim - self.ccl_margin, min=0.0).mean(1)
                ccl = ((1.0 - pos_sim) + self.ccl_w * neg_term).mean()
                neg1 = self._ccl_negatives(users, 1).squeeze(1)
                bpr = (-F.logsigmoid((all_users[users] * all_items[pos]).sum(1) -
                                     (all_users[users] * all_items[neg1]).sum(1))).mean()
                loss = bpr + ccl
                self.ccl_stat = (float(pos_sim.mean()),
                                 float((neg_sim > self.ccl_margin).float().mean()),
                                 float(F.normalize(all_items, dim=1).mean(0).norm()))
            else:
                raise ValueError(f'unknown ccl_mode={self.ccl_mode}')
            u0 = e0[users]
            p0 = e0[self.num_users + pos]
            n0 = e0[self.num_users + n_idx]
            reg_loss = (1 / 2) * (u0.norm(2).pow(2) + p0.norm(2).pow(2) +
                                  n0.norm(dim=2).pow(2).mean()) / float(len(users))
            return loss, reg_loss, self._gate_regularizers()
        if self.au_gamma >= 0:
            # DirectAU-style objective (Yu et al., KDD'22): BPR is replaced by
            # alignment + uniformity of the L2-normalised FINAL embeddings, so
            # no embedding norm can carry signal and no L2 term is needed.
            all_users, all_items, _, _ = self.computer()
            u = torch.nn.functional.normalize(all_users[users], dim=1)
            p = torch.nn.functional.normalize(all_items[pos], dim=1)
            align = (1.0 - (u * p).sum(dim=1)).mean()
            uniform = 0.5 * (self._uniformity(u) + self._uniformity(p))
            g = self.au_gamma
            loss = (1.0 - g) * align + g * uniform
            return loss, torch.zeros((), device=device), self._gate_regularizers()
        users_emb, pos_emb, neg_emb, _, _, _ = self.getEmbedding(users, pos, neg)
        # L2 on the RAW embedding, exactly as in LightGCN/LightGCN++.
        e0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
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
        # v6 calibration head is frozen and has no trainable gate parameters;
        # never feed its (detached) alpha into the BPR regularizers.
        if self.calib_on or not self.gate_enabled \
                or self._epoch < self.warmup or self._alpha is None:
            return torch.zeros((), device=self.embedding_user.weight.device)
        alpha = self._alpha
        zero = torch.zeros((), device=alpha.device)
        reg = zero
        # (a) layer-axis 2nd difference
        if self.lam_s > 0:
            if self.L >= 3:
                d2 = alpha[:, 2:] - 2.0 * alpha[:, 1:-1] + alpha[:, :-2]
                reg = reg + self.lam_s * d2.pow(2).mean()
            elif self.L == 2:
                reg = reg + self.lam_s * (alpha[:, 1:] - alpha[:, :-1]).pow(2).mean()
        # (b) degree decorrelation: only forbids near-pure degree functions
        if self.lam_d > 0:
            reg = reg + self.lam_d * (self._decorr(self.user_mask) +
                                     self.item_decorr_w * self._decorr(self.item_mask))
        # (c) entropy floor
        if self.lam_e > 0:
            ent = -(alpha * torch.log(alpha + 1e-12)).sum(dim=1)
            h_min = self.ent_nu * math.log(self.L)
            reg = reg + self.lam_e * torch.clamp(h_min - ent, min=0.0).pow(2).mean()
        # (d) trust region around the tuned global pooling (node-level deviation)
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