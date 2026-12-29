"""
UltraGCN: Ultra Simplification of Graph Convolutional Networks for Recommendation
(Kelong Mao et al., CIKM 2021)

Faithful re-implementation on top of the LightGCN++ codebase so it shares the
exact same data split and evaluation (Recall@20 / NDCG@20) for a fair head-to-head.

Why this is the right direction for the stated goal (beat LightGCN++ by >=3%):
  * no message passing and no per-node pooling gate -> the "BPR scale game" that
    repeatedly killed AdaPool (v3.1 .. v9) does not exist here, because the
    embeddings are L2-normalised before scoring;
  * the objective is weighted-BCE with ~R popularity-sampled negatives plus an
    item-item structural constraint (Eq. 12/13/17/18), which is a far stronger
    ranking signal than 1-negative BPR.

Reference (Gowalla): UltraGCN Recall@20=0.1862 / NDCG@20=0.1580
vs LightGCN 0.1830 / 0.1554 (and this machine's LightGCN++ plateau 0.1755 / 0.1489).
"""
import world
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataloader import BasicDataset


class UltraGCN(nn.Module):
    def __init__(self, config, dataset):
        super().__init__()
        self.config = config
        self.dataset = dataset
        self.num_users = dataset.n_users
        self.num_items = dataset.m_items
        self.latent_dim = config['latent_dim_rec']
        self.lam = float(config['ultra_lam'])        # lambda: weight of L_C (Eq.18)
        self.gamma = float(config['ultra_gamma'])    # gamma:  weight of L_I (Eq.18)
        self.neg_num = int(config['ultra_neg'])      # R negatives per positive
        self.topk = int(config['ultra_K'])           # K similar items per item
        self.decay = float(config['decay'])          # L2 regularisation weight

        self.embedding_user = nn.Embedding(self.num_users, self.latent_dim)
        self.embedding_item = nn.Embedding(self.num_items, self.latent_dim)
        # UltraGCN initialises embeddings with a small gaussian (std 1e-2 keeps
        # the initial cosine ~0 so BCE starts near its maximum, uninformative).
        nn.init.normal_(self.embedding_user.weight, std=0.01)
        nn.init.normal_(self.embedding_item.weight, std=0.01)

        user_D = np.asarray(dataset.users_D, dtype=np.float32)
        item_D = np.asarray(dataset.items_D, dtype=np.float32)

        # beta_{u,i} = (1/d_u) * sqrt((d_u+1)/(d_i+1)) = beta_user[u] * beta_item[i]
        beta_user = (1.0 / np.maximum(user_D, 1.0)) * np.sqrt(user_D + 1.0)
        beta_item = 1.0 / np.sqrt(item_D + 1.0)
        self.register_buffer('beta_user', torch.from_numpy(beta_user))
        self.register_buffer('beta_item', torch.from_numpy(beta_item))

        # item-item graph: top-K similar items and their omega weights (Eq.16/17)
        sim_items, sim_weights = self._build_item_sim()
        self.register_buffer('sim_items', torch.from_numpy(sim_items))
        self.register_buffer('sim_weights', torch.from_numpy(sim_weights))

        # popularity-based negative sampling distribution (degree ^ 0.75)
        neg_dist = np.power(item_D, 0.75).astype(np.float64)
        neg_dist = neg_dist / neg_dist.sum()
        self.register_buffer('neg_dist', torch.from_numpy(neg_dist.astype(np.float32)))

        world.cprint(f"[UltraGCN] lam={self.lam} gamma={self.gamma} "
                     f"neg={self.neg_num} K={self.topk} dim={self.latent_dim}")

    # ------------------------------------------------------------------ #
    def _build_item_sim(self):
        """G = A^T A (item-item co-occurrence over the TRAIN graph); keep the
        top-K items per row ranked by omega_{i,j} = G_ij/(g_i-G_ii) * sqrt(g_i/g_j).
        Returns (sim_items [m,K] int64 with -1 padding, sim_weights [m,K] float32)."""
        A = self.dataset.UserItemNet.tocsc().astype(np.float32)
        G = (A.T @ A).tocsr()
        g = np.asarray(G.sum(axis=1)).ravel()
        diag = np.asarray(G.diagonal()).ravel()
        m = self.num_items
        K = self.topk
        sim_items = np.full((m, K), -1, dtype=np.int64)
        sim_weights = np.zeros((m, K), dtype=np.float32)
        eps = 1e-9
        for i in range(m):
            row = G.getrow(i)
            j = row.indices.astype(np.int64)
            val = row.data
            mask = j != i
            j, val = j[mask], val[mask]
            if len(j) == 0:
                continue
            denom = g[i] - diag[i]
            if denom <= eps:
                continue
            w = (val / denom) * np.sqrt(g[i] / np.maximum(g[j], eps))
            kk = min(K, len(j))
            idx = np.argpartition(w, -kk)[-kk:]
            idx = idx[np.argsort(-w[idx])]
            sim_items[i, :kk] = j[idx]
            sim_weights[i, :kk] = w[idx]
        return sim_items, sim_weights

    # ------------------------------------------------------------------ #
    def sample_neg(self, n_pos, neg_num):
        """Popularity-weighted negative sampling (Word2Vec-style, no per-user
        filtering, as in UltraGCN).  Returns [n_pos, neg_num] on the model device."""
        neg = torch.multinomial(self.neg_dist, n_pos * neg_num, replacement=True)
        return neg.view(n_pos, neg_num)

    # ------------------------------------------------------------------ #
    def computer(self):
        """Return (users, items, users, items) — no layers in UltraGCN, so the
        first and second element are the normalised embedding tables used for eval."""
        users = F.normalize(self.embedding_user.weight, dim=-1)
        items = F.normalize(self.embedding_item.weight, dim=-1)
        return users, items, users, items

    def getUsersRating(self, users):
        users = users.long()
        u = F.normalize(self.embedding_user(users), dim=-1)
        i = F.normalize(self.embedding_item.weight, dim=-1)
        return torch.matmul(u, i.t())

    # ------------------------------------------------------------------ #
    def ultra_loss(self, users, pos, neg):
        """Combined UltraGCN loss (Eq.18):  L = L_O + lambda*L_C + gamma*L_I + decay*reg."""
        u = F.normalize(self.embedding_user(users.long()), dim=-1)   # [B, d]
        p = F.normalize(self.embedding_item(pos.long()), dim=-1)     # [B, d]
        n = F.normalize(self.embedding_item(neg.long()), dim=-1)     # [B, R, d]

        pos_logits = (u * p).sum(-1)                 # [B]
        neg_logits = (u.unsqueeze(1) * n).sum(-1)    # [B, R]

        # L_O : unweighted BCE (Eq.13)
        lo = -(torch.log(torch.sigmoid(pos_logits) + 1e-9).mean()
               + torch.log(torch.sigmoid(-neg_logits) + 1e-9).mean())

        # L_C : beta-weighted BCE (Eq.12)
        b = self.beta_user[users.long()] * self.beta_item[pos.long()]          # [B]
        bn = (self.beta_user[users.long()].unsqueeze(1)
              * self.beta_item[neg.long()])                                    # [B, R]
        lc = -((b * torch.log(torch.sigmoid(pos_logits) + 1e-9)).mean()
               + (bn * torch.log(torch.sigmoid(-neg_logits) + 1e-9)).mean())

        # L_I : item-item structural constraint (Eq.17)
        sim = self.sim_items[pos.long()]                 # [B, K], -1 padding
        valid = (sim >= 0).float()                        # [B, K], keep mask from the
                                                          # ORIGINAL sim (before clamp)
        sim = sim.clamp(min=0)                            # -1 -> 0: CUDA embedding lookup
                                                          # asserts on any negative index,
                                                          # even though CPU silently wraps it
        sw = self.sim_weights[pos.long()]                # [B, K]
        se = F.normalize(self.embedding_item(sim), dim=-1)   # [B, K, d]
        sim_logits = (u.unsqueeze(1) * se).sum(-1)           # [B, K]
        li = -((sw * torch.log(torch.sigmoid(sim_logits) + 1e-9) * valid).sum(-1)
               / (valid.sum(-1) + 1e-9)).mean()

        # L2 regularisation on the raw embeddings
        reg = 0.5 * (self.embedding_user(users.long()).pow(2).sum(-1).mean()
                     + self.embedding_item(pos.long()).pow(2).sum(-1).mean())

        loss = lo + self.lam * lc + self.gamma * li + self.decay * reg
        return loss, {'lo': lo.item(), 'lc': lc.item(),
                      'li': li.item(), 'reg': reg.item()}
