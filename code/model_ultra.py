"""
UltraGCN: Ultra Simplification of Graph Convolutional Networks for Recommendation
(Kelong Mao et al., CIKM 2021)

Faithful re-implementation on top of the LightGCN++ codebase, sharing the exact
same data split and evaluation (Recall@20 / NDCG@20) for a fair head-to-head.

Key design points (matching the OFFICIAL code, not just the paper's equations):
  * RAW inner-product embeddings -- NO L2 normalisation.  Cosine scoring removes
    the magnitude signal and freezes direction learning on sparse graphs (this
    is exactly why the previous cosine/DirectAU attempts collapsed on Gowalla).
  * weighted BCE with R popularity-sampled negatives, reweighted by
    `negative_weight` (pos term is one value, neg term is mean over R negs).
  * beta coefficients (Eq.9) enter as `w1 + w2*beta` / `w3 + w4*beta`, merging
    L_O and L_C into a single weighted BCE.
  * item-item structural constraint L_I with top-K similar items (Omega weights).
  * L2 regularisation on ALL embeddings (norm_loss), weighted by `ultra_gamma`.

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
        self.topk = int(config['ultra_K'])               # K similar items per item
        self.neg_num = int(config['ultra_neg'])          # R negatives per positive
        self.lam = float(config['ultra_lam'])            # lambda: weight of L_I
        self.neg_weight = float(config['ultra_neg_weight'])  # weight of the negative BCE
        self.l2 = float(config['ultra_gamma'])           # L2 regularisation weight

        # Official UltraGCN uses w1=w3≈0 (tiny) and w2=w4=1 so that the
        # degree-based constraint coefficient beta (Eq.9) DOMINATES the BCE
        # weight.  Setting w1..w4 = 1.0 swamps beta (~1e-2..1e-4) and makes the
        # negative term (weighted by negative_weight) drag ALL scores negative,
        # which is exactly the observed collapse (recall stuck ~0.07 / ~0).
        self.w1 = 1e-7  # base weight of the positive term (L_O part)
        self.w2 = 1.0   # beta weight of the positive term (L_C part)
        self.w3 = 1e-7  # base weight of the negative term
        self.w4 = 1.0   # beta weight of the negative term

        self.embedding_user = nn.Embedding(self.num_users, self.latent_dim)
        self.embedding_item = nn.Embedding(self.num_items, self.latent_dim)
        nn.init.normal_(self.embedding_user.weight, std=0.01)
        nn.init.normal_(self.embedding_item.weight, std=0.01)

        user_D = np.asarray(dataset.users_D, dtype=np.float64)
        item_D = np.asarray(dataset.items_D, dtype=np.float64)

        # beta_{u,i} = (1/d_u)*sqrt((d_u+1)/(d_i+1)) = beta_uD[u] * beta_iD[i]
        beta_uD = np.sqrt(user_D + 1.0) / np.maximum(user_D, 1e-9)
        beta_iD = 1.0 / np.sqrt(item_D + 1.0)
        self.register_buffer('beta_uD', torch.from_numpy(beta_uD.astype(np.float32)))
        self.register_buffer('beta_iD', torch.from_numpy(beta_iD.astype(np.float32)))

        # item-item graph: top-K similar items and their Omega weights
        sim_items, sim_weights = self._build_item_sim()
        self.register_buffer('sim_items', torch.from_numpy(sim_items))
        self.register_buffer('sim_weights', torch.from_numpy(sim_weights))

        # popularity-based negative sampling distribution (degree ^ 0.75)
        neg_dist = np.power(item_D, 0.75)
        neg_dist = neg_dist / neg_dist.sum()
        self.register_buffer('neg_dist', torch.from_numpy(neg_dist.astype(np.float32)))

        world.cprint(f"[UltraGCN] lam={self.lam} neg_weight={self.neg_weight} "
                     f"l2={self.l2} neg={self.neg_num} K={self.topk} dim={self.latent_dim}")

    # ------------------------------------------------------------------ #
    def _build_item_sim(self):
        """Item-item co-occurrence G = A^T A over the TRAIN graph; keep top-K per
        item by Omega_{i,j} = beta_uD[i] * beta_iD[j] * G_{i,j} (official scheme),
        where beta uses the item-item degrees g_i = sum_j G_{i,j}.  Self pairs are
        excluded from the neighbour set.  Returns [m,K] int64 (-1 padding) + [m,K] float."""
        A = self.dataset.UserItemNet.tocsc().astype(np.float32)
        G = (A.T @ A).tocsr()
        m = self.num_items
        K = self.topk
        g = np.asarray(G.sum(axis=1)).ravel().astype(np.float64)
        beta_uD = np.sqrt(g + 1.0) / np.maximum(g, 1e-9)
        beta_iD = 1.0 / np.sqrt(g + 1.0)
        sim_items = np.full((m, K), -1, dtype=np.int64)
        sim_weights = np.zeros((m, K), dtype=np.float32)
        for i in range(m):
            row = G.getrow(i)
            j = row.indices.astype(np.int64)
            val = row.data.astype(np.float64)
            mask = j != i
            j, val = j[mask], val[mask]
            if len(j) == 0:
                continue
            w = beta_uD[i] * beta_iD[j] * val
            kk = min(K, len(j))
            idx = np.argpartition(w, -kk)[-kk:]
            idx = idx[np.argsort(-w[idx])]
            sim_items[i, :kk] = j[idx]
            sim_weights[i, :kk] = w[idx]
        return sim_items, sim_weights

    # ------------------------------------------------------------------ #
    def sample_neg(self, n_pos, neg_num):
        """Popularity-weighted negative sampling (Word2Vec-style).  [n_pos, neg_num]."""
        neg = torch.multinomial(self.neg_dist, n_pos * neg_num, replacement=True)
        return neg.view(n_pos, neg_num)

    # ------------------------------------------------------------------ #
    def computer(self):
        """Raw embeddings (no normalisation) -- used for best-model checkpointing."""
        users = self.embedding_user.weight
        items = self.embedding_item.weight
        return users, items, users, items

    def getUsersRating(self, users):
        users = users.long()
        u = self.embedding_user(users)
        i = self.embedding_item.weight
        return torch.matmul(u, i.t())

    # ------------------------------------------------------------------ #
    def ultra_loss(self, users, pos, neg):
        """L = L(user-item BCE) + lambda*L_I(item-item) + gamma*L2.  Raw inner products."""
        u = self.embedding_user(users.long())                    # [B, d]
        p = self.embedding_item(pos.long())                      # [B, d]
        n = self.embedding_item(neg.long())                      # [B, R, d]

        pos_scores = (u * p).sum(-1)                             # [B]
        neg_scores = (u.unsqueeze(1) * n).sum(-1)                # [B, R]

        # beta-weighted BCE (L_O + L_C merged):  weight = w1 + w2*beta
        beta_pos = self.beta_uD[users.long()] * self.beta_iD[pos.long()]        # [B]
        beta_neg = (self.beta_uD[users.long()].unsqueeze(1)
                    * self.beta_iD[neg.long()])                                 # [B, R]
        pos_weight = self.w1 + self.w2 * beta_pos
        neg_weight = self.w3 + self.w4 * beta_neg

        # Match the OFFICIAL loss shape: sum over the batch (NOT mean), and mean
        # over the R negatives before multiplying by `negative_weight`.  Using
        # mean here would silently up-weight the L2 term by the batch size.
        pos_loss = F.binary_cross_entropy_with_logits(
            pos_scores, torch.ones_like(pos_scores), weight=pos_weight, reduction='none')
        neg_loss = F.binary_cross_entropy_with_logits(
            neg_scores, torch.zeros_like(neg_scores), weight=neg_weight,
            reduction='none').mean(dim=-1)
        loss_L = (pos_loss + self.neg_weight * neg_loss).sum()

        # L_I : item-item structural constraint
        sim = self.sim_items[pos.long()]                         # [B, K], -1 padding
        valid = (sim >= 0).float()
        sim = sim.clamp(min=0)                                   # CUDA-safe embedding lookup
        sw = self.sim_weights[pos.long()]                        # [B, K]
        se = self.embedding_item(sim)                            # [B, K, d]
        sim_logits = (u.unsqueeze(1) * se).sum(-1)               # [B, K]
        # Official cal_loss_I sums over all (u, j) terms (no mean), matching
        # Eq.17 = -sum_{u,i} sum_{j in S(i)} omega_ij * log sigma(e_u^T e_j).
        li = -(sw * torch.log(torch.sigmoid(sim_logits) + 1e-9) * valid).sum()

        # L2 regularisation on all embeddings (norm_loss), weighted by ultra_gamma
        l2 = 0.5 * (self.embedding_user.weight.pow(2).sum()
                    + self.embedding_item.weight.pow(2).sum())

        loss = loss_L + self.lam * li + self.l2 * l2
        return loss, {'lo': pos_loss.mean().item(), 'lc': neg_loss.mean().item(),
                      'li': li.item(), 'reg': l2.item()}
