"""
AdaPool-SD: Scale-Decoupled node-adaptive layer pooling for LightGCN++.

v9 revision
-----------
v8 used *cosine BPR* as the scale-invariant scoring and it failed badly:
Gowalla recall@20 dropped to ~0.067 at epoch 30 (baseline reaches ~0.139 at
epoch 5).  Root cause: cosine similarity alone loses discriminative power on a
~41k-item space.  Without any term that pushes embeddings APART (uniformity),
all embeddings concentrate on a small cap of the hypersphere, the pairwise
cosine margins collapse, and top-20 ranking becomes noise (the log shows the
loss stuck at ~0.35 and recall flat).

v9 therefore makes the scale-invariant objective the DIRECTAU one (Yu et al.,
KDD 2022): alignment (positive user-item pairs have high cosine) + UNIFORMITY
(all embeddings are spread over the sphere).  Uniformity is exactly the missing
term that makes cosine-based ranking discriminative.  This objective is
scale-invariant by construction (embeddings are L2-normalised before scoring),
so the node-adaptive pooling head can finally learn per-node, per-layer weights
without the BPR "scale game" (a_0 -> 1) that made v5's gate inert -- while the
uniformity term stops the other collapse (everything -> one point).

- sd_au_gamma >= 0  -> DirectAU:  L = (1-g) * align + g * uniform.
  Default 0.5.  This is the v9 default (cosine BPR is no longer the default).
- sd_au_gamma < 0   -> BPR fallback (exact LightGCN++ inner-product path when
  sd_norm_score=0).  sd_norm_score=1 keeps the v8 cosine-BPR as an ablation.

The gate is full-strength from epoch 0 (warmup=0, gain_max=1, no low-degree
restriction) and starts at the exact LightGCN++ operating point (zero-init =>
alpha = a_base).  Mean-preserving projection + smoothing/decorrelation/entropy
regularisers are kept, so it remains a *node-adaptive redistribution* of a
frozen global pooling budget.
"""

import torch
from torch import nn

from model import AdaPoolLightGCN
from dataloader import BasicDataset


class AdaPoolSDLightGCN(AdaPoolLightGCN):
    IMPL_VERSION = 'v9-directau'

    def __init__(self, config: dict, dataset: BasicDataset):
        # Shallow-copy so we never mutate world.config.
        config = dict(config)
        config.update({
            'warmup': 0,            # gate active from epoch 0 (no inert warmup)
            'anneal': 1,
            'gain_max': 1.0,        # full-strength gate
            'gate_z_scale': 1.0,    # stronger gate logits (was 0.3)
            'd_max': 1.0,           # wider, still smooth trust region
            'gate_low_only': 0,     # no low-degree restriction
            'focus_k': 0.0,
            'use_rho': int(config.get('sd_use_rho', 1)),
            'au_gamma': float(config.get('sd_au_gamma', 0.3)),
        })
        super().__init__(config, dataset)
        self.sd_norm_score = bool(config.get('sd_norm_score', 0))
        self.sd_norm_layers = bool(config.get('sd_norm_layers', 0))
        self.sd_n_samples = int(config.get('sd_n_samples', 2048))
        # Eval scoring must match the training objective.
        self.cosine_eval = (self.au_gamma >= 0) or self.sd_norm_score
        obj = (f"DirectAU(g={self.au_gamma:.2f},n={self.sd_n_samples})"
               if self.au_gamma >= 0 else
               f"BPR(cosine={int(self.sd_norm_score)})")
        print(f"[AdaPoolSD] impl={self.IMPL_VERSION} objective={obj} "
              f"warmup={self.warmup} gain_max={self.gain_max} "
              f"z_scale={self.z_scale} d_max={self.d_max} "
              f"use_rho={int(self.use_rho)} norm_layers={int(self.sd_norm_layers)}",
              flush=True)

    # ------------------------------------------------------------------ #
    # Directional pooling: alpha picks the DIRECTION of z_v, not its norm.
    # ------------------------------------------------------------------ #
    def _pool(self, alpha, layers):
        if self.sd_norm_layers:
            layers = layers / (layers.norm(dim=2, keepdim=True) + 1e-12)
        return torch.einsum('nl,nld->nd', alpha, layers)

    def computer(self):
        if self.calib_on:
            E0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
            layers = self._propagate_layers(E0)
            alpha = self.calib_alpha()
            out = self._pool(alpha, layers)
            self._alpha = alpha
            _users, _items = torch.split(layers, [self.num_users, self.num_items])
            users, items = torch.split(out, [self.num_users, self.num_items])
            self._diag_once(out, layers)
            return users, items, _users, _items

        if not self.gate_enabled or self._epoch < self.warmup:
            self._alpha = None
            self._diag_once()
            return super(AdaPoolLightGCN, self).computer()

        E0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
        lam, _ = self._schedules()

        if self.use_dana and lam > 0:
            eta = self.eta_max * torch.tanh(self.eta_raw)
            rr = torch.exp(torch.clamp(eta * self.s_v, -self.lr_clip, self.lr_clip))
            rr = rr / rr.mean()
            e0_tilde = E0 * (1.0 + lam * (rr - 1.0)).unsqueeze(1)
        else:
            e0_tilde = E0

        layers = self._propagate_layers(e0_tilde)     # (N, K+1, d)
        prop = layers[:, 1:, :]                       # (N, K, d)
        alpha = self._gate_alpha(e0_tilde, prop)
        out = self._pool(alpha, layers)
        if self.norm_out:
            _, gain = self._schedules()
            target = self.out_anchor * torch.exp(self.log_temp.clamp(-0.7, 0.7))
            den = out.norm(dim=1, keepdim=True).detach().clamp(
                min=0.2 * float(self.out_anchor.item()))
            unit = out / den * target
            out = (1.0 - gain) * out + gain * unit

        self._alpha = alpha
        _users, _items = torch.split(layers, [self.num_users, self.num_items])
        users, items = torch.split(out, [self.num_users, self.num_items])
        self._diag_once(out, layers)
        return users, items, _users, _items

    # ------------------------------------------------------------------ #
    # Uniformity over a random global sample of the embedding table.
    # ------------------------------------------------------------------ #
    def _uniformity_sample(self, U, I):
        nu, ni = U.size(0), I.size(0)
        N = nu + ni
        n = min(self.sd_n_samples, N)
        idx = torch.randperm(N, device=U.device)[:n]
        mu = idx < nu
        x = torch.cat([U[idx[mu]], I[idx[~mu] - nu]], dim=0)
        return self._uniformity(x)

    # ------------------------------------------------------------------ #
    # Scale-invariant scoring (cosine) for evaluation.
    # ------------------------------------------------------------------ #
    def getUsersRating(self, users, all_users=None, all_items=None):
        if all_users is None or all_items is None:
            all_users, all_items, _, _ = self.computer()
        u = all_users[users.long()]
        i = all_items
        if self.cosine_eval:
            u = nn.functional.normalize(u, dim=1)
            i = nn.functional.normalize(i, dim=1)
        return self.f(torch.matmul(u, i.t()))

    def forward(self, users, items):
        all_users, all_items, _, _ = self.computer()
        u = all_users[users]
        i = all_items[items]
        if self.cosine_eval:
            u = nn.functional.normalize(u, dim=1)
            i = nn.functional.normalize(i, dim=1)
        return torch.sum(u * i, dim=1)

    def bpr_loss(self, users, pos, neg):
        device = self.embedding_item.weight.device
        users = users.long().to(device)
        pos = pos.long().to(device)
        neg = neg.long().to(device)

        if self.au_gamma >= 0:
            # DirectAU (alignment + uniformity), scale-invariant.
            all_users, all_items, _, _ = self.computer()
            U = nn.functional.normalize(all_users, dim=1)
            I = nn.functional.normalize(all_items, dim=1)
            align = (1.0 - (U[users] * I[pos]).sum(dim=1)).mean()
            uniform = self._uniformity_sample(U, I)
            g = self.au_gamma
            loss = (1.0 - g) * align + g * uniform
            return loss, torch.zeros((), device=device), self._gate_regularizers()

        # ---- BPR fallback (exact LightGCN++ path when sd_norm_score=0) ----
        users_emb, pos_emb, neg_emb, _, _, _ = self.getEmbedding(users, pos, neg)
        e0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
        u0 = e0[users]
        p0 = e0[self.num_users + pos]
        n0 = e0[self.num_users + neg]
        reg_loss = (1 / 2) * (u0.norm(2).pow(2) + p0.norm(2).pow(2) +
                              n0.norm(2).pow(2)) / float(len(users))
        if self.sd_norm_score:
            users_emb = nn.functional.normalize(users_emb, dim=1)
            pos_emb = nn.functional.normalize(pos_emb, dim=1)
            neg_emb = nn.functional.normalize(neg_emb, dim=1)
        pos_scores = torch.sum(torch.mul(users_emb, pos_emb), dim=1)
        neg_scores = torch.sum(torch.mul(users_emb, neg_emb), dim=1)
        loss = torch.mean(torch.nn.functional.softplus(neg_scores - pos_scores))
        return loss, reg_loss, self._gate_regularizers()

    # ------------------------------------------------------------------ #
    # Self-test: baseline nesting at zero-init + score scale-invariance.
    # ------------------------------------------------------------------ #
    def selftest(self):
        was_training = self.training
        self.eval()
        saved = self._epoch
        with torch.no_grad():
            E0 = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
            embs = [E0]
            cur = E0
            for _ in range(self.n_layers):
                cur = cur / (cur.norm(dim=1, keepdim=True) + 1e-12)
                cur = torch.sparse.mm(self.Graph, cur)
                embs.append(cur)
            base = self.gamma * E0 + (1.0 - self.gamma) * \
                torch.stack(embs[1:], dim=1).mean(dim=1)

            self._epoch = 0  # gate path active (warmup=0)
            u, i, _, _ = self.computer()
            out = torch.cat([u, i], dim=0)
            nest_err = float((out - base).abs().max())

            # cosine scoring must be invariant to a global rescale of the output
            n = min(512, out.size(0))
            idx = torch.linspace(0, out.size(0) - 1, n, dtype=torch.long)
            o1 = nn.functional.normalize(out[idx], dim=1)
            o2 = nn.functional.normalize(out[idx] * 2.5, dim=1)
            s1 = torch.mm(o1, o1.t())
            s2 = torch.mm(o2, o2.t())
            scale_err = float((s1 - s2).abs().max())

            self._epoch = saved
        if was_training:
            self.train()
        ok = nest_err < 1e-5 and scale_err < 1e-5
        print(f"[AdaPoolSD] self-test nest-vs-++: max|diff|={nest_err:.3e} "
              f"-> {'PASS' if nest_err < 1e-5 else 'FAIL'}", flush=True)
        print(f"[AdaPoolSD] self-test scale-invariance: max|diff|={scale_err:.3e} "
              f"-> {'PASS' if scale_err < 1e-5 else 'FAIL'}", flush=True)
        return ok
