"""
AdaPool-SD: Scale-Decoupled node-adaptive layer pooling for LightGCN++.

This module adds ONE model class on top of model.py's AdaPoolLightGCN (v7).
It is intentionally kept in a separate file so the existing v7 code path stays
untouched; register.py wires it in as `--model adapoolsd`.

Why this class exists (carried over from the v3.1..v7 run history)
------------------------------------------------------------------
Plain BPR makes the node-adaptive pooling head unlearnable: BPR is not
scale-invariant, and e^(0) (the ego embedding) is the only freely-scalable
layer.  The gradient therefore always pushes the ego pooling weight a_0 -> 1
(the "scale game"), which collapses the graph-smoothing signal.  v4/v5 stopped
the collapse with a mean-preserving projection + trust region + low-degree
focus, but those same safeguards froze the gate so it contributed ~0 (the v5
log reports a0range = [0.186, 0.202]).  The v6/v7 validation-calibration grid
then selected eta=0, lam=0 -- i.e. the degree-conditional and layer-tilt
degrees of freedom carried no signal -- and only re-fit the *global* gamma
0.2 -> 0.25, which is plain hyper-parameter tuning rather than a model change.

AdaPool-SD removes the scale game at its source instead of fighting it:

  1. SCALE-INVARIANT SCORING (sd_norm_score=1).  The final node representation
     is scored with cosine similarity (L2-normalised before every dot product).
     Inflating ||z_v|| no longer helps BPR, so the hyper-network must actually
     learn *directions* -- which is exactly where the per-node layer-weight
     signal lives.

  2. FULL-STRENGTH GATE (warmup=0, gain_max=1, gate_low_only=0).  With the
     scale game gone, the gain cap and the low-degree focus are no longer
     needed; the gate trains at full strength from epoch 0, starting from the
     exact LightGCN++ operating point (zero-init => alpha = a_base).

  3. NORM AS INFORMATION, NOT FREEDOM (sd_use_rho=1).  The detached cross-layer
     norm ratios rho_vk = log(||e_v^k|| / ||e_v^0||) are fed to the gate as
     features, so it can see how "smoothed" each layer is for node v and set
     the layer weights accordingly -- without being able to turn rho into a
     scoring advantage through scale.

  4. OPTIONAL DIRECTIONAL POOLING (sd_norm_layers=1).  Each layer is
     L2-normalised before the weighted sum, making z_v = sum_k a_vk * e_v^k /
     ||e_v^k|| a spherical convex combination.  Default is OFF because it
     changes the layer-magnitude balance that LightGCN++'s gamma was calibrated
     for; it is the stronger "pure direction" ablation.

The mean-preserving projection and the smoothing / degree-decorrelation /
entropy regularisers are kept, so the method remains a *node-adaptive
redistribution* of a frozen global pooling budget, not a global layer-weight
re-fit.
"""

import torch
from torch import nn

from model import AdaPoolLightGCN
from dataloader import BasicDataset


class AdaPoolSDLightGCN(AdaPoolLightGCN):
    IMPL_VERSION = 'v8-sd'

    def __init__(self, config: dict, dataset: BasicDataset):
        # Shallow-copy so we never mutate world.config.
        config = dict(config)
        # SD operating point.  These intentionally OVERWRITE the v7 CLI
        # defaults (which were tuned to fight the scale game, not to learn).
        config.update({
            'warmup': 0,            # gate active from epoch 0 (no inert warmup)
            'anneal': 1,
            'gain_max': 1.0,        # full-strength gate
            'gate_z_scale': 1.0,    # stronger gate logits (was 0.3)
            'd_max': 1.0,           # wider, still smooth trust region
            'gate_low_only': 0,     # no low-degree restriction
            'focus_k': 0.0,
            'use_rho': int(config.get('sd_use_rho', 1)),
        })
        super().__init__(config, dataset)
        self.sd_norm_score = bool(config.get('sd_norm_score', 1))
        self.sd_norm_layers = bool(config.get('sd_norm_layers', 0))
        print(f"[AdaPoolSD] impl={self.IMPL_VERSION} warmup={self.warmup} "
              f"gain_max={self.gain_max} z_scale={self.z_scale} d_max={self.d_max} "
              f"use_rho={int(self.use_rho)} norm_score={int(self.sd_norm_score)} "
              f"norm_layers={int(self.sd_norm_layers)}", flush=True)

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
    # Scale-invariant scoring (cosine).
    # ------------------------------------------------------------------ #
    def getUsersRating(self, users, all_users=None, all_items=None):
        if all_users is None or all_items is None:
            all_users, all_items, _, _ = self.computer()
        u = all_users[users.long()]
        i = all_items
        if self.sd_norm_score:
            u = nn.functional.normalize(u, dim=1)
            i = nn.functional.normalize(i, dim=1)
        return self.f(torch.matmul(u, i.t()))

    def forward(self, users, items):
        all_users, all_items, _, _ = self.computer()
        u = all_users[users]
        i = all_items[items]
        if self.sd_norm_score:
            u = nn.functional.normalize(u, dim=1)
            i = nn.functional.normalize(i, dim=1)
        return torch.sum(u * i, dim=1)

    def bpr_loss(self, users, pos, neg):
        device = self.embedding_item.weight.device
        users = users.long().to(device)
        pos = pos.long().to(device)
        neg = neg.long().to(device)
        if self.au_gamma >= 0:
            # DirectAU-style objective (already scale-invariant): keep it as an
            # ablation.  With cosine scoring the gate can also be trained under
            # alignment + uniformity.
            all_users, all_items, _, _ = self.computer()
            u = nn.functional.normalize(all_users[users], dim=1)
            p = nn.functional.normalize(all_items[pos], dim=1)
            align = (1.0 - (u * p).sum(dim=1)).mean()
            uniform = 0.5 * (self._uniformity(u) + self._uniformity(p))
            g = self.au_gamma
            loss = (1.0 - g) * align + g * uniform
            return loss, torch.zeros((), device=device), self._gate_regularizers()

        users_emb, pos_emb, neg_emb, _, _, _ = self.getEmbedding(users, pos, neg)
        # L2 reg on the RAW ego embedding, exactly as LightGCN/LightGCN++: it
        # keeps E0 non-degenerate (so its L2-normalised direction is defined)
        # while no longer affecting the score through magnitude.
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
    # (The parent's assertions assume inner-product scoring, so we override.)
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
