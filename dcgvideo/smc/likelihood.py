from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from .. import geometry as G


class ChamferLikelihood:
    def __init__(self, beta=12.0, tau=6.0, tau_max=24.0, max_points=1500, threshold=0.5, v0=0.01, out_penalty=1.0,
                 device="cpu"):
        self.beta, self.tau, self.tau_max, self.out_penalty = beta, tau, tau_max, out_penalty
        self.max_points, self.threshold, self.v0, self.device = max_points, threshold, v0, device

    def frame_points(self, prob, var=None, valid=None, rng=None):
        m = prob >= self.threshold
        if valid is not None:
            m &= valid
        sk = skeletonize(m); ys, xs = np.nonzero(sk)
        if len(xs) > self.max_points:
            rng = rng or np.random.default_rng(0)
            k = rng.choice(len(xs), self.max_points, replace=False); ys, xs = ys[k], xs[k]
        w = np.ones(len(xs)) if var is None else 1.0 / (var[ys, xs] + self.v0)
        w = w / max(w.sum(), 1e-12)
        pts = torch.tensor(np.stack([xs, ys], 1), dtype=torch.float32, device=self.device)
        return pts, torch.tensor(w, dtype=torch.float32, device=self.device)

    def reference(self, fused_prob, covered, with_nearest=False):
        sk = skeletonize((fused_prob >= self.threshold) & covered)
        if sk.any():
            Dn, near = ndi.distance_transform_edt(~sk, return_indices=True)
        else:
            Dn = np.full(fused_prob.shape, self.tau_max); near = np.indices(fused_prob.shape)
        D = np.minimum(Dn, self.tau_max).astype(np.float32)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32))[None, None].to(self.device)
        if with_nearest:
            return t(D), t(covered.astype(np.float32)), (Dn, near)
        return t(D), t(covered.astype(np.float32))

    def tau_at(self, layer, n_layers):
        if n_layers <= 1:
            return self.tau
        return float(self.tau_max * (self.tau / self.tau_max) ** (layer / (n_layers - 1)))

    def cost(self, A, pts, w, D, V, tau=None):
        tau = self.tau if tau is None else tau
        if len(pts) == 0:
            return torch.zeros(len(A), device=self.device)
        H, W = D.shape[-2:]
        q = G.apply_t(A.float(), pts)
        grid = G.to_grid(q, H, W)[None]
        d = torch.nn.functional.grid_sample(D, grid, align_corners=True, padding_mode="border")[0, 0]
        v = torch.nn.functional.grid_sample(V, grid, align_corners=True, padding_mode="zeros")[0, 0]
        wv = v * w[None]; cov = wv.sum(1)
        return (wv * d.clamp(max=tau)).sum(1) / cov.clamp_min(1e-6) + self.out_penalty * (1 - cov) + tau * (cov < 0.2)

    def loglik(self, A, pts, w, D, V, tau=None):
        tau = self.tau if tau is None else tau
        return -self.beta * (self.tau / tau) * self.cost(A, pts, w, D, V, tau)
