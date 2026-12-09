"""Registration likelihood of a particle: truncated chamfer distance between vessel centrelines.

The current frame contributes centreline points (skeleton of p >= 0.5), each weighted by its certainty
1 / (var + v0). The reference contributes a distance map to the centreline of the running fused map.
For a particle with transform A (frame -> canvas), the cost is the weighted mean of min(D(A x), tau) over the
points that land inside the part of the canvas the reference already covers, plus out_penalty times the
uncovered weight fraction; log L = -beta * cost. (Charging uncovered points the full tau would bias every
particle towards the covered area and make the registration drift as the camera moves away.)
tau can be set per call: the particle filter uses a wide truncation (tau_max) in its first annealing layer and
narrows it to tau in the last, a coarse-to-fine schedule that widens the basin of attraction after saccades.
"""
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
        """Centreline points of one frame: (K x 2 tensor (x, y), K weights summing to 1); K may be 0."""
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
        """Truncated distance map to the fused centreline, and the covered-area mask, as 1 x 1 x H x W tensors.
        with_nearest=True also returns (D numpy, (iy, ix) nearest-centreline index maps) for ICP refinement."""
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
        """Truncation for annealing layer `layer` of n_layers (geometric from tau_max down to tau)."""
        if n_layers <= 1:
            return self.tau
        return float(self.tau_max * (self.tau / self.tau_max) ** (layer / (n_layers - 1)))

    def cost(self, A, pts, w, D, V, tau=None):
        """A: N x 2 x 3 (frame -> canvas). Returns N weighted mean truncated distances."""
        tau = self.tau if tau is None else tau
        if len(pts) == 0:
            return torch.zeros(len(A), device=self.device)
        H, W = D.shape[-2:]
        q = G.apply_t(A.float(), pts)                                     # N x K x 2
        grid = G.to_grid(q, H, W)[None]                                   # 1 x N x K x 2
        d = torch.nn.functional.grid_sample(D, grid, align_corners=True, padding_mode="border")[0, 0]
        v = torch.nn.functional.grid_sample(V, grid, align_corners=True, padding_mode="zeros")[0, 0]
        wv = v * w[None]; cov = wv.sum(1)
        return (wv * d.clamp(max=tau)).sum(1) / cov.clamp_min(1e-6) + self.out_penalty * (1 - cov) + tau * (cov < 0.2)

    def loglik(self, A, pts, w, D, V, tau=None):
        """log L = -beta * cost, with beta rescaled by tau / tau_used so that wide early layers are flatter."""
        tau = self.tau if tau is None else tau
        return -self.beta * (self.tau / tau) * self.cost(A, pts, w, D, V, tau)
