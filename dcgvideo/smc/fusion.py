from __future__ import annotations

import numpy as np
import torch

from .. import geometry as G


class Fusion:
    def __init__(self, canvas_hw, v0=0.01, pooling="linear", clamp=0.02, device="cpu"):
        self.hw = canvas_hw; self.v0 = v0; self.pooling = pooling; self.clamp = clamp; self.device = device
        z = lambda: torch.zeros(canvas_hw, dtype=torch.float64, device=device)
        self.sw, self.swl, self.swp, self.swp2, self.swv = z(), z(), z(), z(), z()

    def add(self, prob, var, valid, A_frame_to_canvas, quality=1.0):
        k = len(A_frame_to_canvas)
        x = torch.from_numpy(np.stack([prob, var, valid.astype(np.float32)])).float()[None].to(self.device).expand(k, -1, -1, -1)
        Ainv = G.invert_t(A_frame_to_canvas.to(self.device).double()).float()
        y = G.warp_t(x.contiguous(), Ainv, self.hw)
        p = y[:, 0].double().clamp(0, 1); v = y[:, 1].double().clamp_min(0)
        inside = (y[:, 2] > 0.999).double()
        w = quality * inside / (v + self.v0) / k
        pc = p.clamp(self.clamp, 1 - self.clamp)
        self.sw += w.sum(0); self.swl += (w * torch.log(pc / (1 - pc))).sum(0)
        self.swp += (w * p).sum(0); self.swp2 += (w * p * p).sum(0); self.swv += (w * v).sum(0)

    def result(self, min_weight=1e-6):
        sw = self.sw.clamp_min(min_weight)
        mean = self.swp / sw
        prob = mean if self.pooling == "linear" else torch.sigmoid(self.swl / sw)
        out = {"prob": prob, "epistemic": self.swv / sw, "temporal": (self.swp2 / sw - mean ** 2).clamp_min(0),
               "coverage": self.sw}
        covered = self.sw > min_weight
        out = {k: torch.where(covered, v, torch.zeros_like(v)).float().cpu().numpy() for k, v in out.items()}
        out["covered"] = covered.cpu().numpy()
        return out
