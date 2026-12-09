"""VideoSMC: per-frame Monte Carlo vessel probabilities -> particle-filter registration -> fused vessel map with
uncertainty -> Monte Carlo vein-width series for SVP analysis.

Processing order: the reference frame first (it defines the canvas), then forward to the last frame, then
backward from the reference to the first frame (the filter is restarted at the reference for the backward pass).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from dcgnet.data import fov_from_image

from .. import geometry as G
from ..quality import frame_quality, relative_scores
from ..svp.disc import locate_disc
from ..svp.width import build_profiles, soft_widths, width_series
from .filter import ParticleFilter
from .fusion import Fusion
from .likelihood import ChamferLikelihood
from .refine import icp_refine


@dataclass
class SMCConfig:
    n_particles: int = 256
    fusion_particles: int = 0         # particles drawn per frame for mixture fusion; 0 = fuse at the weighted-mean
                                      #   estimate (sharper; registration uncertainty then enters only via `temporal`)
    width_draws: int = 16             # Monte Carlo draws of the width series (dropout sample x particle)
    pad: float = 0.25                 # canvas margin, fraction of the frame size, for frames that drift away
    sigma: tuple = (3.0, 3.0, 0.008, 0.004)
    prior_sd: tuple = (float("inf"), float("inf"), 0.15, 0.08)   # prior on rotation / log-scale vs the reference
    icp_iters: int = 8                # trimmed ICP refinement of the particle cloud after each update (0 = off)
    p_jump: float = 0.05
    jump_scale: float = 6.0
    n_anneal: int = 3
    beta: float = 12.0
    tau: float = 6.0
    tau_max: float = 24.0             # truncation of the first (coarse) annealing layer
    gate_abs: float = 0.75            # a frame is fused only if its registration cost is below
    gate_mult: float = 1.75           #   max(gate_abs, gate_mult * running median of the registration costs)
    rescue_radius: float = 48.0       # translation grid search (px) when the cost is above the gate
    ref_update_every: int = 1         # rebuild the reference distance map every k frames
    pooling: str = "linear"          # fusion pooling: "linear" or "logodds" (see smc.fusion)
    anchor_weight: float = 5.0        # weight of the reference frame in the fused map, relative to other frames:
                                      #   it anchors the canvas so that small registration errors cannot accumulate
    min_quality: float = 0.05
    fps: float = 25.0
    seed: int = 0
    device: str = "cpu"
    extra: dict = field(default_factory=dict)


class VideoSMC:
    """predict_fn(frame uint8 H x W x 3) -> dict(mean, var[, samples K x H x W]) (see dcgvideo.predictors)."""

    def __init__(self, predict_fn, cfg=SMCConfig()):
        self.predict_fn, self.cfg = predict_fn, cfg

    def run(self, frames, ref_idx=None, valid=None, disc=None, with_widths=True, log=None):
        cfg = self.cfg; T = len(frames); H, W = frames[0].shape[:2]
        rng = np.random.default_rng(cfg.seed)
        valid = [fov_from_image(f) for f in frames] if valid is None else list(valid)
        q_raw = [frame_quality(f, v)["score"] for f, v in zip(frames, valid)]
        q = relative_scores(q_raw, cfg.min_quality)
        ref = int(np.argmax(q)) if ref_idx is None else int(ref_idx)
        px, py = cfg.pad * W, cfg.pad * H
        canvas = (int(round(H + 2 * py)), int(round(W + 2 * px)))
        lik = ChamferLikelihood(cfg.beta, cfg.tau, cfg.tau_max, device=cfg.device)
        fus = Fusion(canvas, pooling=cfg.pooling, device=cfg.device)
        center = (W / 2, H / 2)
        theta = np.full((T, 4), np.nan); ess = np.full(T, np.nan); cost = np.full(T, np.nan)
        fused = np.zeros(T, bool); rescued = np.zeros(T, bool); preds = {}; observed = []

        def pred(t):                      # only the reference frame's prediction is kept (memory on long videos)
            if t == ref:
                if ref not in preds:
                    preds[ref] = self.predict_fn(frames[ref])
                return preds[ref]
            return self.predict_fn(frames[t])

        # ---- reference frame defines the canvas
        p0 = pred(ref); A_id = torch.tensor([[[1.0, 0, px], [0, 1.0, py]]], dtype=torch.float64)
        fus.add(p0["mean"], p0["var"], valid[ref], A_id, quality=cfg.anchor_weight * max(q[ref], 1e-3)); theta[ref] = 0; fused[ref] = True
        D, V, NN = lik.reference(*self._ref_maps(fus), with_nearest=True)

        # ---- Monte Carlo width draws: profiles on the reference frame, followed through the video
        widths = None
        if with_widths:
            disc = disc or locate_disc(frames[ref], valid[ref])
            prof = build_profiles(p0["mean"], disc)
            widths = np.full((T, cfg.width_draws), np.nan); widths_mean = np.full((T, len(prof.points)), np.nan)
            coords_ref = prof.sample_coords() if len(prof.points) else None

        pf = ParticleFilter(center, cfg.n_particles, cfg.sigma, cfg.p_jump, cfg.jump_scale, cfg.n_anneal,
                            seed=cfg.seed, device=cfg.device, prior_sd=cfg.prior_sd)

        def record_widths(t, p):
            if not with_widths or coords_ref is None:
                return
            idx = pf.draw(cfg.width_draws)
            samples = p.get("samples")
            for s, i in enumerate(idx):
                A = G.similarity(pf.theta[i], center)                          # frame -> reference
                c = G.apply(G.invert(A), coords_ref.reshape(-1, 2)).reshape(coords_ref.shape)
                m = samples[s % len(samples)] if samples is not None and len(samples) else p["mean"]
                ws = soft_widths(m, prof, c)
                widths[t, s] = np.nanmedian(ws) if np.isfinite(ws).any() else np.nan
            A = G.similarity(pf.estimate(), center)
            c = G.apply(G.invert(A), coords_ref.reshape(-1, 2)).reshape(coords_ref.shape)
            widths_mean[t] = soft_widths(p["mean"], prof, c)

        record_widths(ref, p0)
        for order in (range(ref + 1, T), range(ref - 1, -1, -1)):
            pf.reset(np.zeros(4))
            for n, t in enumerate(order):
                p = pred(t)
                pts, w = lik.frame_points(p["mean"], p["var"], valid[t], rng)
                pf.predict()
                gate = max(cfg.gate_abs, cfg.gate_mult * float(np.median(observed))) if observed else np.inf
                if len(pts) >= 10 and q[t] > 0:
                    ll = lambda A, m, L: lik.loglik(A, pts, w, D, V, lik.tau_at(m, L))
                    est_cost = lambda: float(lik.cost(pf.matrices(pf.estimate()[None], pad=(px, py)), pts, w, D, V)[0])
                    pts_np, w_np = pts.cpu().numpy().astype(np.float64), w.cpu().numpy().astype(np.float64)

                    def refine(tau0):
                        """ICP move: refine the weighted-mean particle and shift the cloud by the same change."""
                        if not cfg.icp_iters:
                            return
                        th0 = pf.estimate(); A0 = G.similarity(th0, center); A0[:, 2] += (px, py)
                        A1 = icp_refine(A0, pts_np, w_np, NN[1], NN[0], (tau0, 2.0), cfg.icp_iters)
                        A1[:, 2] -= (px, py)
                        th1 = G.params_from_matrix(A1, center)
                        c0 = est_cost(); old_theta = pf.theta.copy(); pf.theta = pf.theta + (th1 - th0)
                        if est_cost() > c0:
                            pf.theta = old_theta
                    diag = pf.update(ll, pad=(px, py)); refine(cfg.tau); ess[t] = diag["ess"]; c = est_cost()
                    if (c > gate or not observed) and cfg.rescue_radius > 0:   # lost track (saccade), or no cost
                        # statistics yet: re-seed by grid search and refine, keep whichever registration is better
                        saved = (pf.theta.copy(), pf.logw.copy(), diag)
                        pf.rescue(lambda A: lik.cost(A, pts, w, D, V, cfg.tau_max), cfg.rescue_radius, pad=(px, py))
                        refine(cfg.tau_max / 2)
                        diag2 = pf.update(ll, pad=(px, py)); refine(cfg.tau); c2 = est_cost()
                        if c2 < c:                                     # keep the rescued particles only if better
                            c, diag, rescued[t] = c2, diag2, True
                        else:
                            pf.theta, pf.logw, diag = saved
                        ess[t] = diag["ess"]
                    cost[t] = c; observed.append(c)
                theta[t] = pf.estimate()
                if q[t] > 0 and np.isfinite(cost[t]) and cost[t] <= gate:
                    th = pf.theta[pf.draw(cfg.fusion_particles)] if cfg.fusion_particles else pf.estimate()[None]
                    fus.add(p["mean"], p["var"], valid[t], pf.matrices(th, pad=(px, py)), quality=q[t])
                    fused[t] = True
                    if (n + 1) % cfg.ref_update_every == 0:
                        D, V, NN = lik.reference(*self._ref_maps(fus), with_nearest=True)
                record_widths(t, p)
                if log and t % 25 == 0:
                    log(f"frame {t}/{T}: ess {ess[t]:.0f}, quality {q[t]:.2f}")

        res = fus.result()
        sl = (slice(int(round(py)), int(round(py)) + H), slice(int(round(px)), int(round(px)) + W))
        out = {"canvas": res, "ref_idx": ref, "theta": theta, "A": np.stack([G.similarity(th, center) for th in theta]),
               "ess": ess, "cost": cost, "fused": fused, "rescued": rescued, "quality": q, "pad": (px, py),
               "fused_ref": {k: v[sl] for k, v in res.items()}, "ref_prob": preds[ref]["mean"], "ref_var": preds[ref]["var"]}
        if with_widths:
            out.update(widths=widths, widths_mean=widths_mean, width_series=width_series(widths_mean), disc=disc,
                       n_profiles=len(prof.points))
        return out

    @staticmethod
    def _ref_maps(fus):
        r = fus.result()
        return r["prob"], r["covered"]
