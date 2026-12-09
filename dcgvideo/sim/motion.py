"""Monte Carlo camera paths for handheld fundus video.

A path is a sequence of similarity parameters theta_t = (tx, ty, angle, log_scale) of the camera relative to
frame 0, in output-frame pixels. Each component follows an Ornstein-Uhlenbeck random walk (slow drift that
returns towards the aiming point) plus rare saccade-like jumps drawn from a wider Gaussian.
`fit_motion_prior` estimates the same parameters from registered real videos, so that the simulator can be
matched to RVD motion statistics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class MotionPrior:
    sigma: tuple = (2.0, 2.0, 0.006, 0.004)   # per-frame innovation SD of (tx px, ty px, angle rad, log scale)
    rho: float = 0.98                          # OU persistence (1 = pure random walk)
    p_jump: float = 0.03                       # probability of a saccade per frame
    jump_scale: float = 8.0                    # saccade SD as a multiple of sigma
    tremor_hz: float = 9.0                     # physiological hand tremor frequency
    tremor_px: float = 0.8                     # tremor amplitude (px)

    def to_dict(self):
        return asdict(self)


def sample_path(T, rng, prior=MotionPrior(), fps=25.0):
    """Returns params (T, 4), with params[0] = 0."""
    sig = np.asarray(prior.sigma, np.float64)
    th = np.zeros((T, 4))
    for t in range(1, T):
        step = rng.normal(0, sig)
        if rng.random() < prior.p_jump:
            step = rng.normal(0, sig * prior.jump_scale)
        th[t] = prior.rho * th[t - 1] + step
    phase = rng.uniform(0, 2 * np.pi, 2); tt = np.arange(T) / fps
    th[:, 0] += prior.tremor_px * np.sin(2 * np.pi * prior.tremor_hz * tt + phase[0])
    th[:, 1] += prior.tremor_px * np.sin(2 * np.pi * prior.tremor_hz * tt + phase[1])
    return th - th[0]


def fit_motion_prior(paths, jump_k=4.0):
    """Estimate a MotionPrior from registered parameter sequences (list of (T, 4) arrays).
    Innovations are robustly scaled (median absolute deviation); steps beyond jump_k robust SDs are saccades."""
    d = np.concatenate([np.diff(np.asarray(p, np.float64), axis=0) for p in paths if len(p) > 1])
    mad = 1.4826 * np.median(np.abs(d - np.median(d, 0)), 0) + 1e-9
    jumps = (np.abs(d) > jump_k * mad).any(1)
    big = d[jumps]
    scale = float(np.median(np.abs(big) / mad)) if len(big) else 8.0
    # persistence from the lag-1 autocorrelation of positions about each path's mean
    num = den = 0.0
    for p in paths:
        p = np.asarray(p, np.float64)[:, :2]; p = p - p.mean(0)
        num += float((p[1:] * p[:-1]).sum()); den += float((p[:-1] ** 2).sum())
    rho = float(np.clip(num / den, 0.5, 1.0)) if den > 0 else 0.98
    return MotionPrior(sigma=tuple(float(s) for s in mad), rho=rho, p_jump=float(jumps.mean()),
                       jump_scale=max(scale, 2.0), tremor_px=0.0)
