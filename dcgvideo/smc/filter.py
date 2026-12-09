from __future__ import annotations

import numpy as np
import torch

from .. import geometry as G


def systematic_resample(weights, n, rng):
    w = np.asarray(weights, np.float64); w = w / w.sum()
    pos = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(np.cumsum(w), pos), len(w) - 1)


class ParticleFilter:
    def __init__(self, center, n=256, sigma=(3.0, 3.0, 0.012, 0.008), p_jump=0.05, jump_scale=6.0,
                 n_anneal=3, shrink=0.4, ess_frac=0.5, seed=0, device="cpu", prior_sd=(np.inf, np.inf, 0.15, 0.08)):
        self.center = center; self.n = n; self.sigma = np.asarray(sigma, np.float64)
        self.prior_sd = np.asarray(prior_sd, np.float64)
        self.p_jump, self.jump_scale, self.n_anneal, self.shrink, self.ess_frac = p_jump, jump_scale, n_anneal, shrink, ess_frac
        self.rng = np.random.default_rng(seed); self.device = device
        self.reset(np.zeros(4))

    def reset(self, theta0, spread=0.0):
        self.theta = np.tile(np.asarray(theta0, np.float64), (self.n, 1))
        if spread:
            self.theta += self.rng.normal(0, spread * self.sigma, self.theta.shape)
        self.logw = np.full(self.n, -np.log(self.n))

    @property
    def weights(self):
        w = np.exp(self.logw - self.logw.max()); return w / w.sum()

    def ess(self):
        w = self.weights; return float(1.0 / np.sum(w ** 2))

    def matrices(self, theta=None, pad=(0.0, 0.0)):
        th = torch.tensor(self.theta if theta is None else theta, dtype=torch.float64)
        A = G.similarity_t(th, self.center)
        A[:, 0, 2] += pad[0]; A[:, 1, 2] += pad[1]
        return A.to(self.device)

    def log_prior(self, theta=None):
        th = self.theta if theta is None else theta
        return -0.5 * np.sum((th / self.prior_sd) ** 2, axis=-1)

    def _resample(self):
        idx = systematic_resample(self.weights, self.n, self.rng)
        self.theta = self.theta[idx]; self.logw = np.full(self.n, -np.log(self.n))

    def predict(self):
        eps = self.rng.normal(0, 1, self.theta.shape) * self.sigma
        jump = self.rng.random(self.n) < self.p_jump
        eps[jump] *= self.jump_scale
        self.theta = self.theta + eps

    def update(self, loglik_fn, pad=(0.0, 0.0)):
        L = self.n_anneal + 1
        betas = np.linspace(1.0, self.n_anneal, self.n_anneal) / L
        for m, beta in enumerate(betas):
            ll = loglik_fn(self.matrices(pad=pad), m, L).double().cpu().numpy() + self.log_prior()
            self.logw = self.logw + beta * ll
            self._resample()
            self.theta = self.theta + self.rng.normal(0, 1, self.theta.shape) * self.sigma * self.shrink ** (m + 1)
        ll = loglik_fn(self.matrices(pad=pad), L - 1, L).double().cpu().numpy() + self.log_prior()
        self.logw = self.logw + ll
        self.logw -= self.logw.max()
        ess = self.ess()
        if ess < self.ess_frac * self.n:
            self._resample()
        return {"ess": ess, "max_loglik": float(ll.max())}

    def rescue(self, cost_fn, radius=48.0, step=3.0, keep=16, pad=(0.0, 0.0)):
        est = self.estimate(); g = np.arange(-radius, radius + 1e-9, step)
        dx, dy = np.meshgrid(g, g); cand = np.tile(est, (dx.size, 1)); cand[:, 0] += dx.ravel(); cand[:, 1] += dy.ravel()
        c = cost_fn(self.matrices(cand, pad=pad)).double().cpu().numpy() - self.log_prior(cand) / 1e3
        best = cand[np.argsort(c)[:keep]]
        self.theta = best[self.rng.integers(keep, size=self.n)] + self.rng.normal(0, 1, (self.n, 4)) * self.sigma * 0.5
        self.logw = np.full(self.n, -np.log(self.n))
        return float(c.min())

    def estimate(self):
        return (self.weights[:, None] * self.theta).sum(0)

    def draw(self, k):
        return systematic_resample(self.weights, k, self.rng)
