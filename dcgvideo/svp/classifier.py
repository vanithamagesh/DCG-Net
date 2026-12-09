"""SVP probability with uncertainty from Monte Carlo width samples.

Input per video: widths W of shape T x S, i.e. S Monte Carlo draws (a dropout sample x a particle drawn by
weight) of the vein-width series. Each draw is analysed separately, so the spread of the features over draws
carries the segmentation and registration uncertainty into the SVP decision.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .spectral import CARDIAC_BAND, bandpass_amplitude, band_peak, permutation_test

FEATURES = ["log_peak_median", "log_peak_iqr", "frac_significant", "amp_median", "amp_iqr", "valid_frac"]


def analyse_draws(W, fps, n_perm=200, band=CARDIAC_BAND, seed=0):
    """W: T x S -> dict with per-draw statistics, the feature vector and a 95% interval of the relative amplitude."""
    W = np.asarray(W, np.float64)
    rng = np.random.default_rng(seed)
    peaks, ps, amps, freqs = [], [], [], []
    for s in range(W.shape[1]):
        x = W[:, s]
        if np.isfinite(x).sum() < 8:
            continue
        r = permutation_test(x, fps, n_perm, band=band, rng=rng) if n_perm else dict(zip(("stat", "freq"), band_peak(x, fps, band)), p=np.nan)
        peaks.append(r["stat"]); ps.append(r["p"]); freqs.append(r["freq"]); amps.append(bandpass_amplitude(x, fps, band))
    if not peaks:
        return {"features": np.full(len(FEATURES), np.nan), "amp_ci": (np.nan, np.nan), "freq": np.nan, "n_draws": 0}
    lp = np.log(np.asarray(peaks) + 1e-6); amps = np.asarray(amps); ps = np.asarray(ps)
    iqr = lambda a: float(np.subtract(*np.nanpercentile(a, [75, 25])))
    feats = np.array([np.median(lp), iqr(lp), float(np.nanmean(ps < 0.05)) if np.isfinite(ps).any() else np.nan,
                      np.nanmedian(amps), iqr(amps), float(np.isfinite(W).mean())])
    return {"features": feats, "amp_ci": tuple(np.nanpercentile(amps, [2.5, 97.5])), "freq": float(np.median(freqs)),
            "p_values": ps, "n_draws": len(peaks)}


class SVPClassifier:
    """Standardised logistic regression on the Monte Carlo features (well calibrated for few features)."""

    def __init__(self, C=1.0):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))

    def fit(self, F, y):
        F = np.nan_to_num(np.asarray(F, np.float64)); self.model.fit(F, np.asarray(y).astype(int)); return self

    def predict_proba(self, F):
        return self.model.predict_proba(np.nan_to_num(np.asarray(F, np.float64)))[:, 1]
