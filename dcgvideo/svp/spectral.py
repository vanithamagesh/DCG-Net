"""Detection of heartbeat-locked periodicity in a vein-width series, with a Monte Carlo permutation test.

The statistic is the peak of the normalised Lomb-Scargle periodogram in the cardiac band (handles frames that
were dropped for quality). The null distribution is built by circular block shuffling: blocks shorter than one
heartbeat are permuted, which destroys periodicity at the heart rate but keeps short-range correlation
(registration jitter, blur), so the test is not fooled by smooth noise.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lombscargle

CARDIAC_BAND = (0.8, 2.0)     # Hz (48-120 beats per minute)


def _clean(x, fps):
    x = np.asarray(x, np.float64); t = np.arange(len(x)) / fps
    ok = np.isfinite(x)
    return t[ok], x[ok]


def periodogram(x, fps, fmin=0.3, fmax=None, n=400):
    """Normalised Lomb-Scargle periodogram of a (possibly gappy) series; returns (freqs Hz, power)."""
    t, y = _clean(x, fps)
    fmax = fmax or min(4.0, 0.5 * fps)
    f = np.linspace(fmin, fmax, n)
    if len(y) < 8 or np.std(y) == 0:
        return f, np.zeros_like(f)
    y = y - np.polyval(np.polyfit(t, y, 1), t)                 # remove linear drift
    p = lombscargle(t, y, 2 * np.pi * f, normalize=True)
    return f, p


def band_peak(x, fps, band=CARDIAC_BAND):
    f, p = periodogram(x, fps)
    sel = (f >= band[0]) & (f <= band[1])
    i = np.argmax(p[sel])
    return float(p[sel][i]), float(f[sel][i])


def _block_shuffle(x, block, rng):
    n = len(x); start = rng.integers(n)
    x = np.roll(x, -start)
    blocks = [x[i:i + block] for i in range(0, n, block)]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


def permutation_test(x, fps, n_perm=500, block_s=0.24, band=CARDIAC_BAND, rng=None):
    """Monte Carlo p-value for 'no heartbeat-locked periodicity'. Returns dict(stat, freq, p)."""
    rng = rng or np.random.default_rng(0)
    stat, freq = band_peak(x, fps, band)
    block = max(2, int(round(block_s * fps)))
    x = np.asarray(x, np.float64)
    null = np.array([band_peak(_block_shuffle(x, block, rng), fps, band)[0] for _ in range(n_perm)])
    return {"stat": stat, "freq": freq, "p": float((1 + (null >= stat).sum()) / (1 + n_perm))}


def bandpass_amplitude(x, fps, band=CARDIAC_BAND):
    """Peak-to-peak amplitude (5th-95th percentile) of the band-passed series, relative to its median level."""
    x = np.asarray(x, np.float64); ok = np.isfinite(x)
    if ok.sum() < 8:
        return np.nan
    xi = np.interp(np.arange(len(x)), np.nonzero(ok)[0], x[ok])
    F = np.fft.rfft(xi - xi.mean()); f = np.fft.rfftfreq(len(xi), 1 / fps)
    F[(f < band[0]) | (f > band[1])] = 0
    y = np.fft.irfft(F, len(xi))
    return float((np.percentile(y, 95) - np.percentile(y, 5)) / max(np.median(x[ok]), 1e-6))
