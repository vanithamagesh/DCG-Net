from __future__ import annotations

import numpy as np
from skimage.morphology import skeletonize

from dcgnet.uq import brier_score, error_detection_auroc, expected_calibration_error, risk_coverage


def dice(pred, gt, valid=None):
    pred = pred.astype(bool); gt = gt.astype(bool)
    if valid is not None:
        pred, gt = pred & valid, gt & valid
    s = pred.sum() + gt.sum()
    return float(2 * (pred & gt).sum() / s) if s else 1.0


def cldice(pred, gt, valid=None):
    pred = pred.astype(bool); gt = gt.astype(bool)
    if valid is not None:
        pred, gt = pred & valid, gt & valid
    sp, sg = skeletonize(pred), skeletonize(gt)
    tprec = (sp & gt).sum() / max(sp.sum(), 1); tsens = (sg & pred).sum() / max(sg.sum(), 1)
    return float(2 * tprec * tsens / max(tprec + tsens, 1e-12))


def flicker(probs, A, valid=None):
    import torch
    from . import geometry as G
    vals = []
    for t in range(1, len(probs)):
        if not (np.isfinite(A[t]).all() and np.isfinite(A[t - 1]).all()):
            continue
        M = G.compose(G.invert(A[t - 1]), A[t])
        x = torch.from_numpy(np.stack([probs[t - 1], np.ones_like(probs[t - 1])]))[None].float()
        y = G.warp_t(x, torch.tensor(M[None]), probs[t].shape)[0].numpy()
        m = y[1] > 0.999
        if valid is not None:
            m &= valid[t]
        if m.any():
            vals.append(float(np.abs(y[0][m] - probs[t][m]).mean()))
    return float(np.mean(vals)) if vals else float("nan")


def hierarchical_bootstrap(values, groups, n_boot=2000, stat=np.mean, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, np.float64); groups = np.asarray(groups)
    ug = np.unique(groups); idx = {g: np.nonzero(groups == g)[0] for g in ug}
    boots = np.empty(n_boot)
    for b in range(n_boot):
        gs = rng.choice(ug, len(ug), replace=True)
        sample = np.concatenate([values[rng.choice(idx[g], len(idx[g]), replace=True)] for g in gs])
        boots[b] = stat(sample)
    return float(stat(values)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))
