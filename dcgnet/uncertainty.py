"""Monte Carlo uncertainty for DCG-Net.

Predictive distribution
  Every combination of (model of the ensemble, flip view, dropout draw) is one Monte Carlo sample p_s.
  mean      p = (1/S) sum_s p_s
  total     H[p]                        predictive entropy
  aleatoric E_s H[p_s]                  expected entropy
  epistemic H[p] - E_s H[p_s]           mutual information (BALD)
  With one model, no TTA and dropout = 0 all samples coincide and the epistemic term is zero.

Evaluation (all accumulated image by image, so large datasets such as FIVES fit in memory)
  * calibration: ECE (15 equal-width bins), Brier score, NLL, reliability table, over FOV pixels;
  * uncertainty vs error: AUROC of the uncertainty for detecting misclassified pixels, area under the
    risk-coverage curve (AURC), Spearman correlation of image-mean uncertainty with image Dice;
  * image-level bootstrap confidence intervals for pooled metrics, paired bootstrap for differences;
  * conformal risk control (Angelopoulos et al., 2022) of the vessel false-negative rate;
  * Monte Carlo propagation of segmentation uncertainty to vascular biomarkers.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from skimage.morphology import skeletonize
from torch import nn

EPS = 1e-6
LN2 = float(np.log(2.0))
VIEWS = [(), (-1,), (-2,), (-2, -1)]


def binary_entropy(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def enable_mc_dropout(model):
    """Eval mode (BatchNorm uses running statistics) with dropout layers switched back on."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()
    return model


def has_dropout(model):
    return any(isinstance(m, (nn.Dropout, nn.Dropout2d)) and m.p > 0 for m in model.modules())


@torch.inference_mode()
def mc_predict(models, case, device, samples=1, tta=True, keep=0, seed=0):
    """Monte Carlo predictive distribution for one image.

    models  : list of DCG-Net models (an ensemble; a single model is a list of one)
    samples : dropout draws per model and view (ignored, i.e. 1, for models without dropout)
    keep    : number of probability samples returned for downstream propagation (evenly spaced)
    Returns a dict of H x W float32 maps (mean, variance, total, aleatoric, epistemic), the number of
    samples S and, if keep > 0, an array (keep, H, W) float16 of individual samples.
    """
    x = torch.from_numpy(case.x.transpose(2, 0, 1)).float()[None].to(device)
    views = VIEWS if tta else [()]
    plan = [(m, v, k) for m in models for v in views for k in range(samples if has_dropout(m) else 1)]
    kept_idx = set(np.linspace(0, len(plan) - 1, keep).round().astype(int).tolist()) if keep else set()
    s1 = s2 = se = None; kept = []
    torch.manual_seed(seed)
    for j, (m, dims, _) in enumerate(plan):
        enable_mc_dropout(m)
        xv = torch.flip(x, dims) if dims else x
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
            p = torch.sigmoid(m(xv)["logits"].float())
        p = (torch.flip(p, dims) if dims else p)[0, 0].cpu().numpy().astype(np.float64)
        h = binary_entropy(p)
        s1, s2, se = (p, p * p, h) if s1 is None else (s1 + p, s2 + p * p, se + h)
        if j in kept_idx: kept.append(p.astype(np.float16))
    n = len(plan); mean = s1 / n
    total = binary_entropy(mean); aleatoric = se / n
    out = dict(mean=mean, variance=np.maximum(s2 / n - mean ** 2, 0), total=total, aleatoric=aleatoric,
               epistemic=np.maximum(total - aleatoric, 0))
    out = {k: v.astype(np.float32) for k, v in out.items()}
    out["n_samples"] = n
    if keep: out["samples"] = np.stack(kept)
    return out


# ---------------------------------------------------------------- calibration and uncertainty quality
class Accumulator:
    """Streaming calibration and uncertainty-error statistics over the FOV pixels of many images."""

    def __init__(self, threshold, bins=15, ubins=1000):
        self.t, self.bins, self.ubins = threshold, bins, ubins
        self.cnt = np.zeros(bins); self.sp = np.zeros(bins); self.sy = np.zeros(bins)
        self.brier = self.nll = self.n = 0.0
        self.err_hist = {}; self.ok_hist = {}; self.images = []

    def add(self, case, pred, threshold=None):
        """pred: output of mc_predict (or a dict with at least 'mean')."""
        t = self.t if threshold is None else threshold
        v = case.fov > 0; y = case.target[v] > 0; p = pred["mean"][v].astype(np.float64)
        b = np.minimum((p * self.bins).astype(int), self.bins - 1)
        self.cnt += np.bincount(b, minlength=self.bins); self.sp += np.bincount(b, p, self.bins); self.sy += np.bincount(b, y, self.bins)
        self.brier += float(((p - y) ** 2).sum()); pc = np.clip(p, EPS, 1 - EPS)
        self.nll += float(-(y * np.log(pc) + (~y) * np.log(1 - pc)).sum()); self.n += p.size
        err = (p >= t) != y; row = {"case": case.id, "dice": dice(p >= t, y)}
        for k in ("total", "aleatoric", "epistemic", "variance"):
            if k not in pred: continue
            u = pred[k][v]; hi = 0.25 if k == "variance" else LN2
            ub = np.minimum((u / hi * self.ubins).astype(int), self.ubins - 1)
            self.err_hist.setdefault(k, np.zeros(self.ubins)); self.ok_hist.setdefault(k, np.zeros(self.ubins))
            self.err_hist[k] += np.bincount(ub[err], minlength=self.ubins); self.ok_hist[k] += np.bincount(ub[~err], minlength=self.ubins)
            row[f"mean_{k}"] = float(u.mean())
        self.images.append(row)

    def summary(self):
        nz = self.cnt > 0
        ece = float((np.abs(self.sp[nz] - self.sy[nz])).sum() / self.n)
        out = dict(ece=ece, brier=self.brier / self.n, nll=self.nll / self.n, pixels=int(self.n),
                   reliability=[dict(lo=i / self.bins, hi=(i + 1) / self.bins, n=int(self.cnt[i]),
                                     confidence=float(self.sp[i] / self.cnt[i]), frequency=float(self.sy[i] / self.cnt[i]))
                                for i in range(self.bins) if self.cnt[i] > 0])
        for k in self.err_hist:
            e, o = self.err_hist[k], self.ok_hist[k]
            out[f"{k}_error_auroc"] = hist_auroc(e, o)
            out[f"{k}_aurc"] = hist_aurc(e, o)
            d = np.array([r["dice"] for r in self.images]); u = np.array([r[f"mean_{k}"] for r in self.images])
            out[f"{k}_image_spearman_vs_dice"] = float(spearmanr(u, d).correlation) if len(d) > 2 else float("nan")
        return out


def dice(b, y):
    return float(2 * (b & y).sum() / (b.sum() + y.sum() + 1e-12))


def hist_auroc(pos, neg):
    """AUROC of a score for separating 'pos' from 'neg' from binned score counts (ties count one half)."""
    P, N = pos.sum(), neg.sum()
    if P == 0 or N == 0: return float("nan")
    neg_below = np.cumsum(neg) - neg
    return float(((pos * neg_below).sum() + 0.5 * (pos * neg).sum()) / (P * N))


def hist_aurc(err, ok):
    """Area under the risk-coverage curve: pixels retained from the least to the most uncertain."""
    n = np.cumsum(err + ok); e = np.cumsum(err); m = n > 0
    if not m.any(): return float("nan")
    cov = n[m] / n[-1]; risk = e[m] / n[m]
    return float(np.trapezoid(risk, cov) if hasattr(np, "trapezoid") else np.trapz(risk, cov))


# ---------------------------------------------------------------- bootstrap over images
def _metric(c, name):
    tp, fp, fn, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]; e = 1e-12
    return {"f1": 2 * tp / (2 * tp + fp + fn + e), "sensitivity": tp / (tp + fn + e), "specificity": tn / (tn + fp + e),
            "accuracy": (tp + tn) / (tp + fp + fn + tn + e), "iou": tp / (tp + fp + fn + e),
            "thin_recall": c[..., 4] / np.maximum(c[..., 5], 1)}[name]


def _count_matrix(cnts):
    return np.array([[c["tp"], c["fp"], c["fn"], c["tn"], c.get("thin_tp", 0), c.get("thin_n", 0)] for c in cnts], dtype=np.float64)


def bootstrap_ci(cnts, metrics=("f1", "sensitivity", "specificity", "accuracy", "thin_recall"), n=10000, alpha=0.05, seed=0):
    """Percentile CI of pooled metrics, resampling images with replacement. cnts: list of engine.counts dicts."""
    C = _count_matrix(cnts); rng = np.random.default_rng(seed); idx = rng.integers(0, len(C), (n, len(C)))
    B = C[idx].sum(1); full = C.sum(0)
    return {m: dict(estimate=float(_metric(full, m)), lo=float(np.quantile(_metric(B, m), alpha / 2)),
                    hi=float(np.quantile(_metric(B, m), 1 - alpha / 2))) for m in metrics}


def paired_bootstrap(cnts_a, cnts_b, metric="f1", n=10000, alpha=0.05, seed=0):
    """Difference of a pooled metric between two methods evaluated on the same images (A - B)."""
    A, Bm = _count_matrix(cnts_a), _count_matrix(cnts_b); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(A), (n, len(A))); d = _metric(A[idx].sum(1), metric) - _metric(Bm[idx].sum(1), metric)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return dict(difference=float(_metric(A.sum(0), metric) - _metric(Bm.sum(0), metric)), lo=float(np.quantile(d, alpha / 2)),
                hi=float(np.quantile(d, 1 - alpha / 2)), p_value=float(min(1.0, p)))


# ---------------------------------------------------------------- conformal risk control
def fnr_curve(prob, case, grid, region="all"):
    """False-negative rate of the mask {p >= t} for each t in grid (non-decreasing in t)."""
    ref = (case.thin if region == "thin" else case.target) > 0
    p = np.sort(prob[ref & (case.fov > 0)])
    if p.size == 0: return np.zeros(len(grid))
    return np.searchsorted(p, grid, side="left") / p.size


def conformal_threshold(probs, cases, alpha=0.1, region="all", grid=None):
    """Largest threshold t with (n/(n+1)) mean_i FNR_i(t) + 1/(n+1) <= alpha (loss bounded by B = 1).
    Then E[FNR] <= alpha on an exchangeable new image. Returns (t, calibration mean FNR) or (None, None)."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2) if grid is None else np.asarray(grid)
    L = np.stack([fnr_curve(probs[c.id], c, grid, region) for c in cases]); n = len(cases)
    ok = n / (n + 1) * L.mean(0) + 1 / (n + 1) <= alpha
    if not ok.any(): return None, None
    j = np.nonzero(ok)[0].max(); return float(grid[j]), float(L[:, j].mean())


# ---------------------------------------------------------------- biomarkers and their Monte Carlo propagation
def box_counting_dimension(mask):
    s = mask.astype(bool)
    if s.sum() < 2: return float("nan")
    k = int(np.log2(min(s.shape))) - 1; sizes = 2 ** np.arange(1, k); counts = []
    for b in sizes:
        H, W = (s.shape[0] // b) * b, (s.shape[1] // b) * b
        counts.append(s[:H, :W].reshape(H // b, b, W // b, b).any((1, 3)).sum())
    return float(-np.polyfit(np.log(sizes), np.log(np.maximum(counts, 1)), 1)[0])


def biomarkers(mask, fov):
    """Image-level vascular descriptors of a binary vessel mask (pixels; no physical calibration)."""
    m = mask.astype(bool) & (fov > 0); sk = skeletonize(m); L = int(sk.sum())
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
    return dict(vessel_density=float(m.sum() / max((fov > 0).sum(), 1)), skeleton_length=L,
                mean_width=float(m.sum() / max(L, 1)), branch_points=int((sk & (nb >= 3)).sum()),
                end_points=int((sk & (nb == 1)).sum()), fractal_dimension=box_counting_dimension(sk))


def propagate_biomarkers(samples, fov, threshold, alpha=0.05):
    """Monte Carlo propagation: biomarkers of every thresholded sample -> mean, SD and (1 - alpha) interval."""
    vals = [biomarkers(s.astype(np.float32) >= threshold, fov) for s in samples]
    out = {}
    for k in vals[0]:
        a = np.array([v[k] for v in vals], dtype=np.float64)
        out[k] = dict(mean=float(np.nanmean(a)), sd=float(np.nanstd(a, ddof=1)) if len(a) > 1 else 0.0,
                      lo=float(np.nanquantile(a, alpha / 2)), hi=float(np.nanquantile(a, 1 - alpha / 2)))
    return out
