import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcgvideo.svp.spectral import CARDIAC_BAND, band_peak, periodogram

CANDIDATES = ["median_series_peak", "profile_peak_max", "profile_peak_p90", "profile_peak_mean", "pooled_periodogram_peak", "pc1_peak", "profile_peak_fap"]


def clean_columns(W, min_valid=0.8):
    W = np.asarray(W, np.float64)
    if W.ndim != 2 or W.shape[0] < 16:
        return None
    ok = np.isfinite(W).mean(0) >= min_valid
    W = W[:, ok]
    if W.shape[1] == 0:
        return None
    idx = np.arange(W.shape[0])
    for j in range(W.shape[1]):
        m = np.isfinite(W[:, j]); W[:, j] = np.interp(idx, idx[m], W[m, j])
    return W[:, W.std(0) > 0]


def scores(W, fps, band=CARDIAC_BAND):
    out = {k: np.nan for k in CANDIDATES}
    W = clean_columns(W)
    if W is None or W.shape[1] == 0:
        return out
    peaks = np.array([band_peak(W[:, j], fps, band)[0] for j in range(W.shape[1])])
    out["median_series_peak"] = band_peak(np.median(W - W.mean(0), 1), fps, band)[0]
    out["profile_peak_max"] = float(peaks.max()); out["profile_peak_p90"] = float(np.percentile(peaks, 90)); out["profile_peak_mean"] = float(peaks.mean())
    n = W.shape[0]; trials = max(1.0, (band[1] - band[0]) * n / fps) * W.shape[1]
    single = np.clip((1.0 - peaks.max()) ** ((n - 3) / 2.0), 1e-300, 1.0 - 1e-12)
    out["profile_peak_fap"] = float(-np.log10(max(-np.expm1(trials * np.log1p(-single)), 1e-300)))
    P = np.array([periodogram(W[:, j], fps)[1] for j in range(W.shape[1])]); f = periodogram(W[:, 0], fps)[0]
    sel = (f >= band[0]) & (f <= band[1]); out["pooled_periodogram_peak"] = float(P.mean(0)[sel].max())
    Z = (W - W.mean(0)) / W.std(0)
    u, s, _ = np.linalg.svd(Z, full_matrices=False)
    out["pc1_peak"] = band_peak(u[:, 0] * s[0], fps, band)[0]
    return out


FPS = None


def load(run_dir):
    rows = list({r["video"]: r for r in (json.loads(l) for l in open(Path(run_dir) / "results.jsonl"))}.values())
    out = []
    for r in rows:
        f = Path(run_dir) / "series" / f"{r['video']}.npz"
        if r["svp"] is None or not f.exists():
            continue
        z = np.load(f); fps = (FPS or r["fps"]) / r["stride"]
        out.append({"video": r["video"], "svp": r["svp"], "frames": r["frames"], **scores(z["widths_mean"], fps)})
    return out


def auroc_table(rows, min_frames):
    from sklearn.metrics import roc_auc_score
    rows = [r for r in rows if r["frames"] >= min_frames]
    y = np.array([r["svp"] for r in rows]); res = {"videos": len(rows), "present": int(y.sum())}
    rng = np.random.default_rng(0)
    for k in CANDIDATES:
        x = np.array([r[k] for r in rows], float); x = np.nan_to_num(x, nan=np.nanmin(x) if np.isfinite(x).any() else 0.0)
        if len(set(y)) < 2:
            continue
        boots = []
        for _ in range(2000):
            s = rng.integers(len(y), size=len(y))
            if len(set(y[s])) == 2:
                boots.append(roc_auc_score(y[s], x[s]))
        res[k] = {"auroc": float(roc_auc_score(y, x)), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]}
    return res


def filled(rows, key, min_frames):
    rows = [r for r in rows if r["frames"] >= min_frames]
    x = np.array([r[key] for r in rows], float); y = np.array([r["svp"] for r in rows])
    return np.nan_to_num(x, nan=np.nanmin(x) if np.isfinite(x).any() else 0.0), y


def operating_point(vrows, trows, key, min_frames):
    from scipy.stats import mannwhitneyu
    xv, yv = filled(vrows, key, min_frames); xt, yt = filled(trows, key, min_frames)
    bal = lambda x, y, t: 0.5 * (((x >= t) & (y == 1)).sum() / max((y == 1).sum(), 1) + ((x < t) & (y == 0)).sum() / max((y == 0).sum(), 1))
    thr = max(np.unique(xv), key=lambda t: bal(xv, yv, t)); b = xt >= thr
    tp, fp, fn, tn = int((b & (yt == 1)).sum()), int((b & (yt == 0)).sum()), int((~b & (yt == 1)).sum()), int((~b & (yt == 0)).sum())
    return {"threshold": float(thr), "validation_accuracy": float(((xv >= thr) == (yv == 1)).mean()), "accuracy": (tp + tn) / len(yt), "recall": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1), "precision": tp / max(tp + fp, 1), "flagged": tp + fp, "correct_flags": tp,
            "mann_whitney_p_one_sided": float(mannwhitneyu(xt[yt == 1], xt[yt == 0], alternative="greater").pvalue)}


def main():
    ap = argparse.ArgumentParser(description="Per-cross-section SVP scores from the saved width series; the score is chosen on the validation videos and applied to the test videos.")
    ap.add_argument("--val", required=True); ap.add_argument("--test", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--min-frames", type=int, default=24); ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--fps", type=float, help="frame rate of the source videos; default: the rate stored in each video file")
    a = ap.parse_args(); warnings.filterwarnings("ignore")
    global FPS
    FPS = a.fps
    vrows, trows = load(a.val), load(a.test)
    val = auroc_table(vrows, a.min_frames)
    best = max((k for k in CANDIDATES if k in val and k not in a.exclude), key=lambda k: val[k]["auroc"])
    test = auroc_table(trows, a.min_frames)
    res = {"min_frames": a.min_frames, "validation": val, "selected_on_validation": best, "test_selected": test.get(best), "test_all_candidates": test,
           "operating_point": operating_point(vrows, trows, best, a.min_frames), "fps": a.fps or "file", "per_video_test": trows}
    Path(a.out).write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
