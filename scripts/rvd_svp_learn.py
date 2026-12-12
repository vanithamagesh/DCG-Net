import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rvd_svp_profiles as P
from dcgvideo.svp.spectral import CARDIAC_BAND, band_peak

DRAW = ["log_peak_median", "log_peak_iqr", "frac_significant", "amp_median", "amp_iqr", "valid_frac"]
NAMES = ["median_series_peak", "profile_peak_max", "profile_peak_p90", "profile_peak_mean", "pooled_periodogram_peak", "pc1_peak", "profile_peak_fap",
         "log_frames", "n_sections", "peak_freq", "jump_fraction", "despiked_peak_max", "despiked_fap", "best_rel_amplitude", "fused_fraction", "median_cost"] + DRAW


FPS = None


def fap(peak, n, fps, m, band=CARDIAC_BAND):
    trials = max(1.0, (band[1] - band[0]) * n / fps) * m
    single = np.clip((1.0 - peak) ** ((n - 3) / 2.0), 1e-300, 1.0 - 1e-12)
    return float(-np.log10(max(-np.expm1(trials * np.log1p(-single)), 1e-300)))


def features(row, z):
    fps = (FPS or row["fps"]) / row["stride"]; W = np.asarray(z["widths_mean"], float); f = dict(P.scores(W.copy(), fps))
    f["log_frames"] = float(np.log(row["frames"])); C = P.clean_columns(W.copy())
    f["n_sections"] = float(0 if C is None else C.shape[1])
    for k in ("peak_freq", "jump_fraction", "despiked_peak_max", "despiked_fap", "best_rel_amplitude"):
        f[k] = np.nan
    if C is not None and C.shape[1]:
        pk = [band_peak(C[:, j], fps) for j in range(C.shape[1])]; j = int(np.argmax([p[0] for p in pk])); f["peak_freq"] = pk[j][1]
        d = np.diff(C, axis=0); med = np.median(d, 0); mad = 1.4826 * np.median(np.abs(d - med), 0) + 1e-6
        f["jump_fraction"] = float(np.median((np.abs(d - med) > 4 * mad).mean(0)))
        S = median_filter(C, size=(3, 1), mode="nearest"); dp = np.array([band_peak(S[:, k], fps)[0] for k in range(S.shape[1])])
        f["despiked_peak_max"] = float(dp.max()); f["despiked_fap"] = fap(dp.max(), C.shape[0], fps, C.shape[1])
        w = C[:, j]; f["best_rel_amplitude"] = float((np.percentile(w, 95) - np.percentile(w, 5)) / max(np.median(w), 1e-6))
    f["fused_fraction"] = row["fused_frames"] / max(row["frames"], 1); f["median_cost"] = row.get("median_cost") if row.get("median_cost") is not None else np.nan
    for k in DRAW:
        v = (row.get("svp_features") or {}).get(k); f[k] = np.nan if v is None else float(v)
    return [float(f[k]) if f[k] is not None else np.nan for k in NAMES]


def load(run_dir):
    rows = list({r["video"]: r for r in (json.loads(l) for l in open(Path(run_dir) / "results.jsonl"))}.values())
    X, y, ids = [], [], []
    for r in rows:
        s = Path(run_dir) / "series" / f"{r['video']}.npz"
        if r.get("svp") is None or not s.exists():
            continue
        X.append(features(r, np.load(s))); y.append(int(r["svp"])); ids.append(r["video"])
    return np.array(X, float), np.array(y), ids


def models():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {"logistic": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1.0], cv=5, scoring="roc_auc", max_iter=5000)),
            "boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, l2_regularization=1.0, random_state=0)}


def oof(make, X, y, repeats=5):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    aucs, P_ = [], np.zeros((repeats, len(y)))
    for r in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            m = make().fit(X[tr], y[tr]); P_[r, te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, P_[r]))
    return float(np.mean(aucs)), float(np.std(aucs)), P_.mean(0)


def boot(y, s, n=2000):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0); b = []
    for _ in range(n):
        k = rng.integers(len(y), size=len(y))
        if len(set(y[k])) == 2:
            b.append(roc_auc_score(y[k], s[k]))
    return float(roc_auc_score(y, s)), [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def point(y, s, t):
    b = s >= t; tp, fp, fn, tn = int((b & (y == 1)).sum()), int((b & (y == 0)).sum()), int((~b & (y == 1)).sum()), int((~b & (y == 0)).sum())
    return {"threshold": float(t), "accuracy": (tp + tn) / len(y), "recall": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1), "precision": tp / max(tp + fp, 1), "flagged": tp + fp}


def develop(a):
    X, y, _ = load(a.train); res = {"training_videos": len(y), "present": int(y.sum()), "features": NAMES, "cv": {}}
    for name, make in models().items():
        m, s, p = oof(make, X, y); res["cv"][name] = {"auroc_mean": m, "auroc_sd": s}
    best = max(res["cv"], key=lambda k: res["cv"][k]["auroc_mean"]); res["selected"] = best
    _, _, p = oof(models()[best], X, y)
    bal = lambda t: 0.5 * (((p >= t) & (y == 1)).sum() / y.sum() + ((p < t) & (y == 0)).sum() / (1 - y).sum())
    res["threshold"] = float(max(np.unique(p), key=bal))
    Xv, yv, _ = load(a.val); model = models()[best]().fit(X, y); sv = model.predict_proba(Xv)[:, 1]
    res["validation"] = {"videos": len(yv), "auroc": boot(yv, sv), **point(yv, sv, res["threshold"])}
    Path(a.out).write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))


def test(a):
    res = json.loads(Path(a.out).read_text())
    if "test" in res:
        sys.exit("the test set was already evaluated; refusing to evaluate it again")
    X, y, _ = load(a.train); Xt, yt, ids = load(a.test); model = models()[res["selected"]]().fit(X, y); st = model.predict_proba(Xt)[:, 1]
    fr = np.array([np.exp(x[NAMES.index("log_frames")]) for x in Xt])
    res["test"] = {"videos": len(yt), "present": int(yt.sum()), "auroc": boot(yt, st), **point(yt, st, res["threshold"]),
                   "auroc_at_least_24_frames": boot(yt[fr >= 24], st[fr >= 24]), "scores": dict(zip(ids, map(float, st)))}
    Path(a.out).write_text(json.dumps(res, indent=2)); print(json.dumps({k: v for k, v in res["test"].items() if k != "scores"}, indent=2))


def main():
    ap = argparse.ArgumentParser(description="SVP classifier on per-cross-section width features, trained on the RVD training videos; the test set is evaluated once.")
    ap.add_argument("cmd", choices=["develop", "test"]); ap.add_argument("--train", default="results/rvd/video_train")
    ap.add_argument("--val", default="results/rvd/video_val_final"); ap.add_argument("--test", default="results/rvd/video_final")
    ap.add_argument("--out", default="results/rvd/svp_learned.json")
    ap.add_argument("--fps", type=float, help="frame rate of the source videos; default: the rate stored in each video file")
    a = ap.parse_args(); warnings.filterwarnings("ignore")
    global FPS
    FPS = a.fps
    (develop if a.cmd == "develop" else test)(a)


if __name__ == "__main__":
    main()
