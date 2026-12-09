"""SVP detection from the Monte Carlo width draws written by run_smc.py.

  python scripts/svp_eval.py --manifest data/rvd/manifest.csv --runs runs_smc --out runs_smc/svp.json

Features per clip come from dcgvideo.svp.classifier.analyse_draws; a logistic regression is evaluated with
patient-grouped cross-validation (no patient in both training and test folds). Reports AUROC with a
patient-level bootstrap CI, Brier score and ECE of the predicted SVP probability, and the out-of-fold predictions.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgvideo as V  # noqa: E402
from dcgvideo.metrics import hierarchical_bootstrap  # noqa: E402
from dcgvideo.svp.classifier import FEATURES, SVPClassifier, analyse_draws  # noqa: E402
from dcgnet.uq import brier_score, expected_calibration_error  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--perm", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    X, y, g, ids = [], [], [], []
    for r in V.read_manifest(a.manifest):
        f = Path(a.runs) / f"{r.clip_id}.npz"
        if r.svp is None or not f.exists():
            continue
        W = np.load(f)["widths"]
        X.append(analyse_draws(W, r.fps, n_perm=a.perm, seed=a.seed)["features"]); y.append(r.svp)
        g.append(r.patient or r.clip_id); ids.append(r.clip_id)
    X, y, g = np.array(X), np.array(y), np.array(g)
    print(f"{len(y)} clips, {int(y.sum())} SVP present, {len(set(g))} patients")
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(a.folds, len(set(g)))).split(X, y, g):
        oof[te] = SVPClassifier().fit(X[tr], y[tr]).predict_proba(X[te])
    auc = roc_auc_score(y, oof)
    rng = np.random.default_rng(a.seed); boots = []
    ug = np.unique(g); idx = {k: np.nonzero(g == k)[0] for k in ug}
    for _ in range(2000):
        s = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        if len(set(y[s])) == 2:
            boots.append(roc_auc_score(y[s], oof[s]))
    res = {"n": int(len(y)), "auroc": float(auc), "auroc_95ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
           "brier": brier_score(oof, y), "ece": expected_calibration_error(oof, y, n_bins=10),
           "accuracy_at_0.5": hierarchical_bootstrap(((oof >= 0.5) == y).astype(float), g, seed=a.seed),
           "features": FEATURES, "predictions": dict(zip(ids, map(float, oof)))}
    Path(a.out).write_text(json.dumps(res, indent=2)); print(json.dumps({k: v for k, v in res.items() if k != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
