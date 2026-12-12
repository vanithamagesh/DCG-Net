import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rvd_svp_profiles as P
import rvd_svp_learn as LRN
from dcgvideo.svp.classifier import FEATURES, SVPClassifier

RAW = Path("results/rvd/medIA/raw"); W = Path("runs_rvd/A3_safeguard_series"); OUT = Path("results/rvd/medIA/manuscript_stats.json")
rows = lambda s: list({r["video"]: r for r in (json.loads(l) for l in open(RAW / f"{s}.jsonl"))}.values())


def boot_auc(y, s, n=2000):
    y = np.asarray(y); s = np.nan_to_num(np.asarray(s, float), nan=np.nanmin(s)); rng = np.random.default_rng(0); b = []
    for _ in range(n):
        k = rng.integers(len(y), size=len(y))
        if len(set(y[k])) == 2:
            b.append(roc_auc_score(y[k], s[k]))
    return [float(roc_auc_score(y, s)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


S = {}
te, va = rows("testing"), rows("validation")
S["registration"] = {"fused_frame_fraction": float(sum(r["fused_frames"] - 1 for r in te) / sum(r["frames"] - 1 for r in te)),
                     "rescued_frame_fraction": float(sum(r["rescued_frames"] for r in te) / sum(r["frames"] - 1 for r in te)),
                     "pf_better_than_ecc_videos": int(sum(r["transfer"]["legacy_region"]["pf"]["ap"] > r["transfer"]["legacy_region"]["ecc"]["ap"] for r in te)),
                     "validation_transfer_ap": {k: float(np.mean([r["transfer"]["legacy_region"][k]["ap"] for r in va])) for k in ("pf", "ecc", "none", "single")},
                     "common_region_better_than": {k: int(sum(r["transfer"]["common_region"]["pf"]["ap"] > r["transfer"]["common_region"][k]["ap"] for r in te)) for k in ("sift", "icp", "ecc", "pf_uniform")}}
seg = lambda r, k, m: r["segmentation"][k][m]
S["fusion"] = {"single_better_dice_fraction": float(np.mean([seg(r, "single", "dice") > seg(r, "fused", "dice") for r in te])),
               "ece_lower_fraction": float(np.mean([seg(r, "fused", "ece") < seg(r, "single", "ece") for r in te])),
               "pf_better_than_stab": {m: float(np.mean([seg(r, "fused", m) > seg(r, "stabilized", m) for r in te])) for m in ("dice", "cldice", "ap")},
               "validation": {k: {m: float(np.mean([seg(r, k, m) for r in va])) for m in ("dice", "ece")} for k in ("single", "fused")}}
cl = {}
for h in "PQRS":
    sub = [r for r in te if r["hospital"] == h]
    d = np.array([seg(r, "fused", "ece") - seg(r, "single", "ece") for r in sub])
    cl[h] = {"videos": len(sub), "median_ap_pf": float(np.median([r["transfer"]["legacy_region"]["pf"]["ap"] for r in sub])),
             "median_ap_ecc": float(np.median([r["transfer"]["legacy_region"]["ecc"]["ap"] for r in sub])),
             "median_ap_sift": float(np.median([r["transfer"]["common_region"]["sift"]["ap"] for r in sub])),
             "median_ece_change": float(np.median(d)), "ece_lower": int((d < 0).sum())}
S["clinics"] = cl
n = np.array([r["fused_frames"] for r in te]); dd = np.array([seg(r, "fused", "dice") - seg(r, "single", "dice") for r in te])
de = np.array([seg(r, "fused", "ece") - seg(r, "single", "ece") for r in te]); fr = np.array([r["frames"] for r in te])
S["robustness"] = {"dice_loss_vs_fused_frames_spearman": [float(x) for x in spearmanr(n, dd)], "ece_gain_vs_frames_spearman": [float(x) for x in spearmanr(fr, de)],
                   "ece_lower_full_length": [int((de[fr == 64] < 0).sum()), int((fr == 64).sum())], "ece_lower_shorter": [int((de[fr < 64] < 0).sum()), int((fr < 64).sum())],
                   "dice_gain_videos": int((dd > 0).sum())}
P.FPS = 25.0
tv, vv = P.load(W / "testing"), P.load(W / "validation")
for name, R in (("test", tv), ("validation", vv)):
    y = np.array([r["svp"] for r in R]); f = np.array([r["frames"] for r in R]); mx = np.array([r["profile_peak_max"] for r in R], float); fp = np.array([r["profile_peak_fap"] for r in R], float)
    ok = np.isfinite(mx)
    E = {"videos": len(R), "no_measurement": int((~ok).sum()), "max_vs_frames_spearman": [float(x) for x in spearmanr(f[ok], mx[ok])],
         "fap_vs_frames_spearman": [float(x) for x in spearmanr(f[ok], fp[ok])]}
    if name == "test":
        mxf = np.nan_to_num(mx, nan=np.nanmin(mx)); fpf = np.nan_to_num(fp, nan=np.nanmin(fp))
        E["max_mannwhitney_p"] = float(mannwhitneyu(mxf[y == 1], mxf[y == 0], alternative="greater").pvalue)
        E["groups"] = {}
        for g, sel in (("all", f > 0), ("at_least_24", f >= 24), ("64", f >= 64), ("24_to_63", (f >= 24) & (f < 64)), ("under_24", f < 24)):
            E["groups"][g] = {"n": int(sel.sum()), "max": boot_auc(y[sel], mxf[sel]), "fap": boot_auc(y[sel], fpf[sel])}
        others = {k: float(roc_auc_score(y, np.nan_to_num(np.array([r[k] for r in R], float), nan=np.nanmin([r[k] for r in R])))) for k in P.CANDIDATES}
        E["all_candidates_test_auroc"] = others
    S[f"svp_{name}"] = E
lab = lambda d: [json.loads(l) for l in open(d / "results.jsonl")]
tr_rows, te_rows, va_rows = lab(W / "training"), lab(W / "testing"), lab(W / "validation")
X = lambda R: np.array([[r["svp_features"].get(k) if r["svp_features"].get(k) is not None else np.nan for k in FEATURES] for r in R], float)
yv = np.array([r["svp"] for r in va_rows]); yt = np.array([r["svp"] for r in te_rows])
lp = X(te_rows)[:, FEATURES.index("log_peak_median")]
S["draw_median"] = {"test_auroc": boot_auc(yt, lp), "validation_fitted_logistic_test_auroc": boot_auc(yt, SVPClassifier().fit(X(va_rows), yv).predict_proba(X(te_rows)))}
from sklearn.inspection import permutation_importance
Xtr, ytr, _ = LRN.load(W / "training"); res = json.load(open("results/rvd/medIA/A3/safeguard_learned_fps_25.json"))
LRN.FPS = 25.0
Xtr, ytr, _ = LRN.load(W / "training")
model = LRN.models()[res["selected"]]().fit(Xtr, ytr)
pi = permutation_importance(model, Xtr, ytr, scoring="roc_auc", n_repeats=10, random_state=0)
order = np.argsort(-pi.importances_mean)
S["learned_importance_training"] = [(LRN.NAMES[i], float(pi.importances_mean[i])) for i in order[:8]]
S["learned_test_flags"] = {"flagged": res["test"]["flagged"], "correct": int(round(res["test"]["precision"] * res["test"]["flagged"]))}
OUT.write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1)[:7000])
