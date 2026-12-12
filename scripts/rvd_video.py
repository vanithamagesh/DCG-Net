import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgnet as D
import dcgvideo as V
from dcgnet.uq import brier_score, error_detection_auroc, expected_calibration_error
from dcgvideo.io import read_frames, read_mask, video_fps, video_length
from dcgvideo.metrics import cldice, dice
from dcgvideo.rvd import RVD
from dcgvideo.stabilize import ecc_stabilize, fuse_with_transforms
from dcgvideo.svp.classifier import FEATURES, SVPClassifier, analyse_draws


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(float(x)) else float(x)
    return x


def seg_metrics(p, y, v, thr):
    from sklearn.metrics import average_precision_score, roc_auc_score
    if v.sum() == 0 or y[v].all() or not y[v].any():
        return {}
    return {"dice": dice(p >= thr, y, v), "cldice": cldice(p >= thr, y, v), "ap": float(average_precision_score(y[v], p[v])),
            "auc": float(roc_auc_score(y[v], p[v])), "ece": expected_calibration_error(p[v], y[v]), "brier": brier_score(p[v], y[v])}


def run(a, rvd, device):
    model, ck_thr = D.load_checkpoint(a.weights, device, p_drop=a.p_drop)
    thr = a.threshold if a.threshold is not None else ck_thr
    base_pred = V.make_dcgnet_predictor(model, T=a.mc, device=device, keep=a.mc)
    cache = {}

    def pred(frame):
        r = base_pred(frame); cache[id(frame)] = (r["mean"], r["var"]); return r
    out = Path(a.out); (out / "series").mkdir(parents=True, exist_ok=True)
    read = lambda f: {json.loads(l)["video"] for l in open(out / f)} if (out / f).exists() else set()
    finished = lambda: read("results.jsonl") | read("errors.jsonl")
    now = time.time()
    vids = [v for v in rvd.videos(a.split) if Path(rvd.video_path(v)).exists() and now - Path(rvd.video_path(v)).stat().st_mtime >= a.min_age][: a.limit]
    if a.videos:
        vids = [v for v in vids if v in set(a.videos)]
    if a.shard:
        k, n = map(int, a.shard.split("/")); vids = vids[k::n]
    if a.reverse:
        vids = vids[::-1]
    print(f"{len(vids)} {a.split} videos available, {len(finished())} already done", flush=True)
    kf_by = {}
    for k in rvd.keyframes(a.split):
        kf_by.setdefault(k.video, []).append(k)
    for v in vids:
        if v in finished():
            continue
        t0 = time.time(); kf = kf_by[v][0]; path = rvd.video_path(v); fps = video_fps(path)
        after = (max(video_length(path) - kf.frame, 1) + a.stride - 1) // a.stride
        ref = 0 if after >= a.frames else min(a.frames - after, kf.frame // a.stride)
        frames = read_frames(path, max_frames=a.frames, stride=a.stride, max_side=a.max_side, start=kf.frame - ref * a.stride)
        ref = min(ref, len(frames) - 1)
        mask = read_mask(kf.mask, shape=frames[ref].shape[:2])
        cfg = V.SMCConfig(n_particles=a.particles, fps=fps / a.stride, device="cpu", seed=0)
        cache.clear()
        try:
            res = V.VideoSMC(pred, cfg).run(frames, ref_idx=ref)
        except Exception as e:
            with open(out / "errors.jsonl", "a") as f:
                f.write(json.dumps({"video": v, "svp": rvd.svp.get(v), "frames": len(frames), "error": repr(e)[:300]}) + "\n")
            print("failed", v, repr(e)[:200], flush=True)
            continue
        row = {"video": v, "svp": rvd.svp.get(v), "hospital": rvd.hospital.get(v), "device": rvd.device.get(v),
               "keyframe": kf.frame, "ref_index": ref, "frames": len(frames), "fps": fps, "stride": a.stride,
               "fused_frames": int(res["fused"].sum()), "rescued_frames": int(res["rescued"].sum()),
               "median_cost": float(np.nanmedian(res["cost"])) if np.isfinite(res["cost"]).any() else float("nan"),
               "n_profiles": int(res["n_profiles"]), "icp_rejected": res.get("icp_rejected"), "threshold": thr, "single": {}, "fused": {}, "stabilized": {}}
        if not a.fast:
            valid = [D.fov_from_image(f) for f in frames]
            probs = [cache[id(f)][0] for f in frames]; vars_ = [cache[id(f)][1] for f in frames]
            A_ecc, ecc_ok = ecc_stabilize(frames, ref, valid)
            stab = fuse_with_transforms(probs, vars_, valid, A_ecc, res["quality"], ref, cfg.anchor_weight, cfg.pooling)
            fov = D.fov_from_image(frames[ref]); fr = res["fused_ref"]; vv = fov & fr["covered"] & stab["covered"]
            row["single"] = seg_metrics(res["ref_prob"], mask, vv, thr)
            row["fused"] = seg_metrics(fr["prob"], mask, vv, thr)
            row["stabilized"] = seg_metrics(stab["prob"], mask, vv, thr)
            row["ecc_converged"] = float(ecc_ok.mean())
            q_smc = np.asarray(res["quality"], float) * res["fused"]; q_smc[ref] = 0
            q_all = np.asarray(res["quality"], float).copy(); q_all[ref] = 0
            eye = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (len(frames), 1, 1))
            loo = {"smc": fuse_with_transforms(probs, vars_, valid, res["A"], q_smc, -1, 1.0, cfg.pooling),
                   "ecc": fuse_with_transforms(probs, vars_, valid, A_ecc, q_all, -1, 1.0, cfg.pooling),
                   "none": fuse_with_transforms(probs, vars_, valid, eye, q_all, -1, 1.0, cfg.pooling)}
            v3 = fov & loo["smc"]["covered"] & loo["ecc"]["covered"] & loo["none"]["covered"]
            row["transfer"] = {k: seg_metrics(x["prob"], mask, v3, thr) for k, x in loo.items()}
            row["transfer"]["single"] = seg_metrics(res["ref_prob"], mask, v3, thr)
            if row["fused"]:
                y = mask[vv]; pf = fr["prob"][vv]; ps = res["ref_prob"][vv]
                row["fused"]["err_auroc_temporal"] = error_detection_auroc(fr["temporal"][vv], pf, y, thr)
                row["fused"]["err_auroc_epistemic"] = error_detection_auroc(fr["epistemic"][vv], pf, y, thr)
                row["single"]["err_auroc_variance"] = error_detection_auroc(res["ref_var"][vv], ps, y, thr)
        svp = analyse_draws(res["widths"], fps / a.stride, n_perm=a.perm, seed=0)
        row["svp_features"] = dict(zip(FEATURES, map(float, svp["features"])))
        row["svp_freq_hz"] = svp["freq"]; row["seconds"] = round(time.time() - t0, 1)
        np.savez_compressed(out / "series" / f"{v}.npz", widths=res["widths"], widths_mean=res["widths_mean"],
                            theta=res["theta"], cost=res["cost"], quality=res["quality"], fused=res["fused"], rescued=res["rescued"])
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(clean(row)) + "\n")
        print(json.dumps(clean({k: row[k] for k in ("video", "svp", "frames", "fused_frames", "seconds")} |
                               {"dice_single": row["single"].get("dice"), "dice_fused": row["fused"].get("dice"),
                                "dice_stab": row["stabilized"].get("dice"), "ap_single": row["single"].get("ap"),
                                "ap_fused": row["fused"].get("ap"), "ap_stab": row["stabilized"].get("ap")})), flush=True)


def summarize(a):
    from scipy.stats import wilcoxon
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    rows = list({r["video"]: r for r in (json.loads(l) for l in open(Path(a.out) / "results.jsonl"))}.values())
    seg = [r for r in rows if r["single"] and r["fused"] and r.get("stabilized")]
    S = {"videos": len(rows), "videos_with_segmentation": len(seg)}
    for m in ("dice", "cldice", "ap", "auc", "ece", "brier"):
        vals = {k: np.array([r[k][m] for r in seg], float) for k in ("single", "stabilized", "fused")}
        ok = np.all([np.isfinite(v) for v in vals.values()], 0)
        entry = {k: float(np.mean(v[ok])) for k, v in vals.items()}
        for k in ("single", "stabilized"):
            d = (vals["fused"][ok] - vals[k][ok]) * (-1 if m in ("ece", "brier") else 1)
            entry[f"fused_vs_{k}_better_fraction"] = float(np.mean(d > 0))
            entry[f"fused_vs_{k}_wilcoxon_p"] = float(wilcoxon(vals["fused"][ok], vals[k][ok]).pvalue) if ok.sum() > 5 and np.any(d != 0) else None
        S[m] = entry
    tr = [r for r in rows if r.get("transfer") and all(r["transfer"].get(k) for k in ("smc", "ecc", "none", "single"))]
    if tr:
        T = {"videos": len(tr)}
        for m in ("dice", "cldice", "ap", "auc"):
            vals = {k: np.array([r["transfer"][k][m] for r in tr], float) for k in ("single", "none", "ecc", "smc")}
            T[m] = {k: float(np.mean(v)) for k, v in vals.items()}
            T[m]["smc_vs_ecc_wilcoxon_p"] = float(wilcoxon(vals["smc"], vals["ecc"]).pvalue) if len(tr) > 5 and np.any(vals["smc"] != vals["ecc"]) else None
            T[m]["smc_better_than_ecc_fraction"] = float(np.mean(vals["smc"] > vals["ecc"]))
        S["label_transfer_without_reference"] = T
    for k in ("err_auroc_temporal", "err_auroc_epistemic"):
        S[k] = float(np.nanmean([r["fused"].get(k) if r["fused"].get(k) is not None else np.nan for r in seg]))
    S["err_auroc_variance_single"] = float(np.nanmean([r["single"].get("err_auroc_variance") if r["single"].get("err_auroc_variance") is not None else np.nan for r in seg]))
    lab = [r for r in rows if r["svp"] is not None]
    y = np.array([r["svp"] for r in lab]); X = np.array([[r["svp_features"].get(k) if r["svp_features"].get(k) is not None else np.nan for k in FEATURES] for r in lab], float)
    unsup = {}
    for j, k in enumerate(FEATURES):
        x = np.nan_to_num(X[:, j], nan=np.nanmin(X[:, j]) if np.isfinite(X[:, j]).any() else 0.0)
        if len(set(y)) == 2:
            rng = np.random.default_rng(0); boots = []
            for _ in range(2000):
                s = rng.integers(len(y), size=len(y))
                if len(set(y[s])) == 2:
                    boots.append(roc_auc_score(y[s], x[s]))
            unsup[k] = {"auroc": float(roc_auc_score(y, x)), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]}
    S["svp"] = {"videos": int(len(y)), "present": int(y.sum()), "unsupervised_feature_auroc": unsup}
    if len(set(y)) == 2 and min(np.bincount(y)) >= 2:
        k = max(2, min(5, int(np.bincount(y).min()))); oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=0).split(X, y):
            oof[te] = SVPClassifier().fit(X[tr], y[tr]).predict_proba(X[te])
        rng = np.random.default_rng(0); boots = []
        for _ in range(2000):
            s = rng.integers(len(y), size=len(y))
            if len(set(y[s])) == 2:
                boots.append(roc_auc_score(y[s], oof[s]))
        S["svp"].update(cv_auroc=float(roc_auc_score(y, oof)), cv_auroc_95ci=[float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                        cv_accuracy=float(np.mean((oof >= 0.5) == y)), cv_brier=brier_score(oof, y), folds=k)
    if a.fit_on and (Path(a.fit_on) / "results.jsonl").exists() and len(set(y)) == 2:
        tr = [r for r in {r["video"]: r for r in (json.loads(l) for l in open(Path(a.fit_on) / "results.jsonl"))}.values() if r["svp"] is not None]
        ytr = np.array([r["svp"] for r in tr])
        Xtr = np.array([[r["svp_features"].get(k) if r["svp_features"].get(k) is not None else np.nan for k in FEATURES] for r in tr], float)
        if len(set(ytr)) == 2:
            pte = SVPClassifier().fit(Xtr, ytr).predict_proba(X)
            rng = np.random.default_rng(0); boots = []
            for _ in range(2000):
                s = rng.integers(len(y), size=len(y))
                if len(set(y[s])) == 2:
                    boots.append(roc_auc_score(y[s], pte[s]))
            pred = pte >= 0.5
            S["svp"]["fitted_on_other_split"] = {"fit_videos": int(len(ytr)), "auroc": float(roc_auc_score(y, pte)),
                                                 "auroc_95ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                                                 "accuracy": float(np.mean(pred == y)), "recall": float(np.mean(pred[y == 1])),
                                                 "specificity": float(np.mean(~pred[y == 0])), "brier": brier_score(pte, y),
                                                 "ece": expected_calibration_error(pte, y, n_bins=10)}
    S["registration"] = {"fused_frame_fraction": float(np.mean([r["fused_frames"] / r["frames"] for r in rows])),
                         "median_cost": float(np.nanmedian([r["median_cost"] if r["median_cost"] is not None else np.nan for r in rows])),
                         "seconds_per_video": float(np.mean([r["seconds"] for r in rows]))}
    Path(a.out, "summary.json").write_text(json.dumps(S, indent=2)); print(json.dumps(S, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Sequential Monte Carlo video pipeline on RVD videos: fused vs single-frame segmentation on the annotated keyframe, and SVP detection.")
    ap.add_argument("cmd", choices=["run", "summarize"]); ap.add_argument("--root", default="data/rvd"); ap.add_argument("--out", required=True)
    ap.add_argument("--weights"); ap.add_argument("--threshold", type=float); ap.add_argument("--p-drop", type=float, default=0.1)
    ap.add_argument("--split", default="testing"); ap.add_argument("--frames", type=int, default=64); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max-side", type=int, default=384); ap.add_argument("--mc", type=int, default=3); ap.add_argument("--particles", type=int, default=256)
    ap.add_argument("--perm", type=int, default=100); ap.add_argument("--limit", type=int); ap.add_argument("--reverse", action="store_true"); ap.add_argument("--fit-on"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--fast", action="store_true"); ap.add_argument("--shard"); ap.add_argument("--min-age", type=float, default=0); ap.add_argument("--videos", nargs="*")
    a = ap.parse_args(); torch.set_num_threads(a.threads); warnings.filterwarnings("ignore", category=RuntimeWarning)
    if a.cmd == "run":
        run(a, RVD(a.root), "cuda" if torch.cuda.is_available() else "cpu")
    summarize(a)


if __name__ == "__main__":
    main()
