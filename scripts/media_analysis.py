import argparse
import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path("results/rvd/medIA")
RAW = OUT / "raw"
INFO = Path("data/rvd/Labels/video_information")
SPATIAL = Path("data/rvd/meta/spatial")


def rows_of(path):
    p = Path(path)
    if not p.exists():
        return []
    return list({r["video"]: r for r in (json.loads(l) for l in open(p))}.values())


def proxy_patients():
    h, g, d, dev = [json.load(open(INFO / f"{f}.json")) for f in ("hospital", "gender", "disease", "device")]
    split = {}
    for s in ("training", "validation", "testing"):
        for v in json.load(open(SPATIAL / f"{s}.json")):
            split[v.split(".")[0]] = s
    group, gid, prev = {}, -1, None
    for v in sorted(h):
        key = (h[v], g[v], d[v], dev[v], split[v])
        if prev is None or key != prev[1] or int(v) - int(prev[0]) > 5:
            gid += 1
        group[v] = f"P{gid:04d}"; prev = (v, key)
    return group, split


GROUP, SPLIT = proxy_patients()


def clustered_ci(values_by_video, stat=np.mean, n=2000, seed=0):
    vids = list(values_by_video)
    groups = {}
    for v in vids:
        groups.setdefault(GROUP[v], []).append(v)
    keys = list(groups); rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        pick = rng.integers(len(keys), size=len(keys))
        vals = [values_by_video[v] for i in pick for v in groups[keys[i]]]
        out.append(stat(np.array(vals, float)))
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def video_ci(values, n=2000, seed=0):
    x = np.asarray(values, float); rng = np.random.default_rng(seed)
    b = [x[rng.integers(len(x), size=len(x))].mean() for _ in range(n)]
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def paired(a_by_video, b_by_video, lower_is_better=False):
    from scipy.stats import wilcoxon
    vids = [v for v in a_by_video if v in b_by_video and np.isfinite(a_by_video[v]) and np.isfinite(b_by_video[v])]
    a = np.array([a_by_video[v] for v in vids]); b = np.array([b_by_video[v] for v in vids]); d = a - b
    better = (d < 0) if lower_is_better else (d > 0)
    return {"videos": len(vids), "proxy_patients": len({GROUP[v] for v in vids}), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "mean_difference": float(d.mean()), "ci95_patient_clustered": clustered_ci(dict(zip(vids, d))), "ci95_video": video_ci(d),
            "a_better_fraction": float(better.mean()), "wilcoxon_p": float(wilcoxon(a, b).pvalue) if len(vids) > 5 and np.any(d != 0) else None}


def auroc_ci(scores, labels):
    from sklearn.metrics import roc_auc_score
    vids = [v for v in scores if v in labels]
    y = np.array([labels[v] for v in vids]); s = np.array([scores[v] for v in vids], float)
    s = np.nan_to_num(s, nan=np.nanmin(s) if np.isfinite(s).any() else 0.0)
    groups = {}
    for i, v in enumerate(vids):
        groups.setdefault(GROUP[v], []).append(i)
    keys = list(groups); rng = np.random.default_rng(0); b = []; bv = []
    for _ in range(2000):
        idx = np.concatenate([groups[keys[i]] for i in rng.integers(len(keys), size=len(keys))])
        if len(set(y[idx])) == 2:
            b.append(roc_auc_score(y[idx], s[idx]))
        k = rng.integers(len(y), size=len(y))
        if len(set(y[k])) == 2:
            bv.append(roc_auc_score(y[k], s[k]))
    return {"videos": len(vids), "auroc": float(roc_auc_score(y, s)), "ci95_patient_clustered": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
            "ci95_video": [float(np.quantile(bv, 0.025)), float(np.quantile(bv, 0.975))]}


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def dump(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2))


def get(r, *path):
    for p in path:
        if r is None:
            return np.nan
        r = r.get(p)
    return np.nan if r is None else float(r)


def item_a2(a):
    t0 = time.time(); S = {}; table = []
    old_tr = {r["video"]: r for r in rows_of("results/rvd/video_transfer/results.jsonl")}
    old_val = {r["video"]: r for r in rows_of("results/rvd/video_val_final/results.jsonl")}
    for split, old in (("testing", old_tr), ("validation", old_val)):
        new = rows_of(RAW / f"{split}.jsonl")
        if not new:
            continue
        E = {"videos": len(new), "errors": rows_of(RAW / f"{split}_errors.jsonl"),
             "videos_with_rejected_refinement_steps": int(sum((r["icp_rejected_pf"] or 0) > 0 for r in new)),
             "rejected_refinement_steps": int(sum(r["icp_rejected_pf"] or 0 for r in new)),
             "seconds_per_video_mean": float(np.mean([r["seconds"]["total"] for r in new]))}
        for m in ("dice", "cldice", "ap", "auc", "ece", "brier"):
            E[f"segmentation_{m}"] = {k: float(np.nanmean([get(r, "segmentation", k, m) for r in new])) for k in ("single", "fused", "stabilized")}
            E[f"segmentation_{m}_old"] = {k: float(np.nanmean([get(old[r["video"]], k, m) for r in new if r["video"] in old])) for k in ("single", "fused", "stabilized")}
            E[f"transfer_{m}"] = {k: float(np.nanmean([get(r, "transfer", "legacy_region", k, m) for r in new])) for k in ("single", "pf", "ecc", "none")}
            if split == "testing":
                E[f"transfer_{m}_old"] = {k: float(np.nanmean([get(old[r["video"]], "transfer", o, m) for r in new if r["video"] in old]))
                                          for k, o in (("single", "single"), ("pf", "smc"), ("ecc", "ecc"), ("none", "none"))}
        changed = []
        for r in new:
            o = old.get(r["video"])
            if o is None:
                continue
            fo = Path("results/rvd/video_transfer" if split == "testing" else "results/rvd/video_val_final") / "series" / f"{r['video']}.npz"
            fn = RAW / "series" / split / f"{r['video']}.npz"
            if fo.exists() and fn.exists():
                d = np.nanmax(np.abs(np.load(fo)["theta"] - np.load(fn)["theta"]))
                if not np.isfinite(d) or d > 0:
                    changed.append(r["video"])
        E["videos_whose_transforms_changed"] = changed
        S[split] = E
        for r in new:
            o = old.get(r["video"], {})
            table.append({"split": split, "video": r["video"], "frames": r["frames"], "icp_rejected": r["icp_rejected_pf"],
                          "fused_frames": r["fused_frames"], "dice_single": get(r, "segmentation", "single", "dice"),
                          "dice_fused": get(r, "segmentation", "fused", "dice"), "dice_fused_old": get(o, "fused", "dice"),
                          "ece_single": get(r, "segmentation", "single", "ece"), "ece_fused": get(r, "segmentation", "fused", "ece"),
                          "transfer_ap_pf": get(r, "transfer", "legacy_region", "pf", "ap"), "transfer_ap_pf_old": get(o, "transfer", "smc", "ap"),
                          "transfer_ap_ecc": get(r, "transfer", "legacy_region", "ecc", "ap"), "transfer_ap_none": get(r, "transfer", "legacy_region", "none", "ap"),
                          "transfer_dice_pf": get(r, "transfer", "legacy_region", "pf", "dice"), "transfer_dice_ecc": get(r, "transfer", "legacy_region", "ecc", "dice"),
                          "seconds": r["seconds"]["total"]})
    tr = rows_of(Path(a.train_safeguard) / "results.jsonl")
    if tr:
        old_t = {r["video"]: r for r in rows_of("results/rvd/video_train/results.jsonl")}
        changed = [r["video"] for r in tr if r["video"] in old_t and Path(a.train_safeguard, "series", f"{r['video']}.npz").exists()
                   and Path("results/rvd/video_train/series", f"{r['video']}.npz").exists()
                   and not np.array_equal(np.nan_to_num(np.load(Path(a.train_safeguard, "series", f"{r['video']}.npz"))["theta"], nan=-9e9),
                                          np.nan_to_num(np.load(Path("results/rvd/video_train/series", f"{r['video']}.npz"))["theta"], nan=-9e9))]
        S["training"] = {"videos": len(tr), "errors": rows_of(Path(a.train_safeguard) / "errors.jsonl"),
                         "videos_with_rejected_refinement_steps": int(sum((r.get("icp_rejected") or 0) > 0 for r in tr)),
                         "videos_whose_transforms_changed": len(changed), "previously_failed_now_processed": [v for v in ("0009",) if v in {r["video"] for r in tr}],
                         "seconds_per_video_mean": float(np.mean([r["seconds"] for r in tr]))}
    S["run_time_analysis_seconds"] = round(time.time() - t0, 1)
    dump("A2_rerun_with_safeguard", S); write_csv(OUT / "A2_per_video.csv", table); print(json.dumps(S, indent=2)[:4000])


def item_a4(a):
    t0 = time.time()
    counts = {}
    for s in ("training", "validation", "testing"):
        vids = [v for v in SPLIT if SPLIT[v] == s]
        counts[s] = {"videos": len(vids), "proxy_patients": len({GROUP[v] for v in vids})}
    S = {"patient_identifiers_released": False,
         "dataset_record": "635 videos, 415 patients (264 male, 151 female); no per-video patient identifier in the released labels",
         "proxy_definition": "maximal runs of video identifiers no more than 5 apart with identical clinic, sex, diagnosis, device and split",
         "proxy_total": len(set(GROUP.values())), "counts": counts, "comparisons": {}}
    new = {r["video"]: r for r in rows_of(RAW / "testing.jsonl")}
    tr = lambda k, m: {v: get(r, "transfer", "legacy_region", k, m) for v, r in new.items()}
    sg = lambda k, m: {v: get(r, "segmentation", k, m) for v, r in new.items()}
    C = S["comparisons"]
    for m in ("ap", "dice"):
        C[f"transfer_{m}_pf_vs_ecc"] = paired(tr("pf", m), tr("ecc", m))
        C[f"transfer_{m}_pf_vs_none"] = paired(tr("pf", m), tr("none", m))
        C[f"transfer_{m}_pf_vs_single"] = paired(tr("pf", m), tr("single", m))
    for m, low in (("dice", False), ("cldice", False), ("ap", False), ("ece", True), ("brier", True)):
        C[f"fused_vs_single_{m}"] = paired(sg("fused", m), sg("single", m), low)
        C[f"fused_vs_stabilized_{m}"] = paired(sg("fused", m), sg("stabilized", m), low)
    labels = {r["video"]: r["svp"] for r in rows_of("results/rvd/video_final/results.jsonl")}
    svp = {}
    pre = json.load(open("results/rvd/svp_profiles_corrected_all118.json"))
    if "per_video_test" in pre:
        rows = pre["per_video_test"]
    else:
        rows = json.load(open(OUT / "A3" / "presafeguard_adjusted_fps_file.json"))["per_video_test"]
    svp["max_peak_file_fps"] = auroc_ci({r["video"]: r["profile_peak_max"] for r in rows}, labels)
    svp["adjusted_file_fps"] = auroc_ci({r["video"]: r["profile_peak_fap"] for r in rows}, labels)
    svp["learned_file_fps"] = auroc_ci(json.load(open("results/rvd/svp_learned.json"))["test"]["scores"], labels)
    S["svp_auroc_presafeguard"] = svp
    S["run_time_seconds"] = round(time.time() - t0, 1)
    dump("A4_patients_and_clustered_ci", S)
    write_csv(OUT / "A4_per_video.csv", [{"video": v, "split": SPLIT[v], "proxy_patient": GROUP[v]} for v in sorted(GROUP)])
    print(json.dumps({k: S[k] for k in ("proxy_total", "counts")}, indent=2))


def failure(r, k):
    if k in ("pf", "pf_uniform", "none"):
        return 0.0
    z = np.load(RAW / "series" / "testing" / f"{r['video']}.npz"); A = z[f"A_{k}"]
    good = np.isfinite(A).all((1, 2)) & (np.abs(np.linalg.det(np.nan_to_num(A[:, :, :2]))) > 1e-6)
    good[r["ref_index"]] = True
    return float(1 - good.sum() / len(good)) * len(good) / max(len(good) - 1, 1)


def ecc_not_converged(r):
    z = np.load(RAW / "series" / "testing" / f"{r['video']}.npz"); ok = z["ecc_ok"].copy(); ok[r["ref_index"]] = True
    return float((~ok).sum() / max(len(ok) - 1, 1))


def item_transfer(a, name, methods, ref="pf"):
    t0 = time.time(); new = rows_of(RAW / "testing.jsonl"); S = {"videos": len(new), "region": "intersection of the covered regions of all methods", "methods": {}}
    for k in methods:
        S["methods"][k] = {m: float(np.nanmean([get(r, "transfer", "common_region", k, m) for r in new])) for m in ("ap", "dice", "cldice", "auc")}
        S["methods"][k]["failure_fraction"] = float(np.mean([failure(r, k) for r in new])) if k in ("pf", "pf_uniform", "ecc", "icp", "sift", "none") else None
        S["methods"][k]["median_step_px"] = float(np.nanmedian([get(r, "median_step_px", k) for r in new])) if k in new[0]["median_step_px"] else None
    if "ecc" in methods:
        S["methods"]["ecc"]["not_converged_fraction"] = float(np.mean([ecc_not_converged(r) for r in new]))
    S["methods"]["pf"]["gate_rejected_fraction"] = float(np.mean([r["failure_fraction"]["pf_gate_rejected"] for r in new]))
    if "pf_uniform" in methods:
        S["methods"]["pf_uniform"]["gate_rejected_fraction"] = float(np.mean([r["failure_fraction"]["pf_uniform_gate_rejected"] for r in new]))
    S["paired_vs_" + ref] = {}
    for k in methods:
        if k == ref:
            continue
        for m in ("ap", "dice"):
            S["paired_vs_" + ref][f"{m}_{ref}_minus_{k}"] = paired({r["video"]: get(r, "transfer", "common_region", ref, m) for r in new},
                                                                    {r["video"]: get(r, "transfer", "common_region", k, m) for r in new})
    S["seconds_per_video"] = {k: float(np.mean([r["seconds"].get(k, np.nan) for r in new])) for k in ("predict", "pf", "pf_uniform", "ecc", "icp", "sift")}
    S["run_time_analysis_seconds"] = round(time.time() - t0, 1)
    dump(name, S)
    write_csv(OUT / f"{name}_per_video.csv", [{"video": r["video"], "frames": r["frames"],
                                                **{f"{m}_{k}": get(r, "transfer", "common_region", k, m) for k in methods for m in ("ap", "dice")},
                                                **{f"failure_{k}": r["failure_fraction"].get(k) for k in methods}} for r in new])
    print(json.dumps(S["methods"], indent=2))


def scores_missing(W, fps, drop):
    from dcgvideo.svp.spectral import CARDIAC_BAND, band_peak, periodogram
    band = CARDIAC_BAND
    W = np.asarray(W, np.float64).copy()
    keep_rows = ~drop
    if keep_rows.sum() < 16:
        return {"profile_peak_max": np.nan, "profile_peak_fap": np.nan, "valid_frames": int(keep_rows.sum())}
    Wk = W[keep_rows]; ok = np.isfinite(Wk).mean(0) >= 0.8
    W = W[:, ok]; Wk = Wk[:, ok]
    if W.shape[1] == 0:
        return {"profile_peak_max": np.nan, "profile_peak_fap": np.nan, "valid_frames": int(keep_rows.sum())}
    idx = np.nonzero(keep_rows)[0]
    for j in range(W.shape[1]):
        m = np.isfinite(Wk[:, j]); Wk[:, j] = np.interp(idx, idx[m], Wk[m, j])
    Wk = Wk[:, Wk.std(0) > 0]
    if Wk.shape[1] == 0:
        return {"profile_peak_max": np.nan, "profile_peak_fap": np.nan, "valid_frames": int(keep_rows.sum())}
    full = np.full((len(W), Wk.shape[1]), np.nan); full[keep_rows] = Wk
    peaks = np.array([band_peak(full[:, j], fps, band)[0] for j in range(full.shape[1])])
    n = int(keep_rows.sum()); trials = max(1.0, (band[1] - band[0]) * len(W) / fps) * full.shape[1]
    single = np.clip((1.0 - peaks.max()) ** ((n - 3) / 2.0), 1e-300, 1.0 - 1e-12)
    return {"profile_peak_max": float(peaks.max()), "profile_peak_fap": float(-np.log10(max(-np.expm1(trials * np.log1p(-single)), 1e-300))), "valid_frames": n}


def item_a6(a):
    import rvd_svp_profiles as P
    t0 = time.time(); S = {}; table = []
    for fps_mode in ("file", 25.0):
        per = {}
        for split in ("validation", "testing"):
            for r in rows_of(RAW / f"{split}.jsonl"):
                z = np.load(RAW / "series" / split / f"{r['video']}.npz")
                fps = (r["fps_file"] if fps_mode == "file" else fps_mode) / r["stride"]
                drop = ~z["fused"].astype(bool); drop[r["ref_index"]] = False
                with_all = P.scores(z["widths_mean"].copy(), fps); gated = scores_missing(z["widths_mean"], fps, drop)
                per[r["video"]] = {"split": split, "svp": r["svp"], "frames": r["frames"], "gate_rejected": int(drop.sum()),
                                   "max_all": with_all["profile_peak_max"], "max_gated": gated["profile_peak_max"],
                                   "adjusted_all": with_all["profile_peak_fap"], "adjusted_gated": gated["profile_peak_fap"]}
        E = {}
        for key in ("max_all", "max_gated", "adjusted_all", "adjusted_gated"):
            val = {v: x[key] for v, x in per.items() if x["split"] == "validation"}; tst = {v: x[key] for v, x in per.items() if x["split"] == "testing"}
            lab = {v: x["svp"] for v, x in per.items()}
            E[key] = {"validation": auroc_ci(val, lab), "test": auroc_ci(tst, lab)}
            xv = np.nan_to_num(np.array(list(val.values()), float), nan=np.nanmin(list(val.values()))); yv = np.array([lab[v] for v in val])
            xt = np.nan_to_num(np.array(list(tst.values()), float), nan=np.nanmin(list(tst.values()))); yt = np.array([lab[v] for v in tst])
            bal = lambda x, y, t: 0.5 * (((x >= t) & (y == 1)).mean() / max((y == 1).mean(), 1e-9) + ((x < t) & (y == 0)).mean() / max((y == 0).mean(), 1e-9))
            thr = max(np.unique(xv), key=lambda t: bal(xv, yv, t)); b = xt >= thr
            E[key]["operating_point"] = {"threshold": float(thr), "accuracy": float((b == (yt == 1)).mean()), "recall": float(b[yt == 1].mean()),
                                         "specificity": float((~b[yt == 0]).mean()), "precision": float(yt[b].mean()) if b.any() else None}
        E["test_videos_with_gate_rejections"] = int(sum(x["gate_rejected"] > 0 for v, x in per.items() if x["split"] == "testing"))
        S[f"fps_{fps_mode}"] = E
        for v, x in per.items():
            table.append({"fps": fps_mode, "video": v, **x})
    S["run_time_seconds"] = round(time.time() - t0, 1)
    dump("A6_gate_rejection_sensitivity", S); write_csv(OUT / "A6_per_video.csv", table)
    print(json.dumps({k: {kk: (vv["test"]["auroc"] if isinstance(vv, dict) else vv) for kk, vv in e.items()} for k, e in S.items() if k.startswith("fps")}, indent=2))


def ece15(p, y):
    from dcgnet.uq import expected_calibration_error
    return expected_calibration_error(p, y, n_bins=15)


def temperature(p, y):
    from scipy.optimize import minimize_scalar
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6); z = np.log(p / (1 - p)); y = np.asarray(y, np.float64)
    nll = lambda T: float(np.mean(np.logaddexp(0, z / T) - y * z / T))
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def scale(p, T):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6); return (1 / (1 + np.exp(-np.log(p / (1 - p)) / T))).astype(np.float32)


def item_b1(a):
    import dcgnet as D
    import dcgvideo as V
    from dcgnet.uq import brier_score, error_detection_auroc
    from dcgvideo.io import read_frames, read_mask
    from dcgvideo.metrics import cldice, dice
    from dcgvideo.rvd import RVD
    from sklearn.metrics import average_precision_score
    t0 = time.time(); maps = Path(a.maps); thr0 = 0.36
    kf_cache = Path(a.maps) / "validation_keyframes.npz"
    if not kf_cache.exists():
        rvd = RVD("data/rvd"); model, _ = D.load_checkpoint("runs_rvd/finetune/model.pt", "cpu", p_drop=0.1)
        P, Y, F = [], [], []
        for k in rvd.keyframes("validation"):
            fr = read_frames(rvd.video_path(k.video), max_frames=1, stride=1, max_side=384, start=k.frame)[0]
            pr = V.make_dcgnet_predictor(model, T=3, device="cpu", keep=3)(fr)
            P.append(pr["mean"].astype(np.float16)); Y.append(read_mask(k.mask, shape=fr.shape[:2])); F.append(D.fov_from_image(fr))
        np.savez_compressed(kf_cache, prob=np.stack(P), mask=np.stack(Y), fov=np.stack(F))
    z = np.load(kf_cache)
    T_single = temperature(np.concatenate([p[f].astype(np.float32) for p, f in zip(z["prob"], z["fov"])]), np.concatenate([m[f] for m, f in zip(z["mask"], z["fov"])]))
    load = lambda split: {f.stem: dict(np.load(f)) for f in sorted((maps / split).glob("*.npz"))}
    val, test = load("validation"), load("testing")
    region = lambda d: d["fov"] & d["a_current_covered"]
    T_fused = temperature(np.concatenate([d["a_current_prob"][region(d)].astype(np.float32) for d in val.values()]),
                          np.concatenate([d["mask"][region(d)] for d in val.values()]))
    names = {"a_current": "a_current", "b_uniform": "b_uniform", "c_quality": "c_quality", "d_inverse_variance": "d_inverse_variance"}

    def views(d):
        out = {k: (d[f"{k}_prob"].astype(np.float32), d[f"{k}_temporal"].astype(np.float32)) for k in names}
        out["e_single_temperature"] = (scale(d["single_prob"], T_single), d["single_var"].astype(np.float32))
        out["single_uncalibrated"] = (d["single_prob"].astype(np.float32), d["single_var"].astype(np.float32))
        out["f_fused_temperature"] = (scale(d["a_current_prob"], T_fused), d["a_current_temporal"].astype(np.float32))
        return out
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2); best_thr = {}
    vd = {v: views(d) for v, d in val.items()}
    for k in next(iter(vd.values())):
        dices = np.array([[dice(vd[v][k][0] >= t, val[v]["mask"], region(val[v])) for t in grid] for v in vd])
        best_thr[k] = float(grid[int(np.argmax(dices.mean(0)))])
    per = {}; table = []
    for v, d in test.items():
        r = region(d); y = d["mask"]; per[v] = {}
        for k, (p, u) in views(d).items():
            m = {"dice_036": dice(p >= thr0, y, r), "dice_valthr": dice(p >= best_thr[k], y, r), "cldice": cldice(p >= thr0, y, r),
                 "ap": float(average_precision_score(y[r], p[r])), "ece": ece15(p[r], y[r]), "brier": brier_score(p[r], y[r]),
                 "uncertainty_auc": error_detection_auroc(u[r], p[r], y[r], thr0)}
            if k in names:
                m["epistemic_auc"] = error_detection_auroc(d[f"{k}_epistemic"][r].astype(np.float32), p[r], y[r], thr0)
            per[v][k] = m; table.append({"video": v, "map": k, **m})
    keys = list(next(iter(per.values())))
    S = {"test_videos": len(per), "validation_videos": len(val), "validation_keyframes_for_single_temperature": int(len(z["prob"])),
         "temperature_single": T_single, "temperature_fused": T_fused, "validation_thresholds": best_thr, "region": "field of view and covered by the fused map",
         "uncertainty_map": "temporal variance for fused maps (a to d, f); dropout variance for single-frame maps (e)",
         "means": {k: {m: float(np.nanmean([per[v][k][m] for v in per])) for m in per[next(iter(per))][k]} for k in keys}, "paired_vs_a": {}}
    for k in keys:
        if k == "a_current":
            continue
        for m, low in (("dice_036", False), ("dice_valthr", False), ("cldice", False), ("ap", False), ("ece", True), ("brier", True), ("uncertainty_auc", False)):
            S["paired_vs_a"][f"{k}_{m}"] = paired({v: per[v][k][m] for v in per}, {v: per[v]["a_current"][m] for v in per}, low)
    S["run_time_seconds"] = round(time.time() - t0, 1)
    dump("B1_fusion_baselines_temperature", S); write_csv(OUT / "B1_per_video.csv", table)
    print(json.dumps(S["means"], indent=2), json.dumps({k: S[k] for k in ("temperature_single", "temperature_fused", "validation_thresholds")}, indent=2))


def item_b4(a):
    t0 = time.time(); S = {}; table = []
    for regime in ("standard", "strong"):
        rows = rows_of(Path(a.b4) / f"{regime}.jsonl")
        if not rows:
            continue
        methods = list(rows[0]["errors"]); E = {"videos": len(rows), "per_video_mean": {}, "pooled": {}, "ap": {}, "paired_vs_pf": {}}
        for k in methods:
            E["per_video_mean"][k] = {m: float(np.nanmean([get(r, "errors", k, m) for r in rows])) for m in ("median", "p90", "within_2px", "median_after_jump", "failed")}
            err = np.concatenate([np.load(Path(a.b4) / "series" / f"{regime}_{r['video']}.npz")[f"err_{k}"] for r in rows])
            jump = np.concatenate([np.load(Path(a.b4) / "series" / f"{regime}_{r['video']}.npz")["jump"] for r in rows])
            e = np.where(np.isfinite(err), err, np.inf)
            E["pooled"][k] = {"frames": int(len(e)), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)), "within_2px": float(np.mean(e <= 2)),
                              "median_after_jump": float(np.median(e[jump])) if jump.any() else None, "jump_frames": int(jump.sum()), "failed": float(np.mean(~np.isfinite(err)))}
        for k in rows[0]["ap"]:
            E["ap"][k] = float(np.mean([r["ap"][k] for r in rows]))
        for k in methods:
            if k == "pf":
                continue
            E["paired_vs_pf"][f"median_error_{k}_minus_pf"] = paired({r["video"]: get(r, "errors", k, "median") for r in rows}, {r["video"]: get(r, "errors", "pf", "median") for r in rows}, True)
            E["paired_vs_pf"][f"ap_pf_minus_{k}"] = paired({r["video"]: r["ap"]["pf"] for r in rows}, {r["video"]: r["ap"][k] for r in rows})
        E["seconds_per_clip"] = {k: float(np.mean([r["seconds"].get(k, np.nan) for r in rows])) for k in rows[0]["seconds"]}
        S[regime] = E
        for r in rows:
            table.append({"regime": regime, "video": r["video"], "jump_frames": r["jump_frames"], "true_max_corner_px": r["true_max_corner_px"],
                          **{f"{m}_{k}": r["errors"][k][m] for k in methods for m in ("median", "p90", "within_2px", "median_after_jump", "failed")},
                          **{f"ap_{k}": x for k, x in r["ap"].items()}})
    S["superretina"] = "not run: the released weights are hosted on Google Drive, which this session's network does not allow"
    S["run_time_analysis_seconds"] = round(time.time() - t0, 1)
    dump("B4_semisynthetic_registration", S); write_csv(OUT / "B4_per_video.csv", table)
    print(json.dumps({r: {"pooled": S[r]["pooled"], "ap": S[r]["ap"]} for r in S if r in ("standard", "strong")}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("item", choices=["a2", "a4", "a5", "a6", "b1", "b2", "b3", "b4"])
    ap.add_argument("--maps", default="runs_rvd/medIA_maps"); ap.add_argument("--b4", default="results/rvd/medIA/B4_raw")
    ap.add_argument("--train-safeguard", default="results/rvd/medIA/video_train_safeguard")
    a = ap.parse_args(); warnings.filterwarnings("ignore")
    if a.item == "a5":
        item_transfer(a, "A5_vessel_icp", ["pf", "icp", "ecc", "none", "single"])
    elif a.item == "b2":
        item_transfer(a, "B2_uniform_point_weights", ["pf", "pf_uniform"])
    elif a.item == "b3":
        item_transfer(a, "B3_keypoint_baselines", ["pf", "pf_uniform", "ecc", "icp", "sift", "none", "single"])
    else:
        globals()[f"item_{a.item}"](a)


if __name__ == "__main__":
    main()
