import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgvideo as V
from dcgvideo import geometry as G
from dcgvideo.metrics import dice
from dcgvideo.stabilize import ecc_stabilize, fuse_with_transforms
from dcgvideo.svp.classifier import FEATURES, SVPClassifier, analyse_draws
from dcgnet.uq import brier_score, error_detection_auroc, expected_calibration_error


def best_dice(p, y, v):
    return max(dice(p >= t, y, v) for t in np.arange(0.1, 0.91, 0.05))


def run_clip(i, a, predictor_factory):
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng([a.seed, i])
    src = V.procedural_fundus(512, seed=1000 * a.seed + i)
    clip = V.render_clip(src, T=a.frames, out=a.size, rng=rng, svp=(i % 2 == 0), p_disc=1.0)
    frames = list(clip["frames"])
    base_pred = predictor_factory(clip, frames, i); cache = {}

    def pred(frame):
        r = base_pred(frame); cache[id(frame)] = (r["mean"], r["var"]); return r
    t0 = time.time()
    cfg = V.SMCConfig(n_particles=a.particles, seed=i, device=a.device)
    res = V.VideoSMC(pred, cfg).run(frames, ref_idx=0, valid=list(clip["valid"]), disc=clip["disc_frame0"])
    sec = time.time() - t0
    A_ecc, _ = ecc_stabilize(frames, 0, list(clip["valid"]))
    stab = fuse_with_transforms([cache[id(f)][0] for f in frames], [cache[id(f)][1] for f in frames], list(clip["valid"]),
                                A_ecc, res["quality"], 0, cfg.anchor_weight, cfg.pooling)
    hw = (a.size, a.size); I = np.array([[1.0, 0, 0], [0, 1, 0]])
    gt = [G.compose(clip["A"][0], G.invert(clip["A"][t])) for t in range(a.frames)]
    err = np.array([G.corner_error(res["A"][t], gt[t], hw) for t in range(1, a.frames)])
    base = np.array([G.corner_error(I, gt[t], hw) for t in range(1, a.frames)])
    ecc = np.array([G.corner_error(A_ecc[t], gt[t], hw) for t in range(1, a.frames)])
    y, v = clip["masks"][0], clip["valid"][0] & res["fused_ref"]["covered"] & stab["covered"]
    p1, pf = res["ref_prob"], res["fused_ref"]["prob"]
    svp = analyse_draws(res["widths"], 25.0, n_perm=a.perm, seed=i)
    row = {"clip": i, "svp": int(clip["svp"]), "true_hr": clip["hr"], "est_hr": svp["freq"], "seconds": round(sec, 1),
           "reg_median": float(np.median(err)), "reg_p90": float(np.percentile(err, 90)), "within_2px": float((err <= 2).mean()),
           "noreg_median": float(np.median(base)), "ecc_median": float(np.median(ecc)), "ecc_p90": float(np.percentile(ecc, 90)),
           "ecc_within_2px": float((ecc <= 2).mean()), "ap_stab": float(average_precision_score(y[v], stab["prob"][v])),
           "dice_stab": best_dice(stab["prob"], y, v), "rescued": int(res["rescued"].sum()), "fused_frames": int(res["fused"].sum()),
           "ap_single": float(average_precision_score(y[v], p1[v])), "ap_fused": float(average_precision_score(y[v], pf[v])),
           "dice_single": best_dice(p1, y, v), "dice_fused": best_dice(pf, y, v),
           "auroc_err_temporal": error_detection_auroc(res["fused_ref"]["temporal"][v], pf[v], y[v]),
           "auroc_err_epistemic": error_detection_auroc(res["fused_ref"]["epistemic"][v], pf[v], y[v]),
           "n_profiles": int(res["n_profiles"])}
    row.update({f"f_{k}": float(x) for k, x in zip(FEATURES, svp["features"])})
    return row, (clip, res, err)


def figures(out, rows, example):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    clip, res, err = example
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.3))
    ax[0].imshow(clip["frames"][0]); ax[0].set_title("synthetic handheld frame"); ax[0].axis("off")
    ax[1].imshow(res["ref_prob"], cmap="gray"); ax[1].set_title("single-frame probability"); ax[1].axis("off")
    ax[2].imshow(res["canvas"]["prob"], cmap="gray"); ax[2].set_title("fused probability (SMC)"); ax[2].axis("off")
    ax[3].imshow(res["canvas"]["temporal"], cmap="magma"); ax[3].set_title("registration / temporal variance"); ax[3].axis("off")
    fig.tight_layout(); fig.savefig(out / "example_maps.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    r = {k: np.array([x[k] for x in rows]) for k in rows[0]}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].scatter(r["noreg_median"], r["reg_median"], s=18)
    m = max(r["noreg_median"].max(), 1); ax[0].plot([0, m], [0, m], "k--", lw=0.8)
    ax[0].set_xlabel("no registration: median error (px)"); ax[0].set_ylabel("SMC: median error (px)"); ax[0].set_title("registration per clip")
    ax[1].scatter(r["ap_single"], r["ap_fused"], s=18, c=r["reg_median"], cmap="viridis"); lo = min(r["ap_single"].min(), r["ap_fused"].min())
    ax[1].plot([lo, 1], [lo, 1], "k--", lw=0.8); ax[1].set_xlabel("AP single frame"); ax[1].set_ylabel("AP fused")
    ax[1].set_title("segmentation (colour = registration error)")
    pos = r["svp"] == 1
    ax[2].scatter(r["true_hr"][pos], r["est_hr"][pos], s=18); ax[2].plot([0.8, 2], [0.8, 2], "k--", lw=0.8)
    ax[2].set_xlabel("true heart rate (Hz)"); ax[2].set_ylabel("estimated pulsation frequency (Hz)"); ax[2].set_title("SVP-present clips")
    fig.tight_layout(); fig.savefig(out / "summary_scatter.png", dpi=120, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=40); ap.add_argument("--frames", type=int, default=75)
    ap.add_argument("--size", type=int, default=256); ap.add_argument("--particles", type=int, default=256)
    ap.add_argument("--perm", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights"); ap.add_argument("--p-drop", type=float, default=0.1); ap.add_argument("--mc", type=int, default=8)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--out", default="results/synthetic")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.weights:
        import dcgnet as D
        model, _ = D.load_checkpoint(a.weights, a.device, p_drop=a.p_drop)
        shared = V.make_dcgnet_predictor(model, T=a.mc, device=a.device)
        factory = lambda clip, frames, i: shared
        predictor = f"DCG-Net ({a.weights}, MC dropout T={a.mc})"
    else:
        def factory(clip, frames, i):
            p = V.make_oracle_predictor(list(clip["masks"]), noise=0.2, miss_rate=0.15, seed=i); p.register(frames); return p
        predictor = "oracle (blurred ground truth + noise + missed segments, 8 samples)"

    rows, example = [], None
    for i in range(a.clips):
        row, ex = run_clip(i, a, factory); rows.append(row)
        if example is None and row["svp"]:
            example = ex
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if not k.startswith("f_")}), flush=True)

    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    X = np.array([[r[f"f_{k}"] for k in FEATURES] for r in rows]); y = np.array([r["svp"] for r in rows])
    oof = np.zeros(len(y))
    k = max(2, min(5, int(np.bincount(y, minlength=2).min())))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=a.seed).split(X, y):
        oof[te] = SVPClassifier().fit(X[tr], y[tr]).predict_proba(X[te])
    rng = np.random.default_rng(a.seed); boots = []
    for _ in range(2000):
        s = rng.integers(len(y), size=len(y))
        if len(set(y[s])) == 2:
            boots.append(roc_auc_score(y[s], oof[s]))
    for r, p in zip(rows, oof):
        r["p_svp"] = float(p)

    col = lambda k: np.array([r[k] for r in rows], np.float64)
    pos = y == 1
    summary = {
        "predictor": predictor, "clips": a.clips, "frames_per_clip": a.frames, "frame_size": a.size, "particles": a.particles,
        "registration": {"median_err_px": float(np.median(col("reg_median"))), "p90_err_px": float(np.median(col("reg_p90"))),
                         "frames_within_2px": float(np.mean(col("within_2px"))), "no_registration_median_px": float(np.median(col("noreg_median"))),
                         "clips_with_median_err_le_2px": float(np.mean(col("reg_median") <= 2)),
                         "ecc_median_err_px": float(np.median(col("ecc_median"))), "ecc_p90_err_px": float(np.median(col("ecc_p90"))),
                         "ecc_frames_within_2px": float(np.mean(col("ecc_within_2px"))),
                         "ecc_clips_with_median_err_le_2px": float(np.mean(col("ecc_median") <= 2))},
        "segmentation": {"ap_single": float(np.mean(col("ap_single"))), "ap_fused": float(np.mean(col("ap_fused"))),
                         "ap_stab": float(np.mean(col("ap_stab"))), "best_dice_stab": float(np.mean(col("dice_stab"))),
                         "fused_better_than_stab_fraction": float(np.mean(col("ap_fused") > col("ap_stab"))),
                         "fused_better_ap_fraction": float(np.mean(col("ap_fused") > col("ap_single"))),
                         "best_dice_single": float(np.mean(col("dice_single"))), "best_dice_fused": float(np.mean(col("dice_fused")))},
        "uncertainty": {"error_detection_auroc_temporal": float(np.nanmean(col("auroc_err_temporal"))),
                        "error_detection_auroc_epistemic": float(np.nanmean(col("auroc_err_epistemic")))},
        "svp": {"auroc": float(roc_auc_score(y, oof)), "auroc_95ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                "brier": brier_score(oof, y), "ece": expected_calibration_error(oof, y, n_bins=10),
                "accuracy_at_0.5": float(np.mean((oof >= 0.5) == y)),
                "heart_rate_abs_err_hz_median": float(np.median(np.abs(col("est_hr")[pos] - col("true_hr")[pos])))},
        "seconds_per_clip": float(np.mean(col("seconds"))),
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    with open(out / "per_clip.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    s = summary; R, S, U, P = s["registration"], s["segmentation"], s["uncertainty"], s["svp"]
    md = f"""# Synthetic benchmark

Predictor: {predictor}. {a.clips} clips x {a.frames} frames ({a.size} x {a.size}), {a.particles} particles; half of the clips have venous pulsation.
These are simulated clips (procedural fundus images), not real video.

| Registration | no registration | ECC stabilisation | SMC (ours) |
|---|---|---|---|
| median corner error (px) | {R['no_registration_median_px']:.2f} | {R['ecc_median_err_px']:.2f} | {R['median_err_px']:.2f} |
| 90th percentile error (px, median over clips) | | {R['ecc_p90_err_px']:.2f} | {R['p90_err_px']:.2f} |
| frames registered within 2 px | | {100 * R['ecc_frames_within_2px']:.1f}% | {100 * R['frames_within_2px']:.1f}% |
| clips with median error <= 2 px | | {100 * R['ecc_clips_with_median_err_le_2px']:.1f}% | {100 * R['clips_with_median_err_le_2px']:.1f}% |

| Segmentation (reference frame) | single frame | stabilise, then fuse | fused (SMC) |
|---|---|---|---|
| average precision | {S['ap_single']:.4f} | {S['ap_stab']:.4f} | {S['ap_fused']:.4f} |
| Dice at best threshold | {S['best_dice_single']:.4f} | {S['best_dice_stab']:.4f} | {S['best_dice_fused']:.4f} |

Fused AP higher than single-frame AP in {100 * S['fused_better_ap_fraction']:.0f}% of clips, and higher than stabilise-then-fuse in {100 * S['fused_better_than_stab_fraction']:.0f}%.
Error-detection AUROC of the uncertainty maps: temporal {U['error_detection_auroc_temporal']:.3f}, epistemic {U['error_detection_auroc_epistemic']:.3f}.

| SVP detection (stratified k-fold CV, k <= 5) | value |
|---|---|
| AUROC | {P['auroc']:.3f} (95% CI {P['auroc_95ci'][0]:.3f}-{P['auroc_95ci'][1]:.3f}) |
| accuracy at 0.5 | {100 * P['accuracy_at_0.5']:.1f}% |
| Brier score | {P['brier']:.3f} |
| ECE | {P['ece']:.3f} |
| median heart-rate error, SVP clips (Hz) | {P['heart_rate_abs_err_hz_median']:.3f} |

Mean run time {s['seconds_per_clip']:.1f} s per clip (CPU).
"""
    (out / "results.md").write_text(md); print(md)
    try:
        figures(out / "figures", rows, example)
    except ImportError:
        print("matplotlib not installed: figures skipped")


if __name__ == "__main__":
    main()
