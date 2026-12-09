"""Monte Carlo uncertainty evaluation of DCG-Net (calibration, uncertainty quality, bootstrap CIs,
conformal false-negative-rate control, biomarker intervals, optional simulated acquisition shift).

DRIVE / CHASE_DB1 (calibration = the four held-out training images):
    python scripts/uncertainty_eval.py --dataset DRIVE --data data/sgl/dataset --weights weights/dcgnet_drive_seed*.pt --out unc
Any other dataset (HRF, FIVES, ...) as folders; calibration images given separately:
    python scripts/uncertainty_eval.py --dataset FOLDER --images X/images --labels X/manual1 --masks X/mask \
        --calib-images C/images --calib-labels C/manual1 --scale 0.5 --weights ... --out unc
Models trained with --dropout > 0 additionally give MC-dropout samples (--samples per model and view).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgnet as D  # noqa: E402
from dcgnet import uncertainty as U  # noqa: E402
from dcgnet.shift import shifted_case  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("DRIVE", "CHASE", "FOLDER"), required=True)
    ap.add_argument("--data", type=Path, help="root with DRIVE/, DRIVET/, CHASE/, CHASET/")
    ap.add_argument("--images", type=Path); ap.add_argument("--labels", type=Path); ap.add_argument("--masks", type=Path)
    ap.add_argument("--calib-images", type=Path); ap.add_argument("--calib-labels", type=Path); ap.add_argument("--calib-masks", type=Path)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--weights", type=Path, nargs="+", required=True)
    ap.add_argument("--samples", type=int, default=10, help="MC-dropout draws per model and view (models with dropout only)")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.10, help="conformal target for the expected vessel FNR")
    ap.add_argument("--keep", type=int, default=24, help="samples kept per image for biomarker propagation (0 = off)")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--shift", nargs="*", default=[], help="e.g. blur:3 haze:2 (applied to the test images)")
    ap.add_argument("--out", type=Path, default=Path("uncertainty"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); t0 = time.time()

    if a.dataset == "FOLDER":
        test = D.load_folder(a.images, a.labels, a.masks, a.scale)
        calib = D.load_folder(a.calib_images, a.calib_labels, a.calib_masks, a.scale) if a.calib_images else []
    else:
        test = D.load_dataset(a.data, a.dataset, "test")
        calib = [c for c in D.load_dataset(a.data, a.dataset, "train") if c.id in D.VAL_IDS[a.dataset]]
    models = [D.load_checkpoint(w, a.device)[0] for w in a.weights]
    mc = dict(samples=a.samples, tta=not a.no_tta)
    print(f"{len(models)} model(s), dropout in {sum(U.has_dropout(m) for m in models)}; "
          f"{len(calib)} calibration and {len(test)} test images", flush=True)

    # threshold: best pooled F1 on the calibration images (fallback: mean checkpoint threshold)
    cal_pred = {c.id: U.mc_predict(models, c, a.device, **mc)["mean"] for c in calib}
    thr = D.best_threshold(cal_pred, calib, 0.30, 0.90)[1] if calib else float(np.mean([D.load_checkpoint(w)[1] for w in a.weights]))
    res = {"weights": [str(w) for w in a.weights], "threshold": thr, "mc": mc, "settings": {}}

    for setting in ["clean"] + a.shift:
        cases = test if setting == "clean" else [shifted_case(c, setting.split(":")[0], int(setting.split(":")[1]), seed=i)
                                                 for i, c in enumerate(test)]
        acc = U.Accumulator(thr); cnts, means, bio_rows = [], {}, []
        for c in cases:
            pr = U.mc_predict(models, c, a.device, keep=a.keep, **mc); acc.add(c, pr)
            cnts.append(D.engine.counts(pr["mean"], c, thr)); means[c.id] = pr["mean"]
            if a.keep and setting == "clean":
                ref = U.biomarkers(c.target > 0, c.fov); mcb = U.propagate_biomarkers(pr["samples"], c.fov, thr)
                bio_rows.append({"case": c.id, **{f"{k}_{s}": (ref[k] if s == "reference" else mcb[k][s])
                                                  for k in ref for s in ("reference", "mean", "lo", "hi")}})
            print(f"[{setting}] {c.id}: S = {pr['n_samples']}", flush=True)
        s, _ = D.evaluate(means, cases, thr)
        out = dict(metrics={k: v for k, v in s.items() if isinstance(v, float)}, calibration=acc.summary(),
                   bootstrap=U.bootstrap_ci(cnts, n=a.bootstrap))
        if calib and setting == "clean":
            for region in ("all", "thin"):
                t_c, cal_fnr = U.conformal_threshold(cal_pred, calib, a.alpha, region)
                if t_c is None:
                    out[f"conformal_{region}"] = dict(alpha=a.alpha, note=f"infeasible with {len(calib)} calibration images "
                                                                         f"(needs alpha >= 1/(n+1) = {1 / (len(calib) + 1):.3f})")
                    continue
                test_fnr = [U.fnr_curve(means[c.id], c, [t_c], region)[0] for c in cases]
                out[f"conformal_{region}"] = dict(alpha=a.alpha, threshold=t_c, calibration_fnr=cal_fnr,
                                                  test_mean_fnr=float(np.mean(test_fnr)), test_max_fnr=float(np.max(test_fnr)))
        if bio_rows:
            with open(a.out / "biomarkers.csv", "w", newline="") as h:
                w = csv.DictWriter(h, fieldnames=list(bio_rows[0])); w.writeheader(); w.writerows(bio_rows)
            out["biomarker_coverage"] = {k: float(np.mean([r[f"{k}_lo"] <= r[f"{k}_reference"] <= r[f"{k}_hi"] for r in bio_rows]))
                                         for k in U.biomarkers(np.zeros((8, 8), bool), np.ones((8, 8)))}
        res["settings"][setting] = out
        cal = out["calibration"]
        print(f"== {setting}: F1 {100 * s['f1']:.2f} [{100 * out['bootstrap']['f1']['lo']:.2f}, {100 * out['bootstrap']['f1']['hi']:.2f}]  "
              f"AUC {100 * s['auc']:.2f}  ECE {100 * cal['ece']:.3f}  Brier {cal['brier']:.4f}  "
              f"error-AUROC(total) {cal.get('total_error_auroc', float('nan')):.3f}", flush=True)
    (a.out / "uncertainty_results.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out / 'uncertainty_results.json'}")


if __name__ == "__main__":
    main()
