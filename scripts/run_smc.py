"""Run the Sequential Monte Carlo video pipeline on every clip of a manifest.

  python scripts/run_smc.py --manifest data/rvd/manifest.csv --weights runs_video/s2/model.pt --out runs_smc

Per clip, writes <clip_id>.npz (fused probability, epistemic / temporal uncertainty, coverage, registration
parameters, ESS, costs, Monte Carlo width draws) and a row of results.jsonl. If the manifest gives the annotated
frame and its mask, the fused map is evaluated on that frame (it is used as the reference frame) and compared with
the single-frame prediction.
"""
import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgnet as D  # noqa: E402
import dcgvideo as V  # noqa: E402
from dcgvideo.metrics import cldice, dice  # noqa: E402
from dcgnet.uq import brier_score, error_detection_auroc, expected_calibration_error  # noqa: E402


def _clean(x):
    """NaN -> None so that results.jsonl is strict JSON."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    return None if isinstance(x, float) and math.isnan(x) else x


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)           # all-NaN medians on clips without vessels
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--p-drop", type=float, default=None, help="override the checkpoint's dropout rate (needed for MC dropout on a model trained without it: use MC TTA instead)")
    ap.add_argument("--mc", type=int, default=10); ap.add_argument("--method", default="dropout", choices=["dropout", "tta"])
    ap.add_argument("--particles", type=int, default=256); ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--max-side", type=int, default=768); ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model, thr = D.load_checkpoint(a.weights, a.device, p_drop=a.p_drop)
    pred = V.make_dcgnet_predictor(model, T=a.mc, device=a.device, method=a.method)
    done = {json.loads(l)["clip_id"] for l in open(out / "results.jsonl")} if (out / "results.jsonl").exists() else set()
    for r in V.read_manifest(a.manifest)[: a.limit]:
        if r.clip_id in done:
            continue
        t0 = time.time()
        frames, mask = r.load(a.max_frames, a.max_side)
        cfg = V.SMCConfig(n_particles=a.particles, fps=r.fps, device=a.device)
        res = V.VideoSMC(pred, cfg).run(frames, ref_idx=r.ann_frame)
        row = {"clip_id": r.clip_id, "patient": r.patient, "clinic": r.clinic, "svp": r.svp, "frames": len(frames),
               "fused_frames": int(res["fused"].sum()), "rescued_frames": int(res["rescued"].sum()),
               "median_cost": float(np.nanmedian(res["cost"])), "seconds": round(time.time() - t0, 1),
               "n_profiles": int(res["n_profiles"])}
        if mask is not None and r.ann_frame is not None:
            fov = D.fov_from_image(frames[r.ann_frame]); fr = res["fused_ref"]; v = fov & fr["covered"]
            p1, pf = res["ref_prob"], fr["prob"]
            for name, p in (("single", p1), ("fused", pf)):
                row[name] = {"dice": dice(p >= thr, mask, v), "cldice": cldice(p >= thr, mask, v),
                             "ece": expected_calibration_error(p[v], mask[v]), "brier": brier_score(p[v], mask[v])}
            row["fused"]["err_auroc_temporal"] = error_detection_auroc(fr["temporal"][v], pf[v], mask[v], thr)
            row["fused"]["err_auroc_epistemic"] = error_detection_auroc(fr["epistemic"][v], pf[v], mask[v], thr)
        np.savez_compressed(out / f"{r.clip_id}.npz", prob=res["canvas"]["prob"].astype(np.float16),
                            epistemic=res["canvas"]["epistemic"].astype(np.float16), temporal=res["canvas"]["temporal"].astype(np.float16),
                            coverage=res["canvas"]["coverage"].astype(np.float32), theta=res["theta"], ess=res["ess"], cost=res["cost"],
                            widths=res["widths"], widths_mean=res["widths_mean"], quality=res["quality"], ref_idx=res["ref_idx"])
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(_clean(row)) + "\n")
        print(json.dumps(_clean(row)), flush=True)


if __name__ == "__main__":
    main()
