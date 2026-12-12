import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgnet as D
import dcgvideo as V
from dcgvideo import geometry as G
from dcgvideo.io import _resize, read_mask
from dcgvideo.rvd import RVD
from dcgvideo.sim.motion import MotionPrior, sample_path
from dcgvideo.sim.optics import OpticsRanges, apply_optics, sample_clip_optics
from dcgvideo.stabilize import ecc_stabilize, fuse_with_transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from media_video import lookup_predictor, ordered_predictions, sanitize, sift_register, vessel_icp
from rvd_video import clean

REGIMES = {"standard": MotionPrior(p_jump=0.05, jump_scale=8.0), "strong": MotionPrior(p_jump=0.12, jump_scale=14.0)}


def make_clip(image, mask, prior, rng, T=40, fps=25.0):
    H, W = image.shape[:2]; c = (W / 2, H / 2)
    fov = D.fov_from_image(image)
    params = sample_path(T, rng, prior, fps)
    A = np.stack([G.similarity(params[t], c) for t in range(T)])
    op = sample_clip_optics(rng, OpticsRanges())
    frames, valid = [image.copy()], [fov]
    for t in range(1, T):
        fr = cv2.warpAffine(image, A[t], (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        fv = cv2.warpAffine(fov.astype(np.uint8), A[t], (W, H), flags=cv2.INTER_NEAREST) > 0
        vel = G.apply(A[t], np.array([c]))[0] - G.apply(A[t - 1], np.array([c]))[0]
        frames.append(apply_optics(fr, op, rng, vel, fv)); valid.append(fv)
    return frames, valid, A


def summarize_errors(err, jump):
    e = np.where(np.isfinite(err), err, np.inf)
    out = {"median": float(np.median(e)), "p90": float(np.percentile(e, 90)), "within_2px": float(np.mean(e <= 2.0)),
           "failed": float(np.mean(~np.isfinite(err)))}
    out["median_after_jump"] = float(np.median(e[jump])) if jump.any() else None
    out["jump_frames"] = int(jump.sum())
    return out


def run(a, rvd):
    model, _ = D.load_checkpoint(a.weights, "cpu", p_drop=a.p_drop)
    out = Path(a.out); (out / "series").mkdir(parents=True, exist_ok=True)
    res_file = out / f"{a.regime}.jsonl"
    done = {json.loads(l)["video"] for l in open(res_file)} if res_file.exists() else set()
    kfs = {}
    for k in rvd.keyframes("testing"):
        kfs.setdefault(k.video, k)
    vids = sorted(kfs)[: a.limit]
    if a.shard:
        k, n = map(int, a.shard.split("/")); vids = vids[k::n]
    prior = REGIMES[a.regime]
    for v in vids:
        if v in done:
            continue
        t_all = time.time(); tim = {}; kf = kfs[v]
        image = _resize(np.asarray(Image.open(kf.image).convert("RGB")), a.max_side)
        mask = read_mask(kf.mask, shape=image.shape[:2])
        rng = np.random.default_rng([int(v), 0 if a.regime == "standard" else 1])
        frames, valid, A_true = make_clip(image, mask, prior, rng, a.frames)
        T = len(frames); hw = image.shape[:2]
        truth = np.stack([G.invert(A_true[t]) for t in range(T)])
        base_pred = V.make_dcgnet_predictor(model, T=a.mc, device="cpu", keep=a.mc)
        t0 = time.time(); preds = ordered_predictions(base_pred, frames, 0); tim["predict"] = time.time() - t0
        probs = [p["mean"] for p in preds]; vars_ = [p["var"] for p in preds]
        cfg = V.SMCConfig(n_particles=a.particles, fps=25.0, device="cpu", seed=0)
        t0 = time.time(); res = V.VideoSMC(lookup_predictor(frames, preds), cfg).run(frames, ref_idx=0, valid=valid, with_widths=False); tim["pf"] = time.time() - t0
        t0 = time.time(); A_ecc, ecc_ok = ecc_stabilize(frames, 0, valid); tim["ecc"] = time.time() - t0
        t0 = time.time(); A_icp, icp_fail, _ = vessel_icp(preds, valid, 0, cfg); tim["icp"] = time.time() - t0
        t0 = time.time(); A_sift, sift_fail, _ = sift_register(frames, valid, 0); tim["sift"] = time.time() - t0
        A_ecc, _ = sanitize(A_ecc); A_icp, _ = sanitize(A_icp); A_sift, _ = sanitize(A_sift)
        eye = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (T, 1, 1))
        methods = {"pf": res["A"], "ecc": A_ecc, "icp": A_icp, "sift": A_sift, "none": eye}
        jump = np.array([G.corner_error(A_true[t], A_true[t - 1], hw) > 8.0 for t in range(1, T)])
        errs = {k: np.array([G.corner_error(M[t], truth[t], hw) if np.isfinite(M[t]).all() else np.nan for t in range(1, T)]) for k, M in methods.items()}
        q = np.asarray(res["quality"], float)
        weights = {k: q.copy() for k in methods}; weights["pf"] = q * res["fused"]
        fused = {k: fuse_with_transforms(probs, vars_, valid, M, weights[k], 0, cfg.anchor_weight, cfg.pooling) for k, M in methods.items()}
        region = valid[0].copy()
        for f in fused.values():
            region &= f["covered"]
        from sklearn.metrics import average_precision_score
        ap = {k: float(average_precision_score(mask[region], f["prob"][region])) for k, f in fused.items()}
        ap["single"] = float(average_precision_score(mask[region], probs[0][region]))
        np.savez_compressed(out / "series" / f"{a.regime}_{v}.npz", truth=truth, jump=jump, **{f"A_{k}": M for k, M in methods.items()},
                            **{f"err_{k}": e for k, e in errs.items()}, pf_fused=res["fused"], quality=q)
        row = {"video": v, "regime": a.regime, "frames": T, "jump_frames": int(jump.sum()),
               "true_max_corner_px": float(max(G.corner_error(A_true[t], eye[t], hw) for t in range(T))),
               "errors": {k: summarize_errors(e, jump) for k, e in errs.items()}, "ap": ap,
               "pf_gate_rejected": float(1 - (res["fused"].sum() - 1) / (T - 1)), "icp_rejected_pf": res["icp_rejected"],
               "seconds": {k: round(x, 1) for k, x in tim.items()} | {"total": round(time.time() - t_all, 1)}}
        with open(res_file, "a") as f:
            f.write(json.dumps(clean(row)) + "\n")
        print(json.dumps(clean({"video": v, "regime": a.regime, "median": {k: round(x["median"], 2) for k, x in row["errors"].items()},
                                "ap": {k: round(x, 3) for k, x in ap.items()}, "s": row["seconds"]["total"]})), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/rvd"); ap.add_argument("--out", default="results/rvd/medIA/B4_raw")
    ap.add_argument("--weights", default="runs_rvd/finetune/model.pt"); ap.add_argument("--p-drop", type=float, default=0.1)
    ap.add_argument("--regime", choices=sorted(REGIMES), default="standard"); ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--max-side", type=int, default=384); ap.add_argument("--mc", type=int, default=3); ap.add_argument("--particles", type=int, default=256)
    ap.add_argument("--limit", type=int); ap.add_argument("--shard"); ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(); torch.set_num_threads(a.threads); cv2.setNumThreads(a.threads); warnings.filterwarnings("ignore")
    run(a, RVD(a.root))


if __name__ == "__main__":
    main()
