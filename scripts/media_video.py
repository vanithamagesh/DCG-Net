import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgnet as D
import dcgvideo as V
from dcgvideo import geometry as G
from dcgvideo.io import read_frames, read_mask, video_fps, video_length
from dcgvideo.rvd import RVD
from dcgvideo.smc.likelihood import ChamferLikelihood
from dcgvideo.smc.refine import icp_refine
from dcgvideo.stabilize import ecc_stabilize, fuse_with_transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rvd_video import clean, seg_metrics


def ordered_predictions(base_pred, frames, ref):
    order = [ref] + list(range(ref + 1, len(frames))) + list(range(ref - 1, -1, -1))
    out = {}
    for t in order:
        out[t] = base_pred(frames[t])
    return [out[t] for t in range(len(frames))]


def lookup_predictor(frames, preds):
    index = {id(f): t for t, f in enumerate(frames)}
    return lambda frame: preds[index[id(frame)]]


def vessel_icp(preds, valid, ref, cfg):
    lik = ChamferLikelihood(cfg.beta, cfg.tau, cfg.tau_max)
    _, _, (Dn, near) = lik.reference(preds[ref]["mean"], valid[ref], with_nearest=True)
    rng = np.random.default_rng(cfg.seed); T = len(preds)
    A = np.full((T, 2, 3), np.nan); A[ref] = [[1, 0, 0], [0, 1, 0]]; failed = np.zeros(T, bool); stats = {}
    for order in (range(ref + 1, T), range(ref - 1, -1, -1)):
        cur = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        for t in order:
            pts, w = lik.frame_points(preds[t]["mean"], preds[t]["var"], valid[t], rng)
            if len(pts) < 10:
                failed[t] = True; continue
            cur = icp_refine(cur, pts.numpy().astype(np.float64), w.numpy().astype(np.float64), near, Dn,
                             (cfg.tau_max, 2.0), cfg.icp_iters, stats=stats)
            A[t] = cur
    return A, failed, int(stats.get("rejected", 0))


def sift_register(frames, valid, ref, ratio=0.8, ransac=3.0):
    sift = cv2.SIFT_create(); clahe = cv2.createCLAHE(2.0, (8, 8))
    prep = lambda f: clahe.apply(np.ascontiguousarray(f[..., 1]))
    kr, dr = sift.detectAndCompute(prep(frames[ref]), valid[ref].astype(np.uint8))
    bf = cv2.BFMatcher(cv2.NORM_L2); T = len(frames)
    A = np.full((T, 2, 3), np.nan); A[ref] = [[1, 0, 0], [0, 1, 0]]; failed = np.zeros(T, bool); inliers = np.zeros(T)
    for t in range(T):
        if t == ref:
            continue
        k, d = sift.detectAndCompute(prep(frames[t]), valid[t].astype(np.uint8))
        if d is None or dr is None or len(k) < 2 or len(kr) < 2:
            failed[t] = True; continue
        good = [m for m, n in (p for p in bf.knnMatch(d, dr, k=2) if len(p) == 2) if m.distance < ratio * n.distance]
        if len(good) < 2:
            failed[t] = True; continue
        src = np.float32([k[m.queryIdx].pt for m in good]); dst = np.float32([kr[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac)
        if M is None or not np.isfinite(M).all():
            failed[t] = True; continue
        A[t] = M; inliers[t] = int(inl.sum()) if inl is not None else 0
    return A, failed, inliers


def sanitize(A, ok=None):
    A = np.array(A, np.float64, copy=True); good = np.isfinite(A).all((1, 2))
    good &= np.abs(np.linalg.det(np.nan_to_num(A[:, :, :2]))) > 1e-6
    if ok is not None:
        good &= ok
    A[~good] = np.nan
    return A, good


def fuse_weighted(probs, vars_, valid, A, frame_weight, use_var, v0=0.01):
    H, W = probs[0].shape
    sw = np.zeros((H, W)); swp = np.zeros((H, W)); swp2 = np.zeros((H, W)); swv = np.zeros((H, W))
    for t in range(len(probs)):
        if frame_weight[t] <= 0 or not np.isfinite(A[t]).all():
            continue
        x = torch.from_numpy(np.stack([probs[t], vars_[t], valid[t].astype(np.float32)])).float()[None]
        Ainv = G.invert_t(torch.tensor(A[t][None], dtype=torch.float64)).float()
        y = G.warp_t(x.contiguous(), Ainv, (H, W))[0].double().numpy()
        p = np.clip(y[0], 0, 1); v = np.maximum(y[1], 0); inside = (y[2] > 0.999).astype(np.float64)
        w = frame_weight[t] * inside / ((v + v0) if use_var else 1.0)
        sw += w; swp += w * p; swp2 += w * p * p; swv += w * v
    covered = sw > 1e-6; s = np.maximum(sw, 1e-6); mean = swp / s
    z = lambda a: np.where(covered, a, 0).astype(np.float32)
    return {"prob": z(mean), "temporal": z(np.maximum(swp2 / s - mean ** 2, 0)), "epistemic": z(swv / s), "covered": covered}


def run(a, rvd):
    model, ck_thr = D.load_checkpoint(a.weights, "cpu", p_drop=a.p_drop)
    thr = a.threshold
    out = Path(a.out); (out / "series" / a.split).mkdir(parents=True, exist_ok=True)
    maps_dir = Path(a.maps) / a.split; maps_dir.mkdir(parents=True, exist_ok=True)
    res_file = out / f"{a.split}.jsonl"; err_file = out / f"{a.split}_errors.jsonl"
    read = lambda f: {json.loads(l)["video"] for l in open(f)} if f.exists() else set()
    vids = rvd.videos(a.split)[: a.limit]
    if a.shard:
        k, n = map(int, a.shard.split("/")); vids = vids[k::n]
    kf_by = {}
    for k in rvd.keyframes(a.split):
        kf_by.setdefault(k.video, []).append(k)
    print(f"{len(vids)} {a.split} videos in this shard", flush=True)
    for v in vids:
        if v in read(res_file) | read(err_file):
            continue
        try:
            one(a, rvd, model, thr, out, maps_dir, res_file, err_file, kf_by, v)
        except Exception as e:
            with open(err_file, "a") as f:
                f.write(json.dumps({"video": v, "stage": "evaluation", "error": repr(e)[:300]}) + "\n")
            print("failed", v, repr(e)[:200], flush=True)


def one(a, rvd, model, thr, out, maps_dir, res_file, err_file, kf_by, v):
    t_all = time.time(); tim = {}
    kf = kf_by[v][0]; path = rvd.video_path(v); fps = video_fps(path)
    after = (max(video_length(path) - kf.frame, 1) + a.stride - 1) // a.stride
    ref = 0 if after >= a.frames else min(a.frames - after, kf.frame // a.stride)
    frames = read_frames(path, max_frames=a.frames, stride=a.stride, max_side=a.max_side, start=kf.frame - ref * a.stride)
    ref = min(ref, len(frames) - 1); T = len(frames)
    mask = read_mask(kf.mask, shape=frames[ref].shape[:2])
    base_pred = V.make_dcgnet_predictor(model, T=a.mc, device="cpu", keep=a.mc)
    t0 = time.time(); preds = ordered_predictions(base_pred, frames, ref); tim["predict"] = time.time() - t0
    pred = lookup_predictor(frames, preds)
    valid = [D.fov_from_image(f) for f in frames]
    probs = [p["mean"] for p in preds]; vars_ = [p["var"] for p in preds]
    runs = {}
    try:
        for name, uniform in (("pf", False), ("pf_uniform", True)):
            cfg = V.SMCConfig(n_particles=a.particles, fps=fps / a.stride, device="cpu", seed=0, uniform_point_weights=uniform)
            t0 = time.time(); runs[name] = V.VideoSMC(pred, cfg).run(frames, ref_idx=ref); tim[name] = time.time() - t0
    except Exception as e:
        with open(err_file, "a") as f:
            f.write(json.dumps({"video": v, "frames": T, "stage": name, "error": repr(e)[:300]}) + "\n")
        print("failed", v, name, repr(e)[:200], flush=True)
        return
    res = runs["pf"]; cfg = V.SMCConfig(n_particles=a.particles, fps=fps / a.stride, seed=0)
    t0 = time.time(); A_ecc, ecc_ok = ecc_stabilize(frames, ref, valid); tim["ecc"] = time.time() - t0
    A_ecc, ecc_valid = sanitize(A_ecc)
    t0 = time.time(); A_icp, icp_fail, icp_rej = vessel_icp(preds, valid, ref, cfg); tim["icp"] = time.time() - t0
    t0 = time.time(); A_sift, sift_fail, sift_inl = sift_register(frames, valid, ref); tim["sift"] = time.time() - t0
    A_icp, icp_valid = sanitize(A_icp); icp_fail = icp_fail | ~icp_valid; icp_fail[ref] = False
    A_sift, sift_valid = sanitize(A_sift); sift_fail = sift_fail | ~sift_valid; sift_fail[ref] = False
    eye = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (T, 1, 1))
    q = np.asarray(res["quality"], float)
    q_all = q.copy(); q_all[ref] = 0
    loo_w = {"pf": q * res["fused"], "pf_uniform": q * runs["pf_uniform"]["fused"], "ecc": q_all, "icp": q_all, "sift": q_all, "none": q_all}
    loo_A = {"pf": res["A"], "pf_uniform": runs["pf_uniform"]["A"], "ecc": A_ecc, "icp": A_icp, "sift": A_sift, "none": eye}
    t0 = time.time(); loo = {}
    for k in loo_A:
        w = np.asarray(loo_w[k], float).copy(); w[ref] = 0
        loo[k] = fuse_with_transforms(probs, vars_, valid, loo_A[k], w, -1, 1.0, cfg.pooling)
    fov = D.fov_from_image(frames[ref])
    r3 = fov & loo["pf"]["covered"] & loo["ecc"]["covered"] & loo["none"]["covered"]
    rall = r3 & loo["pf_uniform"]["covered"] & loo["icp"]["covered"] & loo["sift"]["covered"]
    transfer = {"legacy_region": {k: seg_metrics(loo[k]["prob"], mask, r3, thr) for k in ("pf", "ecc", "none")},
                "common_region": {k: seg_metrics(x["prob"], mask, rall, thr) for k, x in loo.items()}}
    transfer["legacy_region"]["single"] = seg_metrics(res["ref_prob"], mask, r3, thr)
    transfer["common_region"]["single"] = seg_metrics(res["ref_prob"], mask, rall, thr)
    tim["transfer"] = time.time() - t0
    t0 = time.time()
    stab = fuse_with_transforms(probs, vars_, valid, A_ecc, q, ref, cfg.anchor_weight, cfg.pooling)
    fr = res["fused_ref"]; vv = fov & fr["covered"] & stab["covered"]
    seg = {"single": seg_metrics(res["ref_prob"], mask, vv, thr), "fused": seg_metrics(fr["prob"], mask, vv, thr),
           "stabilized": seg_metrics(stab["prob"], mask, vv, thr)}
    gate = res["fused"].astype(float); qa = q * gate; qa[ref] = cfg.anchor_weight * max(q[ref], 1e-3)
    ones = gate.copy(); ones[ref] = 1.0
    variants = {"a_current": fuse_weighted(probs, vars_, valid, res["A"], qa, True),
                "b_uniform": fuse_weighted(probs, vars_, valid, res["A"], ones, False),
                "c_quality": fuse_weighted(probs, vars_, valid, res["A"], qa, False),
                "d_inverse_variance": fuse_weighted(probs, vars_, valid, res["A"], ones, True)}
    tim["fusion_variants"] = time.time() - t0
    agree = float(np.abs(variants["a_current"]["prob"] - fr["prob"])[fov & fr["covered"] & variants["a_current"]["covered"]].mean())
    np.savez_compressed(maps_dir / f"{v}.npz", mask=mask, fov=fov, single_prob=res["ref_prob"].astype(np.float16),
                        single_var=res["ref_var"].astype(np.float16), pipeline_prob=fr["prob"].astype(np.float16),
                        pipeline_covered=fr["covered"],
                        **{f"{k}_{m}": (x[m].astype(np.float16) if m != "covered" else x[m]) for k, x in variants.items() for m in ("prob", "temporal", "epistemic", "covered")})
    steps = lambda A: np.array([np.nan if not (np.isfinite(A[t]).all() and np.isfinite(A[t - 1]).all()) else
                                G.corner_error(A[t], A[t - 1], frames[0].shape[:2]) for t in range(1, T)])
    np.savez_compressed(out / "series" / a.split / f"{v}.npz", widths=res["widths"], widths_mean=res["widths_mean"],
                        theta=res["theta"], cost=res["cost"], quality=res["quality"], fused=res["fused"], rescued=res["rescued"],
                        uniform_theta=runs["pf_uniform"]["theta"], uniform_fused=runs["pf_uniform"]["fused"],
                        A_pf=res["A"], A_ecc=A_ecc, A_icp=A_icp, A_sift=A_sift, ecc_ok=ecc_ok, icp_failed=icp_fail,
                        sift_failed=sift_fail, sift_inliers=sift_inl)
    nonref = T - 1
    row = {"video": v, "split": a.split, "svp": rvd.svp.get(v), "hospital": rvd.hospital.get(v), "device": rvd.device.get(v),
           "keyframe": kf.frame, "ref_index": ref, "frames": T, "fps_file": fps, "stride": a.stride, "threshold": thr,
           "fused_frames": int(res["fused"].sum()), "rescued_frames": int(res["rescued"].sum()),
           "icp_rejected_pf": res["icp_rejected"], "icp_rejected_pf_uniform": runs["pf_uniform"]["icp_rejected"],
           "icp_rejected_vessel_icp": icp_rej, "median_cost": float(np.nanmedian(res["cost"])) if np.isfinite(res["cost"]).any() else None,
           "n_profiles": int(res["n_profiles"]), "fusion_reimplementation_mean_abs_diff": agree,
           "failure_fraction": {"pf": 0.0, "pf_gate_rejected": float(1 - (res["fused"].sum() - 1) / max(nonref, 1)),
                                "pf_uniform": 0.0, "pf_uniform_gate_rejected": float(1 - (runs["pf_uniform"]["fused"].sum() - 1) / max(nonref, 1)),
                                "ecc": float(1 - (ecc_valid.sum() - 1) / max(nonref, 1)), "ecc_not_converged": float(1 - (ecc_ok.sum() - 1) / max(nonref, 1)), "icp": float(icp_fail.sum() / max(nonref, 1)),
                                "sift": float(sift_fail.sum() / max(nonref, 1)), "none": 0.0},
           "median_step_px": {k: float(np.nanmedian(steps(A))) if np.isfinite(steps(A)).any() else None for k, A in loo_A.items() if k != "none"},
           "segmentation": seg, "transfer": transfer, "seconds": {k: round(x, 1) for k, x in tim.items()} | {"total": round(time.time() - t_all, 1)}}
    with open(res_file, "a") as f:
        f.write(json.dumps(clean(row)) + "\n")
    print(json.dumps(clean({"video": v, "frames": T, "s": row["seconds"]["total"], "ap_pf": transfer["common_region"]["pf"].get("ap"),
                            "ap_ecc": transfer["common_region"]["ecc"].get("ap"), "ap_icp": transfer["common_region"]["icp"].get("ap"),
                            "ap_sift": transfer["common_region"]["sift"].get("ap"), "ap_unif": transfer["common_region"]["pf_uniform"].get("ap"),
                            "agree": agree})), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/rvd"); ap.add_argument("--out", default="results/rvd/medIA/raw")
    ap.add_argument("--maps", default="runs_rvd/medIA_maps"); ap.add_argument("--weights", default="runs_rvd/finetune/model.pt")
    ap.add_argument("--threshold", type=float, default=0.36); ap.add_argument("--p-drop", type=float, default=0.1)
    ap.add_argument("--split", default="testing"); ap.add_argument("--frames", type=int, default=64); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max-side", type=int, default=384); ap.add_argument("--mc", type=int, default=3); ap.add_argument("--particles", type=int, default=256)
    ap.add_argument("--limit", type=int); ap.add_argument("--shard"); ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(); torch.set_num_threads(a.threads); cv2.setNumThreads(a.threads); warnings.filterwarnings("ignore")
    run(a, RVD(a.root))


if __name__ == "__main__":
    main()
