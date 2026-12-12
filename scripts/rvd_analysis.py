import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgnet as D
import dcgvideo as V
from dcgnet.uq import mc_dropout_predict
from dcgvideo.io import read_frames, read_mask, video_fps, video_length
from dcgvideo.rvd import RVD
from dcgvideo.stabilize import ecc_stabilize, fuse_with_transforms

NB = 20
UB = np.linspace(-8.0, 0.0, 81)
RADII = np.array([0.0, 1.0, 1.5, 2.0, 3.0, 1e9])


def rel_bins(p, y):
    b = np.minimum((p * NB).astype(int), NB - 1)
    return np.stack([np.bincount(b, minlength=NB), np.bincount(b, p, NB), np.bincount(b, y.astype(float), NB)])


def unc_bins(u, err):
    b = np.clip(np.digitize(np.log10(np.maximum(u, 1e-12)), UB) - 1, 0, len(UB) - 2)
    return np.stack([np.bincount(b, minlength=len(UB) - 1), np.bincount(b, err.astype(float), len(UB) - 1)])


def keyframes(a):
    rvd = RVD(a.root); out = Path(a.out); part = out / "keyframes"; part.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = D.load_checkpoint(a.weights, device, p_drop=a.p_drop)
    kfs = rvd.keyframes("testing")[: a.limit]

    def run(k, keep=False):
        c = rvd.case(k, a.max_side); v = c.fov > 0; y = c.target > 0
        p = D.predict(model, c, device, tta=True)
        r = mc_dropout_predict(model, c, T=a.mc, batch=4, device=device, seed=0)
        if keep:
            return c.image, y, v, p.astype(np.float16), r["mi"].astype(np.float16)
        err = ((r["mean"] >= a.threshold) != y)[v]
        sk = skeletonize(y & v); radius = ndi.distance_transform_edt(y)
        _, idx = ndi.distance_transform_edt(~sk, return_indices=True)
        local = radius[tuple(idx)]; sel = y & v
        wb = np.clip(np.digitize(local[sel], RADII, right=True) - 1, 0, len(RADII) - 2); n = len(RADII) - 1
        hit = (p >= a.threshold)[sel]; b = (p >= a.threshold) & v
        tp, fp, fn = int((b & y).sum()), int((b & ~y).sum()), int((~b & y & v).sum())
        return {"rel_tta": rel_bins(p[v], y[v]), "rel_mc": rel_bins(r["mean"][v], y[v]), "unc_mi": unc_bins(r["mi"][v], err),
                "unc_var": unc_bins(r["var"][v], err), "unc_entropy": unc_bins(r["entropy"][v], err),
                "width": np.stack([np.bincount(wb, minlength=n), np.bincount(wb, hit.astype(float), n), np.bincount(wb, r["mi"][sel], n), np.bincount(wb, r["entropy"][sel], n)]),
                "row": np.array([2 * tp / max(2 * tp + fp + fn, 1), float(y[v].mean()), float(r["mi"][v].mean())])}
    for i, k in enumerate(kfs):
        f = part / f"{k.video}_{k.frame}.npz"
        if not f.exists():
            np.savez_compressed(f, **run(k))
        if i % 20 == 0:
            print(i, len(kfs), flush=True)
    acc = {}; rows = []
    for k in kfs:
        z = np.load(part / f"{k.video}_{k.frame}.npz")
        for key in ("rel_tta", "rel_mc", "unc_mi", "unc_var", "unc_entropy", "width"):
            acc[key] = acc.get(key, 0) + z[key]
        rows.append({"id": f"{k.video}_{k.frame}", "hospital": rvd.hospital.get(k.video), "f1": float(z["row"][0]), "vessel_fraction": float(z["row"][1]), "mean_mi": float(z["row"][2])})
    order = sorted(rows, key=lambda r: r["f1"]); by_id = {f"{k.video}_{k.frame}": k for k in kfs}
    picks = {"low": order[len(order) // 10]["id"], "median": order[len(order) // 2]["id"], "high": order[(9 * len(order)) // 10]["id"]}
    ex = {}
    for name, cid in picks.items():
        im, y, v, p, mi = run(by_id[cid], keep=True)
        ex.update({f"{name}_image": im, f"{name}_mask": y, f"{name}_fov": v, f"{name}_prob": p, f"{name}_mi": mi})
    np.savez_compressed(out / "keyframes.npz", radii=RADII, ub=UB, **acc, **ex)
    (out / "keyframes.json").write_text(json.dumps({"threshold": a.threshold, "max_side": a.max_side, "mc": a.mc, "picks": picks, "rows": rows}, indent=1))
    print("done", flush=True)


def video(a):
    rvd = RVD(a.root); out = Path(a.out) / "video_bins"; out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck_thr = D.load_checkpoint(a.weights, device, p_drop=a.p_drop)
    thr = a.threshold if a.threshold is not None else ck_thr
    cache = {}; state = {}

    def pred(frame):
        r = state["base"](frame); cache[id(frame)] = (r["mean"], r["var"]); return r
    vids = [v for v in rvd.videos("testing") if Path(rvd.video_path(v)).exists()]
    vids = [vids[i] for i in np.random.default_rng(0).permutation(len(vids))]
    vids = ([a.example] if a.example else []) + [v for v in vids if v != a.example]
    kf_by = {}
    for k in rvd.keyframes("testing"):
        kf_by.setdefault(k.video, []).append(k)
    for v in vids[a.offset: a.limit: a.step]:
        if (out / f"{v}.npz").exists():
            continue
        kf = kf_by[v][0]; path = rvd.video_path(v); fps = video_fps(path)
        after = (max(video_length(path) - kf.frame, 1) + a.stride - 1) // a.stride
        ref = 0 if after >= a.frames else min(a.frames - after, kf.frame // a.stride)
        frames = read_frames(path, max_frames=a.frames, stride=a.stride, max_side=a.video_side, start=kf.frame - ref * a.stride)
        ref = min(ref, len(frames) - 1)
        mask = read_mask(kf.mask, shape=frames[ref].shape[:2])
        cfg = V.SMCConfig(n_particles=256, fps=fps / a.stride, device="cpu", seed=0)
        cache.clear(); state["base"] = V.make_dcgnet_predictor(model, T=a.mc_video, device=device, keep=a.mc_video)
        res = V.VideoSMC(pred, cfg).run(frames, ref_idx=ref)
        valid = [D.fov_from_image(f) for f in frames]
        probs = [cache[id(f)][0] for f in frames]; vars_ = [cache[id(f)][1] for f in frames]
        A_ecc, _ = ecc_stabilize(frames, ref, valid)
        stab = fuse_with_transforms(probs, vars_, valid, A_ecc, res["quality"], ref, cfg.anchor_weight, cfg.pooling)
        fov = D.fov_from_image(frames[ref]); fr = res["fused_ref"]; vv = fov & fr["covered"] & stab["covered"]
        if vv.sum() == 0:
            continue
        y = mask[vv]
        save = {"rel_single": rel_bins(res["ref_prob"][vv], y), "rel_stab": rel_bins(stab["prob"][vv], y), "rel_fused": rel_bins(fr["prob"][vv], y),
                "unc_temporal": unc_bins(fr["temporal"][vv], (fr["prob"][vv] >= thr) != y),
                "unc_epistemic": unc_bins(fr["epistemic"][vv], (fr["prob"][vv] >= thr) != y),
                "unc_single": unc_bins(res["ref_var"][vv], (res["ref_prob"][vv] >= thr) != y), "frames": len(frames)}
        if v == a.example:
            H, W = frames[ref].shape[:2]; eye = np.array([[1.0, 0, 0], [0, 1.0, 0]])
            for name, A in (("none", [eye] * len(frames)), ("ecc", A_ecc), ("smc", res["A"])):
                acc = np.zeros((H, W, 3)); n = 0
                for t in range(len(frames)):
                    if np.isfinite(A[t]).all():
                        acc += cv2.warpAffine(frames[t], np.asarray(A[t], np.float64), (W, H), flags=cv2.INTER_LINEAR); n += 1
                save[f"mean_{name}"] = (acc / max(n, 1)).astype(np.uint8)
            save.update(reference=frames[ref], theta=res["theta"], cost=res["cost"], fused=res["fused"], rescued=res["rescued"], ref_index=ref, fps=fps / a.stride)
        np.savez_compressed(out / f"{v}.npz", **save)
        print(v, len(frames), flush=True)
    print("done", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Pixel-level calibration and uncertainty statistics on RVD for the figures.")
    ap.add_argument("cmd", choices=["keyframes", "video"]); ap.add_argument("--root", default="data/rvd")
    ap.add_argument("--weights", default="runs_rvd/finetune/model.pt"); ap.add_argument("--out", default="results/rvd/analysis")
    ap.add_argument("--max-side", type=int, default=512); ap.add_argument("--video-side", type=int, default=384)
    ap.add_argument("--mc", type=int, default=8); ap.add_argument("--mc-video", type=int, default=3); ap.add_argument("--p-drop", type=float, default=0.1)
    ap.add_argument("--threshold", type=float, default=0.4); ap.add_argument("--limit", type=int); ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--step", type=int, default=1); ap.add_argument("--frames", type=int, default=64); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--example", default="0130"); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    (keyframes if a.cmd == "keyframes" else video)(a)


if __name__ == "__main__":
    main()
