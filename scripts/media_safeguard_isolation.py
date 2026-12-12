import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dcgnet as D
import dcgvideo as V
import dcgvideo.smc.refine as R
from dcgvideo.io import read_frames, read_mask, video_fps, video_length
from dcgvideo.rvd import RVD
from dcgvideo.stabilize import fuse_with_transforms
from media_video import lookup_predictor, ordered_predictions
from rvd_video import clean, seg_metrics


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--videos", nargs="+", required=True); ap.add_argument("--split", default="testing")
    ap.add_argument("--out", default="results/rvd/medIA/A2_safeguard_isolation.jsonl"); ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(); torch.set_num_threads(a.threads); warnings.filterwarnings("ignore")
    rvd = RVD("data/rvd"); model, _ = D.load_checkpoint("runs_rvd/finetune/model.pt", "cpu", p_drop=0.1)
    kfs = {}
    for k in rvd.keyframes(a.split):
        kfs.setdefault(k.video, k)
    original = R.plausible
    for v in a.videos:
        t0 = time.time(); kf = kfs[v]; path = rvd.video_path(v); fps = video_fps(path)
        after = (max(video_length(path) - kf.frame, 1) + 2) // 3
        ref = 0 if after >= 64 else min(64 - after, kf.frame // 3)
        frames = read_frames(path, max_frames=64, stride=3, max_side=384, start=kf.frame - ref * 3); ref = min(ref, len(frames) - 1)
        mask = read_mask(kf.mask, shape=frames[ref].shape[:2])
        preds = ordered_predictions(V.make_dcgnet_predictor(model, T=3, device="cpu", keep=3), frames, ref)
        valid = [D.fov_from_image(f) for f in frames]; probs = [p["mean"] for p in preds]; vars_ = [p["var"] for p in preds]
        fov = D.fov_from_image(frames[ref]); row = {"video": v, "split": a.split}; maps = {}
        for name, check in (("with_safeguard", original), ("without_safeguard", lambda *x, **k: True)):
            R.plausible = check
            cfg = V.SMCConfig(n_particles=256, fps=fps / 3, device="cpu", seed=0)
            try:
                res = V.VideoSMC(lookup_predictor(frames, preds), cfg).run(frames, ref_idx=ref)
            except Exception as e:
                row[name] = {"error": repr(e)[:200]}; continue
            q = np.asarray(res["quality"], float) * res["fused"]; q[ref] = 0
            maps[name] = fuse_with_transforms(probs, vars_, valid, res["A"], q, -1, 1.0, cfg.pooling)
            fr = res["fused_ref"]
            row[name] = {"rejected_steps": res["icp_rejected"], "fused_frames": int(res["fused"].sum()),
                         "max_abs_rotation": float(np.nanmax(np.abs(res["theta"][:, 2]))), "max_abs_log_scale": float(np.nanmax(np.abs(res["theta"][:, 3]))),
                         "fused_keyframe": seg_metrics(fr["prob"], mask, fov & fr["covered"], 0.36)}
        R.plausible = original
        if len(maps) == 2:
            r = fov & maps["with_safeguard"]["covered"] & maps["without_safeguard"]["covered"]
            for name in maps:
                row[name]["transfer"] = seg_metrics(maps[name]["prob"], mask, r, 0.36)
        row["seconds"] = round(time.time() - t0, 1)
        with open(a.out, "a") as f:
            f.write(json.dumps(clean(row)) + "\n")
        print(json.dumps(clean(row))[:400], flush=True)


if __name__ == "__main__":
    main()
