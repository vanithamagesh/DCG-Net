import argparse
import json
import os
import sys
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="."); ap.add_argument("--root", default="data/rvd"); ap.add_argument("--weights", default="runs_rvd/finetune/model.pt")
    ap.add_argument("--out", default="results/rvd/medIA/cases"); ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*"); ap.add_argument("--stored", default="results/rvd/medIA/raw/testing.jsonl")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--zip", default="pulsevessel_cases_v1.0.zip")
    a = ap.parse_args(); warnings.filterwarnings("ignore")
    repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo)); sys.path.insert(0, str(repo / "scripts"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    import dcgnet as D
    import dcgvideo as V
    from dcgvideo.io import read_frames, read_mask, video_fps, video_length
    from dcgvideo.rvd import RVD
    from dcgvideo.stabilize import ecc_stabilize, fuse_with_transforms
    from media_video import lookup_predictor, ordered_predictions
    from rvd_video import clean, seg_metrics
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rvd = RVD(a.root); model, _ = D.load_checkpoint(a.weights, "cpu", p_drop=0.1); thr = 0.36
    stored = {json.loads(l)["video"]: json.loads(l) for l in open(a.stored)} if Path(a.stored).exists() else {}
    kfs = {}
    for k in rvd.keyframes("testing"):
        kfs.setdefault(k.video, k)
    labels = a.labels or [""] * len(a.videos)
    fig, ax = plt.subplots(len(a.videos), 7, figsize=(17.5, 2.75 * len(a.videos)), squeeze=False)
    titles = ["Keyframe", "Annotation", "Single frame", "Transfer: particle filter", "Transfer: ECC", "Transfer: none", "Errors, particle filter"]
    table = []
    for i, v in enumerate(a.videos):
        kf = kfs[v]; path = rvd.video_path(v); fps = video_fps(path)
        after = (max(video_length(path) - kf.frame, 1) + 3 - 1) // 3
        ref = 0 if after >= 64 else min(64 - after, kf.frame // 3)
        frames = read_frames(path, max_frames=64, stride=3, max_side=384, start=kf.frame - ref * 3); ref = min(ref, len(frames) - 1)
        mask = read_mask(kf.mask, shape=frames[ref].shape[:2])
        preds = ordered_predictions(V.make_dcgnet_predictor(model, T=3, device="cpu", keep=3), frames, ref)
        cfg = V.SMCConfig(n_particles=256, fps=fps / 3, device="cpu", seed=0)
        res = V.VideoSMC(lookup_predictor(frames, preds), cfg).run(frames, ref_idx=ref)
        valid = [D.fov_from_image(f) for f in frames]; probs = [p["mean"] for p in preds]; vars_ = [p["var"] for p in preds]
        A_ecc, _ = ecc_stabilize(frames, ref, valid); q = np.asarray(res["quality"], float); q_all = q.copy(); q_all[ref] = 0
        q_pf = q * res["fused"]; q_pf[ref] = 0; eye = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (len(frames), 1, 1))
        loo = {"pf": fuse_with_transforms(probs, vars_, valid, res["A"], q_pf, -1, 1.0, cfg.pooling),
               "ecc": fuse_with_transforms(probs, vars_, valid, A_ecc, q_all, -1, 1.0, cfg.pooling),
               "none": fuse_with_transforms(probs, vars_, valid, eye, q_all, -1, 1.0, cfg.pooling)}
        fov = D.fov_from_image(frames[ref]); r3 = fov & loo["pf"]["covered"] & loo["ecc"]["covered"] & loo["none"]["covered"]
        m = {k: seg_metrics(x["prob"], mask, r3, thr) for k, x in loo.items()}; m["single"] = seg_metrics(res["ref_prob"], mask, r3, thr)
        s = stored.get(v, {}).get("transfer", {}).get("legacy_region", {})
        row = {"video": v, "case": labels[i], "frames": len(frames)}
        for k in ("pf", "ecc", "none", "single"):
            for met in ("ap", "dice"):
                row[f"{met}_{k}_recomputed"] = m[k].get(met); row[f"{met}_{k}_stored"] = s.get(k, {}).get(met)
        table.append(clean(row))
        shade = lambda p: np.where(r3, p, np.nan)
        err = np.zeros(mask.shape + (3,)); pb = loo["pf"]["prob"] >= thr
        err[r3 & pb & mask] = (0.1, 0.1, 0.1); err[r3 & pb & ~mask] = (0.85, 0.45, 0.1); err[r3 & ~pb & mask] = (0.15, 0.45, 0.85)
        err[~r3] = (0.82, 0.82, 0.82); err[r3 & ~pb & ~mask] = (1, 1, 1)
        imgs = [frames[ref], mask, shade(res["ref_prob"]), shade(loo["pf"]["prob"]), shade(loo["ecc"]["prob"]), shade(loo["none"]["prob"]), err]
        for j, im in enumerate(imgs):
            axx = ax[i, j]; axx.imshow(im, cmap=None if j in (0, 6) else ("gray" if j == 1 else "magma"), vmin=0, vmax=1)
            axx.set_xticks([]); axx.set_yticks([])
            if i == 0:
                axx.set_title(titles[j], fontsize=9)
        for j, k in ((2, "single"), (3, "pf"), (4, "ecc"), (5, "none")):
            ax[i, j].set_xlabel(f"AP {m[k]['ap']:.3f}  Dice {m[k]['dice']:.3f}", fontsize=8)
        ax[i, 0].set_ylabel(f"{labels[i]}\nvideo {v}".strip(), fontsize=9)
        print(json.dumps(row), flush=True)
    fig.text(0.5, 0.005, "Errors: dark, correct vessel; orange, false positive; blue, missed vessel; grey, outside the scored region. Transfer maps exclude the keyframe itself.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(out / "case_figure.png", dpi=200); fig.savefig(out / "case_figure.pdf")
    keys = list(table[0])
    with open(out / "case_values.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in table:
            f.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")
    (out / "case_values.json").write_text(json.dumps(table, indent=2))
    with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            z.write(f, f"cases/{f.name}")
    print("wrote", out, a.zip)


if __name__ == "__main__":
    main()
