"""Training for handheld fundus video.

S1  pretrain: still-image patches (DRIVE/CHASE/STARE) + on-the-fly Monte Carlo synthetic clips with the
    temporal-consistency loss; DCG-Net with spatial dropout (MC dropout at inference).
      python scripts/train_video.py s1 --data data/sgl/dataset --stare data/stare --out runs_video/s1
    Without any data (smoke test / procedural only):
      python scripts/train_video.py s1 --procedural 50 --steps 200 --out runs_video/s1_proc
S2  fine-tune on the annotated frames of a video manifest (dcgvideo.io), validation by patient:
      python scripts/train_video.py s2 --manifest data/rvd/manifest.csv --init runs_video/s1/model.pt --out runs_video/s2
    Use --test-clinic to hold out one clinic (leave-one-clinic-out).
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgnet as D  # noqa: E402
import dcgvideo as V  # noqa: E402
from dcgvideo.train import pretrain  # noqa: E402


def stage1(a, device):
    still, val, srcs = [], [], []
    if a.data:
        tr = D.load_dataset(a.data, "DRIVE", "train") + D.load_dataset(a.data, "CHASE", "train")
        vid = D.VAL_IDS["DRIVE"] | D.VAL_IDS["CHASE"]
        still += [c for c in tr if c.id not in vid]; val += [c for c in tr if c.id in vid]
    if a.stare:
        still += D.load_stare(a.stare)
    srcs += [V.source_from_case(c) for c in still]
    srcs += [V.procedural_fundus(768, seed=i) for i in range(a.procedural)]
    if not srcs:
        raise SystemExit("no sources: pass --data/--stare and/or --procedural N")
    clips = V.SyntheticVideoDataset(srcs, n=a.steps * a.clip_batch, T=a.clip_T, out=a.clip_size, seed=a.seed)
    cfg = dict(steps=a.steps, p_drop=a.p_drop, lambda_tc=a.lambda_tc, clip_batch=a.clip_batch, clip_T=a.clip_T,
               clip_size=a.clip_size, batch=a.batch, patch=a.patch, workers=a.workers, seed=a.seed, init=a.init,
               val_every=a.val_every, width=a.width)
    pretrain(cfg, still, clips, val, a.out, device)


def stage2(a, device):
    from dcgnet.data import Case, fov_from_image
    recs = [r for r in V.read_manifest(a.manifest) if r.mask and r.ann_frame is not None]
    if a.test_clinic:
        recs = [r for r in recs if r.clinic != a.test_clinic]
    patients = sorted({r.patient or r.clip_id for r in recs}); random.Random(a.seed).shuffle(patients)
    val_p = set(patients[: max(1, int(round(a.val_frac * len(patients))))])
    train_c, val_c = [], []
    for r in recs:
        frames, mask = r.load(max_frames=r.ann_frame + 1, max_side=a.max_side)
        f = frames[r.ann_frame]
        c = Case(r.clip_id, f, mask, fov_from_image(f))
        (val_c if (r.patient or r.clip_id) in val_p else train_c).append(c)
    print(f"fine-tune: {len(train_c)} train / {len(val_c)} validation frames, {len(val_p)} validation patients")
    cfg = dict(steps=a.steps, p_drop=a.p_drop, init=a.init, seed=a.seed, workers=a.workers, batch=a.batch,
               patch=min(a.patch, min(c.target.shape) // 16 * 16), val_every=a.val_every, lr=a.lr, width=a.width)
    D.train(cfg, train_c, val_c, a.out, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["s1", "s2"]); ap.add_argument("--out", required=True)
    ap.add_argument("--data"); ap.add_argument("--stare"); ap.add_argument("--procedural", type=int, default=0)
    ap.add_argument("--manifest"); ap.add_argument("--test-clinic"); ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--init"); ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--p-drop", type=float, default=0.1); ap.add_argument("--lambda-tc", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--patch", type=int, default=384)
    ap.add_argument("--clip-batch", type=int, default=2); ap.add_argument("--clip-T", type=int, default=3)
    ap.add_argument("--clip-size", type=int, default=320); ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--val-every", type=int, default=1000); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    (stage1 if a.stage == "s1" else stage2)(a, device)


if __name__ == "__main__":
    main()
