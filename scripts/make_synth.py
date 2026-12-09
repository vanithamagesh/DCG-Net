"""Render a fixed set of synthetic labelled clips to disk (for a benchmark or to inspect the simulator).
Training normally renders clips on the fly (dcgvideo.SyntheticVideoDataset); this script is for fixed sets.

  python scripts/make_synth.py --source procedural --clips 200 --out data/synth_proc
  python scripts/make_synth.py --source DRIVE --data data/sgl/dataset --clips 1000 --out data/synth_drive
Each clip is saved as clip_XXXXX.npz with frames, masks, valid, A, delta, svp, hr, amp.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgvideo as V  # noqa: E402


def sources(a):
    if a.source == "procedural":
        return [V.procedural_fundus(a.src_size, seed=i) for i in range(a.n_sources)]
    import dcgnet as D
    cases = D.load_stare(a.data) if a.source == "STARE" else D.load_dataset(a.data, a.source, "train")
    return [V.source_from_case(c) for c in cases]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="procedural", choices=["procedural", "DRIVE", "CHASE", "STARE"])
    ap.add_argument("--data"); ap.add_argument("--n-sources", type=int, default=50); ap.add_argument("--src-size", type=int, default=768)
    ap.add_argument("--clips", type=int, default=100); ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--size", type=int, default=384); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src = sources(a); meta = []
    for i in range(a.clips):
        if (out / f"clip_{i:05d}.npz").exists():
            continue                                             # resumable
        rng = np.random.default_rng([a.seed, i])
        c = V.render_clip(src[i % len(src)], T=a.frames, out=a.size, rng=rng)
        np.savez_compressed(out / f"clip_{i:05d}.npz", frames=c["frames"], masks=c["masks"], valid=c["valid"], A=c["A"],
                            delta=c["delta"], svp=c["svp"], hr=c["hr"], amp=c["amp"])
        meta.append({"clip": i, "source": i % len(src), "svp": bool(c["svp"]), "hr": c["hr"], "amp": c["amp"]})
        if i % 20 == 0:
            print(f"{i}/{a.clips}", flush=True)
    with open(out / "meta.jsonl", "a") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")


if __name__ == "__main__":
    main()
