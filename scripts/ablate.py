"""Ablation of the Sequential Monte Carlo components on synthetic clips (no data needed).

For each setting and each of --clips synthetic clips (procedural fundus, oracle probabilities), reports the
median and 90th-percentile registration error, the fraction of frames registered within 2 px, and the average
precision of the single reference frame vs the fused map. Settings: number of particles, annealing layers,
rescue on/off, ICP refinement on/off, and a no-registration baseline.

  python scripts/ablate.py --clips 10 --out runs_ablate
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgvideo as V  # noqa: E402
from dcgvideo import geometry as G  # noqa: E402
from dcgvideo.sim.motion import MotionPrior  # noqa: E402

SETTINGS = {
    "full (N=256)": {},
    "N=16": {"n_particles": 16}, "N=64": {"n_particles": 64}, "N=1024": {"n_particles": 1024},
    "no annealing": {"n_anneal": 0}, "no rescue": {"rescue_radius": 0.0}, "no ICP": {"icp_iters": 0},
    "no anchor": {"anchor_weight": 1.0}, "log-odds pooling": {"pooling": "logodds"},
}


def run_one(seed, overrides, T, size, noise):
    from sklearn.metrics import average_precision_score
    src = V.procedural_fundus(512, seed=seed)
    c = V.render_clip(src, T=T, out=size, rng=np.random.default_rng(seed), p_disc=1.0, prior=MotionPrior(p_jump=0.05))
    frames = list(c["frames"])
    pred = V.make_oracle_predictor(list(c["masks"]), noise=noise, miss_rate=0.15, seed=seed); pred.register(frames)
    cfg = V.SMCConfig(seed=seed, **overrides)
    r = V.VideoSMC(pred, cfg).run(frames, ref_idx=0, valid=list(c["valid"]), with_widths=False)
    gt = [G.compose(c["A"][0], G.invert(c["A"][t])) for t in range(T)]
    err = np.array([G.corner_error(r["A"][t], gt[t], (size, size)) for t in range(T)])[1:]
    base = np.array([G.corner_error(np.array([[1., 0, 0], [0, 1, 0]]), gt[t], (size, size)) for t in range(T)])[1:]
    y, v = c["masks"][0], c["valid"][0] & r["fused_ref"]["covered"]
    return {"err": err, "base": base, "ap_single": average_precision_score(y[v], r["ref_prob"][v]),
            "ap_fused": average_precision_score(y[v], r["fused_ref"]["prob"][v])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=6); ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--size", type=int, default=256); ap.add_argument("--noise", type=float, default=0.2)
    ap.add_argument("--only", nargs="*"); ap.add_argument("--out", default="runs_ablate")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows = []
    for name, ov in SETTINGS.items():
        if a.only and name not in a.only:
            continue
        rs = [run_one(s, ov, a.frames, a.size, a.noise) for s in range(a.clips)]
        e = np.concatenate([r["err"] for r in rs]); b = np.concatenate([r["base"] for r in rs])
        row = {"setting": name, "median_err_px": float(np.median(e)), "p90_err_px": float(np.percentile(e, 90)),
               "within_2px": float((e <= 2).mean()), "no_registration_median_px": float(np.median(b)),
               "ap_single": float(np.mean([r["ap_single"] for r in rs])), "ap_fused": float(np.mean([r["ap_fused"] for r in rs]))}
        rows.append(row); print(json.dumps(row), flush=True)
    (out / "ablation.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
