"""End-to-end demo that needs no downloaded data.

A procedural fundus image is turned into a synthetic handheld clip (camera motion, saccades, blur, glare, venous
pulsation); the clip is processed by VideoSMC and the result is compared with the simulator's ground truth.
Per-frame probabilities come from a DCG-Net checkpoint (--weights, MC dropout) or, by default, from the
corrupted-ground-truth oracle, which tests registration, fusion and the SVP analysis in isolation.

  python scripts/demo_video.py --out demo_out
  python scripts/demo_video.py --out demo_out --weights weights/dcgnet_drive_seed1.pt --p-drop 0.1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgvideo as V  # noqa: E402
from dcgvideo import geometry as G  # noqa: E402
from dcgvideo.metrics import cldice, dice  # noqa: E402
from dcgvideo.svp.classifier import analyse_draws  # noqa: E402
from dcgvideo.svp.spectral import periodogram  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo_out"); ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--frames", type=int, default=75); ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--svp", type=int, default=1); ap.add_argument("--weights")
    ap.add_argument("--p-drop", type=float, default=0.1); ap.add_argument("--mc", type=int, default=8)
    ap.add_argument("--particles", type=int, default=256); ap.add_argument("--device", default="cpu")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    src = V.procedural_fundus(512, seed=a.seed)
    clip = V.render_clip(src, T=a.frames, out=a.size, rng=np.random.default_rng(a.seed), svp=bool(a.svp), p_disc=1.0)
    frames = list(clip["frames"])
    if a.weights:
        import dcgnet as D
        model, thr = D.load_checkpoint(a.weights, a.device, p_drop=a.p_drop)
        pred = V.make_dcgnet_predictor(model, T=a.mc, device=a.device)
    else:
        pred = V.make_oracle_predictor(list(clip["masks"]), noise=0.2, miss_rate=0.15, seed=a.seed); pred.register(frames)
    cfg = V.SMCConfig(n_particles=a.particles, device=a.device, seed=a.seed)
    res = V.VideoSMC(pred, cfg).run(frames, ref_idx=0, valid=list(clip["valid"]), disc=clip["disc_frame0"],
                                    log=lambda s: print(s, flush=True))

    hw = (a.size, a.size)
    err = [G.corner_error(res["A"][t], G.compose(clip["A"][0], G.invert(clip["A"][t])), hw) for t in range(a.frames)]
    y, v = clip["masks"][0], clip["valid"][0] & res["fused_ref"]["covered"]
    p1, pf = res["ref_prob"], res["fused_ref"]["prob"]
    from sklearn.metrics import average_precision_score
    svp = analyse_draws(res["widths"], 25.0, n_perm=200, seed=a.seed)
    summary = {
        "registration_error_px": {"median": float(np.median(err)), "p90": float(np.percentile(err, 90)), "max": float(np.max(err))},
        "rescued_frames": int(res["rescued"].sum()), "fused_frames": int(res["fused"].sum()),
        "single_frame": {"dice@0.5": dice(p1 >= 0.5, y, v), "cldice@0.5": cldice(p1 >= 0.5, y, v), "ap": float(average_precision_score(y[v], p1[v]))},
        "fused": {"dice@0.5": dice(pf >= 0.5, y, v), "cldice@0.5": cldice(pf >= 0.5, y, v), "ap": float(average_precision_score(y[v], pf[v]))},
        "svp": {"true_present": bool(clip["svp"]), "true_hr_hz": clip["hr"], "est_freq_hz": svp["freq"],
                "features": dict(zip(__import__("dcgvideo.svp.classifier", fromlist=["FEATURES"]).FEATURES, map(float, svp["features"]))),
                "rel_amplitude_95ci": list(map(float, svp["amp_ci"])), "profiles": int(res["n_profiles"])},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: figure skipped"); return
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    ax[0, 0].imshow(frames[0]); ax[0, 0].set_title("frame 0 (reference)")
    ax[0, 1].imshow(frames[int(np.argmax(err))]); ax[0, 1].set_title(f"frame {int(np.argmax(err))} (hardest)")
    ax[0, 2].imshow(p1, cmap="gray"); ax[0, 2].set_title("single-frame probability")
    ax[0, 3].imshow(res["canvas"]["prob"], cmap="gray"); ax[0, 3].set_title("fused probability (canvas)")
    ax[1, 0].imshow(res["canvas"]["temporal"], cmap="magma"); ax[1, 0].set_title("temporal / registration variance")
    ax[1, 1].plot(err, label="registration error (px)"); ax[1, 1].plot(res["cost"], label="chamfer cost")
    ax[1, 1].legend(); ax[1, 1].set_xlabel("frame")
    t = np.arange(a.frames) / 25.0
    ax[1, 2].plot(t, res["widths"], color="0.8", lw=0.5); ax[1, 2].plot(t, np.nanmedian(res["widths"], 1), color="k")
    ax[1, 2].set_title("vein width, Monte Carlo draws (px)"); ax[1, 2].set_xlabel("s")
    f, pw = periodogram(np.nanmedian(res["widths"], 1), 25.0)
    ax[1, 3].plot(f, pw); ax[1, 3].axvspan(0.8, 2.0, alpha=0.15)
    if clip["svp"]:
        ax[1, 3].axvline(clip["hr"], color="r", ls="--", label="true heart rate"); ax[1, 3].legend()
    ax[1, 3].set_title("Lomb-Scargle periodogram"); ax[1, 3].set_xlabel("Hz")
    for x in ax.ravel()[:5]:
        if x.images: x.axis("off")
    fig.tight_layout(); fig.savefig(out / "demo.png", dpi=110); print("figure:", out / "demo.png")


if __name__ == "__main__":
    main()
