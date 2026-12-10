import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 200,
                         "savefig.bbox": "tight", "savefig.facecolor": "white", "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
    return plt


def rows_of(run_dir):
    return list({r["video"]: r for r in (json.loads(l) for l in open(Path(run_dir) / "results.jsonl"))}.values())


def strip(ax, groups, colors, log=False):
    rng = np.random.default_rng(0)
    for i, (name, x) in enumerate(groups):
        x = np.asarray(x, float); x = x[np.isfinite(x)]
        ax.scatter(x, i + rng.uniform(-0.22, 0.22, len(x)), s=9, color=colors[i], alpha=0.55, linewidths=0)
        med = float(np.median(x)); ax.plot([med, med], [i - 0.34, i + 0.34], color=INK, lw=1.6)
        ax.text(med, i + 0.37, f"{med:.3g}", ha="center", va="top", fontsize=8, color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
    ax.set_yticks(range(len(groups))); ax.set_yticklabels([g[0] for g in groups]); ax.set_ylim(len(groups) - 0.3, -0.6); ax.grid(axis="y", visible=False)
    if log:
        ax.set_xscale("log")


def fig_registration(a, plt):
    tr = [r["transfer"] for r in rows_of(a.transfer) if r.get("transfer") and all(r["transfer"].get(k) for k in ("none", "ecc", "smc", "single"))]
    colors = [AQUA, ORANGE, BLUE, YELLOW]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2), gridspec_kw={"wspace": 0.3, "width_ratios": [1.45, 1]})
    strip(ax[0], [("No registration", [t["none"]["ap"] for t in tr]), ("ECC stabilisation", [t["ecc"]["ap"] for t in tr]),
                  ("Particle filter", [t["smc"]["ap"] for t in tr]), ("Keyframe itself", [t["single"]["ap"] for t in tr])], colors)
    ax[0].set_xlabel("Average precision of the transferred vessel map"); ax[0].set_title(f"(a) Label transfer, {len(tr)} RVD test videos"); ax[0].set_xlim(0, 1)
    e = np.array([t["ecc"]["ap"] for t in tr]); s = np.array([t["smc"]["ap"] for t in tr])
    ax[1].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (4, 3))); ax[1].scatter(e, s, s=12, color=BLUE, alpha=0.65, linewidths=0)
    ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1); ax[1].set_aspect("equal"); ax[1].set_xlabel("ECC stabilisation"); ax[1].set_ylabel("Particle filter")
    ax[1].set_title(f"(b) Per video: better in {int((s > e).sum())} of {len(tr)}")
    fig.savefig(Path(a.out) / "fig_registration.png"); plt.close(fig)


def fig_fusion(a, plt):
    rows = [r for r in rows_of(a.test) if r.get("single") and r.get("fused")]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 2.7), gridspec_kw={"wspace": 0.28})
    for k, (key, name, better) in enumerate([("dice", "Dice", 1), ("ece", "Expected calibration error", -1)]):
        d = np.array([r["fused"][key] - r["single"][key] for r in rows]); lim = np.abs(d).max() * 1.05
        ax[k].hist(d, bins=np.linspace(-lim, lim, 41), color=BLUE, edgecolor="white", linewidth=0.6)
        ax[k].axvline(0, color=INK, lw=1); frac = float((better * d > 0).mean())
        ax[k].set_xlabel(f"{name}: fusion minus single frame"); ax[k].set_ylabel("Videos" if k == 0 else "")
        ax[k].yaxis.get_major_locator().set_params(integer=True)
        ax[k].set_title(f"({'ab'[k]}) {name}: fusion better in {100 * frac:.0f}% of {len(d)} videos"); ax[k].grid(axis="x", visible=False)
    fig.savefig(Path(a.out) / "fig_fusion.png"); plt.close(fig)


def fig_svp(a, plt):
    import rvd_svp_profiles as m
    from sklearn.metrics import roc_auc_score, roc_curve
    from dcgvideo.svp.spectral import CARDIAC_BAND, band_peak, periodogram
    rows = m.load(a.test); y = np.array([r["svp"] for r in rows]); fr = np.array([r["frames"] for r in rows])
    raw = np.array([r["profile_peak_max"] for r in rows], float); cor = np.array([r["profile_peak_fap"] for r in rows], float)
    ok = np.isfinite(raw); raw = np.nan_to_num(raw, nan=np.nanmin(raw)); cor = np.nan_to_num(cor, nan=np.nanmin(cor))
    fig = plt.figure(figsize=(9.6, 3.2)); ax = [fig.add_axes(r) for r in ([0.065, 0.17, 0.25, 0.68], [0.45, 0.17, 0.25, 0.68], [0.775, 0.17, 0.205, 0.68])]
    rng = np.random.default_rng(0); jit = rng.uniform(-0.6, 0.6, len(fr))
    for lab, color, name in ((0, ORANGE, "SVP absent"), (1, BLUE, "SVP present")):
        sel = ok & (y == lab); ax[0].scatter(fr[sel] + jit[sel], raw[sel], s=11, color=color, alpha=0.65, linewidths=0, label=name)
    ax[0].set_xlabel("Frames in the clip"); ax[0].set_ylabel("Maximum peak power (Equation 16)"); ax[0].set_title("(a) Uncorrected score and clip length")
    ax[0].legend(frameon=False, fontsize=8, loc="upper right", handletextpad=0.2)
    strip(ax[1], [(f"SVP present ({int(y.sum())})", cor[y == 1]), (f"SVP absent ({int((1 - y).sum())})", cor[y == 0])], [BLUE, ORANGE])
    ax[1].set_xlabel("−log₁₀ false-alarm probability (Equation 17)"); ax[1].set_title("(b) Corrected score by label")
    for s, color, name in ((cor, BLUE, "Length-corrected"), (raw, YELLOW, "Uncorrected")):
        fpr, tpr, _ = roc_curve(y, s); ax[2].plot(fpr, tpr, color=color, lw=2, label=f"{name}, AUC {roc_auc_score(y, s):.2f}")
    ax[2].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax[2].set_xlabel("False positive rate"); ax[2].set_ylabel("True positive rate"); ax[2].set_xlim(0, 1); ax[2].set_ylim(0, 1)
    ax[2].legend(frameon=False, fontsize=7.5, loc="lower right"); ax[2].set_title("(c) ROC curves")
    fig.savefig(Path(a.out) / "fig_svp_roc.png"); plt.close(fig)
    meta = {r["video"]: r for r in rows_of(a.test)}
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 4.4), gridspec_kw={"wspace": 0.22, "hspace": 0.55})
    for j, (vid, color) in enumerate([(a.present, BLUE), (a.absent, ORANGE)]):
        r = meta[vid]; fps = r["fps"] / r["stride"]; W = m.clean_columns(np.load(Path(a.test) / "series" / f"{vid}.npz")["widths_mean"])
        peaks = [band_peak(W[:, i], fps)[0] for i in range(W.shape[1])]; i = int(np.argmax(peaks)); w = W[:, i]; t = np.arange(len(w)) / fps
        ax[0, j].plot(t, w, color=color, lw=2, marker="o", ms=3); ax[0, j].set_xlabel("Time (s)"); ax[0, j].set_ylabel("Width of the highest-scoring\ncross-section (pixels)" if j == 0 else "")
        ax[0, j].set_title(f"({'ab'[j]}) Video {vid}, SVP {'present' if r['svp'] else 'absent'}")
        f, p = periodogram(w, fps); ax[1, j].axvspan(*CARDIAC_BAND, color="#f0efec", lw=0); ax[1, j].plot(f, p, color=color, lw=2)
        ax[1, j].set_xlabel("Frequency (Hz)"); ax[1, j].set_ylabel("Normalised power" if j == 0 else ""); ax[1, j].set_ylim(0, 1); ax[1, j].set_xlim(f.min(), f.max())
        ax[1, j].set_title(f"({'cd'[j]}) Periodogram, peak in the cardiac band {max(peaks):.2f}")
        ax[1, j].text(np.mean(CARDIAC_BAND), 0.93, "cardiac band", ha="center", va="top", fontsize=8, color=INK2)
    fig.savefig(Path(a.out) / "fig_svp_examples.png"); plt.close(fig)


def example(a, plt):
    import torch
    import dcgnet as D
    import dcgvideo as V
    from dcgvideo.io import read_frames, read_mask, video_fps, video_length
    from dcgvideo.rvd import RVD
    rvd = RVD(a.root); torch.set_num_threads(a.threads)
    model, thr = D.load_checkpoint(a.weights, "cpu", p_drop=0.1)
    pred = V.make_dcgnet_predictor(model, T=3, device="cpu", keep=3)
    kf = [k for k in rvd.keyframes("testing") if k.video == a.video][0]; path = rvd.video_path(a.video); fps = video_fps(path)
    after = (max(video_length(path) - kf.frame, 1) + 2) // 3; ref = 0 if after >= 64 else min(64 - after, kf.frame // 3)
    frames = read_frames(path, max_frames=64, stride=3, max_side=384, start=kf.frame - ref * 3); ref = min(ref, len(frames) - 1)
    mask = read_mask(kf.mask, shape=frames[ref].shape[:2])
    res = V.VideoSMC(pred, V.SMCConfig(n_particles=256, fps=fps / 3, device="cpu", seed=0)).run(frames, ref_idx=ref)
    fr = res["fused_ref"]; fov = D.fov_from_image(frames[ref])
    np.savez_compressed(Path(a.out) / f"example_{a.video}.npz", image=frames[ref], mask=mask, single=res["ref_prob"], fused=fr["prob"],
                        temporal=fr["temporal"], epistemic=fr["epistemic"], covered=fr["covered"], fov=fov, threshold=thr)


def fig_example(a, plt):
    z = np.load(Path(a.out) / f"example_{a.video}.npz"); v = z["fov"] & z["covered"]; thr = float(z["threshold"])
    img = z["image"][..., ::-1] if a.bgr else z["image"]
    y = z["mask"].astype(bool); p = z["fused"] >= thr
    err = np.ones(y.shape + (3,)); err[y & p] = (0.1, 0.1, 0.1); err[~y & p] = (0.957, 0.447, 0.188); err[y & ~p] = (0.145, 0.490, 0.878); err[~v] = (0.94, 0.94, 0.93)
    panels = [("(a) Keyframe", img, None), ("(b) Annotation", y, "gray_r"), ("(c) Single-frame probability", np.where(v, z["single"], 0), "Blues"),
              ("(d) Fused probability", np.where(v, z["fused"], 0), "Blues"), ("(e) Temporal uncertainty", np.where(v, np.sqrt(z["temporal"]), 0), "Oranges"),
              ("(f) Fused map: errors", err, None)]
    fig, ax = plt.subplots(2, 3, figsize=(9.6, 6.6), gridspec_kw={"wspace": 0.04, "hspace": 0.12})
    for axi, (title, im, cmap) in zip(ax.ravel(), panels):
        axi.imshow(im, cmap=cmap, vmin=None if cmap is None else 0, vmax=None if cmap is None else (np.percentile(im[v], 99.5) if "uncertainty" in title else 1), interpolation="nearest")
        axi.set_title(title); axi.set_xticks([]); axi.set_yticks([]); axi.grid(False)
        for sp in axi.spines.values():
            sp.set_visible(False)
    fig.text(0.5, 0.075, "Panel (f): black, correct vessel; orange, false positive; blue, missed vessel; grey, outside the scored region", ha="center", va="top", fontsize=8, color=INK2)
    fig.savefig(Path(a.out) / "fig_example.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Figures for the RVD experiments, drawn from the saved result files.")
    ap.add_argument("cmd", choices=["plots", "example", "example-figure"]); ap.add_argument("--out", default="results/rvd/figures")
    ap.add_argument("--test", default="results/rvd/video_final"); ap.add_argument("--transfer", default="results/rvd/video_transfer")
    ap.add_argument("--synthetic", default="results/synthetic/per_clip.csv"); ap.add_argument("--present", default="0123"); ap.add_argument("--absent", default="0003")
    ap.add_argument("--root", default="data/rvd"); ap.add_argument("--weights", default="runs_rvd/finetune/model.pt"); ap.add_argument("--video", default="0130")
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--bgr", action="store_true")
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True); plt = style()
    if a.cmd == "example":
        example(a, plt); fig_example(a, plt)
    elif a.cmd == "example-figure":
        fig_example(a, plt)
    else:
        fig_registration(a, plt); fig_fusion(a, plt); fig_svp(a, plt)


if __name__ == "__main__":
    main()
