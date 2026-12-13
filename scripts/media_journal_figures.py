"""Journal versions of the real-video figures of the PulseVessel manuscript.

Draws Figs 6, 8, 9, 10 and 12 of the Medical Image Analysis submission at 600 dpi from the
result files of the final runs with per-video dropout seeding:

    results/rvd/analysis_final/video_bins/*.npz   per-video reliability and uncertainty bins
    results/rvd/figures_final/example_0130.npz      maps of the example video
    results/rvd/figures_final/cache/*.npz           maps and width series of the gallery videos

Run from the repository root:

    python scripts/media_journal_figures.py --out results/rvd/journal_figures

The numbers printed at the end are those quoted in the manuscript text.
"""
import argparse
import glob
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rvd_svp_profiles as P  # noqa: E402  (clean_columns, scores, band_peak)

BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#666666"
FPS_SVP = 25 / 3  # RVD records 25 frames per second; every third frame is sampled
MAP_VIDEOS = [("P", "0087"), ("Q", "0299"), ("R", "0316"), ("S", "1201")]
SVP_VIDEOS = [(1, "0245"), (1, "0337"), (1, "1074"), (0, "0301"), (0, "0316"), (0, "0358")]


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black",
        "ytick.color": "black", "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "legend.frameon": False, "savefig.bbox": "standard"})


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def rgb(im):
    """Images are stored as RGB or BGR; fundus images are red-dominant, so a brighter third channel means BGR."""
    return im[..., ::-1] if im[..., 2].mean() > im[..., 0].mean() * 1.05 else im


def errmap(y, b, v):
    e = np.ones(y.shape + (3,))
    e[y & b] = (0.1, 0.1, 0.1); e[~y & b] = (0.957, 0.447, 0.188); e[y & ~b] = (0.145, 0.490, 0.878); e[~v] = (0.94, 0.94, 0.93)
    return e


def dice(y, b, v):
    return 2 * (b & y & v).sum() / max((b & v).sum() + (y & v).sum(), 1)


def save(fig, out, name, dpi):
    fig.savefig(out / name, dpi=dpi, facecolor="white"); plt.close(fig); print("wrote", out / name)


def fig_registration(res, out, dpi):
    """Fig. 6: registration of test video 0130."""
    z = np.load(res / "analysis_final/video_bins/0130.npz"); th = z["theta"]; t = np.arange(len(th)) / float(z["fps"])
    H, W = z["reference"].shape[:2]; cy, cx, hw = int(0.62 * H), int(0.5 * W), int(0.2 * W)
    crop = (slice(cy - hw, cy + hw), slice(cx - hw, cx + hw))

    def sharp(im):  # mean Sobel gradient of the blurred green channel inside the crop
        g = cv2.GaussianBlur(np.ascontiguousarray(rgb(im))[..., 1].astype(np.float32), (0, 0), 1.0)[crop]
        return float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())

    s0 = sharp(z["reference"]); edge = {}
    fig = plt.figure(figsize=(6.3, 3.75)); top = fig.add_gridspec(1, 4, left=0.01, right=0.99, top=0.93, bottom=0.5, wspace=0.04)
    for j, (key, title) in enumerate([("reference", "(a) Reference frame"), ("mean_none", "(b) Mean, no registration"),
                                      ("mean_ecc", "(c) Mean, ECC"), ("mean_smc", "(d) Mean, particle filter")]):
        a = fig.add_subplot(top[0, j]); a.imshow(rgb(z[key])[crop]); bare(a); a.set_title(title, pad=3); edge[key] = 100 * sharp(z[key]) / s0
        a.text(0.04, 0.04, f"Edge strength {edge[key]:.0f}%", transform=a.transAxes, fontsize=7, color="white", va="bottom")
    bot = fig.add_gridspec(1, 3, left=0.085, right=0.99, top=0.39, bottom=0.1, wspace=0.42)
    a = fig.add_subplot(bot[0, 0]); a.plot(t, th[:, 0], color=BLUE, lw=1.4, label="Horizontal"); a.plot(t, th[:, 1], color=ORANGE, lw=1.4, label="Vertical")
    a.set_xlabel("Time (s)"); a.set_ylabel("Shift (pixels)"); a.set_title("(e) Translation"); a.legend(loc="center right", handlelength=1.4)
    a = fig.add_subplot(bot[0, 1]); a.plot(t, np.degrees(th[:, 2]), color=BLUE, lw=1.4)
    a.set_xlabel("Time (s)"); a.set_ylabel("Rotation (degrees)"); a.set_title("(f) Rotation")
    a = fig.add_subplot(bot[0, 2]); cost = z["cost"]; ok = z["fused"].astype(bool); res_ = z["rescued"].astype(bool); a.plot(t, cost, color=BLUE, lw=1.4)
    if (~ok).any():
        a.scatter(t[~ok], cost[~ok], s=16, color=ORANGE, zorder=3, label=f"Rejected ({int((~ok).sum())})")
    a.scatter(t[res_], cost[res_], s=16, color=YELLOW, zorder=3, label=f"Rescued ({int(res_.sum())})")
    a.set_xlabel("Time (s)"); a.set_ylabel("Cost (pixels)"); a.set_title("(g) Cost per frame")
    a.legend(loc="upper right", handletextpad=0.2); a.set_ylim(np.nanmin(cost) * 0.95, np.nanmax(cost) * 1.14)
    save(fig, out, "fig06_registration_example.png", dpi)
    return {"edge_strength_%": {k: round(v) for k, v in edge.items()}, "max_shift_px": round(float(np.abs(th[:, :2]).max()), 1), "rescued": int(res_.sum())}


def fig_calibration(res, out, dpi):
    """Fig. 8: pixel-level reliability and uncertainty of 40 test videos."""
    files = sorted(glob.glob(str(res / "analysis_final/video_bins/*.npz"))); acc = {}
    for f in files:
        zz = np.load(f)
        for k in ("rel_single", "rel_stab", "rel_fused", "unc_temporal", "unc_epistemic", "unc_single"):
            acc[k] = acc.get(k, 0) + zz[k]

    def curve(b):  # error rate among retained pixels, most certain first
        n, e = b[0], b[1]; cn = np.cumsum(n); ce = np.cumsum(e); k = cn > 0
        return cn[k] / cn[-1], ce[k] / cn[k]

    def ece_parts(r):  # rows: pixel count, summed prediction, summed label per bin
        n = r[0]; k = n > 0; o = np.zeros(len(n)); o[k] = np.abs(r[2][k] - r[1][k]) / n.sum()
        return o

    fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.45), gridspec_kw={"wspace": 0.5, "left": 0.08, "right": 0.975, "top": 0.9, "bottom": 0.2})
    ax[0].plot([0, 1], [0, 1], color=GREY, lw=0.7, ls=(0, (4, 3)))
    for name, r, col in (("Single frame", acc["rel_single"], YELLOW), ("Stabilise, then fuse", acc["rel_stab"], ORANGE), ("Particle filter", acc["rel_fused"], BLUE)):
        k = r[0] > 200; ax[0].plot(r[1][k] / r[0][k], r[2][k] / r[0][k], color=col, lw=1.3, marker="o", ms=2.6, label=name)
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1); ax[0].set_xlabel("Predicted probability"); ax[0].set_ylabel("Observed vessel fraction")
    ax[0].legend(loc="upper left", handlelength=1.1, borderaxespad=0.1); ax[0].set_title(f"(a) Reliability, {len(files)} videos")
    nb = acc["rel_single"].shape[1]; ce = (np.arange(nb) + 0.5) / nb; wd = 0.4 / nb
    ax[1].bar(ce - wd / 2, 1000 * ece_parts(acc["rel_single"]), width=wd, color=YELLOW, label="Single frame")
    ax[1].bar(ce + wd / 2, 1000 * ece_parts(acc["rel_fused"]), width=wd, color=BLUE, label="Particle filter")
    ax[1].set_xlim(0, 1); ax[1].set_xlabel("Predicted probability"); ax[1].set_ylabel("Share of calibration error (×0.001)")
    ax[1].legend(loc="upper center", handlelength=1.0); ax[1].set_title("(b) Calibration error by bin")
    for key, name, col in (("unc_temporal", "Temporal variance", BLUE), ("unc_epistemic", "Epistemic variance", AQUA), ("unc_single", "Single-frame dropout", YELLOW)):
        cv_, rk = curve(acc[key]); ax[2].plot(100 * cv_, 100 * rk, color=col, lw=1.3, label=name)
    ax[2].set_xlim(0, 100); ax[2].set_ylim(0, None); ax[2].set_xlabel("Pixels retained (%)"); ax[2].set_ylabel("Error rate (%)")
    ax[2].legend(loc="upper left", handlelength=1.3); ax[2].set_title("(c) Error against retention")
    save(fig, out, "fig08_video_calibration.png", dpi)
    hi = slice(nb // 2, nb)
    return {"pooled_ece": {k: round(float(ece_parts(acc[k]).sum()), 4) for k in ("rel_single", "rel_stab", "rel_fused")},
            "ece_above_0.5": {k: round(float(ece_parts(acc[k])[hi].sum()), 4) for k in ("rel_single", "rel_fused")},
            "error_rate_%_at_80%_retained": {k: round(100 * float(np.interp(0.8, *curve(acc[k]))), 2) for k in ("unc_temporal", "unc_epistemic", "unc_single")}}


def fig_example(res, out, dpi):
    """Fig. 9: keyframe maps of test video 0130."""
    z = np.load(res / "figures_final/example_0130.npz"); y = z["mask"].astype(bool); v = z["fov"].astype(bool) & z["covered"].astype(bool)
    thr = float(z["threshold"]); ds, df = dice(y, z["single"] >= thr, v), dice(y, z["fused"] >= thr, v); u = np.sqrt(np.maximum(z["temporal"], 0))
    fig, ax = plt.subplots(2, 3, figsize=(5.6, 4.0), gridspec_kw={"wspace": 0.04, "hspace": 0.13, "left": 0.01, "right": 0.99, "top": 0.95, "bottom": 0.01})
    pan = [(rgb(z["image"]), None, None, "(a) Keyframe"), (y, "gray_r", 1, "(b) Annotation"),
           (np.where(v, z["single"], 0), "Blues", 1, f"(c) Single frame, Dice {ds:.3f}"), (np.where(v, z["fused"], 0), "Blues", 1, f"(d) Fused, Dice {df:.3f}"),
           (np.where(v, u, 0), "Oranges", np.percentile(u[v], 99.5), "(e) Temporal uncertainty"), (errmap(y, z["fused"] >= thr, v), None, None, "(f) Errors of the fused map")]
    for k, (im, cm, vm, ti) in enumerate(pan):
        a = ax.flat[k]; a.imshow(im, cmap=cm, vmin=None if cm is None else 0, vmax=vm, interpolation="nearest"); bare(a); a.set_title(ti, pad=3)
    save(fig, out, "fig09_example_video.png", dpi)
    return {"dice_single": round(ds, 3), "dice_fused": round(df, 3)}


def fig_clinic_gallery(res, out, dpi):
    """Fig. 10: fused maps of one test video from each clinic."""
    fig, ax = plt.subplots(4, 5, figsize=(6.3, 5.38), gridspec_kw={"wspace": 0.03, "hspace": 0.05, "left": 0.055, "right": 0.995, "top": 0.965, "bottom": 0.005})
    out_d = {}
    for i, (cl, vid) in enumerate(MAP_VIDEOS):
        z = np.load(res / f"figures_final/cache/{vid}.npz"); v = z["fov"].astype(bool) & z["covered"].astype(bool); thr = float(z["threshold"])
        y = z["mask"].astype(bool); p = z["fused"].astype(np.float32); b = p >= thr; u = np.sqrt(np.maximum(z["temporal"], 0)); out_d[vid] = round(dice(y, b, v), 3)
        for j, (im, cm, vm) in enumerate([(rgb(z["image"]), None, None), (y, "gray_r", 1), (np.where(v, p, 0), "Blues", 1),
                                          (np.where(v, u, 0), "Oranges", np.percentile(u[v], 99.5)), (errmap(y, b, v), None, None)]):
            ax[i, j].imshow(im, cmap=cm, vmin=None if cm is None else 0, vmax=vm, interpolation="nearest"); bare(ax[i, j])
        ax[i, 0].set_ylabel(f"Clinic {cl}, video {vid}\nDice {out_d[vid]:.2f}", fontsize=7.5, labelpad=3)
    for j, ti in enumerate(["(a) Keyframe", "(b) Annotation", "(c) Fused probability", "(d) Uncertainty", "(e) Errors"]):
        ax[0, j].set_title(ti, pad=3)
    save(fig, out, "fig10_clinic_gallery.png", dpi)
    return {"dice_fused": out_d}


def fig_pulsation_gallery(res, out, dpi):
    """Fig. 12: width series of the highest-peak cross-section in six full-length test videos."""
    fig = plt.figure(figsize=(6.3, 3.9)); outer = fig.add_gridspec(2, 3, left=0.005, right=0.99, top=0.93, bottom=0.1, wspace=0.16, hspace=0.62)
    sc_out = {}
    for n, (lab, vid) in enumerate(SVP_VIDEOS):
        z = np.load(res / f"figures_final/cache/{vid}.npz"); cx, cy, r = z["disc"][:3]; H, W = z["mask"].shape
        Wm = np.asarray(z["widths_mean"], float); ok = np.nonzero(np.isfinite(Wm).mean(0) >= 0.8)[0]
        Wc = P.clean_columns(Wm.copy()); sc = P.scores(Wm.copy(), FPS_SVP); sc_out[vid] = round(float(sc["profile_peak_fap"]), 2)
        inner = outer[n // 3, n % 3].subgridspec(1, 2, width_ratios=[0.9, 1.1], wspace=0.42); a0 = fig.add_subplot(inner[0, 0]); a1 = fig.add_subplot(inner[0, 1])
        hw = 1.8 * r; a0.imshow(rgb(z["image"]), interpolation="bilinear"); a0.set_xlim(max(cx - hw, 0), min(cx + hw, W)); a0.set_ylim(min(cy + hw, H), max(cy - hw, 0)); bare(a0)
        pts = z["points"]; a0.scatter(pts[:, 0], pts[:, 1], s=2.5, color=AQUA, linewidths=0, zorder=4)
        if Wc is not None and Wc.shape[1] and Wc.shape[1] == len(ok):
            pk = np.array([P.band_peak(Wc[:, k], FPS_SVP)[0] for k in range(Wc.shape[1])]); k = int(np.argmax(pk)); w = Wc[:, k]
            a0.scatter([pts[ok[k], 0]], [pts[ok[k], 1]], s=40, facecolor="none", edgecolor=YELLOW, linewidth=1.3, zorder=5)
            a1.plot(np.arange(len(w)) / FPS_SVP, w, color=BLUE if lab else ORANGE, lw=1.0)
        a1.set_xlabel("Time (s)", labelpad=1); a1.set_ylabel("Width (pixels)", labelpad=1); a1.set_title(f"Score {sc['profile_peak_fap']:.2f}", pad=3)
        a0.set_title(f"({'abcdef'[n]}) SVP {'present' if lab else 'absent'}", pad=3); a0.set_anchor("C")
    save(fig, out, "fig12_pulsation_gallery.png", dpi)
    return {"adjusted_score": sc_out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/rvd", help="folder holding analysis_final/ and figures_final/")
    ap.add_argument("--out", default="results/rvd/journal_figures")
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True); style()
    for f in (fig_registration, fig_calibration, fig_example, fig_clinic_gallery, fig_pulsation_gallery):
        print(f.__doc__.split(":")[0], f(res, out, a.dpi))


if __name__ == "__main__":
    main()
