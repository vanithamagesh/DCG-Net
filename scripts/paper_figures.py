import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rvd_figures import AQUA, BLUE, GRID, INK, INK2, ORANGE, YELLOW, rows_of, strip, style

TINT = {BLUE: "#e7f1fb", ORANGE: "#fdeee6", AQUA: "#e0f6f1", YELLOW: "#fdf3d9", INK2: "#f0efec"}


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def overview_data(a):
    import torch
    import dcgnet as D
    import dcgvideo as V
    from dcgvideo.io import read_frames, video_fps, video_length
    from dcgvideo.rvd import RVD
    from dcgvideo.svp.width import build_profiles
    rvd = RVD(a.root); torch.set_num_threads(a.threads)
    model, thr = D.load_checkpoint(a.weights, "cpu", p_drop=0.1)
    base = V.make_dcgnet_predictor(model, T=3, device="cpu", keep=3); cache = {}

    def pred(f):
        r = base(f); cache[id(f)] = r["mean"]; return r
    kf = [k for k in rvd.keyframes("testing") if k.video == a.pipeline_video][0]; path = rvd.video_path(a.pipeline_video); fps = video_fps(path)
    after = (max(video_length(path) - kf.frame, 1) + 2) // 3; ref = 0 if after >= 64 else min(64 - after, kf.frame // 3)
    frames = read_frames(path, max_frames=64, stride=3, max_side=384, start=kf.frame - ref * 3); ref = min(ref, len(frames) - 1)
    res = V.VideoSMC(pred, V.SMCConfig(n_particles=256, fps=fps / 3, device="cpu", seed=0)).run(frames, ref_idx=ref)
    prof = build_profiles(res["ref_prob"], res["disc"]); n = len(frames)
    pick = [t for t in (ref, (ref + n // 3) % n, (ref + 2 * n // 3) % n)]
    fr = res["fused_ref"]
    np.savez_compressed(Path(a.out) / f"overview_{a.pipeline_video}.npz", frames=np.stack([frames[t] for t in pick]), probs=np.stack([cache[id(frames[t])] for t in pick]).astype(np.float16),
                        fused=fr["prob"].astype(np.float16), temporal=fr["temporal"].astype(np.float32), covered=fr["covered"], disc=np.asarray(res["disc"], float),
                        points=prof.points, widths_mean=res["widths_mean"], fps=fps / 3, pick=np.array(pick), threshold=thr)


def overview(a, plt):
    import rvd_svp_profiles as m
    from matplotlib.patches import ConnectionPatch
    from dcgvideo.svp.spectral import CARDIAC_BAND, band_peak, periodogram
    f = Path(a.out) / f"overview_{a.pipeline_video}.npz"
    if not f.exists():
        overview_data(a)
    z = np.load(f); fps = a.svp_fps / 3 if a.svp_fps else float(z["fps"]); H, W = z["fused"].shape; cx, cy, r = z["disc"][:3]
    Wm = np.asarray(z["widths_mean"], float); ok = np.isfinite(Wm).mean(0) >= 0.8; idx = np.nonzero(ok)[0]; Wc = m.clean_columns(Wm.copy())
    peaks = np.array([band_peak(Wc[:, j], fps)[0] for j in range(Wc.shape[1])]); j = int(np.argmax(peaks)); best = idx[np.nonzero(Wc.std(0) > -1)[0][j]] if len(idx) == Wc.shape[1] else idx[j]
    fig = plt.figure(figsize=(9.6, 5.6)); g1 = fig.add_gridspec(1, 4, left=0.03, right=0.985, top=0.9, bottom=0.55, wspace=0.16)
    g2 = fig.add_gridspec(1, 4, left=0.03, right=0.985, top=0.42, bottom=0.1, wspace=0.42, width_ratios=[1, 1.05, 1.05, 0.9])
    ax = [[fig.add_subplot(g1[0, k]) for k in range(4)], [fig.add_subplot(g2[0, k]) for k in range(4)]]

    def stack(axi, ims, cmap=None):
        d = 0.09 * W
        for k in (2, 1, 0):
            axi.imshow(ims[k], extent=(k * d, k * d + W, H + (2 - k) * d, (2 - k) * d), cmap=cmap, vmin=None if cmap is None else 0, vmax=None if cmap is None else 1, interpolation="bilinear", zorder=3 - k)
            axi.add_patch(plt.Rectangle((k * d, (2 - k) * d), W, H, fill=False, edgecolor="white", linewidth=1.2, zorder=3 - k + 0.5))
        axi.set_xlim(0, W + 2 * d); axi.set_ylim(H + 2 * d, 0); bare(axi)
    stack(ax[0][0], z["frames"]); stack(ax[0][1], z["probs"].astype(np.float32), "Blues")
    cov = z["covered"].astype(bool)
    ax[0][2].imshow(np.where(cov, z["fused"].astype(np.float32), 0), cmap="Blues", vmin=0, vmax=1, interpolation="bilinear"); bare(ax[0][2])
    u = np.sqrt(np.maximum(z["temporal"], 0)); ax[0][3].imshow(np.where(cov, u, 0), cmap="Oranges", vmin=0, vmax=np.percentile(u[cov], 99.5), interpolation="bilinear"); bare(ax[0][3])
    hw = 1.9 * r; x0, x1, y0, y1 = max(cx - hw, 0), min(cx + hw, W), max(cy - hw, 0), min(cy + hw, H)
    ax[1][0].imshow(z["frames"][0], interpolation="bilinear"); ax[1][0].set_xlim(x0, x1); ax[1][0].set_ylim(y1, y0); bare(ax[1][0])
    for k in (0.5, 1.4):
        ax[1][0].add_patch(plt.Circle((cx, cy), k * r, fill=False, edgecolor="white", linewidth=1.1, linestyle=(0, (4, 3))))
    pts = z["points"]; ax[1][0].scatter(pts[:, 0], pts[:, 1], s=7, color=AQUA, linewidths=0, zorder=4)
    ax[1][0].scatter([pts[best, 0]], [pts[best, 1]], s=70, facecolor="none", edgecolor=YELLOW, linewidth=2, zorder=5)
    w = Wc[:, j]; tt = np.arange(len(w)) / fps
    ax[1][1].plot(tt, w, color=BLUE, lw=1.8, marker="o", ms=2.5); ax[1][1].set_xlabel("Time (s)", fontsize=8); ax[1][1].set_ylabel("Width (pixels)", fontsize=8); ax[1][1].tick_params(labelsize=7.5)
    ff, pp = periodogram(w, fps); ax[1][2].axvspan(*CARDIAC_BAND, color="#f0efec", lw=0); ax[1][2].plot(ff, pp, color=BLUE, lw=1.8)
    ax[1][2].set_xlabel("Frequency (Hz)", fontsize=8); ax[1][2].set_ylabel("Normalised power", fontsize=8); ax[1][2].set_xlim(ff.min(), ff.max()); ax[1][2].set_ylim(0, 1); ax[1][2].tick_params(labelsize=7.5)
    ax[1][2].text(np.mean(CARDIAC_BAND), 0.94, "cardiac band", ha="center", va="top", fontsize=7.5, color=INK2)
    sc = m.scores(Wm.copy(), fps); peak, freq = band_peak(w, fps); bare(ax[1][3]); ax[1][3].set_xlim(0, 1); ax[1][3].set_ylim(0, 1)
    ax[1][3].add_patch(plt.Rectangle((0.04, 0.12), 0.92, 0.76, facecolor="#f7f6f3", edgecolor=GRID, linewidth=1))
    lines = [("Peak power", f"{sc['profile_peak_max']:.2f}"), ("Frequency", f"{freq:.2f} Hz"), ("Corrected score", f"{sc['profile_peak_fap']:.1f}"), ("Cross-sections", f"{int(ok.sum())}")]
    for k, (name, val) in enumerate(lines):
        ax[1][3].text(0.1, 0.76 - 0.17 * k, name, fontsize=7.6, color=INK2, va="center"); ax[1][3].text(0.92, 0.76 - 0.17 * k, val, fontsize=8.8, color=INK, va="center", ha="right", fontweight="bold")
    titles = [["1  Video frames", "2  Vessel probability per frame", "3  Registered and fused map", "4  Temporal uncertainty"],
              ["5  Cross-sections at the disc", "6  Width over time", "7  Periodogram", "8  Pulsation output"]]
    for i in range(2):
        for k in range(4):
            ax[i][k].set_title(titles[i][k], fontsize=8.6)
        for k in range(3):
            fig.add_artist(ConnectionPatch((1.03, 0.5), (-0.05 if i == 0 or k == 2 else -0.27, 0.5), "axes fraction", "axes fraction", axesA=ax[i][k], axesB=ax[i][k + 1], arrowstyle="-|>", mutation_scale=11, color=INK2, lw=1.2))
    fig.text(0.03, 0.965, "Vessel map", fontsize=10, fontweight="bold", color=INK, va="center"); fig.text(0.03, 0.485, "Venous pulsation", fontsize=10, fontweight="bold", color=INK, va="center")
    fig.savefig(Path(a.out) / "fig_overview.png"); plt.close(fig)


MAP_VIDEOS = [("P", "0087"), ("Q", "0299"), ("R", "0316"), ("S", "1098")]
SVP_VIDEOS = [(1, "0235"), (1, "0048"), (1, "0092"), (0, "0345"), (0, "0301"), (0, "1239")]


def map_videos(a):
    return [(c, v) for c, v in zip("PQRS", a.map_videos)] if a.map_videos else MAP_VIDEOS


def svp_videos(a):
    return [(1, v) for v in a.svp_videos[:3]] + [(0, v) for v in a.svp_videos[3:]] if a.svp_videos else SVP_VIDEOS


def pipeline_cache(a, video):
    f = Path(a.out) / "cache" / f"{video}.npz"
    if f.exists():
        return np.load(f)
    import torch
    import dcgnet as D
    import dcgvideo as V
    from dcgvideo.io import read_frames, read_mask, video_fps, video_length
    from dcgvideo.rvd import RVD
    from dcgvideo.svp.width import build_profiles
    f.parent.mkdir(parents=True, exist_ok=True)
    rvd = RVD(a.root); torch.set_num_threads(a.threads)
    model, thr = D.load_checkpoint(a.weights, "cpu", p_drop=0.1)
    pred = V.make_dcgnet_predictor(model, T=3, device="cpu", keep=3)
    kf = [k for k in rvd.keyframes("testing") if k.video == video][0]; path = rvd.video_path(video); fps = video_fps(path)
    after = (max(video_length(path) - kf.frame, 1) + 2) // 3; ref = 0 if after >= 64 else min(64 - after, kf.frame // 3)
    frames = read_frames(path, max_frames=64, stride=3, max_side=384, start=kf.frame - ref * 3); ref = min(ref, len(frames) - 1)
    mask = read_mask(kf.mask, shape=frames[ref].shape[:2])
    res = V.VideoSMC(pred, V.SMCConfig(n_particles=256, fps=fps / 3, device="cpu", seed=0)).run(frames, ref_idx=ref)
    prof = build_profiles(res["ref_prob"], res["disc"]); fr = res["fused_ref"]
    np.savez_compressed(f, image=frames[ref], mask=mask, single=res["ref_prob"].astype(np.float16), fused=fr["prob"].astype(np.float16), temporal=fr["temporal"].astype(np.float32),
                        covered=fr["covered"], fov=D.fov_from_image(frames[ref]), disc=np.asarray(res["disc"], float), points=prof.points,
                        widths_mean=res["widths_mean"], fps=fps / 3, threshold=thr, svp=int(rvd.svp.get(video, -1)))
    print("cached", video, flush=True)
    return np.load(f)


def map_gallery(a, plt):
    fig, ax = plt.subplots(len(map_videos(a)), 5, figsize=(9.6, 7.9), gridspec_kw={"wspace": 0.03, "hspace": 0.06})
    for i, (clinic, video) in enumerate(map_videos(a)):
        z = pipeline_cache(a, video); v = z["fov"].astype(bool) & z["covered"].astype(bool); thr = float(z["threshold"]); y = z["mask"].astype(bool)
        p = z["fused"].astype(np.float32); b = p >= thr; d = 2 * (b & y & v).sum() / max((b & v).sum() + (y & v).sum(), 1)
        err = np.ones(y.shape + (3,)); err[y & b] = (0.1, 0.1, 0.1); err[~y & b] = (0.957, 0.447, 0.188); err[y & ~b] = (0.145, 0.490, 0.878); err[~v] = (0.94, 0.94, 0.93)
        u = np.sqrt(np.maximum(z["temporal"], 0))
        for j, (im, cmap, vmax) in enumerate([(z["image"], None, None), (y, "gray_r", 1), (np.where(v, p, 0), "Blues", 1), (np.where(v, u, 0), "Oranges", np.percentile(u[v], 99.5)), (err, None, None)]):
            ax[i, j].imshow(im, cmap=cmap, vmin=None if cmap is None else 0, vmax=vmax, interpolation="nearest"); bare(ax[i, j])
        ax[i, 0].set_ylabel(f"Clinic {clinic}\nDice {d:.2f}", fontsize=8.5, color=INK)
    for j, title in enumerate(["(a) Keyframe", "(b) Annotation", "(c) Fused probability", "(d) Uncertainty", "(e) Errors"]):
        ax[0, j].set_title(title, fontsize=9)
    fig.text(0.5, 0.085, "Column (e): black, correct vessel; orange, false positive; blue, missed vessel; grey, outside the scored region", ha="center", va="top", fontsize=8, color=INK2)
    fig.savefig(Path(a.out) / "fig_map_gallery.png"); plt.close(fig)


def svp_gallery(a, plt):
    import rvd_svp_profiles as m
    from dcgvideo.svp.spectral import band_peak
    fig = plt.figure(figsize=(9.6, 5.6)); outer = fig.add_gridspec(2, 3, left=0.02, right=0.985, top=0.93, bottom=0.1, wspace=0.2, hspace=0.5)
    for n, (label, video) in enumerate(svp_videos(a)):
        z = pipeline_cache(a, video); fps = a.svp_fps / 3 if a.svp_fps else float(z["fps"]); cx, cy, r = z["disc"][:3]; H, W = z["mask"].shape
        Wm = np.asarray(z["widths_mean"], float); ok = np.nonzero(np.isfinite(Wm).mean(0) >= 0.8)[0]; Wc = m.clean_columns(Wm.copy()); sc = m.scores(Wm.copy(), fps)
        inner = outer[n // 3, n % 3].subgridspec(1, 2, width_ratios=[0.85, 1.15], wspace=0.34)
        a0 = fig.add_subplot(inner[0, 0]); a1 = fig.add_subplot(inner[0, 1])
        hw = 1.8 * r; a0.imshow(z["image"], interpolation="bilinear"); a0.set_xlim(max(cx - hw, 0), min(cx + hw, W)); a0.set_ylim(min(cy + hw, H), max(cy - hw, 0)); bare(a0)
        pts = z["points"]; a0.scatter(pts[:, 0], pts[:, 1], s=4, color=AQUA, linewidths=0, zorder=4)
        color = BLUE if label else ORANGE
        if Wc is not None and Wc.shape[1] and Wc.shape[1] == len(ok):
            peaks = np.array([band_peak(Wc[:, k], fps)[0] for k in range(Wc.shape[1])]); k = int(np.argmax(peaks)); w = Wc[:, k]
            a0.scatter([pts[ok[k], 0]], [pts[ok[k], 1]], s=55, facecolor="none", edgecolor=YELLOW, linewidth=1.8, zorder=5)
            a1.plot(np.arange(len(w)) / fps, w, color=color, lw=1.6)
        a1.set_xlabel("Time (s)", fontsize=7.5); a1.tick_params(labelsize=7)
        flag = sc["profile_peak_fap"] >= a.svp_threshold if np.isfinite(sc["profile_peak_fap"]) else False
        a1.set_title(f"Width (px), score {sc['profile_peak_fap']:.1f}", fontsize=8, fontweight="normal")
        a0.set_title(f"({'abcdef'[n]}) SVP {'present' if label else 'absent'}", fontsize=8.4); a0.set_anchor("C")
    fig.savefig(Path(a.out) / "fig_svp_gallery.png"); plt.close(fig)


def cache_all(a, plt):
    for _, v in map_videos(a) + svp_videos(a):
        pipeline_cache(a, v)


def architecture(a, plt):
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(9.6, 4.5)); bare(ax); ax.set_xlim(0, 22); ax.set_ylim(0.1, 9.3)
    w, h = 2.5, 1.0

    def box(x, y, top, bottom, color, width=w):
        ax.add_patch(FancyBboxPatch((x - width / 2, y - h / 2), width, h, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=TINT[color], edgecolor=color, linewidth=1.3))
        ax.text(x, y + 0.18, top, ha="center", va="center", fontsize=8.2, fontweight="bold", color=INK)
        ax.text(x, y - 0.22, bottom, ha="center", va="center", fontsize=7, color=INK2)

    def arrow(p, q, color=INK2, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, linewidth=1.1, color=color, linestyle=ls, shrinkA=0, shrinkB=0))
    ch = [32, 64, 128, 256, 256]; ys = [8.3, 6.75, 5.2, 3.65, 2.1]; xe = [4.0, 5.3, 6.6, 7.9, 9.2]; xd = [18.0, 16.7, 15.4, 14.1]
    size = ["1/1", "1/2", "1/4", "1/8", "1/16"]
    box(1.25, ys[0], "Input", "5 channels", INK2, 2.0); arrow((2.25, ys[0]), (xe[0] - w / 2, ys[0]))
    for i in range(5):
        box(xe[i], ys[i], f"Encoder {i + 1}", f"{ch[i]} ch · {size[i]}", BLUE)
        if i < 4:
            arrow((xe[i] + 0.3, ys[i] - h / 2), (xe[i + 1] - 0.3, ys[i + 1] + h / 2))
    ax.text(xe[0] - 0.2, (ys[0] + ys[1]) / 2, "max-pool 2×", ha="right", va="center", fontsize=7, color=INK2)
    xc = 12.3; box(xc, ys[4], "Context block", "dilations 1, 2, 4, 8", ORANGE, 2.9); arrow((xe[4] + w / 2, ys[4]), (xc - 1.45, ys[4]))
    for i in (3, 2, 1, 0):
        x = xd[i]; box(x, ys[i], f"Decoder {i + 1}", f"{ch[i]} ch · {size[i]}", AQUA)
        src = (xc + 0.9, ys[4] + h / 2) if i == 3 else (xd[i + 1] + 0.3, ys[i + 1] + h / 2)
        arrow(src, (x - 0.3, ys[i] - h / 2))
        g = (x - w / 2 - 0.8, ys[i])
        arrow((xe[i] + w / 2, ys[i]), (g[0] - 0.32, ys[i]), color=BLUE, ls=(0, (4, 2)))
        ax.add_patch(Circle(g, 0.32, facecolor=TINT[YELLOW], edgecolor=YELLOW, linewidth=1.3)); ax.text(g[0], g[1], "g", ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
        arrow((g[0] + 0.32, ys[i]), (x - w / 2, ys[i]), color=BLUE)
        if i in (1, 2, 3):
            ax.plot([x + w / 2 + 0.08, x + w / 2 + 0.6], [ys[i], ys[i]], color=INK2, lw=1.0, ls=(0, (1, 1.5)))
            ax.text(x + w / 2 + 0.7, ys[i], f"aux {i}", ha="left", va="center", fontsize=7.2, color=INK2)
    ax.text(xd[0] + 0.5, (ys[0] + ys[1]) / 2, "bilinear 2×", ha="left", va="center", fontsize=7, color=INK2)
    box(20.75, ys[0], "Output", "probability", INK2, 2.0); arrow((xd[0] + w / 2, ys[0]), (20.75 - 1.0, ys[0]))
    ax.text((xe[2] + w / 2 + xd[2] - w / 2 - 1.1) / 2, ys[2] + 0.22, "gated skip connection", ha="center", va="bottom", fontsize=7.4, color=BLUE)
    for x, y in [(xc + 1.45, ys[4] + 0.5)] + [(xd[i] + w / 2, ys[i] + 0.5) for i in (3, 2, 1)]:
        ax.add_patch(Circle((x, y), 0.15, facecolor=ORANGE, edgecolor="white", linewidth=0.8, zorder=5))
    ax.add_patch(Circle((0.6, 0.6), 0.15, facecolor=ORANGE, edgecolor="white", linewidth=0.8)); ax.text(0.95, 0.6, "spatial dropout (p = 0.1), active at test time for Monte Carlo sampling", ha="left", va="center", fontsize=7.4, color=INK2)
    ax.add_patch(Circle((12.6, 0.6), 0.24, facecolor=TINT[YELLOW], edgecolor=YELLOW, linewidth=1.2)); ax.text(12.6, 0.6, "g", ha="center", va="center", fontsize=7, fontweight="bold")
    ax.text(13.0, 0.6, "skip gate: s · σ(conv[d, s])", ha="left", va="center", fontsize=7.4, color=INK2)
    ax.text(17.9, 0.6, "aux: deep-supervision loss", ha="left", va="center", fontsize=7.4, color=INK2)
    fig.savefig(Path(a.out) / "fig_architecture.png"); plt.close(fig)


def simulator(a, plt):
    import dcgvideo as V
    from dcgvideo.sim.motion import MotionPrior
    src = V.procedural_fundus(512, seed=7)
    c = V.render_clip(src, T=75, out=256, rng=np.random.default_rng(7), svp=True, p_disc=1.0, prior=MotionPrior())
    fps = 25.0; t = np.arange(75) / fps; idx = [0, 18, 37, 55, 74]
    fig = plt.figure(figsize=(9.6, 5.0)); top = fig.add_gridspec(1, 5, left=0.06, right=0.98, top=0.9, bottom=0.56, wspace=0.06)
    for j, k in enumerate(idx):
        ax = fig.add_subplot(top[0, j]); ax.imshow(c["frames"][k]); bare(ax); ax.set_title(f"t = {t[k]:.2f} s", fontweight="normal", fontsize=8.5, loc="center")
    fig.text(0.06, 0.955, "(a) Simulated frames of one clip", fontsize=9.5, fontweight="bold", ha="left", va="center")
    bot = fig.add_gridspec(1, 3, left=0.06, right=0.98, top=0.44, bottom=0.1, wspace=0.34)
    ax = fig.add_subplot(bot[0, 0]); p = c["params"]
    ax.plot(t, p[:, 0], color=BLUE, lw=2); ax.plot(t, p[:, 1], color=ORANGE, lw=2)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Camera shift (pixels)"); ax.set_title("(b) Camera path")
    ax.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, label="horizontal"), plt.Line2D([], [], color=ORANGE, lw=2, label="vertical")], frameon=False, fontsize=8, loc="best")
    ax = fig.add_subplot(bot[0, 1]); ax.plot(t, 2 * c["delta"], color=BLUE, lw=2)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Vein width change (pixels)"); ax.set_title(f"(c) Venous pulsation, {c['hr']:.2f} Hz")
    ax = fig.add_subplot(bot[0, 2]); ax.imshow(c["masks"][0], cmap="gray_r", interpolation="nearest"); bare(ax); ax.set_title("(d) True vessels and measurement ring")
    if c["disc_frame0"] is not None:
        cx, cy, r = c["disc_frame0"]
        for k in (0.5, 1.4):
            ax.add_patch(plt.Circle((cx, cy), k * r, fill=False, edgecolor=ORANGE, linewidth=1.4))
    fig.savefig(Path(a.out) / "fig_simulator.png"); plt.close(fig)


def synthetic(a, plt):
    from sklearn.metrics import roc_auc_score, roc_curve
    rows = list(csv.DictReader(open(a.synthetic))); y = np.array([int(r["svp"]) for r in rows]); p = np.array([float(r["p_svp"]) for r in rows])
    ab = json.load(open(a.ablation))
    names = {"full (N=256)": "Full method, 256 particles", "N=16": "16 particles", "N=64": "64 particles", "N=1024": "1,024 particles", "no annealing": "No annealing",
             "no rescue": "No rescue search", "no ICP": "No refinement move", "no anchor": "No reference anchor", "log-odds pooling": "Log-odds pooling"}
    fig = plt.figure(figsize=(9.6, 3.1)); ax = [fig.add_axes(r) for r in ([0.06, 0.17, 0.2, 0.66], [0.34, 0.17, 0.2, 0.66], [0.765, 0.17, 0.2, 0.66])]
    fpr, tpr, _ = roc_curve(y, p); ax[0].plot(fpr, tpr, color=BLUE, lw=2); ax[0].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
    ax[0].set_title("(a) Pulsation detection"); ax[0].text(0.96, 0.06, f"AUC {roc_auc_score(y, p):.2f}\n{len(y)} clips", ha="right", va="bottom", fontsize=8.5, color=INK)
    sel = y == 1; th = np.array([float(r["true_hr"]) for r in rows])[sel]; eh = np.array([float(r["est_hr"]) for r in rows])[sel]
    ax[1].plot([0.8, 2.0], [0.8, 2.0], color=INK2, lw=0.8, ls=(0, (4, 3))); ax[1].scatter(th, eh, s=22, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    ax[1].set_xlim(0.8, 2.0); ax[1].set_ylim(0.8, 2.0); ax[1].set_xlabel("True pulse frequency (Hz)"); ax[1].set_ylabel("Estimated frequency (Hz)")
    ax[1].set_title("(b) Pulse frequency"); ax[1].text(1.96, 0.84, f"{int(sel.sum())} clips with pulsation", ha="right", va="bottom", fontsize=8.5, color=INK)
    order = list(names); v = [next(r["median_err_px"] for r in ab if r["setting"] == k) for k in order]; yy = np.arange(len(order))
    ax[2].barh(yy, v, height=0.62, color=[BLUE if k == "full (N=256)" else "#9cc3f0" for k in order])
    for i, x in enumerate(v):
        ax[2].text(x + 0.04, i, f"{x:.2f}", va="center", fontsize=8, color=INK)
    ax[2].set_yticks(yy); ax[2].set_yticklabels([names[k] for k in order]); ax[2].invert_yaxis(); ax[2].grid(axis="y", visible=False); ax[2].set_xlim(0, max(v) * 1.2)
    ax[2].set_xlabel("Median registration error (pixels)"); ax[2].set_title("(c) Ablation, 20 clips")
    fig.savefig(Path(a.out) / "fig_synthetic.png"); plt.close(fig)


def subgroups(a, plt):
    import rvd_svp_profiles as m
    from sklearn.metrics import roc_auc_score
    rows = [r for r in rows_of(a.test) if r.get("single") and r.get("fused")]; tr = [r for r in rows_of(a.transfer) if r.get("transfer")]
    clinics = ["P", "Q", "R", "S"]
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 6.2), gridspec_kw={"wspace": 0.48, "hspace": 0.5})
    rng = np.random.default_rng(0)
    for k, (key, color, name) in enumerate([("none", AQUA, "No registration"), ("ecc", ORANGE, "ECC stabilisation"), ("smc", BLUE, "Particle filter")]):
        for i, h in enumerate(clinics):
            x = np.array([r["transfer"][key]["ap"] for r in tr if r["hospital"] == h]); pos = i + (k - 1) * 0.26
            ax[0, 0].scatter(pos + rng.uniform(-0.08, 0.08, len(x)), x, s=7, color=color, alpha=0.5, linewidths=0)
            ax[0, 0].plot([pos - 0.11, pos + 0.11], [np.median(x)] * 2, color=INK, lw=1.6)
    ax[0, 0].set_xticks(range(4)); ax[0, 0].set_xticklabels([f"Clinic {h}\n({sum(r['hospital'] == h for r in tr)} videos)" for h in clinics]); ax[0, 0].grid(axis="x", visible=False)
    ax[0, 0].set_ylabel("Label-transfer average precision"); ax[0, 0].set_ylim(0, 1); ax[0, 0].set_title("(a) Registration by clinic")
    ax[0, 0].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=n, markersize=5) for c, n in ((AQUA, "No registration"), (ORANGE, "ECC stabilisation"), (BLUE, "Particle filter"))],
                    frameon=False, fontsize=7.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handletextpad=0.2)
    for i, h in enumerate(clinics):
        d = np.array([r["fused"]["ece"] - r["single"]["ece"] for r in rows if r["hospital"] == h])
        ax[0, 1].scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=9, color=BLUE, alpha=0.55, linewidths=0); ax[0, 1].plot([i - 0.28, i + 0.28], [np.median(d)] * 2, color=INK, lw=1.6)
        ax[0, 1].text(i, 0.0098, f"median\n{np.median(d):+.4f}", ha="center", va="center", fontsize=7.5, color=INK)
    ax[0, 1].axhline(0, color=INK, lw=0.9); ax[0, 1].set_xticks(range(4)); ax[0, 1].set_xticklabels([f"Clinic {h}" for h in clinics]); ax[0, 1].grid(axis="x", visible=False); ax[0, 1].set_xlim(-0.5, 3.5); ax[0, 1].set_ylim(-0.0155, 0.0115)
    ax[0, 1].set_ylabel("ECE: fusion minus single frame"); ax[0, 1].set_title("(b) Calibration change by clinic")
    n = np.array([r["fused_frames"] for r in rows]); d = np.array([r["fused"]["dice"] - r["single"]["dice"] for r in rows])
    ax[1, 0].scatter(n + rng.uniform(-0.4, 0.4, len(n)), d, s=11, color=BLUE, alpha=0.6, linewidths=0); ax[1, 0].axhline(0, color=INK, lw=0.9)
    ax[1, 0].set_xlabel("Frames fused"); ax[1, 0].set_ylabel("Dice: fusion minus single frame"); ax[1, 0].set_title("(c) Accuracy change by fused frames")
    sv = m.load(a.test); y = np.array([r["svp"] for r in sv]); fr = np.array([r["frames"] for r in sv])
    groups = [("All videos", np.ones(len(y), bool)), ("64 frames", fr >= 64), ("24 to 63 frames", (fr >= 24) & (fr < 64)), ("Under 24 frames", fr < 24)]
    for k, (key, color, name) in enumerate((("profile_peak_fap", BLUE, "Length-corrected"), ("profile_peak_max", YELLOW, "Uncorrected"))):
        s = np.array([r[key] for r in sv], float); s = np.nan_to_num(s, nan=np.nanmin(s)); b = np.random.default_rng(0)
        for i, (gname, sel) in enumerate(groups):
            ys, ss = y[sel], s[sel]; au = roc_auc_score(ys, ss); bs = []
            for _ in range(2000):
                j = b.integers(len(ys), size=len(ys))
                if len(set(ys[j])) == 2:
                    bs.append(roc_auc_score(ys[j], ss[j]))
            lo, hi = np.quantile(bs, [0.025, 0.975]); pos = i + (k - 0.5) * 0.34
            ax[1, 1].plot([lo, hi], [pos, pos], color=color, lw=2); ax[1, 1].scatter([au], [pos], s=38, color=color, edgecolor="white", linewidth=1.1, zorder=3, label=name if i == 0 else None)
            ax[1, 1].text(1.03, pos, f"{au:.2f}", va="center", fontsize=7.8, color=INK, transform=ax[1, 1].get_yaxis_transform())
    ax[1, 1].axvline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3))); ax[1, 1].set_yticks(range(4)); ax[1, 1].set_yticklabels([f"{g}\n(n = {int(sel.sum())})" for g, sel in groups]); ax[1, 1].set_ylim(3.6, -0.75)
    ax[1, 1].set_xlim(0, 1); ax[1, 1].grid(axis="y", visible=False); ax[1, 1].set_xlabel("SVP AUROC (95% bootstrap interval)"); ax[1, 1].set_title("(d) SVP detection by clip length")
    ax[1, 1].legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2, columnspacing=1.0, handletextpad=0.2, bbox_to_anchor=(0.0, 1.0))
    fig.savefig(Path(a.out) / "fig_subgroups.png"); plt.close(fig)


def registration_example(a, plt):
    z = np.load(Path(a.analysis) / "video_bins" / f"{a.video}.npz"); fps = float(z["fps"]); th = z["theta"]; t = np.arange(len(th)) / fps
    import cv2
    H, W = z["reference"].shape[:2]; cy, cx, hw = int(0.62 * H), int(0.5 * W), int(0.2 * W); crop = (slice(cy - hw, cy + hw), slice(cx - hw, cx + hw))

    def sharp(im):
        g = cv2.GaussianBlur(im[..., 1].astype(np.float32), (0, 0), 1.0)[crop]
        return float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())
    s0 = sharp(z["reference"])
    fig = plt.figure(figsize=(9.6, 5.3)); top = fig.add_gridspec(1, 4, left=0.05, right=0.98, top=0.93, bottom=0.52, wspace=0.05)
    for j, (key, title) in enumerate([("reference", "(a) Reference frame"), ("mean_none", "(b) Mean, no registration"), ("mean_ecc", "(c) Mean, ECC"), ("mean_smc", "(d) Mean, particle filter")]):
        ax = fig.add_subplot(top[0, j]); im = z[key]; ax.imshow((im[..., ::-1] if a.bgr else im)[crop]); bare(ax); ax.set_title(title)
        ax.text(0.03, 0.04, f"edge strength {100 * sharp(im) / s0:.0f}%", transform=ax.transAxes, fontsize=8, color="white", ha="left", va="bottom")
    bot = fig.add_gridspec(1, 3, left=0.07, right=0.98, top=0.4, bottom=0.11, wspace=0.36)
    ax = fig.add_subplot(bot[0, 0]); ax.plot(t, th[:, 0], color=BLUE, lw=2); ax.plot(t, th[:, 1], color=ORANGE, lw=2)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Estimated shift (pixels)"); ax.set_title("(e) Translation")
    ax.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, label="horizontal"), plt.Line2D([], [], color=ORANGE, lw=2, label="vertical")], frameon=False, fontsize=8, loc="best")
    ax = fig.add_subplot(bot[0, 1]); ax.plot(t, np.degrees(th[:, 2]), color=BLUE, lw=2); ax.set_xlabel("Time (s)"); ax.set_ylabel("Estimated rotation (degrees)"); ax.set_title("(f) Rotation")
    ax = fig.add_subplot(bot[0, 2]); cost = z["cost"]; ok = z["fused"].astype(bool); res = z["rescued"].astype(bool)
    ax.plot(t, cost, color=BLUE, lw=2)
    if (~ok).any():
        ax.scatter(t[~ok], cost[~ok], s=30, color=ORANGE, zorder=3, edgecolor="white", linewidth=0.8, label=f"rejected ({int((~ok).sum())})")
    ax.scatter(t[res], cost[res], s=30, color=YELLOW, zorder=3, edgecolor="white", linewidth=0.8, label=f"rescued ({int(res.sum())})")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Registration cost (pixels)"); ax.set_title("(g) Cost per frame")
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.savefig(Path(a.out) / "fig_registration_example.png"); plt.close(fig)


def keyframe_examples(a, plt):
    z = np.load(Path(a.analysis) / "keyframes.npz"); meta = json.load(open(Path(a.analysis) / "keyframes.json")); thr = meta["threshold"]
    f1 = {r["id"]: r["f1"] for r in meta["rows"]}
    fig, ax = plt.subplots(3, 4, figsize=(9.6, 7.5), gridspec_kw={"wspace": 0.04, "hspace": 0.1})
    for i, name in enumerate(("high", "median", "low")):
        im, y, v, p = z[f"{name}_image"], z[f"{name}_mask"].astype(bool), z[f"{name}_fov"].astype(bool), z[f"{name}_prob"].astype(np.float32)
        b = p >= thr; err = np.ones(y.shape + (3,)); err[y & b] = (0.1, 0.1, 0.1); err[~y & b] = (0.957, 0.447, 0.188); err[y & ~b] = (0.145, 0.490, 0.878); err[~v] = (0.94, 0.94, 0.93)
        cid = meta["picks"][name]
        for j, (panel, cmap) in enumerate([(im, None), (y, "gray_r"), (np.where(v, p, 0), "Blues"), (err, None)]):
            ax[i, j].imshow(panel, cmap=cmap, vmin=None if cmap is None else 0, vmax=None if cmap is None else 1, interpolation="nearest"); bare(ax[i, j])
        ax[i, 0].set_ylabel(f"{ {'high': '90th percentile', 'median': 'Median', 'low': '10th percentile'}[name]}\nF1 {100 * f1[cid]:.1f}%", fontsize=9, color=INK)
    for j, title in enumerate(["(a) Keyframe", "(b) Annotation", "(c) Vessel probability", "(d) Errors"]):
        ax[0, j].set_title(title)
    fig.text(0.5, 0.085, "Column (d): black, correct vessel; orange, false positive; blue, missed vessel; grey, outside the field of view", ha="center", va="top", fontsize=8, color=INK2)
    fig.savefig(Path(a.out) / "fig_keyframe_examples.png"); plt.close(fig)


def curve(bins):
    n, e = bins[0], bins[1]; cn = np.cumsum(n); ce = np.cumsum(e); keep = cn > 0
    return cn[keep] / cn[-1], ce[keep] / cn[keep]


def reliability(ax, series):
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (4, 3)))
    for name, r, color in series:
        ok = r[0] > 200; ax.plot(r[1][ok] / r[0][ok], r[2][ok] / r[0][ok], color=color, lw=2, marker="o", ms=4, markeredgecolor="white", markeredgewidth=0.6, label=name)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Predicted vessel probability"); ax.set_ylabel("Observed vessel fraction"); ax.legend(frameon=False, fontsize=8, loc="upper left")


def ece_parts(r):
    n = r[0]; ok = n > 0; out = np.zeros(len(n)); out[ok] = np.abs(r[2][ok] - r[1][ok]) / n.sum()
    return out


def keyframe_uncertainty(a, plt):
    z = np.load(Path(a.analysis) / "keyframes.npz"); meta = json.load(open(Path(a.analysis) / "keyframes.json"))
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 6.6), gridspec_kw={"wspace": 0.3, "hspace": 0.42})
    reliability(ax[0, 0], [("Flip averaging", z["rel_tta"], BLUE), ("Monte Carlo dropout", z["rel_mc"], ORANGE)]); ax[0, 0].set_title(f"(a) Reliability, {len(meta['rows'])} test keyframes")
    for key, name, color in (("unc_mi", "Mutual information", BLUE), ("unc_var", "Predictive variance", ORANGE), ("unc_entropy", "Predictive entropy", AQUA)):
        cov, risk = curve(z[key]); ax[0, 1].plot(100 * cov, 100 * risk, color=color, lw=2, label=name)
    ax[0, 1].set_xlabel("Pixels retained, most certain first (%)"); ax[0, 1].set_ylabel("Error rate among retained pixels (%)"); ax[0, 1].set_xlim(0, 100); ax[0, 1].set_ylim(0, None)
    ax[0, 1].legend(frameon=False, fontsize=8, loc="upper left"); ax[0, 1].set_title("(b) Error rate against retained fraction")
    w = z["width"]; labels = ["up to 2", "2 to 3", "3 to 4", "4 to 6", "over 6"]; x = np.arange(len(labels))
    rec = 100 * w[1] / np.maximum(w[0], 1); ax[1, 0].bar(x, rec, width=0.62, color=BLUE)
    for i, v in enumerate(rec):
        ax[1, 0].text(i, v + 1.2, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax[1, 0].set_xticks(x); ax[1, 0].set_xticklabels(labels); ax[1, 0].set_xlabel("Local vessel width (pixels at 512 px)"); ax[1, 0].set_ylabel("Vessel pixels detected (%)"); ax[1, 0].set_ylim(0, 100)
    ax[1, 0].grid(axis="x", visible=False); ax[1, 0].set_title("(c) Recall by vessel width")
    mi = 1000 * w[2] / np.maximum(w[0], 1); ax[1, 1].bar(x, mi, width=0.62, color=BLUE)
    for i, v in enumerate(mi):
        ax[1, 1].text(i, v + mi.max() * 0.015, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(labels); ax[1, 1].set_xlabel("Local vessel width (pixels at 512 px)"); ax[1, 1].set_ylabel("Mean mutual information (×10⁻³)")
    ax[1, 1].grid(axis="x", visible=False); ax[1, 1].set_title("(d) Model uncertainty by vessel width")
    fig.savefig(Path(a.out) / "fig_keyframe_uncertainty.png"); plt.close(fig)


def video_calibration(a, plt):
    files = sorted((Path(a.analysis) / "video_bins").glob("*.npz")); acc = {}
    for f in files:
        z = np.load(f)
        for k in ("rel_single", "rel_stab", "rel_fused", "unc_temporal", "unc_epistemic", "unc_single"):
            acc[k] = acc.get(k, 0) + z[k]
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.2), gridspec_kw={"wspace": 0.36})
    reliability(ax[0], [("Single frame", acc["rel_single"], YELLOW), ("Stabilise, then fuse", acc["rel_stab"], ORANGE), ("Particle-filter fusion", acc["rel_fused"], BLUE)])
    ax[0].set_title(f"(a) Reliability, {len(files)} test videos")
    centres = (np.arange(acc["rel_single"].shape[1]) + 0.5) / acc["rel_single"].shape[1]; wd = 0.4 / acc["rel_single"].shape[1]
    ax[1].bar(centres - wd / 2, 1000 * ece_parts(acc["rel_single"]), width=wd, color=YELLOW, label="Single frame")
    ax[1].bar(centres + wd / 2, 1000 * ece_parts(acc["rel_fused"]), width=wd, color=BLUE, label="Particle-filter fusion")
    ax[1].set_xlabel("Predicted vessel probability"); ax[1].set_ylabel("Contribution to calibration error (×10⁻³)"); ax[1].set_xlim(0, 1); ax[1].grid(axis="x", visible=False)
    ax[1].legend(frameon=False, fontsize=8, loc="upper right"); ax[1].set_title("(b) Calibration error by bin")
    for key, name, color in (("unc_temporal", "Temporal variance (fused)", BLUE), ("unc_epistemic", "Epistemic variance (fused)", AQUA), ("unc_single", "Dropout variance (single frame)", YELLOW)):
        cov, risk = curve(acc[key]); ax[2].plot(100 * cov, 100 * risk, color=color, lw=2, label=name)
    ax[2].set_xlabel("Pixels retained, most certain first (%)"); ax[2].set_ylabel("Error rate among retained pixels (%)"); ax[2].set_xlim(0, 100); ax[2].set_ylim(0, None)
    ax[2].legend(frameon=False, fontsize=7.5, loc="upper center"); ax[2].set_title("(c) Error against retained pixels")
    fig.savefig(Path(a.out) / "fig_video_calibration.png"); plt.close(fig)
    tot = {k: float(ece_parts(acc[k]).sum()) for k in ("rel_single", "rel_stab", "rel_fused")}
    (Path(a.analysis) / "video_calibration.json").write_text(json.dumps({"videos": len(files), "pooled_ece_20_bins": tot,
        "low_bin_share_single": float(ece_parts(acc["rel_single"])[:2].sum() / tot["rel_single"]), "error_rate_all": {k: float(acc[k][1].sum() / acc[k][0].sum()) for k in ("unc_temporal", "unc_single")},
        "error_rate_at_80pct": {k: float(np.interp(0.8, *curve(acc[k]))) for k in ("unc_temporal", "unc_epistemic", "unc_single")}}, indent=1))


FIGS = {"cache_all": cache_all, "map_gallery": map_gallery, "svp_gallery": svp_gallery, "overview": overview, "architecture": architecture, "simulator": simulator, "synthetic": synthetic, "subgroups": subgroups, "registration_example": registration_example,
        "keyframe_examples": keyframe_examples, "keyframe_uncertainty": keyframe_uncertainty, "video_calibration": video_calibration}


def main():
    ap = argparse.ArgumentParser(description="Additional manuscript figures.")
    ap.add_argument("which", nargs="+", choices=list(FIGS)); ap.add_argument("--out", default="results/rvd/figures")
    ap.add_argument("--test", default="results/rvd/video_final"); ap.add_argument("--transfer", default="results/rvd/video_transfer")
    ap.add_argument("--synthetic", default="results/synthetic/per_clip.csv"); ap.add_argument("--ablation", default="results/ablation/ablation.json")
    ap.add_argument("--analysis", default="results/rvd/analysis"); ap.add_argument("--video", default="0130"); ap.add_argument("--pipeline-video", default="0123"); ap.add_argument("--root", default="data/rvd"); ap.add_argument("--weights", default="runs_rvd/finetune/model.pt"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--svp-threshold", type=float, default=1.718); ap.add_argument("--svp-fps", type=float); ap.add_argument("--map-videos", nargs=4); ap.add_argument("--svp-videos", nargs=6); ap.add_argument("--bgr", action="store_true")
    a = ap.parse_args(); plt = style(); Path(a.out).mkdir(parents=True, exist_ok=True)
    for k in a.which:
        FIGS[k](a, plt)


if __name__ == "__main__":
    main()
