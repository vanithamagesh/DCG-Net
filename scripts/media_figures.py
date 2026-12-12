import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rvd_figures as F
from rvd_figures import AQUA, BLUE, INK, INK2, ORANGE, YELLOW, strip, style

PURPLE, GREY = "#7b61c9", "#8a8580"
RAW = Path("results/rvd/medIA/raw")


def adapter(dst):
    dst = Path(dst); (dst / "series").mkdir(parents=True, exist_ok=True); out = []
    for r in map(json.loads, open(RAW / "testing.jsonl")):
        t = r["transfer"]["legacy_region"]
        out.append({"video": r["video"], "svp": r["svp"], "hospital": r["hospital"], "device": r["device"], "frames": r["frames"], "fps": 25.0, "stride": r["stride"],
                    "fused_frames": r["fused_frames"], "single": r["segmentation"]["single"], "fused": r["segmentation"]["fused"], "stabilized": r["segmentation"]["stabilized"],
                    "transfer": {"smc": t["pf"], "ecc": t["ecc"], "none": t["none"], "single": t["single"]}})
        link = dst / "series" / f"{r['video']}.npz"
        if not link.exists():
            link.symlink_to((RAW / "series" / "testing" / f"{r['video']}.npz").resolve())
    (dst / "results.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    return dst


def registration(out, plt):
    rows = [json.loads(l) for l in open(RAW / "testing.jsonl")]
    g = lambda k: np.array([r["transfer"]["common_region"][k]["ap"] for r in rows])
    fig, ax = plt.subplots(1, 3, figsize=(12.4, 3.4), gridspec_kw={"wspace": 0.34, "width_ratios": [1.6, 1, 1]})
    strip(ax[0], [("No registration", g("none")), ("ECC", g("ecc")), ("Vessel ICP", g("icp")), ("SIFT", g("sift")), ("Particle filter", g("pf")), ("Keyframe itself", g("single"))],
          [AQUA, ORANGE, GREY, PURPLE, BLUE, YELLOW])
    ax[0].set_xlim(0, 1); ax[0].set_xlabel("Average precision of the transferred vessel map"); ax[0].set_title(f"(a) Label transfer, {len(rows)} test videos")
    for j, (k, name, color) in enumerate((("sift", "SIFT", PURPLE), ("ecc", "ECC", ORANGE))):
        x, y = g(k), g("pf"); a = ax[j + 1]
        a.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (4, 3))); a.scatter(x, y, s=12, color=color, alpha=0.7, linewidths=0)
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal"); a.set_xlabel(name); a.set_ylabel("Particle filter")
        a.set_title(f"({'bc'[j]}) Particle filter better in {int((y > x).sum())} of {len(x)}")
    fig.savefig(Path(out) / "fig_registration.png"); plt.close(fig)


def semisynth(out, plt):
    names = [("none", "No registration", AQUA), ("ecc", "ECC", ORANGE), ("icp", "Vessel ICP", GREY), ("sift", "SIFT", PURPLE), ("pf", "Particle filter", BLUE)]
    fig, ax = plt.subplots(1, 3, figsize=(12.4, 3.5), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1, 0.9]})
    S = json.load(open("results/rvd/medIA/B4_semisynthetic_registration.json"))
    for j, regime in enumerate(("standard", "strong")):
        rows = [json.loads(l) for l in open(f"results/rvd/medIA/B4_raw/{regime}.jsonl")]
        for k, name, color in names:
            e = np.concatenate([np.load(f"results/rvd/medIA/B4_raw/series/{regime}_{r['video']}.npz")[f"err_{k}"] for r in rows])
            e = np.where(np.isfinite(e), e, np.inf); x = np.sort(e); y = np.arange(1, len(x) + 1) / len(x)
            ax[j].plot(np.clip(x, 0.05, 400), y, color=color, lw=2, label=name)
        ax[j].axvline(2, color=INK2, lw=0.8, ls=(0, (4, 3))); ax[j].set_xscale("log"); ax[j].set_xlim(0.05, 400); ax[j].set_ylim(0, 1)
        ax[j].set_xlabel("Corner error (pixels)"); ax[j].set_ylabel("Fraction of frames" if j == 0 else "")
        ax[j].set_title(f"({'ab'[j]}) {regime.capitalize()} motion, {len(rows)} clips")
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    yy = np.arange(len(names)); w = 0.38
    for j, (regime, alpha) in enumerate((("standard", 1.0), ("strong", 0.55))):
        v = [S[regime]["ap"][k] for k, _, _ in names]
        ax[2].barh(yy + (j - 0.5) * w, v, height=w, color=[c for _, _, c in names], alpha=alpha, label=regime)
        for i, x in enumerate(v):
            ax[2].text(x + 0.01, i + (j - 0.5) * w, f"{x:.3f}", va="center", fontsize=7.5, color=INK)
    ax[2].axvline(S["standard"]["ap"]["single"], color=YELLOW, lw=1.6); ax[2].text(S["standard"]["ap"]["single"], -0.75, "keyframe", ha="center", fontsize=7.5, color=INK)
    ax[2].set_yticks(yy); ax[2].set_yticklabels([n for _, n, _ in names]); ax[2].set_xlim(0, 0.8); ax[2].set_ylim(len(names) - 0.4, -1.0); ax[2].grid(axis="y", visible=False)
    ax[2].set_xlabel("Average precision of the fused map"); ax[2].set_title("(c) Fused map; light bars: strong motion")
    fig.savefig(Path(out) / "fig_semisynthetic.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/rvd/figures_medIA"); a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True); plt = style()
    d = adapter("runs_rvd/medIA_fig_test")
    registration(a.out, plt); semisynth(a.out, plt)
    ns = argparse.Namespace(out=a.out, test=str(d), transfer=str(d), present="0123", absent="0003")
    F.fig_fusion(ns, plt); F.fig_svp(ns, plt)
    import paper_figures as PF
    PF.subgroups(ns, plt)
    print("ok")


if __name__ == "__main__":
    main()
