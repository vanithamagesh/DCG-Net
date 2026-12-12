import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcgvideo import geometry as G
from dcgvideo.svp.classifier import FEATURES, analyse_draws

RERUN = ["0009", "0093", "0184", "0274", "0285", "0306", "0329", "0342"]
OUT = Path("results/rvd/medIA/A3")
WORK = Path("runs_rvd/A3_safeguard_series")
FPS = 25.0


def rows(path):
    return list({r["video"]: r for r in (json.loads(l) for l in open(path))}.values())


def draw_features(series, stride):
    z = np.load(series)
    d = analyse_draws(z["widths"], FPS / stride, n_perm=100, seed=0)
    return dict(zip(FEATURES, map(float, d["features"]))), float(d["freq"])


JOBS = []


def put(split, row, series):
    JOBS.append((split, row, str(series)))


def _features(job):
    split, row, series = job
    row["svp_features"], row["svp_freq_hz"] = draw_features(series, row["stride"])
    return split, row, series


def flush(procs=4):
    from multiprocessing import Pool
    with Pool(procs) as pool:
        done = pool.map(_features, JOBS, chunksize=4)
    for split, row, series in done:
        d = WORK / split; (d / "series").mkdir(parents=True, exist_ok=True)
        link = d / "series" / f"{row['video']}.npz"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(Path(series).resolve())
        with open(d / "results.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")


def assemble():
    import shutil
    if WORK.exists():
        shutil.rmtree(WORK)
    rerun = {r["video"]: r for r in rows(OUT / "train_safeguard_rerun" / "results.jsonl")}
    missing = [v for v in RERUN if v not in rerun]
    if missing:
        sys.exit(f"rerun incomplete: {missing}")
    stored = [r for r in rows("results/rvd/video_train/results.jsonl") if r["video"] not in RERUN]
    for r in stored:
        put("training", dict(r), f"results/rvd/video_train/series/{r['video']}.npz")
    for r in rerun.values():
        put("training", dict(r), OUT / "train_safeguard_rerun" / "series" / f"{r['video']}.npz")
    for split in ("validation", "testing"):
        for r in rows(f"results/rvd/medIA/raw/{split}.jsonl"):
            row = {"video": r["video"], "svp": r["svp"], "hospital": r["hospital"], "device": r["device"], "frames": r["frames"],
                   "fps": r["fps_file"], "stride": r["stride"], "fused_frames": r["fused_frames"], "median_cost": r["median_cost"],
                   "n_profiles": r["n_profiles"]}
            put(split, row, f"results/rvd/medIA/raw/series/{split}/{r['video']}.npz")
    flush()
    return {"training": len(stored) + len(rerun), "training_stored": len(stored), "training_rerun": len(rerun)}


def rerun_report():
    out = []
    old_err = {r["video"] for r in rows("results/rvd/video_train/errors.jsonl")}
    for r in rows(OUT / "train_safeguard_rerun" / "results.jsonl"):
        v = r["video"]; new = np.load(OUT / "train_safeguard_rerun" / "series" / f"{v}.npz")["theta"]
        row = {"video": v, "svp": r["svp"], "frames": r["frames"], "rejected_steps": r.get("icp_rejected"), "fused_frames": r["fused_frames"],
               "max_abs_rotation_new": float(np.nanmax(np.abs(new[:, 2]))), "max_abs_log_scale_new": float(np.nanmax(np.abs(new[:, 3]))),
               "committed_run_failed": v in old_err}
        p = Path(f"results/rvd/video_train/series/{v}.npz")
        if p.exists():
            old = np.load(p)["theta"]; ref = r["ref_index"] if "ref_index" in r else int(np.nanargmin(np.abs(old).sum(1)))
            row["max_abs_rotation_committed"] = float(np.nanmax(np.abs(old[:, 2]))); row["max_abs_log_scale_committed"] = float(np.nanmax(np.abs(old[:, 3])))
            same = np.array([np.array_equal(np.nan_to_num(a, nan=-9e9), np.nan_to_num(b, nan=-9e9)) for a, b in zip(old, new)])
            row["frames_identical_to_committed"] = int(same.sum())
            hw = (384, 384); c = (192, 192)
            e = [G.corner_error(G.similarity(a, c), G.similarity(b, c), hw) for a, b in zip(old, new) if np.isfinite(a).all() and np.isfinite(b).all()]
            row["max_corner_difference_px"] = float(max(e)) if e else None
        out.append(row)
    return out


def training_check():
    import rvd_svp_profiles as P
    P.FPS = FPS
    tr = P.load(WORK / "training")
    return {"all_frames": P.auroc_table(tr, 0), "at_least_24_frames": P.auroc_table(tr, 24)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-assemble", action="store_true"); a = ap.parse_args()
    t0 = time.time(); S = {"fps": FPS, "draw_features": "recomputed at 25 fps from the saved width draws for every split", "timing_seconds": {}}
    if not a.skip_assemble:
        S["counts"] = assemble(); S["timing_seconds"]["assemble_and_draw_features"] = round(time.time() - t0, 1)
    rr = rerun_report(); S["training_rerun"] = {"videos": rr, "rejected_steps_total": int(sum(r["rejected_steps"] or 0 for r in rr))}
    py = sys.executable; W = str(WORK)
    t1 = time.time()
    subprocess.run([py, "scripts/rvd_svp_profiles.py", "--val", f"{W}/validation", "--test", f"{W}/testing", "--min-frames", "0", "--exclude", "profile_peak_fap",
                    "--fps", "25", "--out", str(OUT / "safeguard_six_summaries_fps_25.json")], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([py, "scripts/rvd_svp_profiles.py", "--val", f"{W}/validation", "--test", f"{W}/testing", "--min-frames", "0",
                    "--fps", "25", "--out", str(OUT / "safeguard_adjusted_fps_25.json")], check=True, stdout=subprocess.DEVNULL)
    S["timing_seconds"]["training_free_scores"] = round(time.time() - t1, 1)
    t1 = time.time(); learned = OUT / "safeguard_learned_fps_25.json"
    if learned.exists():
        learned.unlink()
    for cmd in ("develop", "test"):
        subprocess.run([py, "scripts/rvd_svp_learn.py", cmd, "--fps", "25", "--train", f"{W}/training", "--val", f"{W}/validation", "--test", f"{W}/testing",
                        "--out", str(learned)], check=True, stdout=subprocess.DEVNULL)
    S["timing_seconds"]["learned_classifier"] = round(time.time() - t1, 1)
    t1 = time.time(); check = training_check(); (OUT / "safeguard_training_check_fps_25.json").write_text(json.dumps(check, indent=2))
    S["timing_seconds"]["training_check"] = round(time.time() - t1, 1)
    six = json.load(open(OUT / "safeguard_six_summaries_fps_25.json")); adj = json.load(open(OUT / "safeguard_adjusted_fps_25.json")); L = json.load(open(learned))
    S["six_summaries"] = {"selected": six["selected_on_validation"], "validation_auroc": six["validation"][six["selected_on_validation"]]["auroc"],
                          "test": six["test_selected"], "operating_point": six["operating_point"]}
    S["adjusted"] = {"selected": adj["selected_on_validation"], "validation_auroc": adj["validation"][adj["selected_on_validation"]]["auroc"],
                     "test": adj["test_selected"], "operating_point": adj["operating_point"]}
    S["learned"] = {"training_videos": L["training_videos"], "present": L["present"], "cv": L["cv"], "selected": L["selected"], "threshold": L["threshold"],
                    "validation": L["validation"], "test": {k: v for k, v in L["test"].items() if k != "scores"}}
    S["training_check"] = {k: {kk: vv["auroc"] for kk, vv in v.items() if isinstance(vv, dict)} for k, v in check.items()}
    S["timing_seconds"]["total"] = round(time.time() - t0, 1)
    (OUT / "safeguard_summary.json").write_text(json.dumps(S, indent=2))
    with open(OUT / "safeguard_training_rerun.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); [w.writerow(r) for r in rr]
    per = {r["video"]: r for r in adj["per_video_test"]}
    with open(OUT / "safeguard_per_video_test.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "svp", "frames", "max_peak", "adjusted", "learned"])
        for v, r in sorted(per.items()):
            w.writerow([v, r["svp"], r["frames"], r["profile_peak_max"], r["profile_peak_fap"], L["test"]["scores"].get(v)])
    print(json.dumps({k: S[k] for k in ("six_summaries", "adjusted", "learned", "training_check", "training_rerun")}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
