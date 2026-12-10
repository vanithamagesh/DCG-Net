import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dcgnet as D
from dcgnet.uq import brier_score, error_detection_auroc, expected_calibration_error, mc_dropout_predict
from dcgvideo.metrics import cldice
from dcgvideo.io import read_mask
from dcgvideo.rvd import RVD, CachedPatches, LazyPatches, build_cache


def rvd_protocol(cases, probs, rvd, thr):
    import cv2
    from PIL import Image
    kfs = {f"{k.video}_{k.frame}": k for k in rvd.keyframes("testing") + rvd.keyframes("validation") + rvd.keyframes("training")}
    tp = fp = fn = tn = 0
    for c in cases:
        k = kfs[c.id]; y = read_mask(k.mask); H, W = y.shape
        im = np.asarray(Image.open(k.image).convert("RGB")); fov = D.fov_from_image(im)
        p = cv2.resize(probs[c.id].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        b = (p >= thr) & fov
        tp += int((b & y).sum()); fp += int((b & ~y).sum()); fn += int((~b & y).sum()); tn += int((~b & ~y).sum())
    iou_v, iou_b = tp / (tp + fp + fn), tn / (tn + fn + fp)
    rec_v, rec_b = tp / (tp + fn), tn / (tn + fp)
    pre_v, pre_b = tp / (tp + fp), tn / (tn + fn)
    f_v, f_b = 2 * pre_v * rec_v / (pre_v + rec_v), 2 * pre_b * rec_b / (pre_b + rec_b)
    return {"mIoU": 100 * (iou_v + iou_b) / 2, "mAcc": 100 * (rec_v + rec_b) / 2, "mFscore": 100 * (f_v + f_b) / 2,
            "vessel_IoU": 100 * iou_v, "vessel_F1": 100 * f_v, "vessel_recall": 100 * rec_v, "vessel_precision": 100 * pre_v}


def load_cases(rvd, split, max_side, limit=None):
    kfs = rvd.keyframes(split)[:limit]
    t0 = time.time(); cases = [rvd.case(k, max_side) for k in kfs]
    print(f"{split}: {len(cases)} keyframes loaded in {time.time() - t0:.0f}s", flush=True)
    return cases


def finetune(a, rvd, device):
    va = load_cases(rvd, "validation", a.max_side, a.limit)
    cfg = dict(steps=a.steps, p_drop=a.p_drop, init=a.init, seed=a.seed, workers=a.workers, batch=a.batch,
               patch=a.patch, val_every=a.val_every, lr=a.lr, arch=a.arch, pretrained=not a.no_pretrained)
    if a.cache:
        kfs = rvd.keyframes("training")[: a.limit]
        prefix = build_cache(rvd, kfs, a.max_side, Path(a.cache) / f"training_{a.max_side}_{len(kfs)}", a.cache_procs)
        D.train(cfg, None, va, a.out, device, dataset=CachedPatches(prefix, a.steps * a.batch, a.patch, a.seed))
    elif a.lazy:
        kfs = rvd.keyframes("training")[: a.limit]
        data = LazyPatches(rvd, kfs, a.steps * a.batch, a.patch, a.seed, a.max_side)
        D.train(cfg, None, va, a.out, device, dataset=data)
    else:
        D.train(cfg, load_cases(rvd, "training", a.max_side, a.limit), va, a.out, device)


def predict_all(model, cases, device, mode, mc):
    out = {}
    for c in cases:
        if mode == "mc":
            r = mc_dropout_predict(model, c, T=mc, batch=min(mc, 4), device=device, seed=0)
            out[c.id] = (r["mean"], r["mi"], r["var"])
        else:
            out[c.id] = (D.predict(model, c, device, tta=(mode == "tta")), None, None)
    return out


def bootstrap_videos(cases, probs, thr, n=1000, seed=0):
    vids = sorted({c.id.split("_")[0] for c in cases}); rng = np.random.default_rng(seed)
    by = {v: [c for c in cases if c.id.startswith(v + "_")] for v in vids}
    f1s = []
    for _ in range(n):
        sel = [c for v in rng.choice(vids, len(vids)) for c in by[v]]
        tp = fp = fn = 0
        for c in sel:
            p = probs[c.id] >= thr; y = c.target > 0; v = c.fov > 0
            tp += int((p & y & v).sum()); fp += int((p & ~y & v).sum()); fn += int((~p & y & v).sum())
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return [float(np.quantile(f1s, 0.025)), float(np.quantile(f1s, 0.975))]


def score(name, pv, pt, va, te, rvd, a, ck_thr, t0):
    _, thr = D.best_threshold({k: v[0] for k, v in pv.items()}, va, 0.1, 0.9)
    probs = {k: v[0] for k, v in pt.items()}
    summ, rows = D.evaluate(probs, te, thr)
    fov = lambda c: c.fov > 0
    P = np.concatenate([probs[c.id][fov(c)] for c in te]).astype(np.float32); Y = np.concatenate([c.target[fov(c)] for c in te]) > 0
    r = {k: float(summ[k]) for k in ("sensitivity", "specificity", "accuracy", "auc", "pr_auc", "f1", "iou", "thin_recall")}
    r.update(threshold=thr, checkpoint_threshold=ck_thr, mode=a.mode, max_side=a.max_side, images=len(te),
             cldice=float(np.mean([cldice(probs[c.id] >= thr, c.target > 0, fov(c)) for c in te])),
             ece=expected_calibration_error(P, Y), brier=brier_score(P, Y),
             f1_95ci_video_bootstrap=bootstrap_videos(te, probs, thr), seconds=round(time.time() - t0, 1))
    if a.mode == "mc" and all(v[1] is not None for v in pt.values()):
        MI = np.concatenate([pt[c.id][1][fov(c)] for c in te]); VAR = np.concatenate([pt[c.id][2][fov(c)] for c in te])
        r["error_auroc_mutual_information"] = error_detection_auroc(MI, P, Y, thr)
        r["error_auroc_variance"] = error_detection_auroc(VAR, P, Y, thr)
    r["rvd_protocol_full_resolution"] = rvd_protocol(te, probs, rvd, thr)
    by_h = {}
    for c in te:
        by_h.setdefault(rvd.hospital.get(c.id.split("_")[0], "?"), []).append(c)
    r["f1_by_hospital"] = {h: float(D.evaluate(probs, cs, thr)[0]["f1"]) for h, cs in sorted(by_h.items())}
    print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    return r


def evaluate(a, rvd, device):
    te = load_cases(rvd, a.split, a.max_side, a.limit); va = load_cases(rvd, "validation", a.max_side, a.limit)
    results = {}; sum_v, sum_t = {}, {}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for w in a.weights:
        name = Path(w).stem if Path(w).name != "model.pt" else Path(w).parent.name
        model, ck_thr = D.load_checkpoint(w, device, p_drop=(a.p_drop if a.mode == "mc" else None))
        t0 = time.time()
        pv = predict_all(model, va, device, a.mode, a.mc); pt = predict_all(model, te, device, a.mode, a.mc)
        results[name] = score(name, pv, pt, va, te, rvd, a, ck_thr, t0)
        Path(a.out).write_text(json.dumps(results, indent=2))
        if a.ensemble:
            for acc, src in ((sum_v, pv), (sum_t, pt)):
                for k, v in src.items():
                    acc[k] = v[0].astype(np.float32) + acc.get(k, 0)
    if a.ensemble and len(a.weights) > 1:
        n = len(a.weights); t0 = time.time()
        pv = {k: (v / n, None, None) for k, v in sum_v.items()}; pt = {k: (v / n, None, None) for k, v in sum_t.items()}
        results[f"ensemble_of_{n}"] = score(f"ensemble_of_{n}", pv, pt, va, te, rvd, a, None, t0)
        Path(a.out).write_text(json.dumps(results, indent=2))


def main():
    ap = argparse.ArgumentParser(description="DCG-Net on the annotated RVD keyframes: fine-tuning and evaluation (official splits).")
    ap.add_argument("cmd", choices=["finetune", "eval"]); ap.add_argument("--root", default="data/rvd")
    ap.add_argument("--out", required=True); ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--init"); ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--p-drop", type=float, default=0.1); ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--arch", help="decoder:encoder of segmentation_models_pytorch, for example Unet:tu-convnext_small; default is the PulseVessel network")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--weights", nargs="*"); ap.add_argument("--split", default="testing")
    ap.add_argument("--mode", default="tta", choices=["tta", "plain", "mc"]); ap.add_argument("--mc", type=int, default=8)
    ap.add_argument("--limit", type=int); ap.add_argument("--lazy", action="store_true"); ap.add_argument("--cache"); ap.add_argument("--cache-procs", type=int, default=2); ap.add_argument("--ensemble", action="store_true"); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rvd = RVD(a.root)
    (finetune if a.cmd == "finetune" else evaluate)(a, rvd, device)


if __name__ == "__main__":
    main()
