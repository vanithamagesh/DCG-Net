"""Training for video: still-image patches + Monte Carlo synthetic clips with a temporal-consistency term.

Stage S1 (pretrain): each step combines
  * a batch of still-image patches (dcgnet.data.Patches) with the DCG-Net loss, and
  * a batch of synthetic clips (SyntheticVideoDataset) with the DCG-Net loss on every frame plus
    lambda_tc * L_tc, where L_tc is the mean absolute difference between the probability of frame t and the
    probability of frame t-1 warped onto frame t with the simulator's exact transform (valid pixels only).
Stage S2 (fine-tune on annotated video frames) reuses dcgnet.engine.train with cfg["init"] (see scripts/train_video.py).
Checkpoints use the DCG-Net format (model, cfg, threshold), so dcgnet.load_checkpoint reads them.
"""
from __future__ import annotations

import copy
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dcgnet.data import Patches
from dcgnet.engine import best_threshold, predict
from dcgnet.losses import dcgnet_loss
from dcgnet.model import DCGNet, count_parameters

from . import geometry as G

S1_CFG = dict(width=32, p_drop=0.1, patch=384, batch=4, clip_batch=2, clip_T=3, clip_size=320, steps=8000, lr=1e-3,
              lambda_tc=0.5, val_every=1000, workers=2, seed=1, init=None)


def temporal_consistency_loss(prob, A, valid):
    """prob: B x T x 1 x H x W probabilities; A: B x T x 2 x 3 (source -> frame); valid: B x T x 1 x H x W.
    Warps frame t-1 onto frame t with the known motion and returns the masked mean |p_t - warp(p_{t-1})|."""
    B, T, _, H, W = prob.shape
    if T < 2:
        return prob.new_zeros(())
    losses = []
    for t in range(1, T):
        # output (frame t) -> input (frame t-1):  A_{t-1} . A_t^{-1}
        M = torch.stack([torch.tensor(G.compose(A[b, t - 1].detach().cpu().double().numpy(),
                                                G.invert(A[b, t].detach().cpu().double().numpy())), dtype=prob.dtype)
                         for b in range(B)]).to(prob.device)
        x = torch.cat([prob[:, t - 1], valid[:, t - 1]], 1)
        w = G.warp_t(x, M, (H, W))
        m = (w[:, 1:2] > 0.999).float() * valid[:, t]
        losses.append((m * (prob[:, t] - w[:, :1]).abs()).sum() / m.sum().clamp_min(1.0))
    return torch.stack(losses).mean()


def _collate(items):
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}


def pretrain(cfg, still_cases, clip_dataset, val_cases, out_dir, device, log=print):
    """Stage S1. Returns (EMA model, validation-selected threshold); writes model.pt and history.json."""
    cfg = dict(S1_CFG, **cfg); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"]); random.seed(cfg["seed"])
    model = DCGNet(cfg["width"], p_drop=cfg["p_drop"])
    if cfg["init"]:
        model.load_state_dict(torch.load(cfg["init"], map_location="cpu", weights_only=False)["model"])
    model = model.to(device); ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["steps"], pct_start=0.05,
                                              div_factor=10, final_div_factor=50)
    cuda = str(device).startswith("cuda")
    still = iter(DataLoader(Patches(still_cases, cfg["steps"] * cfg["batch"], cfg["patch"], cfg["seed"]),
                            batch_size=cfg["batch"], num_workers=cfg["workers"], drop_last=True)) if still_cases else None
    clips = DataLoader(clip_dataset, batch_size=cfg["clip_batch"], shuffle=True, num_workers=cfg["workers"],
                       drop_last=True, collate_fn=_collate)
    clips = itertools.cycle(clips) if len(clips) else None
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    hist = {"loss": [], "tc": [], "parameters": count_parameters(model), "config": cfg}; best = {"f1": -1.0}; t0 = time.time()
    for step in range(1, cfg["steps"] + 1):
        model.train(); opt.zero_grad(set_to_none=True); loss = 0.0; tc = torch.zeros(())
        if still is not None:
            x, y, v, thin, thick, sk = [a.to(device) for a in next(still)]
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                out = model(x)
            loss = loss + dcgnet_loss({k: o.float() for k, o in out.items()}, y, v, sk, step / cfg["steps"])
        if clips is not None:
            b = next(clips); B, T = b["x"].shape[:2]
            flat = lambda a: a.reshape(B * T, *a.shape[2:]).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                out = model(flat(b["x"]))
            out = {k: o.float() for k, o in out.items()}
            loss = loss + dcgnet_loss(out, flat(b["y"]), flat(b["valid"]), flat(b["skeleton"]), step / cfg["steps"])
            prob = torch.sigmoid(out["logits"]).reshape(B, T, 1, *out["logits"].shape[-2:])
            tc = temporal_consistency_loss(prob, b["A"], b["valid"].to(device))
            loss = loss + cfg["lambda_tc"] * tc
        scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        scaler.step(opt); scaler.update(); sch.step()
        with torch.no_grad():
            dec = min(0.999, (1 + step) / (10 + step))
            for e, p in zip(ema.parameters(), model.parameters()): e.lerp_(p, 1 - dec)
            for e, p in zip(ema.buffers(), model.buffers()):
                if e.dtype.is_floating_point: e.lerp_(p, 1 - dec)
                else: e.copy_(p)
        hist["loss"].append(float(loss.detach())); hist["tc"].append(float(tc.detach()))
        if step == 1 or step % 100 == 0:
            log(json.dumps({"step": step, "of": cfg["steps"], "loss": round(float(np.mean(hist["loss"][-100:])), 4),
                            "tc": round(float(np.mean(hist["tc"][-100:])), 4), "minutes": round((time.time() - t0) / 60, 1)}))
        if val_cases and (step % cfg["val_every"] == 0 or step == cfg["steps"]):
            probs = {c.id: predict(ema, c, device, tta=False) for c in val_cases}
            f1, thr = best_threshold(probs, val_cases); log(f"validation step {step}: F1 {100 * f1:.2f} at threshold {thr:.2f}")
            hist.setdefault("validation", []).append({"step": step, "f1": f1, "threshold": thr})
            if f1 > best["f1"]:
                best = {"f1": f1, "threshold": thr, "step": step, "state": copy.deepcopy(ema.state_dict())}
    if "state" in best:
        ema.load_state_dict(best.pop("state"))
    else:
        best = {"f1": float("nan"), "threshold": 0.5, "step": cfg["steps"]}
    hist["selected"] = best
    torch.save({"model": ema.state_dict(), "cfg": cfg, "threshold": best["threshold"]}, out_dir / "model.pt")
    (out_dir / "history.json").write_text(json.dumps(hist))
    return ema, best["threshold"]
