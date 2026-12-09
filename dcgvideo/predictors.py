"""Per-frame probability predictors for VideoSMC.

make_dcgnet_predictor   DCG-Net with MC dropout (or MC test-time augmentation when the model has no dropout)
make_oracle_predictor   noisy, blurred ground truth: for testing registration and fusion without a trained model
"""
from __future__ import annotations

import cv2
import numpy as np

from dcgnet.data import features


def make_dcgnet_predictor(model, T=10, device="cpu", keep=8, method="dropout", seed=0):
    from dcgnet.uq import mc_dropout_predict, mc_tta_predict
    counter = {"n": 0}

    def predict(frame):
        counter["n"] += 1
        x = features(frame)
        if method == "dropout":
            return mc_dropout_predict(model, x, T=T, device=device, keep=keep, seed=seed + counter["n"])
        return mc_tta_predict(model, x, T=T, device=device, keep=keep, seed=seed + counter["n"])
    return predict


def make_oracle_predictor(masks_by_frame, noise=0.15, blur=1.0, miss_rate=0.1, K=8, seed=0):
    """masks_by_frame: list of T boolean masks aligned with the frames passed to VideoSMC (called in any order).
    Each call returns a corrupted probability map plus K 'MC samples' with independent corruption."""
    rng = np.random.default_rng(seed)
    lookup = {}

    def corrupt(m):
        p = cv2.GaussianBlur(m.astype(np.float32), (0, 0), blur) if blur else m.astype(np.float32)
        drop = cv2.GaussianBlur((rng.random(m.shape) < miss_rate).astype(np.float32), (0, 0), 3) > 0.15
        p = np.where(drop, p * 0.3, p)
        return np.clip(p + rng.normal(0, noise, m.shape), 0, 1).astype(np.float32)

    def predict(frame):
        key = frame.__array_interface__["data"][0]
        t = lookup.get(key)
        if t is None:
            raise KeyError("oracle predictor: frame not registered; build it with register(frames)")
        s = np.stack([corrupt(masks_by_frame[t]) for _ in range(K)])
        return {"mean": s.mean(0), "var": s.var(0), "samples": s}

    def register(frames):
        for t, f in enumerate(frames):
            lookup[f.__array_interface__["data"][0]] = t
    predict.register = register
    return predict
