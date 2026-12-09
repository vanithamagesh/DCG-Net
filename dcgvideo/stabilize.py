from __future__ import annotations

import cv2
import numpy as np
import torch

from dcgnet.data import fov_from_image

from . import geometry as G
from .smc.fusion import Fusion

MOTIONS = {"translation": cv2.MOTION_TRANSLATION, "euclidean": cv2.MOTION_EUCLIDEAN, "affine": cv2.MOTION_AFFINE}


def _prep(frame):
    g = cv2.createCLAHE(2.0, (8, 8)).apply(frame[..., 1])
    return cv2.GaussianBlur(g, (0, 0), 1.5).astype(np.float32) / 255.0


def ecc_stabilize(frames, ref_idx=0, valid=None, motion="euclidean", scale=0.5, iters=100, eps=1e-5):
    ref = _prep(frames[ref_idx]); T = len(frames)
    mask = (fov_from_image(frames[ref_idx]) if valid is None else valid[ref_idx]).astype(np.uint8)
    small = lambda a, interp=cv2.INTER_AREA: cv2.resize(a, None, fx=scale, fy=scale, interpolation=interp)
    ref_s, mask_s = small(ref), small(mask, cv2.INTER_NEAREST)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
    S = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1.0]]); Si = np.linalg.inv(S)
    A = np.full((T, 2, 3), np.nan); A[ref_idx] = [[1, 0, 0], [0, 1, 0]]
    ok = np.zeros(T, bool); ok[ref_idx] = True
    for order in (range(ref_idx + 1, T), range(ref_idx - 1, -1, -1)):
        W = np.eye(2, 3, dtype=np.float32)
        for t in order:
            img = _prep(frames[t])
            Ws = (S @ G.to3(W) @ Si)[:2].astype(np.float32)
            try:
                _, Ws = cv2.findTransformECC(ref_s, small(img), Ws, MOTIONS[motion], crit, mask_s, 5)
                W = (Si @ G.to3(Ws) @ S)[:2].astype(np.float32)
                _, W = cv2.findTransformECC(ref, img, W, MOTIONS[motion], (crit[0], 30, eps), mask, 5)
                ok[t] = True
            except cv2.error:
                pass
            A[t] = G.invert(W.astype(np.float64))
    return A, ok


def fuse_with_transforms(probs, vars_, valid, A, quality=None, ref_idx=0, anchor_weight=5.0, pooling="linear"):
    H, W = probs[0].shape
    fus = Fusion((H, W), pooling=pooling)
    for t in range(len(probs)):
        if not np.isfinite(A[t]).all():
            continue
        q = 1.0 if quality is None else float(quality[t])
        if q <= 0:
            continue
        if t == ref_idx:
            q *= anchor_weight
        fus.add(probs[t], vars_[t], valid[t], torch.tensor(A[t][None], dtype=torch.float64), quality=q)
    return fus.result()
