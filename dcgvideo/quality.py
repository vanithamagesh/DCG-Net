"""Per-frame quality: sharpness, glare and visible field. Used to weight frames in fusion and to skip bad ones."""
from __future__ import annotations

import cv2
import numpy as np


def frame_quality(frame, valid=None):
    """Returns dict(sharpness, glare, field, score in [0, 1])."""
    g = frame[..., 1].astype(np.float32)
    if valid is None:
        valid = frame.max(-1) > 15
    if valid.sum() < 100:
        return {"sharpness": 0.0, "glare": 1.0, "field": 0.0, "score": 0.0}
    lap = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.0), cv2.CV_32F)
    sharp = float(lap[valid].var() / (g[valid].mean() + 1.0))
    glare = float((frame.min(-1)[valid] > 235).mean())
    field = float(valid.mean())
    score = (1 - np.exp(-sharp / 0.05)) * (1 - min(1.0, 4 * glare)) * min(1.0, field / 0.3)
    return {"sharpness": sharp, "glare": glare, "field": field, "score": float(score)}


def relative_scores(scores, floor=0.05):
    """Normalise raw scores within a video so the best frames get weight ~1; frames below `floor` get 0."""
    s = np.asarray(scores, np.float64)
    if s.max() <= 0:
        return np.zeros_like(s)
    r = s / np.percentile(s, 90).clip(1e-9)
    r = np.clip(r, 0, 1)
    r[r < floor] = 0
    return r
