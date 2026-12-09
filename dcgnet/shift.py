"""Monte Carlo simulation of acquisition shift for fundus images.

Each degradation has a severity in {1, ..., 5}; its parameters are drawn at random (seeded) around the
level of that severity, so repeated draws give a distribution of shifted copies of the same image.
Labels and FOV masks are unchanged; only the image is degraded and its input channels recomputed.
"""
from __future__ import annotations

import cv2
import numpy as np

from .data import Case

KINDS = ("blur", "noise", "illumination", "haze", "jpeg", "contrast")


def degrade(image, kind, severity, rng):
    """image: H x W x 3 uint8 RGB; returns a degraded uint8 copy."""
    s = int(severity); assert 1 <= s <= 5, severity
    im = image.astype(np.float32)
    jit = lambda v: v * rng.uniform(0.8, 1.2)
    if kind == "blur":                       # defocus / motion-free Gaussian blur
        sigma = jit([0.6, 1.0, 1.5, 2.2, 3.0][s - 1]) * max(image.shape[:2]) / 584
        im = cv2.GaussianBlur(im, (0, 0), sigma)
    elif kind == "noise":                    # sensor noise
        im = im + rng.normal(0, jit([4, 8, 12, 18, 25][s - 1]), im.shape)
    elif kind == "illumination":             # uneven illumination: smooth random gain field
        H, W = image.shape[:2]; yy, xx = np.mgrid[0:H, 0:W] / max(H, W)
        cy, cx = rng.uniform(0.2, 0.8, 2); a = jit([0.15, 0.3, 0.45, 0.6, 0.75][s - 1])
        g = 1 - a * np.clip(((yy - cy) ** 2 + (xx - cx) ** 2) / 0.5, 0, 1)
        im = im * g[..., None]
    elif kind == "haze":                     # media opacity (cataract-like): blend with a blurred bright veil
        a = jit([0.1, 0.2, 0.3, 0.4, 0.5][s - 1])
        veil = cv2.GaussianBlur(im, (0, 0), max(image.shape[:2]) / 20) * 0.5 + 0.5 * 220
        im = (1 - a) * im + a * veil
    elif kind == "jpeg":                     # compression
        q = int(round(jit([60, 40, 25, 15, 8][s - 1])))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, max(q, 2)])
        im = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32)
    elif kind == "contrast":                 # under-exposure with reduced contrast
        c = 1 - jit([0.15, 0.3, 0.45, 0.55, 0.65][s - 1]); im = (im - im.mean()) * c + im.mean() * c
    else:
        raise ValueError(kind)
    return np.clip(im, 0, 255).astype(np.uint8)


def shifted_case(case, kind, severity, seed=0):
    """A new Case with a degraded image and the original target and FOV."""
    rng = np.random.default_rng(seed)
    return Case(f"{case.id}~{kind}{severity}", degrade(case.image, kind, severity, rng), case.target > 0, case.fov > 0)
