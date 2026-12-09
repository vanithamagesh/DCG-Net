"""Optic-disc localisation baseline: the brightest large blob of the smoothed red + green channels.

Simple and dependency-free; replace with a trained detector for real data if it fails on a clip
(`locate_disc` accepts a manual override through VideoSMC(disc=...)).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def locate_disc(image, fov=None, rel_sigma=1 / 40):
    """Returns (cx, cy, r) in pixels."""
    H, W = image.shape[:2]
    lum = 0.5 * image[..., 0].astype(np.float32) + image[..., 1].astype(np.float32)
    if fov is None:
        fov = image.max(-1) > 15
    fov = ndi.binary_erosion(fov, iterations=max(1, int(0.02 * max(H, W))))
    sm = cv2.GaussianBlur(lum, (0, 0), max(H, W) * rel_sigma)
    sm = np.where(fov, sm, sm[fov].min() if fov.any() else 0)
    cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
    # radius: area of the connected bright region around the peak (above the midpoint to the FOV median)
    thr = 0.5 * (sm[cy, cx] + np.median(sm[fov])) if fov.any() else 0.5 * sm[cy, cx]
    lab, _ = ndi.label(sm > thr)
    area = (lab == lab[cy, cx]).sum()
    r = float(np.clip(np.sqrt(area / np.pi), 0.03 * max(H, W), 0.35 * max(H, W)))
    return float(cx), float(cy), r
