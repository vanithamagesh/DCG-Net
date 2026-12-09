"""Spontaneous venous pulsation (SVP) model: a heartbeat-locked change of vein radius near the optic disc.

The vein is represented by a signed distance field (negative inside); changing its radius by delta pixels is
a threshold shift of that field, so the new mask is exact and changes smoothly with delta. The image is
updated with a local vessel-contrast model so that image and label stay consistent.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def pulse_trace(T, fps, rng, present=True, hr=(0.9, 1.7), amp=(0.4, 1.6)):
    """Change of vein radius (px) per frame. Collapse-type waveform: the vein narrows once per heartbeat."""
    if not present:
        return np.zeros(T), 0.0, 0.0
    f = rng.uniform(*hr); a = rng.uniform(*amp); ph = rng.uniform(0, 2 * np.pi)
    t = np.arange(T) / fps
    f_t = f * (1 + 0.03 * np.sin(2 * np.pi * 0.2 * t + rng.uniform(0, 6.3)))     # small heart-rate variability
    phase = 2 * np.pi * np.cumsum(f_t) / fps + ph
    wave = (0.5 - 0.5 * np.cos(phase)) ** 1.5
    return -a * wave, f, a


class Pulsator:
    """Precomputes the signed distance field of the veins in a region around the disc of one source image."""

    def __init__(self, image, mask, vein, disc, outer=1.6, inner=1.1):
        cx, cy, r = disc
        H, W = mask.shape; R = int(np.ceil(outer * r)) + 4
        self.y0, self.y1 = max(0, int(cy) - R), min(H, int(cy) + R)
        self.x0, self.x1 = max(0, int(cx) - R), min(W, int(cx) + R)
        sl = (slice(self.y0, self.y1), slice(self.x0, self.x1))
        v = vein[sl].astype(bool); m = mask[sl].astype(bool)
        self.sdf = ndi.distance_transform_edt(~v) - ndi.distance_transform_edt(v)
        yy, xx = np.mgrid[self.y0:self.y1, self.x0:self.x1]
        d = np.hypot(xx - cx, yy - cy) / r
        self.w = np.clip((outer - d) / (outer - inner), 0, 1)              # 1 on the disc, 0 outside `outer`
        self.artery = m & ~v
        img = image[sl].astype(np.float32)
        bg = cv2.medianBlur(image[sl], 21).astype(np.float32) + 1
        sel = v & (self.w > 0)
        ratio = (img[sel] / bg[sel]).mean(0) if sel.any() else np.array([0.8, 0.6, 0.7])
        self.contrast = np.clip(1 - ratio, 0.05, 0.8).astype(np.float32)   # per-channel darkening of a vein
        self.soft0 = self._soft(0.0)
        self.sl = sl

    def _soft(self, delta):
        return np.clip((delta * self.w - self.sdf) / 2 + 0.5, 0, 1).astype(np.float32)

    def apply(self, image, mask, delta):
        """Returns copies of (image, mask) with the vein radius near the disc changed by delta px."""
        if delta == 0:
            return image, mask
        soft = self._soft(delta)
        img = image.copy(); msk = mask.copy()
        sub = img[self.sl].astype(np.float32)
        sub *= (1 - self.contrast * (soft - self.soft0)[..., None])
        img[self.sl] = np.clip(sub, 0, 255).astype(np.uint8)
        msk[self.sl] = self.artery | (soft > 0.5)
        return img, msk


def veins_from_width(mask, quantile=0.5):
    """Fallback vein mask when only a binary vessel mask exists: the vessels thicker than the given quantile of
    centreline radius (retinal veins are wider than the paired arteries)."""
    from skimage.morphology import skeletonize
    m = mask.astype(bool); rad = ndi.distance_transform_edt(m); sk = skeletonize(m)
    if not sk.any():
        return np.zeros_like(m)
    thr = np.quantile(rad[sk], quantile)
    _, idx = ndi.distance_transform_edt(~sk, return_indices=True)
    return m & (rad[tuple(idx)] > thr)
