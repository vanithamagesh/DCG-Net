"""Monte Carlo image-formation effects of a smartphone fundus camera, applied per frame."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class OpticsRanges:
    defocus: tuple = (0.0, 2.2)        # Gaussian blur sigma (px)
    exposure: tuple = (0.2, 0.7)       # fraction of the frame interval the shutter is open (motion blur length)
    vignette: tuple = (0.1, 0.6)       # radial falloff strength
    gain: tuple = (0.6, 1.3)
    gamma: tuple = (0.8, 1.25)
    cast: tuple = (0.88, 1.12)         # per-channel colour gain
    p_glare: float = 0.35
    glare: tuple = (40.0, 160.0)       # peak glare intensity (grey levels)
    noise: tuple = (1.0, 7.0)          # Gaussian noise SD (grey levels)
    jpeg: tuple = (35, 95)             # JPEG quality


def sample_clip_optics(rng, R=OpticsRanges()):
    """Parameters that stay fixed within a clip (camera and illumination); per-frame jitter is added later."""
    u = lambda r: rng.uniform(*r)
    return dict(defocus=u(R.defocus), exposure=u(R.exposure), vignette=u(R.vignette), gain=u(R.gain),
                gamma=u(R.gamma), cast=rng.uniform(*R.cast, 3), glare=rng.random() < R.p_glare,
                glare_amp=u(R.glare), glare_pos=rng.uniform(0.2, 0.8, 2), glare_r=rng.uniform(0.05, 0.2),
                noise=u(R.noise), jpeg=int(u(R.jpeg)))


def motion_blur_kernel(dx, dy, exposure):
    L = float(np.hypot(dx, dy) * exposure)
    if L < 1.0:
        return None
    n = int(np.ceil(L)) | 1
    k = np.zeros((n, n), np.float32); c = n // 2
    ang = np.arctan2(dy, dx)
    x0, y0 = c - L / 2 * np.cos(ang), c - L / 2 * np.sin(ang)
    x1, y1 = c + L / 2 * np.cos(ang), c + L / 2 * np.sin(ang)
    cv2.line(k, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), 1.0, 1, cv2.LINE_AA)
    return k / max(k.sum(), 1e-6)


def apply_optics(frame, p, rng, velocity=(0.0, 0.0), aperture=None):
    """frame uint8 HxWx3 -> degraded uint8 frame. p from sample_clip_optics; velocity = image motion (px/frame)."""
    H, W = frame.shape[:2]
    x = frame.astype(np.float32)
    sig = max(0.0, p["defocus"] + rng.normal(0, 0.3))
    if sig > 0.3:
        x = cv2.GaussianBlur(x, (0, 0), sig)
    k = motion_blur_kernel(velocity[0], velocity[1], p["exposure"])
    if k is not None:
        x = cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (0.5 * max(H, W)) ** 2
    x = x * (1 - p["vignette"] * r2)[..., None]
    gain = p["gain"] * (1 + rng.normal(0, 0.03))           # flicker of the illumination
    x = 255 * np.clip(x * gain * p["cast"] / 255, 0, 1) ** p["gamma"]
    if p["glare"]:
        gx, gy = p["glare_pos"] * [W, H] + rng.normal(0, 2, 2)
        x = x + p["glare_amp"] * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * (p["glare_r"] * W) ** 2))[..., None]
    x = x + rng.normal(0, p["noise"], x.shape).astype(np.float32)
    x = np.clip(x, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]])
    x = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
    if aperture is not None:
        x = x * aperture[..., None].astype(np.uint8)
    return np.ascontiguousarray(x)
