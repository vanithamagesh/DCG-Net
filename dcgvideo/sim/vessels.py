"""Procedural fundus images with exact vessel, vein and FOV masks.

Used to test the video pipeline without any downloaded data and as an optional extra source of synthetic
training clips. The images are schematic (branching trees from the optic disc on an orange background with
texture), not photo-realistic.
"""
from __future__ import annotations

import cv2
import numpy as np


def _grow(segs, rng, x, y, angle, width, depth, fov_c, fov_r, vein):
    """Recursively grow one vessel: a random-walk polyline that thins and branches."""
    pts = [(x, y)]
    step = 6.0
    while width >= 0.7 and depth < 7:
        angle += rng.normal(0, 0.12)
        x += step * np.cos(angle); y += step * np.sin(angle)
        if np.hypot(x - fov_c[0], y - fov_c[1]) > fov_r * 0.98:
            break
        pts.append((x, y))
        width *= 0.993
        if len(pts) > 6 and rng.random() < 0.06:
            side = rng.choice([-1, 1])
            _grow(segs, rng, x, y, angle + side * rng.uniform(0.4, 1.0), width * rng.uniform(0.6, 0.8), depth + 1,
                  fov_c, fov_r, vein)
            width *= 0.9
            angle -= side * 0.15
    if len(pts) > 1:
        segs.append((np.array(pts), width, vein))


def procedural_fundus(size=512, seed=0):
    """Returns dict(image uint8 HxWx3, mask bool, vein bool, fov bool, disc=(cx, cy, r))."""
    rng = np.random.default_rng(seed)
    S = size; ss = 2                                          # supersampling factor for anti-aliased masks
    fov_c = (S / 2, S / 2); fov_r = 0.47 * S
    disc_r = S * rng.uniform(0.05, 0.065)
    side = rng.choice([-1, 1])
    disc = (S / 2 + side * S * rng.uniform(0.17, 0.24), S / 2 + S * rng.normal(0, 0.02), disc_r)
    segs = []
    # four arcades (upper/lower temporal, upper/lower nasal), each with a vein and an artery
    temporal = np.pi if side > 0 else 0.0
    for base in (temporal - 0.9, temporal + 0.9, temporal + np.pi - 0.6, temporal + np.pi + 0.6):
        for vein in (True, False):
            a = base + rng.normal(0, 0.12) + (0.12 if vein else -0.12)
            w0 = S / 512 * (rng.uniform(4.2, 5.2) if vein else rng.uniform(3.2, 4.0))
            if abs(np.cos(base - temporal)) < 0.5:
                w0 *= 0.75                                    # nasal vessels are thinner
            x0 = disc[0] + 0.3 * disc_r * np.cos(a); y0 = disc[1] + 0.3 * disc_r * np.sin(a)
            _grow(segs, rng, x0, y0, a, w0, 0, fov_c, fov_r, vein)
    hi = np.zeros((S * ss, S * ss), np.uint8); hv = np.zeros_like(hi)
    for pts, w, vein in sorted(segs, key=lambda s: s[1]):
        p = np.round(pts * ss * 8).astype(np.int32)           # 3 fractional bits
        th = max(1, int(round(w * ss)))
        cv2.polylines(hi, [p], False, 255, th, cv2.LINE_AA, shift=3)
        if vein:
            cv2.polylines(hv, [p], False, 255, th, cv2.LINE_AA, shift=3)
    soft = cv2.resize(hi, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    softv = cv2.resize(hv, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    rr = np.hypot(xx - fov_c[0], yy - fov_c[1]) / fov_r
    fov = rr <= 1.0
    # background: orange-red, darker towards the periphery, with low-frequency texture
    tex = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), S / 40)
    tex = tex / (tex.std() + 1e-6)
    base = np.array([0.78, 0.38, 0.16], np.float32)
    shade = (1 - 0.35 * rr ** 2)[..., None] * (1 + 0.05 * tex[..., None])
    img = base * shade
    dd = np.hypot(xx - disc[0], yy - disc[1])
    img = img + np.exp(-(dd / disc_r) ** 4)[..., None] * np.array([0.22, 0.45, 0.30], np.float32)
    mac = (S / 2 - side * S * 0.05, disc[1])
    img = img * (1 - 0.25 * np.exp(-((xx - mac[0]) ** 2 + (yy - mac[1]) ** 2) / (2 * (S * 0.06) ** 2)))[..., None]
    contrast = np.where(softv > 0.05, 0.50, 0.65)[..., None] * np.array([0.35, 1.0, 0.8], np.float32)
    img = img * (1 - contrast * soft[..., None])
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    img = np.clip(img * fov[..., None] * 255, 0, 255).astype(np.uint8)
    return {"image": img, "mask": (soft > 0.5) & fov, "vein": (softv > 0.5) & fov, "fov": fov, "disc": disc}
