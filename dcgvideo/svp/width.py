"""Vein width near the optic disc, measured on probability maps along normals to the centreline.

Profiles are built once in reference-frame coordinates (from the reference frame's vessel probability) and
mapped into every frame with that frame's registration, so the same vein cross-sections are followed through
the video. Width of a cross-section = integral of the vessel probability along the normal over the run of
pixels around the centre where p > p_stop ("soft width", sub-pixel and robust to the threshold).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


@dataclass
class Profiles:
    points: np.ndarray     # P x 2 (x, y) centreline points, reference coordinates
    normals: np.ndarray    # P x 2 unit normals
    offsets: np.ndarray    # L sample offsets along the normal (px)
    step: float

    def sample_coords(self):
        """P x L x 2 sample positions."""
        return self.points[:, None, :] + self.offsets[None, :, None] * self.normals[:, None, :]


def build_profiles(prob, disc, ring=(0.5, 1.4), thick_quantile=0.5, half_len=None, step=0.5, spacing=3, threshold=0.5):
    """Cross-sections of the thicker vessels (veins) in a ring around the disc. Returns Profiles (P may be 0)."""
    cx, cy, r = disc
    m = prob >= threshold
    sk = skeletonize(m); rad = ndi.distance_transform_edt(m)
    ys, xs = np.nonzero(sk)
    d = np.hypot(xs - cx, ys - cy) / r
    sel = (d >= ring[0]) & (d <= ring[1])
    xs, ys = xs[sel], ys[sel]
    if len(xs) < 3:
        return Profiles(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(1), step)
    rads = rad[ys, xs]
    keep = rads >= np.quantile(rads, thick_quantile)
    pts_all = np.stack([xs, ys], 1).astype(np.float64)
    pts = pts_all[keep]
    # thin out to one profile every `spacing` px
    tree = cKDTree(pts); taken = np.zeros(len(pts), bool); order = []
    for i in range(len(pts)):
        if not taken[i]:
            order.append(i); taken[tree.query_ball_point(pts[i], spacing)] = True
    pts = pts[order]
    # tangent from PCA of the skeleton neighbourhood
    tree_all = cKDTree(pts_all); normals = []
    for p in pts:
        nb = pts_all[tree_all.query_ball_point(p, 5)]
        if len(nb) < 3:
            normals.append([np.nan, np.nan]); continue
        c = np.cov((nb - nb.mean(0)).T)
        w, v = np.linalg.eigh(c); t = v[:, -1]
        normals.append([-t[1], t[0]])
    normals = np.asarray(normals); ok = np.isfinite(normals).all(1)
    if half_len is None:
        half_len = max(6.0, 4.0 * float(np.max(rads))) if len(rads) else 8.0
    offsets = np.arange(-half_len, half_len + 1e-9, step)
    return Profiles(pts[ok], normals[ok], offsets, step)


def soft_widths(prob, profiles, coords=None, p_stop=0.15):
    """Width (px) of every profile on one probability map. coords: optional P x L x 2 sample positions already
    mapped into this map's coordinates (default: the profiles' own positions). NaN where a profile leaves the map."""
    if len(profiles.points) == 0:
        return np.zeros(0)
    c = profiles.sample_coords() if coords is None else coords
    H, W = prob.shape
    vals = ndi.map_coordinates(prob.astype(np.float32), [c[..., 1].ravel(), c[..., 0].ravel()], order=1,
                               mode="constant", cval=np.nan).reshape(c.shape[:2])
    inside = (c[..., 0] >= 0) & (c[..., 0] <= W - 1) & (c[..., 1] >= 0) & (c[..., 1] <= H - 1)
    L = c.shape[1]; mid = L // 2
    v = np.nan_to_num(vals, nan=0.0)
    run = v >= p_stop
    right = np.cumprod(run[:, mid:], 1); left = np.cumprod(run[:, :mid + 1][:, ::-1], 1)[:, ::-1]
    keep = np.concatenate([left[:, :-1], right], 1).astype(np.float32)
    w = (v * keep).sum(1) * profiles.step
    w[~inside.all(1)] = np.nan
    return w


def width_series(widths):
    """Per-frame summary of profile widths: T x P (NaN allowed) -> T, the median over profiles after removing
    each profile's own mean (so profiles of different calibre contribute changes, not levels), plus the mean level."""
    widths = np.asarray(widths, np.float64)
    good = np.isfinite(widths).mean(0) > 0.5
    w = widths[:, good]
    if w.shape[1] == 0:
        return np.full(len(widths), np.nan)
    with np.errstate(all="ignore"):
        lvl = np.nanmean(w, 0)
        return np.nanmedian(w - lvl, 1) + np.nanmean(lvl)
