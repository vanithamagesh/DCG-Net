"""Monte Carlo synthesis of labelled handheld fundus video from still images.

For a source image with a vessel mask, one clip is rendered as follows:
  1. Choose the camera aim (the optic disc with probability p_disc, else a random FOV point) and a zoom, so that
     the frame shows a small field like a smartphone fundus camera.
  2. Sample a camera path (motion.sample_path) and an SVP trace (pulse.pulse_trace; present with probability p_svp).
  3. For each frame: change the vein radius near the disc, warp image and mask with the frame transform, apply the
     optics model (blur along the motion, vignetting, glare, noise, JPEG) and a circular aperture.
Every frame keeps an exact mask and the transform A_t (source -> frame t), so frame-to-frame correspondences
are known: frame s -> frame t is A_t . A_s^-1.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize
from torch.utils.data import Dataset

from .. import geometry as G
from .motion import MotionPrior, sample_path
from .optics import OpticsRanges, apply_optics, sample_clip_optics
from .pulse import Pulsator, pulse_trace, veins_from_width


def source_from_case(case, disc=None):
    """Turn a dcgnet.data.Case (image, target, fov) into a simulator source; the disc is located if not given."""
    from ..svp.disc import locate_disc
    mask = case.target > 0
    return {"image": case.image, "mask": mask, "vein": veins_from_width(mask), "fov": case.fov > 0,
            "disc": disc if disc is not None else locate_disc(case.image, case.fov > 0), "id": case.id}


def render_clip(src, T=16, out=384, rng=None, fps=25.0, zoom=(0.35, 0.75), p_disc=0.6, p_svp=0.5,
                prior=MotionPrior(), optics=OpticsRanges(), svp=None, degrade=True):
    """Returns dict(frames T x out x out x 3 uint8, masks T x out x out bool, valid (aperture & FOV) bool,
    A T x 2 x 3 (source -> frame), delta T (vein radius change, px), svp bool, hr Hz, amp px, disc_frame0)."""
    rng = rng or np.random.default_rng()
    img, mask, fov = src["image"], src["mask"].astype(bool), src["fov"].astype(bool)
    H, W = mask.shape
    ys, xs = np.nonzero(fov); diam = max(np.ptp(xs), np.ptp(ys)) + 1
    disc = src.get("disc")
    if disc is not None and rng.random() < p_disc:
        c0 = np.array(disc[:2]) + rng.normal(0, 0.03 * diam, 2)
    else:
        k = rng.integers(len(xs)); c0 = np.array([xs[k], ys[k]], np.float64)
    s = out / (rng.uniform(*zoom) * diam)
    A_crop = np.array([[s, 0, out / 2 - s * c0[0]], [0, s, out / 2 - s * c0[1]]])
    params = sample_path(T, rng, prior, fps)
    A = np.stack([G.compose(G.similarity(params[t], (out / 2, out / 2)), A_crop) for t in range(T)])
    present = (rng.random() < p_svp) if svp is None else bool(svp)
    delta, hr, amp = pulse_trace(T, fps, rng, present)
    pul = Pulsator(img, mask, src["vein"], disc) if (disc is not None and src.get("vein") is not None and present) else None
    yy, xx = np.mgrid[0:out, 0:out]
    aperture = np.hypot(xx - out / 2 + rng.normal(0, 4), yy - out / 2 + rng.normal(0, 4)) <= out * rng.uniform(0.42, 0.5)
    op = sample_clip_optics(rng, optics)
    frames, masks, valid = [], [], []
    for t in range(T):
        im_t, m_t = pul.apply(img, mask, delta[t]) if pul is not None else (img, mask)
        fr = cv2.warpAffine(im_t, A[t], (out, out), flags=cv2.INTER_LINEAR, borderValue=0)
        mk = cv2.warpAffine(m_t.astype(np.float32), A[t], (out, out), flags=cv2.INTER_LINEAR) > 0.5
        fv = cv2.warpAffine(fov.astype(np.uint8), A[t], (out, out), flags=cv2.INTER_NEAREST) > 0
        v = aperture & fv
        if degrade:
            c_prev = G.apply(A[t - 1], c0[None])[0] if t > 0 else G.apply(A[t], c0[None])[0]
            vel = G.apply(A[t], c0[None])[0] - c_prev
            fr = apply_optics(fr, op, rng, vel, aperture)
        else:
            fr = fr * aperture[..., None].astype(np.uint8)
        frames.append(fr); masks.append(mk & v); valid.append(v)
    disc_f = None
    if disc is not None:
        cx, cy = G.apply(A[0], np.array([disc[:2]]))[0]; disc_f = (cx, cy, disc[2] * s)
    return {"frames": np.stack(frames), "masks": np.stack(masks), "valid": np.stack(valid), "A": A,
            "delta": delta * s, "svp": present, "hr": hr, "amp": amp * s, "disc_frame0": disc_f, "params": params}


class SyntheticVideoDataset(Dataset):
    """Unlimited labelled clips: item i is rendered from source i % len(sources) with a generator seeded by
    (seed, i), so the dataset is reproducible. Returns tensors
      x  T x 5 x H x W   (DCG-Net input channels)     y, valid, skeleton  T x 1 x H x W
      A  T x 2 x 3       (source -> frame)           svp, delta (T)"""

    def __init__(self, sources, n, T=8, out=384, seed=0, **render_kw):
        self.sources, self.n, self.T, self.out, self.seed, self.kw = sources, n, T, out, seed, render_kw

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        from dcgnet.data import features
        rng = np.random.default_rng([self.seed, i])
        c = render_clip(self.sources[i % len(self.sources)], self.T, self.out, rng, **self.kw)
        x = np.stack([features(f) for f in c["frames"]]).transpose(0, 3, 1, 2)
        sk = np.stack([skeletonize(m) for m in c["masks"]])
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()
        return {"x": t(x), "y": t(c["masks"])[:, None], "valid": t(c["valid"])[:, None], "skeleton": t(sk)[:, None],
                "A": t(c["A"]), "svp": torch.tensor(float(c["svp"])), "delta": t(c["delta"])}


def pair_warp(A, s, t):
    """Transform from frame s to frame t for a clip's A (T x 2 x 3, numpy or torch)."""
    if isinstance(A, torch.Tensor):
        A = A.detach().cpu().double().numpy()
    return G.compose(A[t], G.invert(A[s]))
