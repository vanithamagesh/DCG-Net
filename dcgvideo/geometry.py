from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def similarity(params, center):
    params = np.asarray(params, np.float64)
    tx, ty, a, ls = np.moveaxis(params, -1, 0)
    s = np.exp(ls); c, sn = s * np.cos(a), s * np.sin(a)
    cx, cy = center
    A = np.stack([np.stack([c, -sn, cx + tx - c * cx + sn * cy], -1),
                  np.stack([sn, c, cy + ty - sn * cx - c * cy], -1)], -2)
    return A


def similarity_t(params, center):
    tx, ty, a, ls = params.unbind(-1)
    s = ls.exp(); c, sn = s * a.cos(), s * a.sin()
    cx, cy = center
    row0 = torch.stack([c, -sn, cx + tx - c * cx + sn * cy], -1)
    row1 = torch.stack([sn, c, cy + ty - sn * cx - c * cy], -1)
    return torch.stack([row0, row1], -2)


def to3(A):
    A = np.asarray(A, np.float64)
    bottom = np.zeros(A.shape[:-2] + (1, 3)); bottom[..., 0, 2] = 1
    return np.concatenate([A, bottom], -2)


def compose(A, B):
    return (to3(A) @ to3(B))[..., :2, :]


def invert(A):
    return np.linalg.inv(to3(A))[..., :2, :]


def invert_t(A):
    M = A[..., :2]; t = A[..., 2:]
    Mi = torch.linalg.inv(M)
    return torch.cat([Mi, -Mi @ t], -1)


def apply(A, pts):
    return pts @ np.asarray(A)[:, :2].T + np.asarray(A)[:, 2]


def apply_t(A, pts):
    return torch.einsum("nij,kj->nki", A[..., :2], pts) + A[:, None, :, 2]


def params_from_matrix(A, center):
    A = np.asarray(A, np.float64)
    s = np.sqrt(abs(np.linalg.det(A[:2, :2]))); a = np.arctan2(A[1, 0], A[0, 0])
    cx, cy = center
    tx = A[0, 2] - cx + A[0, 0] * cx + A[0, 1] * cy
    ty = A[1, 2] - cy + A[1, 0] * cx + A[1, 1] * cy
    return np.array([tx, ty, a, np.log(s)])


def to_grid(pts, H, W):
    gx = pts[..., 0] * (2.0 / max(W - 1, 1)) - 1
    gy = pts[..., 1] * (2.0 / max(H - 1, 1)) - 1
    return torch.stack([gx, gy], -1)


def warp_t(img, A_dst_to_src, out_hw, mode="bilinear"):
    N, _, H, W = img.shape; Ho, Wo = out_hw
    ys, xs = torch.meshgrid(torch.arange(Ho, dtype=img.dtype, device=img.device),
                            torch.arange(Wo, dtype=img.dtype, device=img.device), indexing="ij")
    pts = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)
    src = apply_t(A_dst_to_src.to(img.dtype), pts)
    grid = to_grid(src, H, W).reshape(N, Ho, Wo, 2)
    return F.grid_sample(img, grid, mode=mode, padding_mode="zeros", align_corners=True)


def corner_error(A, B, hw):
    H, W = hw
    pts = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], np.float64)
    return float(np.linalg.norm(apply(A, pts) - apply(B, pts), axis=1).mean())
