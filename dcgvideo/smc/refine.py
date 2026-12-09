from __future__ import annotations

import numpy as np

from .. import geometry as G


def umeyama_similarity(X, Y, w):
    w = w / w.sum(); mx = w @ X; my = w @ Y
    Xc, Yc = X - mx, Y - my
    S = (Yc * w[:, None]).T @ Xc
    U, d, Vt = np.linalg.svd(S)
    D = np.eye(2); D[1, 1] = np.sign(np.linalg.det(U @ Vt)) or 1.0
    R = U @ D @ Vt
    var_x = (w * (Xc ** 2).sum(1)).sum()
    s = float(np.trace(np.diag(d) @ D) / max(var_x, 1e-12))
    t = my - s * R @ mx
    return np.concatenate([s * R, t[:, None]], 1)


def icp_refine(A, pts, w, near, D, tau=(8.0, 2.0), iters=8, min_points=10):
    H, W = D.shape; A = np.asarray(A, np.float64)
    taus = np.geomspace(tau[0], tau[1], iters)
    for tr in taus:
        q = G.apply(A, pts); xi = np.rint(q[:, 0]).astype(int); yi = np.rint(q[:, 1]).astype(int)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        if ok.sum() < min_points:
            return A
        xi, yi = xi[ok], yi[ok]
        d = D[yi, xi]; keep = d <= tr
        if keep.sum() < min_points:
            return A
        tgt = np.stack([near[1][yi, xi], near[0][yi, xi]], 1).astype(np.float64)[keep]
        A = umeyama_similarity(pts[ok][keep], tgt, w[ok][keep] + 1e-12)
    return A
