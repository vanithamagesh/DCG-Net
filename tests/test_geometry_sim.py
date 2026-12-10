import cv2
import numpy as np
import torch

from dcgvideo import geometry as G
from dcgvideo.sim.motion import MotionPrior, fit_motion_prior, sample_path
from dcgvideo.sim.synth import pair_warp, render_clip
from dcgvideo.sim.vessels import procedural_fundus


def test_similarity_roundtrip_and_torch():
    th = np.array([4.0, -3.0, 0.07, 0.03]); c = (100.0, 80.0)
    M = G.similarity(th, c)
    assert np.allclose(G.params_from_matrix(M, c), th)
    assert np.allclose(G.similarity_t(torch.tensor(th)[None], c)[0].numpy(), M)
    assert np.allclose(G.compose(M, G.invert(M)), [[1, 0, 0], [0, 1, 0]])


def test_warp_t_is_bilinear():
    from scipy.ndimage import map_coordinates
    img = np.random.default_rng(0).random((60, 70)).astype(np.float32)
    A = G.similarity([3, -2, 0.1, 0.05], (35, 30)); B = G.invert(A)
    ys, xs = np.mgrid[0:60, 0:70].astype(np.float64)
    ref = map_coordinates(img.astype(np.float64), [B[1, 0] * xs + B[1, 1] * ys + B[1, 2], B[0, 0] * xs + B[0, 1] * ys + B[0, 2]], order=1, mode="constant")
    out = G.warp_t(torch.from_numpy(img)[None, None], torch.tensor(B)[None].float(), (60, 70))[0, 0].numpy()
    assert np.abs(ref - out)[5:-5, 5:-5].max() < 1e-3


def test_procedural_fundus():
    s = procedural_fundus(256, seed=1)
    assert s["image"].shape == (256, 256, 3) and s["mask"].any() and s["vein"].any()
    assert not (s["mask"] & ~s["fov"]).any() and not (s["vein"] & ~s["mask"]).any()


def test_clip_labels_follow_the_motion():
    src = procedural_fundus(384, seed=2)
    c = render_clip(src, T=6, out=128, rng=np.random.default_rng(0), svp=False, degrade=False)
    M = pair_warp(c["A"], 0, 3)
    w = cv2.warpAffine(c["masks"][0].astype(np.float32), M, (128, 128)) > 0.5
    both = c["valid"][3] & (cv2.warpAffine(c["valid"][0].astype(np.uint8), M, (128, 128), flags=cv2.INTER_NEAREST) > 0)
    agree = (w == c["masks"][3])[both].mean()
    assert agree > 0.97


def test_pulsation_changes_vein_width():
    src = procedural_fundus(384, seed=3)
    c = render_clip(src, T=40, out=192, rng=np.random.default_rng(1), svp=True, p_disc=1.0, degrade=False,
                    prior=MotionPrior(sigma=(0, 0, 0, 0), p_jump=0, tremor_px=0))
    area = c["masks"].sum((1, 2)).astype(float)
    assert c["svp"] and area.std() > 0
    assert np.corrcoef(area, c["delta"])[0, 1] > 0.8


def test_fit_motion_prior_recovers_scale():
    rng = np.random.default_rng(0)
    paths = [sample_path(400, rng, MotionPrior(sigma=(2, 2, 0.005, 0.003), rho=1.0, p_jump=0.0, tremor_px=0)) for _ in range(5)]
    pr = fit_motion_prior(paths)
    assert abs(pr.sigma[0] - 2) < 0.3 and pr.p_jump < 0.02
