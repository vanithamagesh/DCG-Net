import numpy as np
import torch

import dcgvideo as V
from dcgvideo import geometry as G
from dcgvideo.sim.motion import MotionPrior
from dcgvideo.smc.filter import ParticleFilter, systematic_resample
from dcgvideo.smc.fusion import Fusion
from dcgvideo.smc.refine import umeyama_similarity


def test_systematic_resample_follows_weights():
    idx = systematic_resample([0.0, 0.75, 0.25], 1000, np.random.default_rng(0))
    assert (idx == 0).sum() == 0 and abs((idx == 1).mean() - 0.75) < 0.01


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0); X = rng.uniform(0, 100, (50, 2))
    A = G.similarity([5, -7, 0.1, 0.05], (50, 50))
    assert np.allclose(umeyama_similarity(X, G.apply(A, X), np.ones(50)), A, atol=1e-8)


def test_particle_filter_finds_translation():
    pf = ParticleFilter((32, 32), n=256, sigma=(2, 2, 1e-4, 1e-4), n_anneal=3, seed=0)
    target = np.array([6.0, -4.0])
    ll = lambda A, m=0, L=1: -0.5 * ((A[:, :, 2].double() - torch.tensor(target)) ** 2).sum(1) / 0.5
    for _ in range(8):
        pf.predict(); pf.update(ll)
    assert np.linalg.norm(pf.estimate()[:2] - target) < 0.5


def test_fusion_identity_returns_input():
    p = np.random.default_rng(0).random((20, 30)).astype(np.float32)
    f = Fusion((20, 30)); A = torch.tensor([[[1.0, 0, 0], [0, 1.0, 0]]], dtype=torch.float64)
    f.add(p, np.zeros_like(p), np.ones_like(p, bool), A); f.add(p, np.zeros_like(p), np.ones_like(p, bool), A)
    r = f.result()
    assert np.allclose(r["prob"][1:-1, 1:-1], p[1:-1, 1:-1], atol=1e-4) and r["temporal"].max() < 1e-6


def test_video_smc_registers_synthetic_clip():
    src = V.procedural_fundus(512, seed=4)
    c = V.render_clip(src, T=20, out=192, rng=np.random.default_rng(4), svp=False, p_disc=1.0, prior=MotionPrior(p_jump=0.0))
    frames = list(c["frames"])
    pred = V.make_oracle_predictor(list(c["masks"]), noise=0.1, miss_rate=0.05, seed=0); pred.register(frames)
    r = V.VideoSMC(pred, V.SMCConfig(n_particles=128, seed=0)).run(frames, ref_idx=0, valid=list(c["valid"]), with_widths=False)
    err = [G.corner_error(r["A"][t], G.compose(c["A"][0], G.invert(c["A"][t])), (192, 192)) for t in range(20)]
    base = [G.corner_error(np.array([[1.0, 0, 0], [0, 1, 0]]), G.compose(c["A"][0], G.invert(c["A"][t])), (192, 192)) for t in range(20)]
    assert np.median(err) < 2.0 and np.median(err) < 0.5 * np.median(base)


def test_refinement_safeguard_rejects_implausible_steps():
    from scipy import ndimage as ndi
    from dcgvideo.smc.refine import icp_refine, plausible
    assert plausible(G.similarity([3, -2, 0.1, 0.05], (50, 50)))
    assert not plausible(G.similarity([0, 0, 0.7, 0.0], (50, 50)))
    assert not plausible(G.similarity([0, 0, 0.0, 0.4], (50, 50)))
    assert not plausible(np.array([[np.nan, 0, 0], [0, 1, 0]]))
    assert not plausible(np.array([[1.0, 0, 0], [0, -1, 0]]))
    H = W = 200; yy, xx = np.mgrid[0:H, 0:W]
    near = np.stack([np.clip(100 + 2 * (yy - 100), 0, H - 1), np.clip(100 + 2 * (xx - 100), 0, W - 1)])
    D = np.zeros((H, W)); rng = np.random.default_rng(0)
    pts = rng.uniform(60, 140, (200, 2)); w = np.ones(len(pts))
    A0 = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    stats = {}
    A = icp_refine(A0, pts, w, near, D, tau=(80.0, 80.0), iters=4, stats=stats)
    assert np.allclose(A, A0) and stats["rejected"] == 1
    A = icp_refine(A0, pts, w, near, D, tau=(80.0, 80.0), iters=4, max_log_scale=1.0)
    assert not plausible(A)
