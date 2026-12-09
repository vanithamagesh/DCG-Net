import numpy as np
import torch

from dcgnet.model import DCGNet
from dcgnet.uq import (enable_mc_dropout, expected_calibration_error, mc_dropout_predict, mc_tta_predict,
                       risk_coverage, summarize_samples)


def _x(h=48, w=40, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).uniform(-1, 1, (5, h, w)).astype(np.float32))


def test_checkpoints_load_into_dropout_variant():
    a = DCGNet(width=8); b = DCGNet(width=8, p_drop=0.2)
    b.load_state_dict(a.state_dict())                      # dropout adds no parameters
    a.eval(); b.eval()
    x = _x()[None]
    assert torch.allclose(a(x)["logits"], b(x)["logits"])  # identical in eval mode


def test_mc_dropout_gives_variance_and_valid_maps():
    m = DCGNet(width=8, p_drop=0.3)
    r = mc_dropout_predict(m, _x(), T=6, batch=3, keep=4, seed=0)
    assert r["mean"].shape == (48, 40) and r["samples"].shape == (4, 48, 40)
    assert r["var"].max() > 0
    assert np.all(r["mi"] >= 0) and np.all(r["entropy"] + 1e-6 >= r["aleatoric"])
    assert not m.training                                  # model left in eval mode


def test_enable_mc_dropout_requires_dropout():
    try:
        enable_mc_dropout(DCGNet(width=8))
    except ValueError:
        return
    raise AssertionError("expected ValueError for a model without dropout")


def test_mc_tta_inverts_views():
    m = DCGNet(width=8).eval()
    r = mc_tta_predict(m, _x(32, 32), T=8, jitter=0.0)
    assert r["mean"].shape == (32, 32)


def test_summaries_and_calibration():
    s = torch.tensor([[[0.0, 1.0]], [[1.0, 1.0]]])
    r = summarize_samples(s)
    assert np.allclose(r["mean"], [[0.5, 1.0]]) and np.allclose(r["var"], [[0.25, 0.0]])
    assert expected_calibration_error([0.9] * 10, [1] * 9 + [0]) < 1e-9
    cov, risk, aurc = risk_coverage(np.array([0.1, 0.2, 0.9]), np.array([0.9, 0.1, 0.9]), np.array([1, 0, 0]), n=3)
    assert risk[0] == 0 and risk[-1] == 1 / 3 and aurc >= 0
