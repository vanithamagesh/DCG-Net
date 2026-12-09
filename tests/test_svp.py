import numpy as np

from dcgvideo.svp.classifier import SVPClassifier, analyse_draws
from dcgvideo.svp.spectral import bandpass_amplitude, permutation_test
from dcgvideo.svp.width import Profiles, soft_widths


def _series(present, rng, T=200, fps=25.0, hr=1.2):
    t = np.arange(T) / fps
    x = 6 + rng.normal(0, 0.15, T) + np.cumsum(rng.normal(0, 0.01, T))
    if present:
        x -= 0.5 * (0.5 - 0.5 * np.cos(2 * np.pi * hr * t))
    return x


def test_permutation_test_detects_pulsation():
    rng = np.random.default_rng(0)
    r1 = permutation_test(_series(True, rng), 25.0, n_perm=300, rng=rng)
    assert r1["p"] < 0.01 and abs(r1["freq"] - 1.2) < 0.1
    ps = [permutation_test(_series(False, rng), 25.0, n_perm=200, rng=rng)["p"] for _ in range(20)]
    assert np.mean(np.array(ps) < 0.05) <= 0.2              # roughly controls false positives


def test_soft_width_of_a_bar():
    prob = np.zeros((40, 40), np.float32); prob[:, 18:23] = 1.0    # 5 px wide vertical vessel
    prof = Profiles(np.array([[20.0, 20.0]]), np.array([[1.0, 0.0]]), np.arange(-8, 8.01, 0.5), 0.5)
    assert abs(soft_widths(prob, prof)[0] - 5.0) < 0.6


def test_classifier_separates_draws():
    rng = np.random.default_rng(1); F, y = [], []
    for i in range(30):
        present = i % 2 == 0
        W = np.stack([_series(present, rng) for _ in range(6)], 1)
        F.append(analyse_draws(W, 25.0, n_perm=0)["features"]); y.append(int(present))
    clf = SVPClassifier().fit(F[:20], y[:20])
    acc = ((clf.predict_proba(F[20:]) >= 0.5) == np.array(y[20:])).mean()
    assert acc >= 0.8
    assert np.isfinite(bandpass_amplitude(_series(True, rng), 25.0))
