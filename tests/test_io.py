import numpy as np
from PIL import Image

from dcgvideo.io import read_frames, read_mask


def test_read_frames_window_and_resize(tmp_path):
    for i in range(10):
        Image.fromarray(np.full((40, 60, 3), i * 20, np.uint8)).save(tmp_path / f"{i:03d}.png")
    fr = read_frames(tmp_path, start=2, stop=9, stride=3, max_side=30)
    assert [int(f[0, 0, 0]) for f in fr] == [40, 100, 160]
    assert fr[0].shape == (20, 30, 3)


def test_read_mask_accepts_0_1_and_0_255(tmp_path):
    m = np.zeros((20, 20), np.uint8); m[5:10] = 1
    Image.fromarray(m).save(tmp_path / "a.png"); Image.fromarray(m * 255).save(tmp_path / "b.png")
    assert (read_mask(tmp_path / "a.png") == (m > 0)).all() and (read_mask(tmp_path / "b.png") == (m > 0)).all()
    assert read_mask(tmp_path / "b.png", shape=(10, 10)).shape == (10, 10)
