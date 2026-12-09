from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def read_frames(path, max_frames=None, stride=1, max_side=None, start=0, stop=None):
    path = Path(path); frames = []
    take = lambda f: frames.append(_resize(f, max_side) if max_side else f)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)[start:stop:stride]
        for p in files[:max_frames]:
            take(np.asarray(Image.open(p).convert("RGB")))
    else:
        cap = cv2.VideoCapture(str(path))
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        i = start
        while stop is None or i < stop:
            ok, f = cap.read()
            if not ok or (max_frames and len(frames) >= max_frames):
                break
            if (i - start) % stride == 0:
                take(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            i += 1
        cap.release()
    return frames


def read_mask(path, max_side=None, shape=None):
    m = np.asarray(Image.open(path).convert("L"))
    m = (m > (m.max() / 2 if m.max() > 0 else 0)).astype(np.uint8) * 255
    if shape is not None and m.shape != tuple(shape):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    elif max_side:
        m = _resize(m, max_side)
    return m > 127


def video_length(path):
    cap = cv2.VideoCapture(str(path)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    return n


def _resize(f, max_side):
    s = max_side / max(f.shape[:2])
    return f if s >= 1 else cv2.resize(f, (round(f.shape[1] * s), round(f.shape[0] * s)), interpolation=cv2.INTER_AREA)


def video_fps(path, default=25.0):
    path = Path(path)
    if path.is_dir():
        return default
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
    return float(fps) if fps and fps > 0 else default


@dataclass
class ClipRecord:
    clip_id: str
    video: str
    mask: str | None = None
    ann_frame: int | None = None
    svp: int | None = None
    patient: str | None = None
    clinic: str | None = None
    fps: float = 25.0

    def load(self, max_frames=None, max_side=None, start=0, stop=None, stride=1):
        frames = read_frames(self.video, max_frames, stride, max_side, start, stop)
        mask = read_mask(self.mask, shape=frames[0].shape[:2]) if self.mask and frames else None
        return frames, mask


def read_manifest(path):
    root = Path(path).parent; out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rel = lambda k: str((root / r[k]).resolve()) if r.get(k) else None
            out.append(ClipRecord(r["clip_id"], rel("video"), rel("mask"),
                                  int(r["ann_frame"]) if r.get("ann_frame") not in (None, "") else None,
                                  int(r["svp"]) if r.get("svp") not in (None, "") else None,
                                  r.get("patient") or None, r.get("clinic") or None, float(r.get("fps") or 25)))
    return out


def write_manifest(path, records):
    cols = ["clip_id", "video", "mask", "ann_frame", "svp", "patient", "clinic", "fps"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        for r in records:
            w.writerow({c: ("" if getattr(r, c) is None else getattr(r, c)) for c in cols})
