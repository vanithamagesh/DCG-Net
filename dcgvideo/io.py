"""Video input and the clip manifest.

RVD and other video datasets are described by a CSV manifest, one row per clip, so that the loader does not
depend on how a dataset happens to be packaged. Columns (only `clip_id` and `video` are required):
  clip_id     unique name
  video       a video file (mp4/avi/mov) or a folder of frames (png/jpg/tif, sorted by name)
  mask        vessel mask (image) of the annotated frame
  ann_frame   index of the annotated frame in the clip (RVD annotates the sharpest frame)
  svp         1 if spontaneous venous pulsation is present, 0 if absent
  patient     patient id (for patient-level splits and the hierarchical bootstrap)
  clinic      site id (for leave-one-clinic-out evaluation)
  fps         frame rate (default 25)
Write the manifest for RVD with scripts/make_manifest.py after downloading the data.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def read_frames(path, max_frames=None, stride=1, max_side=None):
    """RGB uint8 frames from a video file or a folder of images."""
    path = Path(path); frames = []
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)[::stride]
        for p in files[:max_frames]:
            frames.append(np.asarray(Image.open(p).convert("RGB")))
    else:
        cap = cv2.VideoCapture(str(path)); i = 0
        while True:
            ok, f = cap.read()
            if not ok or (max_frames and len(frames) >= max_frames):
                break
            if i % stride == 0:
                frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            i += 1
        cap.release()
    if max_side:
        frames = [_resize(f, max_side) for f in frames]
    return frames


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

    def load(self, max_frames=None, max_side=None):
        frames = read_frames(self.video, max_frames, max_side=max_side)
        mask = None
        if self.mask:
            m = np.asarray(Image.open(self.mask).convert("L")) > 127
            if max_side:
                m = _resize(m.astype(np.uint8) * 255, max_side) > 127
            mask = m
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
