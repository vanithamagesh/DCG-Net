from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import random

from torch.utils.data import Dataset

from dcgnet.data import Case, Patches, fov_from_image

from .io import _resize, read_mask

SPLITS = ("training", "validation", "testing")


@dataclass
class Keyframe:
    video: str
    frame: int
    image: str
    mask: str


class RVD:
    def __init__(self, root):
        self.root = Path(root)
        meta = self.root / "meta"
        if (meta / "spatial").exists():
            spatial, temporal, info = meta / "spatial", meta / "temporal", meta / "video_information"
        else:
            labels = self.root / "Labels"
            spatial, temporal, info = labels / "Spatial" / "metadata", labels / "Temporal", labels / "video_information"
        self.splits = {s: json.load(open(spatial / f"{s}.json")) for s in SPLITS}
        self.svp = {k.split(".")[0]: v for k, v in json.load(open(temporal / "SVP_Classification" / "SVP_classification.json")).items()}
        self.hospital = json.load(open(info / "hospital.json"))
        self.device = json.load(open(info / "device.json"))
        self.disease = json.load(open(info / "disease.json"))
        loc = temporal / "Temporal_Localization" / "Temporal_localization.json"
        self.n_frames = {k.split(".")[0]: v["Num_frames"] for k, v in json.load(open(loc)).items()} if loc.exists() else {}
        self._videos = {p.stem: p for p in self.root.rglob("*.avi")}

    def videos(self, split):
        return [v.split(".")[0] for v in self.splits[split]]

    def keyframes(self, split):
        out = []
        for v, frames in self.splits[split].items():
            for img, ann in frames.items():
                name = Path(img).name
                out.append(Keyframe(v.split(".")[0], int(Path(img).stem.split("_")[1]),
                                    str(self.root / "Labels" / "Spatial" / "images" / name),
                                    str(self.root / "Labels" / "Spatial" / "masks" / "Binary" / Path(ann["binary_mask"]).name)))
        return sorted(out, key=lambda k: (k.video, k.frame))

    def video_path(self, video):
        p = self._videos.get(video)
        return str(p) if p is not None else str(self.root / "videos" / f"{video}.avi")

    def case(self, kf, max_side=512, compact=True):
        im = np.asarray(Image.open(kf.image).convert("RGB"))
        im = _resize(im, max_side) if max_side else im
        m = read_mask(kf.mask, shape=im.shape[:2])
        c = Case(f"{kf.video}_{kf.frame}", im, m, fov_from_image(im))
        if compact:
            c.x = c.x.astype(np.float16)
            for k in ("target", "fov", "thin", "thick", "center", "skeleton"):
                setattr(c, k, getattr(c, k).astype(np.uint8))
        return c


class LazyPatches(Dataset):
    def __init__(self, rvd, keyframes, n, patch, seed, max_side):
        self.rvd, self.keyframes, self.n, self.patch, self.seed, self.max_side = rvd, keyframes, n, patch, seed, max_side

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1_000_003 + i)
        for _ in range(8):
            c = self.rvd.case(self.keyframes[rng.randrange(len(self.keyframes))], self.max_side, compact=False)
            if c.target.sum() > 0 and min(c.target.shape) >= self.patch:
                break
        if not (c.thin > 0).any():
            c.thin = c.target.copy()
        return Patches([c], 1, self.patch, rng.randrange(1 << 30))[0]
