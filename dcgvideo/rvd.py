from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import random

from torch.utils.data import Dataset

import torch

from dcgnet.data import Case, Patches, features, fov_from_image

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
        if (meta / "spatial" / "testing.json").exists():
            spatial, temporal, info = meta / "spatial", meta / "temporal", meta / "video_information"
            self.labels = self.root / "Labels"
        else:
            found = [q for q in self.root.rglob("testing.json") if q.parent.name == "metadata" and q.parent.parent.name == "Spatial"]
            if not found:
                raise FileNotFoundError(f"no RVD labels under {self.root}: expected a folder Labels/Spatial/metadata with testing.json")
            self.labels = found[0].parent.parent.parent
            spatial, temporal, info = self.labels / "Spatial" / "metadata", self.labels / "Temporal", self.labels / "video_information"
        self.splits = {s: json.load(open(spatial / f"{s}.json")) for s in SPLITS}
        self.svp = {k.split(".")[0]: v for k, v in json.load(open(temporal / "SVP_Classification" / "SVP_classification.json")).items()}
        self.hospital = json.load(open(info / "hospital.json"))
        self.device = json.load(open(info / "device.json"))
        self.disease = json.load(open(info / "disease.json"))
        loc = temporal / "Temporal_Localization" / "Temporal_localization.json"
        self.n_frames = {k.split(".")[0]: v["Num_frames"] for k, v in json.load(open(loc)).items()} if loc.exists() else {}
        self._videos = {q.stem: q for q in self.root.rglob("*.avi")}

    def videos(self, split):
        return [v.split(".")[0] for v in self.splits[split]]

    def keyframes(self, split):
        out = []
        for v, frames in self.splits[split].items():
            for img, ann in frames.items():
                name = Path(img).name
                out.append(Keyframe(v.split(".")[0], int(Path(img).stem.split("_")[1]),
                                    str(self.labels / "Spatial" / "images" / name),
                                    str(self.labels / "Spatial" / "masks" / "Binary" / Path(ann["binary_mask"]).name)))
        return sorted(out, key=lambda k: (k.video, k.frame))

    def video_path(self, video):
        p = self._videos.get(video)
        return str(p) if p is not None else str(self.root / "videos" / f"{video}.avi")

    def case(self, kf, max_side=512, compact=True):
        return load_case(kf, max_side, compact)


def load_case(kf, max_side=512, compact=True):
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


BITS = {"target": 1, "fov": 2, "thin": 4, "thick": 8, "skeleton": 16}


def _cache_item(args):
    kf, max_side = args
    c = load_case(kf, max_side, compact=False)
    bits = np.zeros(c.target.shape, np.uint8)
    for k, b in BITS.items():
        bits |= (getattr(c, k) > 0).astype(np.uint8) * b
    return c.image, bits


def build_cache(rvd, keyframes, max_side, prefix, procs=2, log=print):
    from multiprocessing import Pool
    img_path, bit_path = Path(f"{prefix}_img.npy"), Path(f"{prefix}_bits.npy")
    if img_path.exists() and bit_path.exists():
        return str(prefix)
    img_path.parent.mkdir(parents=True, exist_ok=True)
    first_img, first_bits = _cache_item((keyframes[0], max_side))
    H, W = first_bits.shape; n = len(keyframes)
    imgs = np.lib.format.open_memmap(str(img_path) + ".tmp", mode="w+", dtype=np.uint8, shape=(n, H, W, 3))
    bits = np.lib.format.open_memmap(str(bit_path) + ".tmp", mode="w+", dtype=np.uint8, shape=(n, H, W))
    with Pool(procs) as pool:
        for i, (im, b) in enumerate(pool.imap(_cache_item, [(k, max_side) for k in keyframes], chunksize=4)):
            if b.shape != (H, W):
                raise ValueError(f"keyframe {keyframes[i].image} has shape {b.shape}, expected {(H, W)}")
            imgs[i] = im; bits[i] = b
            if i % 100 == 0:
                log(f"cache {i}/{n}")
    imgs.flush(); bits.flush(); del imgs, bits
    Path(str(img_path) + ".tmp").rename(img_path); Path(str(bit_path) + ".tmp").rename(bit_path)
    return str(prefix)


class CachedPatches(Dataset):
    def __init__(self, prefix, n, patch, seed):
        self.prefix, self.n, self.patch, self.seed = str(prefix), n, patch, seed
        self._img = self._bits = None
        self.count = np.load(f"{self.prefix}_bits.npy", mmap_mode="r").shape[0]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self._img is None:
            self._img = np.load(f"{self.prefix}_img.npy", mmap_mode="r"); self._bits = np.load(f"{self.prefix}_bits.npy", mmap_mode="r")
        rng = random.Random(self.seed * 1_000_003 + i)
        k = rng.randrange(self.count); bits = np.asarray(self._bits[k]); img = np.asarray(self._img[k])
        H, W = bits.shape; P = self.patch
        u = rng.random(); want = BITS["thin"] if u < 0.35 else BITS["target"] if u < 0.65 else BITS["fov"]
        idx = np.flatnonzero(bits & want)
        if len(idx) == 0:
            idx = np.flatnonzero(bits & BITS["fov"])
        cy, cx = divmod(int(idx[rng.randrange(len(idx))]), W) if len(idx) else (H // 2, W // 2)
        y0 = min(max(cy - rng.randrange(P), 0), H - P); x0 = min(max(cx - rng.randrange(P), 0), W - P)
        b = bits[y0:y0 + P, x0:x0 + P]
        arrs = [features(img)[y0:y0 + P, x0:x0 + P]] + [((b & BITS[k]) > 0).astype(np.float32) for k in ("target", "fov", "thin", "thick", "skeleton")]
        r = rng.randrange(4); arrs = [np.rot90(a, r) for a in arrs]
        if rng.random() < 0.5: arrs = [a[:, ::-1] for a in arrs]
        if rng.random() < 0.5: arrs = [a[::-1] for a in arrs]
        arrs[0] = np.clip(arrs[0] * rng.uniform(0.85, 1.15) + rng.uniform(-0.08, 0.08), -1, 1)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()
        return (t(arrs[0].transpose(2, 0, 1)),) + tuple(t(a)[None] for a in arrs[1:])
