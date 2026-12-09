import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/8287928/files/{}/content"
PARTS = [f"videos_part{i}.zip" for i in range(10)]


def download(name, dest):
    for _ in range(6):
        if subprocess.call(["curl", "-sS", "-L", "-C", "-", "--retry", "5", "-o", str(dest), URL.format(name)]) == 0:
            return True
    return False


def extract_labels(z, root):
    with zipfile.ZipFile(z) as f:
        for m in f.namelist():
            if m.endswith("/"):
                continue
            rel = m.split("/", 1)[1]
            if rel.startswith("Spatial/images/") or rel.startswith("Spatial/masks/Binary/") or not rel.endswith(".png"):
                out = root / "Labels" / rel; out.parent.mkdir(parents=True, exist_ok=True)
                with f.open(m) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    meta = root / "meta"; meta.mkdir(exist_ok=True)
    pairs = {"Spatial/metadata": "spatial", "Temporal": "temporal", "video_information": "video_information"}
    for a, b in pairs.items():
        if (root / "Labels" / a).exists() and not (meta / b).exists():
            shutil.copytree(root / "Labels" / a, meta / b)


def extract_videos(z, root, keep):
    out = root / "videos"; out.mkdir(exist_ok=True); n = 0
    with zipfile.ZipFile(z) as f:
        for m in f.namelist():
            b = os.path.basename(m)
            if b.endswith(".avi") and (keep is None or b in keep):
                with f.open(m) as src, open(out / b, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
    return n


def fetch(name, zips, own):
    if own and (Path(own) / name).exists():
        return Path(own) / name, False
    z = zips / name
    return (z, True) if download(name, z) else (None, False)


def main():
    ap = argparse.ArgumentParser(description="Download RVD (Zenodo record 8287928, CC BY-NC-ND 4.0) and unpack it into data/rvd.")
    ap.add_argument("--root", default="data/rvd")
    ap.add_argument("--videos", default="eval", choices=["none", "eval", "all"],
                    help="eval: keep only the official validation and test videos; all: keep every video")
    ap.add_argument("--zips", help="folder that already holds Labels.zip and videos_partN.zip; files found there are not downloaded")
    ap.add_argument("--keep-zips", action="store_true")
    a = ap.parse_args(); root = Path(a.root); zips = root / "zips"; zips.mkdir(parents=True, exist_ok=True)
    if not (root / "Labels" / "Spatial" / "images").exists():
        z, mine = fetch("Labels.zip", zips, a.zips)
        if z is None:
            sys.exit("Labels.zip is missing and its download failed")
        extract_labels(z, root)
        if mine and not a.keep_zips:
            z.unlink()
    if a.videos == "none":
        return
    keep = None
    if a.videos == "eval":
        sp = root / "meta" / "spatial"
        keep = set(json.load(open(sp / "testing.json"))) | set(json.load(open(sp / "validation.json")))
        if all((root / "videos" / v).exists() for v in keep):
            print("validation and test videos already present"); return
    for name in PARTS:
        z, mine = fetch(name, zips, a.zips)
        if z is None:
            print("missing:", name); continue
        print(name, "videos extracted:", extract_videos(z, root, keep), flush=True)
        if mine and not a.keep_zips:
            z.unlink()


if __name__ == "__main__":
    main()
