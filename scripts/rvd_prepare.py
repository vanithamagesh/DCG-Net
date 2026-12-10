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
    print(f"downloading {name} from Zenodo (no progress is shown until it finishes)", flush=True)
    for _ in range(6):
        if subprocess.call(["curl", "-sS", "-L", "-C", "-", "--retry", "5", "-o", str(dest), URL.format(name)]) == 0:
            print(f"downloaded {name}: {os.path.getsize(dest) / 1e9:.2f} GB", flush=True)
            return True
    return False


TOP = ("Spatial/", "Temporal/", "video_information/")


def label_path(member):
    hits = [member.find(t) for t in TOP if t in member]
    return member[min(hits):] if hits else None


def extract_labels(z, root):
    with zipfile.ZipFile(z) as f:
        for m in f.namelist():
            rel = label_path(m)
            if rel is None or m.endswith("/"):
                continue
            if rel.startswith("Spatial/images/") or rel.startswith("Spatial/masks/Binary/") or not rel.endswith(".png"):
                out = root / "Labels" / rel; out.parent.mkdir(parents=True, exist_ok=True)
                with f.open(m) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    meta = root / "meta"; meta.mkdir(exist_ok=True)
    pairs = {"Spatial/metadata": "spatial", "Temporal": "temporal", "video_information": "video_information"}
    for a, b in pairs.items():
        if (root / "Labels" / a).exists() and not (meta / b).exists():
            shutil.copytree(root / "Labels" / a, meta / b)


def scan_zips(folder):
    labels, videos = None, []
    for z in sorted(Path(folder).rglob("*.zip")):
        try:
            with zipfile.ZipFile(z) as f:
                names = f.namelist()
        except zipfile.BadZipFile:
            print("not a valid zip (incomplete upload?):", z); continue
        if any(n.endswith("Spatial/metadata/testing.json") for n in names):
            labels = z
        elif any(n.lower().endswith(".avi") for n in names):
            videos.append(z)
    return labels, videos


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


def main():
    ap = argparse.ArgumentParser(description="Unpack RVD (Zenodo record 8287928, CC BY-NC-ND 4.0) into data/rvd, from your own zip files and/or by download.")
    ap.add_argument("--root", default="data/rvd")
    ap.add_argument("--videos", default="eval", choices=["none", "eval", "all"],
                    help="eval: keep only the official validation and test videos; all: keep every video")
    ap.add_argument("--zips", help="folder with your RVD zip files (any names, searched recursively); whatever is missing is downloaded")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--keep-zips", action="store_true")
    a = ap.parse_args(); root = Path(a.root); zips = root / "zips"; zips.mkdir(parents=True, exist_ok=True)
    own_labels, own_videos = scan_zips(a.zips) if a.zips else (None, [])
    if a.zips:
        print("labels zip:", own_labels, "| video zips:", len(own_videos), flush=True)
    if not (root / "Labels" / "Spatial" / "images").exists():
        z = own_labels
        if z is None:
            if a.no_download:
                sys.exit("no labels zip found and --no-download given")
            z = zips / "Labels.zip"
            if not download("Labels.zip", z):
                sys.exit("download of Labels.zip failed")
        print("unpacking labels from", z, flush=True)
        extract_labels(z, root)
        if z != own_labels and not a.keep_zips:
            z.unlink()
    if a.videos == "none":
        return
    keep = None
    if a.videos == "eval":
        sp = root / "meta" / "spatial"
        keep = set(json.load(open(sp / "testing.json"))) | set(json.load(open(sp / "validation.json")))
    complete = lambda: keep is not None and all((root / "videos" / v).exists() for v in keep)
    for z in own_videos:
        if complete():
            break
        print(z.name, "videos extracted:", extract_videos(z, root, keep), flush=True)
    used = {z.name for z in own_videos}
    for name in PARTS:
        if complete() or a.no_download or name in used:
            continue
        z = zips / name
        if not download(name, z):
            print("download failed:", name); continue
        print(name, "videos extracted:", extract_videos(z, root, keep), flush=True)
        if not a.keep_zips:
            z.unlink()
    n = len(list((root / "videos").glob("*.avi"))) if (root / "videos").exists() else 0
    print("videos on disk:", n, "| validation and test complete:", complete() if keep is not None else "n/a")


if __name__ == "__main__":
    main()
