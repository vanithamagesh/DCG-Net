import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcgvideo.io import IMG_EXT, ClipRecord, write_manifest

VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--masks"); ap.add_argument("--labels")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out).resolve(); root = out.parent
    vids = sorted(p for p in Path(a.videos).rglob("*") if p.suffix.lower() in VID_EXT)
    vids += sorted(p for p in Path(a.videos).rglob("*") if p.is_dir() and any(q.suffix.lower() in IMG_EXT for q in p.iterdir()))
    masks = {p.stem: p for p in Path(a.masks).rglob("*") if p.suffix.lower() in IMG_EXT} if a.masks else {}
    labels = {}
    if a.labels:
        with open(a.labels, newline="") as f:
            labels = {r["clip_id"]: r for r in csv.DictReader(f)}
    rel = lambda p: str(Path(p).resolve().relative_to(root)) if str(Path(p).resolve()).startswith(str(root)) else str(Path(p).resolve())
    recs = []
    for v in vids:
        cid = v.stem if v.is_file() else v.name; lab = labels.get(cid, {})
        num = lambda k, f: f(lab[k]) if lab.get(k) not in (None, "") else None
        recs.append(ClipRecord(cid, rel(v), rel(masks[cid]) if cid in masks else None, num("ann_frame", int), num("svp", int),
                               lab.get("patient") or None, lab.get("clinic") or None, num("fps", float) or 25.0))
    write_manifest(out, recs)
    print(f"{len(recs)} clips, {sum(r.mask is not None for r in recs)} with masks, {sum(r.svp is not None for r in recs)} with SVP labels -> {out}")


if __name__ == "__main__":
    main()
