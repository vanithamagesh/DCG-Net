#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-runs_gpu}
RES=${RES:-1024}
PATCH=${PATCH:-512}
BATCH=${BATCH:-8}
STEPS=${STEPS:-12000}
SEEDS=${SEEDS:-"1 2 3"}
VIDEO_RES=${VIDEO_RES:-512}
INIT=${INIT:-weights/dcgnet_drive_seed1.pt}
python scripts/rvd_prepare.py --root data/rvd --videos eval
W=""
for s in $SEEDS; do
  [ -f "$OUT/hires_seed$s/history.json" ] || python scripts/rvd_keyframes.py finetune --cache data/rvd/cache --max-side "$RES" --patch "$PATCH" --batch "$BATCH" --steps "$STEPS" --lr 1e-3 --val-every 1000 --workers 2 --seed "$s" --init "$INIT" --out "$OUT/hires_seed$s"
  W="$W $OUT/hires_seed$s/model.pt"
done
python scripts/rvd_keyframes.py eval --mode tta --ensemble --max-side "$RES" --weights $W --out "$OUT/keyframes_hires_tta.json"
[ -f "$OUT/video_model/history.json" ] || python scripts/rvd_keyframes.py finetune --cache data/rvd/cache --max-side "$VIDEO_RES" --patch 256 --batch 8 --steps 3000 --lr 1e-3 --val-every 500 --workers 2 --init "$INIT" --out "$OUT/video_model"
python scripts/rvd_video.py run --split validation --weights "$OUT/video_model/model.pt" --max-side "$VIDEO_RES" --mc 5 --out "$OUT/video_val"
python scripts/rvd_video.py run --split testing --weights "$OUT/video_model/model.pt" --max-side "$VIDEO_RES" --mc 5 --out "$OUT/video_test"
python scripts/rvd_video.py summarize --out "$OUT/video_test" --fit-on "$OUT/video_val"
