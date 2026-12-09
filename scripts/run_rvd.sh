#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
INIT=${INIT:-weights/dcgnet_drive_seed1.pt}
STEPS=${STEPS:-1500}
python scripts/rvd_prepare.py --root data/rvd --videos eval
python scripts/rvd_keyframes.py finetune --init "$INIT" --steps "$STEPS" --out runs_rvd/finetune
python scripts/rvd_keyframes.py eval --mode tta --weights weights/dcgnet_drive_seed1.pt weights/dcgnet_chase_seed1.pt runs_rvd/finetune/model.pt --out results/rvd/keyframes_tta.json
python scripts/rvd_keyframes.py eval --mode mc --mc 8 --weights runs_rvd/finetune/model.pt --out results/rvd/keyframes_mc.json
THR=$(python -c "import json; print(list(json.load(open('results/rvd/keyframes_mc.json')).values())[0]['threshold'])")
python scripts/rvd_video.py run --weights runs_rvd/finetune/model.pt --threshold "$THR" --out results/rvd/video
