#!/usr/bin/env bash
# Usage: run_all.sh DATASET.pt OUTDIR [CONFIGS] [SEEDS] [PREFIX]
#   trains each config for each seed, two jobs at a time
#   defaults: all five configs, seeds "0 1 2", no prefix
set -u
DATA=$1; OUT=$2
CONFIGS=${3:-"full orbit_only single_gauss no_hnoise no_pretrain"}
SEEDS=${4:-"0 1 2"}; PREFIX=${5:-}
mkdir -p "$OUT"
HERE=$(cd "$(dirname "$0")" && pwd)
for seed in $SEEDS; do for cfg in $CONFIGS; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do sleep 5; done
  python3 "$HERE/train.py" --data "$DATA" --config "$cfg" --seed "$seed" --threads 2 \
      --out "$OUT/${PREFIX}${cfg}_s${seed}" > /dev/null 2>&1 &
done; done
wait
echo done
