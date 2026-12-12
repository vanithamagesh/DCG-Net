#!/usr/bin/env bash
# Usage: run_all.sh DATASET.pt OUTDIR   -- trains every config for seeds 0-2, two jobs at a time
set -u
DATA=$1; OUT=$2; mkdir -p "$OUT"
HERE=$(cd "$(dirname "$0")" && pwd)
jobs_list=()
for seed in 0 1 2; do for cfg in full orbit_only single_gauss no_hnoise no_pretrain; do
  jobs_list+=("$cfg $seed"); done; done
for j in "${jobs_list[@]}"; do
  set -- $j
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do sleep 5; done
  python3 "$HERE/train.py" --data "$DATA" --config "$1" --seed "$2" --threads 2 \
      --out "$OUT/$1_s$2" > /dev/null 2>&1 &
done
wait
echo done
