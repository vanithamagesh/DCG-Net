#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
python -m pytest -q tests
python scripts/demo_video.py --out results/demo
python scripts/synthetic_benchmark.py --clips 40 --frames 75 --perm 100 --out results/synthetic
python scripts/ablate.py --clips 10 --frames 40 --out results/ablation
