#!/usr/bin/env bash
# Usage: setup_workdir.sh WORKDIR
# Builds the working-directory layout the scripts expect (out/, dl/, runs*/, mb/)
# from the packaged folders, using symlinks. Large inputs (ssoBFT.parquet,
# ssoft, NEOWISE PDS) must be downloaded into WORKDIR/dl yourself: see README.
set -eu
W=${1:?give a work directory}; H=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W/out" "$W/dl/fink" "$W/phys" "$W/mb"
for f in "$H"/data/labels/* "$H"/data/catalogue/* "$H"/data/ztf/ztf_pairs.csv "$H"/results/neo/*; do
  ln -sf "$f" "$W/out/$(basename "$f")"; done
ln -sfn "$H/data/fink/neo" "$W/dl/fink/neo"; ln -sfn "$H/data/fink/mba" "$W/dl/fink/mba"
ln -sf "$H/data/ztf/ztf_phase_fits.csv" "$W/phys/ztf_phase_fits.csv"
for f in "$H"/results/mainbelt/*; do ln -sf "$f" "$W/mb/$(basename "$f")"; done
ln -sfn "$H/models/runs1_catalogue_ablations" "$W/runs"
ln -sfn "$H/models/runs2_catalogue_only" "$W/runs2"
ln -sfn "$H/models/runs3_ztf" "$W/runs3"
ln -sfn "$H/models/runs4_pair" "$W/runs4"
ln -sfn "$H/models/runs5_phys" "$W/runs5"
ln -sfn "$H/models/runs_orbit" "$W/runs_orbit"
ln -sfn "$H/models/runs7_summary" "$W/runs7"
ln -sfn "$H/models/runs8_crossfit" "$W/runs8"
echo "work directory ready: $W"
echo "still needed in $W/dl: ssoBFT.parquet, ssoft/ssoft_shg1g2.parquet (ZTF variant), neowise_pds/ (labels)"
