# dcgvideo: Monte Carlo methods for handheld fundus video

`dcgvideo` extends DCG-Net from still images to smartphone fundus video (for example the RVD dataset).
It has four parts:
- a Monte Carlo simulator that turns still images into labelled video;
- MC-dropout uncertainty for each frame;
- particle-filter registration that fuses frames into one vessel map with uncertainty;
- vein-width tracking near the optic disc, to detect spontaneous venous pulsation (SVP).

The original DCG-Net code and released weights are unchanged. The only addition to the model is an optional
`DCGNet(p_drop=...)`, which is off by default.

## Layout

```
dcgnet/uq.py              MC dropout, MC test-time augmentation, ensembles; ECE, Brier, error-detection AUROC, risk-coverage
dcgvideo/geometry.py      similarity transforms (numpy and torch), warping
dcgvideo/sim/             vessels.py (procedural fundus), motion.py (camera paths, fit to real motion),
                          optics.py (blur, vignetting, glare, noise, JPEG), pulse.py (venous pulsation), synth.py (clips)
dcgvideo/smc/             likelihood.py (chamfer), filter.py (annealed particle filter + rescue), refine.py (ICP move),
                          fusion.py (uncertainty-weighted fusion), pipeline.py (VideoSMC)
dcgvideo/svp/             disc.py, width.py (soft vein width along normals), spectral.py (Lomb-Scargle,
                          permutation test), classifier.py (features from Monte Carlo draws, logistic regression)
dcgvideo/train.py         S1 pretraining: still patches + synthetic clips + temporal-consistency loss
dcgvideo/io.py            video/frame-folder reading, clip manifest (CSV)
dcgvideo/metrics.py       Dice, clDice, flicker, hierarchical bootstrap
scripts/demo_video.py     end-to-end demo on a synthetic clip (no data needed)
scripts/ablate.py         ablation of the SMC components on synthetic clips (no data needed)
scripts/synthetic_benchmark.py  full synthetic benchmark: registration, segmentation, uncertainty, SVP (no data needed)
scripts/run_synthetic.sh  runs the tests, the demo, the synthetic benchmark and the ablation into results/
scripts/make_synth.py     render a fixed synthetic clip set
scripts/train_video.py    S1 pretraining, S2 fine-tuning on annotated video frames
scripts/make_manifest.py  build the clip manifest for a video dataset
scripts/run_smc.py        run the pipeline on every clip of a manifest
scripts/svp_eval.py       SVP detection with patient-grouped cross-validation
tests/                    pytest suite (python -m pytest -q tests)
```

## Method in brief

1. **Per-frame uncertainty.** DCG-Net with spatial dropout gives T Monte Carlo samples per frame:
   mean, variance, entropy and mutual information (`dcgnet.uq`).
2. **Registration with Sequential Monte Carlo.** Each particle is a similarity transform from the frame to the
   reference frame. The likelihood is a truncated chamfer distance between the frame's vessel centreline and the
   centreline of the running fused map, with each point weighted by its certainty.
   - **Proposals** are heavy-tailed, to follow saccades.
   - **Annealing:** the likelihood is tempered, and the truncation narrows from coarse to fine.
   - **Rescue:** a grid search re-seeds the particles when the registration cost exceeds a gate.
   - **ICP move:** a trimmed, weighted ICP step refines the particle cloud.
3. **Fusion.** Frames that pass the gate are pooled on a canvas with weights from frame quality and inverse
   variance. The reference frame is weighted more heavily, so that errors cannot accumulate. Outputs:
   - fused probability;
   - epistemic variance (from the network);
   - temporal/registration variance;
   - coverage.
4. **SVP.** Vein cross-sections are placed near the disc on the reference frame and followed through the video.
   Each Monte Carlo draw pairs one dropout sample with one particle drawn by weight, and gives one vein-width
   series. For each series:
   - the Lomb–Scargle peak in the cardiac band (0.8–2 Hz);
   - a block-permutation p-value;
   - the band-passed amplitude.

   These features feed a logistic regression that gives P(SVP). The spread across draws gives intervals,
   for example a 95% interval on pulse amplitude.

## Quick start (no data)

```bash
pip install -r requirements.txt
python -m pytest -q tests
bash scripts/run_synthetic.sh
```

`run_synthetic.sh` writes:
- `results/demo/` (`demo.png`, `summary.json`);
- `results/synthetic/` (`results.md`, `results.json`, `per_clip.csv`, `figures/`);
- `results/ablation/` (`ablation.md`, `ablation.json`).

It takes about 15 minutes on a 4-core CPU.

## With data

```bash
# S1: pretrain on still images plus synthetic clips (GPU recommended)
python scripts/train_video.py s1 --data data/sgl/dataset --stare data/stare --procedural 50 --out runs_video/s1
# Manifest for the video dataset; check the matching rules against the release you downloaded
python scripts/make_manifest.py --videos data/rvd/videos --masks data/rvd/masks --labels data/rvd/labels.csv --out data/rvd/manifest.csv
# S2: fine-tune on the annotated frames; use --test-clinic for leave-one-clinic-out
python scripts/train_video.py s2 --manifest data/rvd/manifest.csv --init runs_video/s1/model.pt --out runs_video/s2
python scripts/run_smc.py --manifest data/rvd/manifest.csv --weights runs_video/s2/model.pt --out runs_smc
python scripts/svp_eval.py --manifest data/rvd/manifest.csv --runs runs_smc --out runs_smc/svp.json
```

**RVD loader:** the loader for RVD has not been checked against the actual release. `dcgvideo.io` reads
any clip listed in the manifest, and `make_manifest.py` matches files by name. Both may need adjusting to
RVD's folder and label format once the data is downloaded.

## Status

Tested on synthetic clips only (procedural fundus images, with the corrupted-ground-truth "oracle" predictor
standing in for the network):

| Component | Result on synthetic clips |
|---|---|
| Registration | median error about 1 px where plain alignment is off by 8–25 px |
| Recovery after saccades | recovers from saccades of up to about 50 px |
| Fusion | improves average precision over a single frame when registration error is ≤ 1–1.5 px; does not when it is larger |
| SVP | recovers the simulated heart rate |

With real video, and with a DCG-Net model trained for that kind of video, these components have **not**
been validated. In particular, the defaults for `SMCConfig` (beta, tau, gates, anchor weight) were tuned
only on synthetic data.
