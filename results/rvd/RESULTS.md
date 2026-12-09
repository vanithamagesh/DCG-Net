# RVD results (final protocol)

All numbers are measured on the official RVD split with the code in this repository. CPU only, network fine-tuned at 512 px, videos processed at 384 px.

## Keyframe segmentation, 236 test keyframes (official two-class metrics, full resolution)

| Model | mIoU | mAcc | mFscore |
|---|---|---|---|
| Trained on DRIVE only (no RVD training) | 65.58 | 75.34 | 74.84 |
| Trained on CHASE_DB1 only (no RVD training) | 66.70 | 77.21 | 76.03 |
| Fine-tuned on RVD, flip averaging | 69.60 | 80.48 | 78.92 |
| Fine-tuned on RVD, 8 Monte Carlo dropout passes | 69.50 | 80.63 | 78.83 |
| Best published (Mask2Former Swin-L) | 74.09 | 78.70 | 80.63 |

Files: `keyframes_zeroshot_tta.json`, `keyframes_finetuned_tta.json`, `keyframes_finetuned_mc.json`.

## Video, 118 test videos (`video_final/summary.json`)

| Measure | Single frame | Stabilise, then fuse | Particle-filter fusion |
|---|---|---|---|
| Dice | 0.617 | 0.454 | 0.601 |
| clDice | 0.655 | 0.435 | 0.625 |
| Average precision | 0.665 | 0.475 | 0.643 |
| AUC | 0.954 | 0.920 | 0.953 |
| Expected calibration error | 0.0181 | 0.0156 | 0.0145 |
| Brier score | 0.0280 | 0.0328 | 0.0274 |

Fusion does not improve keyframe accuracy. It improves calibration (lower error in 91% of videos).

## Label transfer (registration check on real video)

Keyframe vessels predicted from the other frames only. Average precision: no registration 0.248, ECC 0.362, particle filter 0.617, keyframe itself 0.660 (58 test videos). Validation, 32 videos: 0.246, 0.445, 0.649, 0.706.

## SVP recognition, 118 test videos (`svp_profiles_final_all118.json`)

| Method | AUROC (95% CI) |
|---|---|
| Median over Monte Carlo draws, training-free | 0.46 (0.35 to 0.56) |
| Logistic regression fitted on validation videos | 0.45 (0.35 to 0.57) |
| Per-cross-section maximum, chosen on validation, training-free | 0.66 (0.56 to 0.76) |
| Best published on the official split (VTN, trained on SVP labels) | 0.656 |

At the validation threshold: accuracy 55.9%, recall 38.2%, specificity 80.0%.

Figures: `figures/`. Reproduce with `scripts/rvd_video.py`, `scripts/rvd_svp_profiles.py` and `scripts/rvd_figures.py`.
