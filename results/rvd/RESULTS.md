# RVD results (final protocol)

All numbers are measured on the official RVD split with the code in this repository. CPU only, network fine-tuned at 512 px, videos processed at 384 px.

## Keyframe segmentation, 236 test keyframes (official two-class metrics, full resolution)

| Model | mIoU | mAcc | mFscore |
|---|---|---|---|
| Trained on DRIVE only (no RVD training) | 65.58 | 75.34 | 74.84 |
| Trained on CHASE_DB1 only (no RVD training) | 66.70 | 77.21 | 76.03 |
| Fine-tuned on RVD, flip averaging | 69.60 | 80.48 | 78.92 |
| Fine-tuned on RVD at 1,024 px on a GPU, mean of three runs (`gpu_hires/keyframes_hires_tta_table.json`) | 70.04 | 80.91 | 79.34 |
| Ensemble of the three 1,024 px runs | 70.06 | 80.93 | 79.36 |
| U-Net with pretrained ConvNeXt-Small encoder (53.6 M), same protocol, 1,024 px (`gpu_hires/convnext_small_test_table.json`) | 70.22 | 81.06 | 79.51 |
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

## Label transfer (registration check on real video, `video_transfer/summary.json`)

Keyframe vessels predicted from the other frames only. Mean over all 118 test videos.

| Measure | No registration | ECC stabilisation | Particle filter | Keyframe itself |
|---|---|---|---|---|
| Dice | 0.220 | 0.399 | 0.592 | 0.618 |
| clDice | 0.188 | 0.372 | 0.613 | 0.656 |
| Average precision | 0.229 | 0.411 | 0.633 | 0.665 |
| AUC | 0.827 | 0.898 | 0.949 | 0.954 |

The particle filter is better than ECC in 116 of 118 videos on average precision. Validation, 32 videos, average precision: 0.246, 0.445, 0.649, 0.706.

## SVP recognition, 118 test videos (`svp_profiles_final_all118.json`, `svp_profiles_corrected_all118.json`)

| Method | AUROC (95% CI) |
|---|---|
| Median over Monte Carlo draws, training-free | 0.46 (0.35 to 0.56) |
| Logistic regression fitted on validation videos | 0.45 (0.35 to 0.57) |
| Per-cross-section maximum, chosen on validation, training-free (pre-specified) | 0.66 (0.56 to 0.76) |
| Per-cross-section maximum corrected for clip length (false-alarm probability), chosen on validation, added after a first look at the test results | 0.72 (0.63 to 0.81) |
| Best published on the official split (VTN, trained on SVP labels) | 0.656 |

At the validation threshold: pre-specified score accuracy 55.9%, recall 38.2%, specificity 80.0%; length-corrected score accuracy 61.9%, recall 41.2%, specificity 90.0%.

The uncorrected score falls with the number of frames (rank correlation -0.53). On the 102 videos of at least 24 frames the corrected score reaches 0.75 (0.66 to 0.84) (`svp_profiles_corrected_min24.json`).

Figures: `figures/`. Reproduce with `scripts/rvd_video.py`, `scripts/rvd_svp_profiles.py` and `scripts/rvd_figures.py`.

## Software

The numbers in this file and in `results/synthetic` were computed with Python 3.13, PyTorch 2.15, OpenCV 5.1 and NumPy 2.5 on CPU. The synthetic clips are rendered with OpenCV's affine warp, whose interpolation differs slightly between OpenCV 4 and 5, so synthetic values change a little with the OpenCV version. The 40-clip benchmark repeated with OpenCV 4.14 is in `results/synthetic_opencv4`: median registration error 1.07 px for the particle filter (1.11 with OpenCV 5) and 4.69 px for ECC (4.69).

## Pixel-level analysis (`analysis/`, `scripts/rvd_analysis.py`, `scripts/paper_figures.py`)

Keyframes, 236 test keyframes at 512 px: per-image F1 median 59.0% (10th to 90th percentile 46.9 to 69.5%). Vessels at most 2 px wide hold 39% of the vessel pixels, are detected 42% of the time and account for 60% of the missed pixels. Setting aside the 20% most uncertain pixels lowers the error rate from 4.2% to 0.55% (predictive entropy).

Video, 40 test videos (39 drawn at random and the example video), pooled over pixels: calibration error in 20 bins 0.0179 single frame, 0.0143 particle-filter fusion, 0.0097 stabilise-then-fuse. The gain of fusion is in the pixels with probability above 0.5 (overconfidence 0.21 for the single frame, 0.16 after fusion).

GPU training at 1024 px (three seeds, `gpu_hires/training_log.json`): validation F1 62.90, 62.92, 62.96%, against 62.17% for the CPU model at 512 px. Test results: 70.05, 70.04 and 70.04% mIoU.

## Learned SVP classifier (training videos, pre-specified protocol)

Training: 484 of 485 training videos (registration failed on 0009), 253 with SVP; 22 pipeline features, clinic and device excluded.
Selection by 5 x 5-fold cross-validation on training only: logistic regression AUROC 0.652 (SD 0.014), gradient boosting 0.640 (SD 0.022); logistic selected, threshold 0.582 (balanced accuracy on out-of-fold predictions).
Validation (32 videos, independent check): AUROC 0.854 (0.692 to 0.980), accuracy 75.0%, recall 46.2%, specificity 94.7%.
Test (118 videos, scored once): AUROC 0.675 (0.578 to 0.767); 102 clips of at least three seconds 0.718 (0.624 to 0.809); accuracy 61.9%, recall 35.3%, specificity 98.0%, precision 96.0% (25 flagged, 24 correct).
Largest coefficients: despiked_fap and profile_peak_fap (the length-corrected scores). Full output in results/rvd/svp_learned.json.
