# Published results to compare against (from the papers provided)

## SVP detection

| Paper | Data | Protocol | Result |
|---|---|---|---|
| Sheng, Yu, Li, Golzan. *Context-Based Masking for Spontaneous Venous Pulsations Detection* (STC Masking). AI 2023, LNAI 14471, pp. 520–532 | RVD: 635 videos, 1800 × 1800 | Their own 7:1:2 train/val/test split, not the official RVD split. The test clips are cut using the temporal SVP annotations. | ROC AUC on test (Fig. 6): plain I3D 0.56, TSN 0.51, VTN 0.46, X3D 0.53. With STC Masking: I3D 0.74, TSN 0.71, VTN 0.74, X3D 0.75. PR AUC with STC: 0.74–0.81. |
| Panahi et al. *Autonomous assessment of spontaneous retinal venous pulsations in fundus videos using a deep learning framework* (U3D-Net). Sci Rep 13:14445 (2023) | Private: 185 videos, 113 participants, Marsden Eye Clinic; benchtop, 30 fps, 46/60° | 5-fold cross-validation | 3D Inception: sensitivity 90 ± 8%, specificity 82 ± 9%, precision 76 ± 13%, accuracy 84 ± 5%, F1 81 ± 6%, mean ROC AUC 96.2% (not RVD, so not directly comparable) |

## Video stabilisation

| Paper | Method | Evaluation |
|---|---|---|
| Sheng et al. *Autonomous Stabilization of Retinal Videos for Streamlining Assessment of SVP*. EMBC 2023 | Faster R-CNN optic-disc detection, jitter filtering, then noise-aware template matching. Crops a 640 × 640 region around the disc from the 1800 × 1800 RVD-type videos. | Variance of optical flow, and a user study (25 subjects, 20 videos). Compared with ImageJ and Adobe Premiere. No registration error or segmentation numbers. |

## Vessel segmentation on RVD

| Paper | Task | RVD result |
|---|---|---|
| Fhima et al. *Enhancing Retinal Vessel Segmentation Generalization via Layout-Aware Generative Modelling* (RLAD), arXiv:2503.01190 | Artery/vein segmentation, mean of artery and vein Dice; RVD used as out-of-distribution data (1270 frames) | RVDSwin-L (from the RVD paper, trained on RVD) 53.0. Zero-shot: Little W-Net 34.7, Automorph 34.1, VascX 42.6, LUNet 35.2, DinoV2-small 45.4 (with RLAD 46.7), RETFound 42.5 (46.4), SwinV2-tiny 44.1 (46.3), SwinV2-large 48.2 (48.2). clDice on RVD up to about 47. |

These are artery/vein scores. Our task here is binary vessel segmentation, so the numbers are not directly comparable. The binary-vessel benchmark tables from the RVD paper (Khan et al., NeurIPS 2023) are still needed.

## RVD paper: official benchmark

Khan, Sheng, Zhang et al. *RVD: A Handheld Device-Based Fundus Video Dataset for Retinal Vessel Segmentation*. NeurIPS 2023 Datasets and Benchmarks.

**Split.** 517 training + validation videos and 118 test videos, divided by patient. The released split is 485 training, 32 validation and 118 test videos (two annotated keyframes each).

**Segmentation metrics.** mIoU, mAcc and mFscore, averaged over the two classes (background and vessel), in the MMSegmentation convention, on full 1800 × 1800 images. Because background scores about 98–99%, mFscore ≈ (vessel F1 + background F1) / 2.

Binary vessel segmentation, Table 2 (mean ± SD over 3 splits):

| Method | mIoU | mAcc | mFscore |
|---|---|---|---|
| DeepLabV3 UNet | 66.59 ± 0.6 | 72.92 ± 1.0 | 76.67 ± 0.9 |
| DeepLabV3 ResNet101 | 62.89 ± 0.7 | 71.45 ± 1.0 | 78.45 ± 1.3 |
| Mask2Former ResNet101 | 70.74 ± 0.3 | 78.78 ± 0.3 | 79.99 ± 0.3 |
| Mask2Former Swin-B-1k | 71.20 ± 0.6 | 78.74 ± 0.9 | 80.38 ± 0.6 |
| Mask2Former Swin-L (best) | 74.09 ± 3.0 | 78.70 ± 0.9 | 80.63 ± 0.4 |

Domain gap, Table 4 (binary). Models trained on DRIVE and tested on RVD reach mIoU 62.2–68.4 (Mask2Former Swin-B-22k: 68.36). Models trained on CHASE_DB1 and tested on RVD reach 62.2–70.5.

SVP recognition and localisation, Table 3 (official test set):

| Method | Acc | AUROC | Recall | F-mAP | V-mAP | mIoU |
|---|---|---|---|---|---|---|
| LRCN | 52.68 | 56.79 | 45.00 | 64.62 | 59.06 | 50.62 |
| I3D | 60.71 | 61.83 | 61.67 | 67.49 | 60.63 | 51.89 |
| X3D | 52.68 | 51.60 | 75.00 | 61.12 | 52.60 | 50.53 |
| TSN | 50.89 | 64.39 | 30.00 | 67.60 | 56.85 | 50.89 |
| VTN (best AUROC) | 58.93 | 65.58 | 86.67 | 68.08 | 57.64 | 51.25 |

**Targets.**
- Binary segmentation: beat mIoU 74.09 / mFscore 80.63, computed with the same two-class, full-resolution protocol (`rvd_protocol_full_resolution` in `results/rvd/keyframes_*.json`).
- SVP recognition: beat AUROC 65.58 (official split), and the 0.75 of STC Masking (its own split).

**Resolution ceiling.** Our CPU runs predict at 512 px. The ground truth itself, shrunk to 512 px and scaled back to 1800 px, gives vessel F1 94.1 and mFscore 96.9. That is the ceiling this resolution imposes.
