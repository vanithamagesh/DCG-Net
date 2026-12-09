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
