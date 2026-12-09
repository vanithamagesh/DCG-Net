# Synthetic benchmark

Predictor: oracle (blurred ground truth + noise + missed segments, 8 samples). 40 clips x 75 frames (256 x 256), 256 particles; half of the clips have venous pulsation.
These are simulated clips (procedural fundus images), not real video.

| Registration | value |
|---|---|
| median corner error, SMC (px) | 1.11 |
| median corner error, no registration (px) | 18.22 |
| 90th percentile error, SMC (px, median over clips) | 2.20 |
| frames registered within 2 px | 77.8% |
| clips with median error <= 2 px | 90.0% |

| Segmentation (reference frame) | single frame | fused (SMC) |
|---|---|---|
| average precision | 0.9741 | 0.9764 |
| Dice at best threshold | 0.9164 | 0.9187 |

Fused AP higher than single-frame AP in 72% of clips.
Error-detection AUROC of the uncertainty maps: temporal 0.952, epistemic 0.946.

| SVP detection (stratified k-fold CV, k <= 5) | value |
|---|---|
| AUROC | 0.860 (95% CI 0.717-0.970) |
| accuracy at 0.5 | 82.5% |
| Brier score | 0.140 |
| ECE | 0.173 |
| median heart-rate error, SVP clips (Hz) | 0.078 |

Mean run time 3.2 s per clip (CPU).
