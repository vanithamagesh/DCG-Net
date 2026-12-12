# Medical Image Analysis experiments

Protocol unchanged: 64 frames, stride 3, 384 px, three dropout passes, 256 particles, seed 0, runs_rvd/finetune/model.pt, threshold 0.36.

## A1. Refinement safeguard

`icp_refine` rejects a step whose transform is not finite, is reflected or degenerate, or has |rotation| > 0.6 rad or |log-scale| > 0.32; the last accepted transform is kept. Unit test added; suite 22 passed. Rerun of test video 0003 reproduces the committed transforms, widths and metrics exactly. Run time: under one minute (tests 19 s).

## A3. SVP rescoring at 25 fps (on the committed, pre-safeguard width series)

The video files declare 30 fps (63 test, 19 validation, 280 training videos) or 24 fps (56, 14, 202); two training videos declare 25 fps. The dataset record states 25 fps for all videos. All analyses below repeat the published protocol with 25 fps in place of the file rate. The learned classifier here used the six draw features as stored, at the file rate; the safeguard version below recomputes them at 25 fps. The repeat on the safeguard series is in the section \"A3 on the safeguard series\".

| Test videos (118) | File rate (published) | 25 fps |
|---|---|---|
| Six summaries: selected on validation | maximum (val 0.808) | maximum (val 0.808) |
| Selected summary: test AUROC | 0.659 (0.556 to 0.755) | 0.655 (0.553 to 0.752) |
| Its validation threshold; accuracy / recall / specificity | 0.347; 55.9 / 38.2 / 80.0 | 0.346; 56.8 / 38.2 / 82.0 |
| Adjusted (false-alarm) score: test AUROC | 0.724 (0.628 to 0.814) | 0.713 (0.614 to 0.804) |
| Its validation threshold; accuracy / recall / specificity | 1.718; 61.9 / 41.2 / 90.0 | 1.648; 62.7 / 41.2 / 92.0 |
| Learned classifier: training CV AUROC (logistic / boosting) | 0.652 / 0.640 | 0.605 / 0.583 |
| Learned classifier: validation AUROC | 0.854 | 0.818 |
| Learned classifier: test AUROC | 0.675 (0.578 to 0.767) | 0.691 (0.594 to 0.782) |
| Learned classifier at its threshold: accuracy / recall / specificity / precision | 61.9 / 35.3 / 98.0 / 96.0 | 62.7 / 45.6 / 86.0 / 81.6 |

Run time: 7 min (training-free scores, both rates) and 7 min (classifier, develop and test). Files: `A3/presafeguard_*.json`, `A3/A3_presafeguard_per_video_test.csv`.

## A2. Video experiments rerun with the safeguard

| Split | Videos | Errors | Videos with rejected steps | Rejected steps | Mean seconds per video (all methods) |
|---|---|---|---|---|---|
| validation | 32 | 0 | 2 | 4 | 250 |
| testing | 118 | 0 | 4 | 113 | 205 |

Test videos, means (new run; committed run in brackets):

| Map | Label-transfer AP | Label-transfer Dice | Keyframe Dice | Keyframe ECE |
|---|---|---|---|---|
| single | 0.6649 (0.6650) | 0.6182 (0.6179) | 0.6180 (0.6177) | 0.0181 (0.0180) |
| pf | 0.6332 (0.6333) | 0.5915 (0.5916) | 0.6000 (0.6004) | 0.0143 (0.0145) |
| ecc | 0.4116 (0.4114) | 0.3982 (0.3985) | 0.4545 (0.4539) | 0.0155 (0.0156) |
| none | 0.2294 (0.2295) | 0.2196 (0.2203) |  |  |

Keyframe rows: single = single frame, pf = particle-filter fusion, ecc = stabilise-then-fuse.

Reproducibility. The new transforms differ from the committed ones in most videos: in 106 of 118 test videos at least one frame moved by more than 1 px (median of the per-video maximum 1.95 px), in 11 by more than 5 px. Two causes, both amplified by the particle filter. (1) The committed runs (`scripts/rvd_video.py`) created the dropout predictor once per worker process, and the seed of each frame's dropout masks was a running count of all frames that process had predicted, so the masks of a video depended on which videos the same worker had processed before it; the new runs create the predictor per video, so each video is reproducible on its own (test video 0003, the first video of its worker in the committed run, is reproduced exactly). (2) The committed runs used four CPU threads, these one; this changes the network output by up to 1.8e-7. The aggregate metrics are unchanged to the third decimal. The largest differences are in the videos where the safeguard fired (isolated below).

Safeguard isolated (same predictions, same thread count, safeguard on and off):

| Video | Split | Rejected steps | Max |rotation| on / off (rad) | Max |log-scale| on / off | Transfer AP on / off | Fused keyframe Dice on / off |
|---|---|---|---|---|---|---|
| 0312 | testing | 59 | 0.575 / run failed | 0.320 / run failed | not comparable | 0.164 / run failed (_LinAlgError('linalg.inv: (Batch element 0): The diagonal el) |
| 0299 | testing | 21 | 0.590 / 1.000 | 0.320 / 1.406 | 0.584 / 0.571 | 0.594 / 0.594 |
| 0347 | testing | 2 | 0.014 / 0.698 | 0.013 / 1.231 | 0.676 / 0.576 | 0.600 / 0.525 |
| 1027 | testing | 31 | 0.169 / 0.205 | 0.319 / 1.007 | 0.605 / 0.582 | 0.647 / 0.614 |
| 0288 | validation | 3 | 0.091 / 2.750 | 0.080 / 67.946 | 0.713 / 0.716 | 0.659 / 0.666 |
| 0111 | validation | 1 | 0.056 / 1.820 | 0.146 / 68.158 | 0.074 / 0.085 | 0.052 / 0.099 |

Files: `A2_rerun_with_safeguard.json`, `A2_per_video.csv`, `A2_thread_count_differences.json`, `A2_safeguard_isolation.jsonl`, raw rows in `raw/`.

## A4. Patients and patient-clustered confidence intervals

The released RVD labels contain no patient identifier; the dataset record gives only the total (415 patients, 264 male, 151 female). Exact patient counts per split cannot be derived. As an approximation we group videos into proxy patients: maximal runs of video identifiers at most 5 apart with the same clinic, sex, diagnosis, device and split. This gives 426 groups in total (more than the true 415, so the grouping under-merges and the clustered intervals are, if anything, too narrow): training 282 groups for 485 videos, validation 32 for 32, test 112 for 118.

| Comparison | Mean A | Mean B | A − B | 95% CI (proxy-patient clustered) | 95% CI (video) | A better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| transfer_ap_pf_vs_ecc | 0.6332 | 0.4116 | 0.2216 | 0.1961 to 0.2478 | 0.1966 to 0.2464 | 0.98 | < 1e-4 |
| transfer_ap_pf_vs_none | 0.6332 | 0.2294 | 0.4038 | 0.3793 to 0.4280 | 0.3782 to 0.4279 | 0.99 | < 1e-4 |
| transfer_ap_pf_vs_single | 0.6332 | 0.6649 | -0.0317 | -0.0389 to -0.0250 | -0.0389 to -0.0249 | 0.15 | < 1e-4 |
| transfer_dice_pf_vs_ecc | 0.5915 | 0.3982 | 0.1933 | 0.1653 to 0.2213 | 0.1663 to 0.2208 | 0.98 | < 1e-4 |
| transfer_dice_pf_vs_none | 0.5915 | 0.2196 | 0.3719 | 0.3457 to 0.3968 | 0.3468 to 0.3953 | 0.99 | < 1e-4 |
| transfer_dice_pf_vs_single | 0.5915 | 0.6182 | -0.0267 | -0.0337 to -0.0209 | -0.0339 to -0.0206 | 0.14 | < 1e-4 |
| fused_vs_single_dice | 0.6000 | 0.6180 | -0.0180 | -0.0242 to -0.0130 | -0.0245 to -0.0130 | 0.15 | < 1e-4 |
| fused_vs_stabilized_dice | 0.6000 | 0.4545 | 0.1455 | 0.1210 to 0.1718 | 0.1222 to 0.1711 | 0.97 | < 1e-4 |
| fused_vs_single_cldice | 0.6238 | 0.6541 | -0.0303 | -0.0389 to -0.0235 | -0.0382 to -0.0235 | 0.13 | < 1e-4 |
| fused_vs_stabilized_cldice | 0.6238 | 0.4359 | 0.1879 | 0.1609 to 0.2170 | 0.1622 to 0.2150 | 0.97 | < 1e-4 |
| fused_vs_single_ap | 0.6427 | 0.6646 | -0.0218 | -0.0275 to -0.0167 | -0.0276 to -0.0165 | 0.21 | < 1e-4 |
| fused_vs_stabilized_ap | 0.6427 | 0.4757 | 0.1671 | 0.1470 to 0.1879 | 0.1468 to 0.1874 | 0.98 | < 1e-4 |
| fused_vs_single_ece | 0.0143 | 0.0181 | -0.0037 | -0.0042 to -0.0032 | -0.0043 to -0.0032 | 0.94 | < 1e-4 |
| fused_vs_stabilized_ece | 0.0143 | 0.0155 | -0.0012 | -0.0023 to 0.0000 | -0.0023 to 0.0000 | 0.49 | 0.3384 |
| fused_vs_single_brier | 0.0274 | 0.0280 | -0.0006 | -0.0009 to -0.0003 | -0.0009 to -0.0003 | 0.69 | < 1e-4 |
| fused_vs_stabilized_brier | 0.0274 | 0.0327 | -0.0053 | -0.0064 to -0.0044 | -0.0064 to -0.0044 | 0.94 | < 1e-4 |

SVP AUROC on the test videos (committed series):

| Score | AUROC | 95% CI clustered | 95% CI video |
|---|---|---|---|
| max_peak_file_fps | 0.6594 | 0.5606 to 0.7545 | 0.5537 to 0.7530 |
| adjusted_file_fps | 0.7243 | 0.6278 to 0.8132 | 0.6294 to 0.8075 |
| learned_file_fps | 0.6753 | 0.5813 to 0.7687 | 0.5717 to 0.7688 |

Run time: 22 s. Files: `A4_patients_and_clustered_ci.json`, `A4_per_video.csv` (proxy group of every video).

## A5. Vessel ICP baseline on real video

Same centreline extraction and similarity ICP (Umeyama, with the A1 safeguard), fixed reference = centrelines of the keyframe prediction, each frame started from the previous frame's estimate, capture radius annealed from 24 to 2 px over 8 iterations, no particles. Label transfer as in the paper; region = intersection of the covered regions of all methods of B3 (118 test videos).

| Method | Transfer AP | Transfer Dice | clDice | Frames without a transform | Gate-rejected frames | Median frame-to-frame step (px) |
|---|---|---|---|---|---|---|
| pf | 0.6333 | 0.5916 | 0.6133 | 0.00% | 3.41% | 0.895 |
| icp | 0.6095 | 0.5770 | 0.5878 | 0.26% |  | 1.000 |
| ecc | 0.4116 | 0.3982 | 0.3716 | 0.00% |  | 0.992 |
| none | 0.2294 | 0.2196 | 0.1874 | 0.00% |  |  |
| single | 0.6650 | 0.6182 | 0.6543 |  |  |  |

ECC did not converge on 1.30% of frames; it then keeps the previous estimate, so these frames still have a transform.

Paired against the particle filter (A = particle filter):

| Comparison | Mean A | Mean B | A − B | 95% CI (proxy-patient clustered) | 95% CI (video) | A better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| ap_pf_minus_icp | 0.6333 | 0.6095 | 0.0238 | 0.0154 to 0.0342 | 0.0158 to 0.0343 | 0.88 | < 1e-4 |
| dice_pf_minus_icp | 0.5916 | 0.5770 | 0.0146 | 0.0055 to 0.0259 | 0.0059 to 0.0258 | 0.87 | < 1e-4 |
| ap_pf_minus_ecc | 0.6333 | 0.4116 | 0.2217 | 0.1962 to 0.2479 | 0.1966 to 0.2465 | 0.98 | < 1e-4 |
| dice_pf_minus_ecc | 0.5916 | 0.3982 | 0.1933 | 0.1653 to 0.2213 | 0.1663 to 0.2208 | 0.98 | < 1e-4 |
| ap_pf_minus_none | 0.6333 | 0.2294 | 0.4039 | 0.3794 to 0.4281 | 0.3783 to 0.4279 | 0.99 | < 1e-4 |
| dice_pf_minus_none | 0.5916 | 0.2196 | 0.3720 | 0.3457 to 0.3968 | 0.3468 to 0.3953 | 0.99 | < 1e-4 |
| ap_pf_minus_single | 0.6333 | 0.6650 | -0.0317 | -0.0389 to -0.0250 | -0.0389 to -0.0249 | 0.15 | < 1e-4 |
| dice_pf_minus_single | 0.5916 | 0.6182 | -0.0266 | -0.0337 to -0.0209 | -0.0339 to -0.0206 | 0.14 | < 1e-4 |

Mean seconds per video: predict 179.6, pf 5.7, pf_uniform 5.7, ecc 1.8, icp 0.3, sift 2.9 (one CPU thread). Files: `A5_vessel_icp.json`, `A5_vessel_icp_per_video.csv`.

## B2. Registration without uncertainty weights

Particle filter with every centreline point weighted 1 (`var=None` in `frame_points`), nothing else changed; same predictions, same region as B3.

| Method | Transfer AP | Transfer Dice | clDice | Frames without a transform | Gate-rejected frames | Median frame-to-frame step (px) |
|---|---|---|---|---|---|---|
| pf | 0.6333 | 0.5916 | 0.6133 | 0.00% | 3.41% | 0.895 |
| pf_uniform | 0.6327 | 0.5916 | 0.6124 | 0.00% | 3.39% | 0.911 |

Paired against the particle filter (A = particle filter):

| Comparison | Mean A | Mean B | A − B | 95% CI (proxy-patient clustered) | 95% CI (video) | A better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| ap_pf_minus_pf_uniform | 0.6333 | 0.6327 | 0.0006 | -0.0009 to 0.0019 | -0.0010 to 0.0021 | 0.54 | 0.0614 |
| dice_pf_minus_pf_uniform | 0.5916 | 0.5916 | 0.0000 | -0.0023 to 0.0022 | -0.0023 to 0.0023 | 0.53 | 0.5046 |

Mean seconds per video: predict 179.6, pf 5.7, pf_uniform 5.7, ecc 1.8, icp 0.3, sift 2.9 (one CPU thread). Files: `B2_uniform_point_weights.json`, `B2_uniform_point_weights_per_video.csv`.

## B3. Keypoint baselines on real video

SIFT on the CLAHE-enhanced green channel inside the field of view, ratio test 0.8, similarity by `estimateAffinePartial2D` (RANSAC, 3 px). SuperRetina was not run: its released weights are only on Google Drive, which this session's network does not allow. All methods fused the same way and scored on one common region.

| Method | Transfer AP | Transfer Dice | clDice | Frames without a transform | Gate-rejected frames | Median frame-to-frame step (px) |
|---|---|---|---|---|---|---|
| pf | 0.6333 | 0.5916 | 0.6133 | 0.00% | 3.41% | 0.895 |
| pf_uniform | 0.6327 | 0.5916 | 0.6124 | 0.00% | 3.39% | 0.911 |
| ecc | 0.4116 | 0.3982 | 0.3716 | 0.00% |  | 0.992 |
| icp | 0.6095 | 0.5770 | 0.5878 | 0.26% |  | 1.000 |
| sift | 0.6143 | 0.5814 | 0.5999 | 0.35% |  | 2.400 |
| none | 0.2294 | 0.2196 | 0.1874 | 0.00% |  |  |
| single | 0.6650 | 0.6182 | 0.6543 |  |  |  |

ECC did not converge on 1.30% of frames; it then keeps the previous estimate, so these frames still have a transform.

Paired against the particle filter (A = particle filter):

| Comparison | Mean A | Mean B | A − B | 95% CI (proxy-patient clustered) | 95% CI (video) | A better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| ap_pf_minus_pf_uniform | 0.6333 | 0.6327 | 0.0006 | -0.0009 to 0.0019 | -0.0010 to 0.0021 | 0.54 | 0.0614 |
| dice_pf_minus_pf_uniform | 0.5916 | 0.5916 | 0.0000 | -0.0023 to 0.0022 | -0.0023 to 0.0023 | 0.53 | 0.5046 |
| ap_pf_minus_ecc | 0.6333 | 0.4116 | 0.2217 | 0.1962 to 0.2479 | 0.1966 to 0.2465 | 0.98 | < 1e-4 |
| dice_pf_minus_ecc | 0.5916 | 0.3982 | 0.1933 | 0.1653 to 0.2213 | 0.1663 to 0.2208 | 0.98 | < 1e-4 |
| ap_pf_minus_icp | 0.6333 | 0.6095 | 0.0238 | 0.0154 to 0.0342 | 0.0158 to 0.0343 | 0.88 | < 1e-4 |
| dice_pf_minus_icp | 0.5916 | 0.5770 | 0.0146 | 0.0055 to 0.0259 | 0.0059 to 0.0258 | 0.87 | < 1e-4 |
| ap_pf_minus_sift | 0.6333 | 0.6143 | 0.0190 | 0.0136 to 0.0247 | 0.0138 to 0.0247 | 0.84 | < 1e-4 |
| dice_pf_minus_sift | 0.5916 | 0.5814 | 0.0101 | 0.0065 to 0.0144 | 0.0064 to 0.0143 | 0.74 | < 1e-4 |
| ap_pf_minus_none | 0.6333 | 0.2294 | 0.4039 | 0.3794 to 0.4281 | 0.3783 to 0.4279 | 0.99 | < 1e-4 |
| dice_pf_minus_none | 0.5916 | 0.2196 | 0.3720 | 0.3457 to 0.3968 | 0.3468 to 0.3953 | 0.99 | < 1e-4 |
| ap_pf_minus_single | 0.6333 | 0.6650 | -0.0317 | -0.0389 to -0.0250 | -0.0389 to -0.0249 | 0.15 | < 1e-4 |
| dice_pf_minus_single | 0.5916 | 0.6182 | -0.0266 | -0.0337 to -0.0209 | -0.0339 to -0.0206 | 0.14 | < 1e-4 |

Mean seconds per video: predict 179.6, pf 5.7, pf_uniform 5.7, ecc 1.8, icp 0.3, sift 2.9 (one CPU thread). Files: `B3_keypoint_baselines.json`, `B3_keypoint_baselines_per_video.csv`.

## A6. Gate-rejection sensitivity of the SVP score

Per-frame fusion flags are saved in `raw/series/<split>/<video>.npz` (`fused`). The SVP scores were recomputed with the widths of gate-rejected frames treated as missing (left out of the Lomb-Scargle periodogram, not interpolated), the threshold again chosen on the validation videos. Same (new) series for both columns.

| Frame rate | Score | Validation AUROC | Test AUROC | 95% CI clustered | Threshold | Accuracy | Recall | Specificity | Precision |
|---|---|---|---|---|---|---|---|---|---|
| file | max_all | 0.816 | 0.653 | 0.5524 to 0.7463 | 0.317 | 55.9 | 41.2 | 76.0 | 70.0 |
| file | max_gated | 0.800 | 0.640 | 0.5401 to 0.7308 | 0.379 | 56.8 | 36.8 | 84.0 | 75.8 |
| file | adjusted_all | 0.866 | 0.708 | 0.6135 to 0.7980 | 1.730 | 65.3 | 47.1 | 90.0 | 86.5 |
| file | adjusted_gated | 0.860 | 0.688 | 0.5926 to 0.7808 | 1.246 | 61.9 | 51.5 | 76.0 | 74.5 |
| 25.0 | max_all | 0.832 | 0.655 | 0.5548 to 0.7473 | 0.316 | 58.5 | 44.1 | 78.0 | 73.2 |
| 25.0 | max_gated | 0.808 | 0.634 | 0.5321 to 0.7271 | 0.378 | 56.8 | 36.8 | 84.0 | 75.8 |
| 25.0 | adjusted_all | 0.895 | 0.710 | 0.6191 to 0.7992 | 0.859 | 66.9 | 60.3 | 76.0 | 77.4 |
| 25.0 | adjusted_gated | 0.872 | 0.684 | 0.5884 to 0.7755 | 1.768 | 62.7 | 42.6 | 90.0 | 85.3 |

Test videos with at least one gate-rejected frame: 46 of 118. Run time 187 s. Files: `A6_gate_rejection_sensitivity.json`, `A6_per_video.csv`.

## B1. Fusion baselines and temperature scaling (118 test videos)

Same particle-filter transforms and gate for every fused map. (a) current rule: quality × anchor × 1/(variance + 0.01); (b) uniform over frames passing the gate (no anchor); (c) quality weights with the keyframe anchor; (d) inverse variance only; (e) single keyframe prediction with one temperature fitted on the 64 validation keyframes (T = 1.277); (f) the current fused map with a temperature fitted on the 32 validation videos (T = 1.107). Region: field of view covered by the fused map. ECE with 15 equal-width bins. Uncertainty AUC: temporal variance for fused maps, dropout variance for single-frame maps, errors at 0.36. Validation thresholds (best mean Dice): a_current 0.44, b_uniform 0.41, c_quality 0.44, d_inverse_variance 0.45, e_single_temperature 0.51, single_uncalibrated 0.51, f_fused_temperature 0.45.

| Map | Dice 0.36 | Dice val. thr. | clDice | AP | ECE | Brier | Uncertainty AUC |
|---|---|---|---|---|---|---|---|
| a_current | 0.6000 | 0.6021 | 0.6238 | 0.6426 | 0.0143 | 0.0274 | 0.9363 |
| b_uniform | 0.5928 | 0.5952 | 0.6161 | 0.6355 | 0.0144 | 0.0276 | 0.9362 |
| c_quality | 0.5999 | 0.6023 | 0.6258 | 0.6432 | 0.0142 | 0.0273 | 0.9362 |
| d_inverse_variance | 0.5929 | 0.5946 | 0.6145 | 0.6348 | 0.0145 | 0.0277 | 0.9362 |
| e_single_temperature | 0.6150 | 0.6234 | 0.6577 | 0.6644 | 0.0183 | 0.0273 | 0.9312 |
| single_uncalibrated | 0.6180 | 0.6233 | 0.6541 | 0.6644 | 0.0181 | 0.0280 | 0.9289 |
| f_fused_temperature | 0.5989 | 0.6020 | 0.6265 | 0.6426 | 0.0138 | 0.0272 | 0.9373 |

Paired against (a) (A = the other map, B = (a)):

| Comparison | Mean A | Mean B | A − B | 95% CI (proxy-patient clustered) | 95% CI (video) | A better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| b_uniform_dice_036 | 0.5928 | 0.6000 | -0.0072 | -0.0088 to -0.0058 | -0.0087 to -0.0058 | 0.06 | < 1e-4 |
| b_uniform_dice_valthr | 0.5952 | 0.6021 | -0.0070 | -0.0085 to -0.0056 | -0.0085 to -0.0056 | 0.14 | < 1e-4 |
| b_uniform_cldice | 0.6161 | 0.6238 | -0.0077 | -0.0097 to -0.0058 | -0.0097 to -0.0058 | 0.19 | < 1e-4 |
| b_uniform_ap | 0.6355 | 0.6426 | -0.0071 | -0.0085 to -0.0058 | -0.0085 to -0.0057 | 0.04 | < 1e-4 |
| b_uniform_ece | 0.0144 | 0.0143 | 0.0000 | -0.0001 to 0.0002 | -0.0001 to 0.0002 | 0.50 | 0.7605 |
| b_uniform_brier | 0.0276 | 0.0274 | 0.0002 | 0.0002 to 0.0003 | 0.0002 to 0.0003 | 0.22 | < 1e-4 |
| b_uniform_uncertainty_auc | 0.9362 | 0.9363 | -0.0001 | -0.0003 to 0.0001 | -0.0003 to 0.0001 | 0.44 | 0.3466 |
| c_quality_dice_036 | 0.5999 | 0.6000 | -0.0001 | -0.0004 to 0.0002 | -0.0004 to 0.0002 | 0.46 | 0.1960 |
| c_quality_dice_valthr | 0.6023 | 0.6021 | 0.0002 | -0.0000 to 0.0004 | -0.0000 to 0.0004 | 0.52 | 0.3835 |
| c_quality_cldice | 0.6258 | 0.6238 | 0.0020 | 0.0014 to 0.0026 | 0.0014 to 0.0026 | 0.78 | < 1e-4 |
| c_quality_ap | 0.6432 | 0.6426 | 0.0006 | 0.0004 to 0.0007 | 0.0005 to 0.0007 | 0.81 | < 1e-4 |
| c_quality_ece | 0.0142 | 0.0143 | -0.0001 | -0.0002 to -0.0000 | -0.0002 to -0.0000 | 0.61 | 0.0067 |
| c_quality_brier | 0.0273 | 0.0274 | -0.0001 | -0.0001 to -0.0001 | -0.0001 to -0.0001 | 0.92 | < 1e-4 |
| c_quality_uncertainty_auc | 0.9362 | 0.9363 | -0.0000 | -0.0001 to 0.0001 | -0.0001 to 0.0001 | 0.42 | 0.2906 |
| d_inverse_variance_dice_036 | 0.5929 | 0.6000 | -0.0072 | -0.0088 to -0.0057 | -0.0088 to -0.0057 | 0.04 | < 1e-4 |
| d_inverse_variance_dice_valthr | 0.5946 | 0.6021 | -0.0075 | -0.0093 to -0.0059 | -0.0093 to -0.0059 | 0.08 | < 1e-4 |
| d_inverse_variance_cldice | 0.6145 | 0.6238 | -0.0092 | -0.0114 to -0.0072 | -0.0115 to -0.0072 | 0.11 | < 1e-4 |
| d_inverse_variance_ap | 0.6348 | 0.6426 | -0.0078 | -0.0092 to -0.0064 | -0.0092 to -0.0064 | 0.03 | < 1e-4 |
| d_inverse_variance_ece | 0.0145 | 0.0143 | 0.0002 | 0.0001 to 0.0003 | 0.0001 to 0.0003 | 0.38 | 0.0027 |
| d_inverse_variance_brier | 0.0277 | 0.0274 | 0.0003 | 0.0003 to 0.0004 | 0.0003 to 0.0004 | 0.09 | < 1e-4 |
| d_inverse_variance_uncertainty_auc | 0.9362 | 0.9363 | -0.0000 | -0.0002 to 0.0002 | -0.0002 to 0.0002 | 0.44 | 0.6279 |
| e_single_temperature_dice_036 | 0.6150 | 0.6000 | 0.0150 | 0.0100 to 0.0216 | 0.0101 to 0.0217 | 0.80 | < 1e-4 |
| e_single_temperature_dice_valthr | 0.6234 | 0.6021 | 0.0213 | 0.0155 to 0.0284 | 0.0155 to 0.0286 | 0.81 | < 1e-4 |
| e_single_temperature_cldice | 0.6577 | 0.6238 | 0.0339 | 0.0271 to 0.0425 | 0.0273 to 0.0422 | 0.90 | < 1e-4 |
| e_single_temperature_ap | 0.6644 | 0.6426 | 0.0218 | 0.0164 to 0.0272 | 0.0164 to 0.0274 | 0.79 | < 1e-4 |
| e_single_temperature_ece | 0.0183 | 0.0143 | 0.0039 | 0.0030 to 0.0049 | 0.0029 to 0.0049 | 0.29 | < 1e-4 |
| e_single_temperature_brier | 0.0273 | 0.0274 | -0.0001 | -0.0004 to 0.0001 | -0.0004 to 0.0001 | 0.53 | 0.3438 |
| e_single_temperature_uncertainty_auc | 0.9312 | 0.9363 | -0.0051 | -0.0068 to -0.0034 | -0.0069 to -0.0034 | 0.30 | < 1e-4 |
| single_uncalibrated_dice_036 | 0.6180 | 0.6000 | 0.0180 | 0.0130 to 0.0246 | 0.0131 to 0.0247 | 0.85 | < 1e-4 |
| single_uncalibrated_dice_valthr | 0.6233 | 0.6021 | 0.0212 | 0.0155 to 0.0283 | 0.0155 to 0.0286 | 0.81 | < 1e-4 |
| single_uncalibrated_cldice | 0.6541 | 0.6238 | 0.0303 | 0.0234 to 0.0390 | 0.0237 to 0.0387 | 0.87 | < 1e-4 |
| single_uncalibrated_ap | 0.6644 | 0.6426 | 0.0218 | 0.0164 to 0.0272 | 0.0164 to 0.0274 | 0.79 | < 1e-4 |
| single_uncalibrated_ece | 0.0181 | 0.0143 | 0.0037 | 0.0033 to 0.0043 | 0.0032 to 0.0043 | 0.06 | < 1e-4 |
| single_uncalibrated_brier | 0.0280 | 0.0274 | 0.0006 | 0.0003 to 0.0009 | 0.0003 to 0.0009 | 0.31 | < 1e-4 |
| single_uncalibrated_uncertainty_auc | 0.9289 | 0.9363 | -0.0074 | -0.0091 to -0.0056 | -0.0092 to -0.0056 | 0.23 | < 1e-4 |
| f_fused_temperature_dice_036 | 0.5989 | 0.6000 | -0.0011 | -0.0014 to -0.0007 | -0.0014 to -0.0007 | 0.29 | < 1e-4 |
| f_fused_temperature_dice_valthr | 0.6020 | 0.6021 | -0.0001 | -0.0003 to -0.0000 | -0.0003 to -0.0000 | 0.42 | 0.1000 |
| f_fused_temperature_cldice | 0.6265 | 0.6238 | 0.0027 | 0.0022 to 0.0032 | 0.0022 to 0.0032 | 0.87 | < 1e-4 |
| f_fused_temperature_ap | 0.6426 | 0.6426 | 0.0000 | 0.0000 to 0.0000 | 0.0000 to 0.0000 | 0.00 |  |
| f_fused_temperature_ece | 0.0138 | 0.0143 | -0.0006 | -0.0011 to -0.0001 | -0.0011 to -0.0001 | 0.59 | 0.0243 |
| f_fused_temperature_brier | 0.0272 | 0.0274 | -0.0002 | -0.0002 to -0.0001 | -0.0002 to -0.0001 | 0.86 | < 1e-4 |
| f_fused_temperature_uncertainty_auc | 0.9373 | 0.9363 | 0.0011 | 0.0010 to 0.0012 | 0.0010 to 0.0012 | 0.98 | < 1e-4 |

Run time 377 s (analysis, including prediction of the 64 validation keyframes). Files: `B1_fusion_baselines_temperature.json`, `B1_per_video.csv`.

## B5. Real-image case figure

Cases chosen from the new label-transfer results (legacy region): highest pf ap 0123, median pf ap 0311, largest loss vs ecc 0223, lowest pf ap 0248. The particle filter lost to ECC in only two test videos. Figure: `cases/case_figure.png` and `.pdf`; values recomputed from the raw videos with one thread, next to the stored values:

| Video | Case | AP pf recomputed / stored | AP ECC recomputed / stored | AP none recomputed / stored | AP single recomputed / stored | Dice pf recomputed / stored |
|---|---|---|---|---|---|---|
| 0123 | Highest AP | 0.7889 / 0.7889 | 0.7735 / 0.7735 | 0.1595 / 0.1595 | 0.7925 / 0.7925 | 0.7048 / 0.7048 |
| 0311 | Median AP | 0.6513 / 0.6513 | 0.4815 / 0.4815 | 0.3458 / 0.3458 | 0.6414 / 0.6414 | 0.5930 / 0.5930 |
| 0223 | Largest loss to ECC | 0.4344 / 0.4344 | 0.5039 / 0.5039 | 0.3409 / 0.3409 | 0.3870 / 0.3870 | 0.4288 / 0.4288 |
| 0248 | Lowest AP | 0.0946 / 0.0946 | 0.1239 / 0.1239 | 0.1788 / 0.1788 | 0.0937 / 0.0937 | 0.1500 / 0.1500 |

In video 0248 the single-frame prediction also scores AP 0.094: the annotated vessel tree does not match the vessels visible in the keyframe, which points to a mismatch between annotation and frame rather than a registration failure.

All recomputed values equal the stored ones. Run time about 12 minutes for the four videos (one thread, alongside B4). Script: `scripts/media_case_figure.py`; archive `pulsevessel_cases_v1.0.zip`.

## A3 on the safeguard series (25 fps)

Training = 477 stored series + 8 rerun with the safeguard (485 videos); validation and test = the A2 series. The six draw features of the classifier were recomputed at 25 fps from the saved width draws for every split (in the pre-safeguard A3 table above they had been left at the file rate).

Safeguard in the eight training reruns: 49 rejected steps in total.

| Video | SVP | Rejected steps | Committed run | Max abs rotation committed / rerun (rad) | Max abs log-scale committed / rerun | Fused frames (of 64) |
|---|---|---|---|---|---|---|
| 0093 | 1 | 11 | processed | 0.170 / 0.590 | 0.378 / 0.320 | 43 |
| 0009 | 1 | 1 | failed (LinAlgError) |  / 0.009 |  / 0.024 | 60 |
| 0274 | 0 | 1 | processed | 0.928 / 0.339 | 5.620 / 0.053 | 55 |
| 0184 | 1 | 1 | processed | 0.316 / 0.297 | 1.435 / 0.283 | 57 |
| 0306 | 0 | 1 | processed | 3.069 / 0.137 | 70.660 / 0.093 | 59 |
| 0285 | 1 | 3 | processed | 2.827 / 0.048 | 68.362 / 0.053 | 50 |
| 0342 | 1 | 31 | processed | 3.059 / 0.518 | 70.072 / 0.333 | 50 |
| 0329 | 1 | 0 | processed | 0.714 / 0.009 | 0.911 / 0.006 | 61 |

The reruns share only the reference frame's transform with the committed series, also for 0329 where no step was rejected: the committed run's dropout seeds depended on the processing order (A2, reproducibility). All eight rerun trajectories stay inside the bounds.

| Test videos (118), 25 fps | Pre-safeguard series | Safeguard series |
|---|---|---|
| Six summaries: selected on validation (val AUROC) | profile_peak_max (0.808) | profile_peak_max (0.832) |
| Selected summary: test AUROC | 0.655 (0.553 to 0.752) | 0.655 (0.551 to 0.756) |
| Its threshold; accuracy / recall / specificity / precision | 0.346; 56.8 / 38.2 / 82.0 / 74.3 | 0.316; 58.5 / 44.1 / 78.0 / 73.2 |
| Adjusted score: val AUROC; test AUROC | 0.872; 0.713 (0.614 to 0.804) | 0.895; 0.710 (0.615 to 0.798) |
| Its threshold; accuracy / recall / specificity / precision | 1.648; 62.7 / 41.2 / 92.0 / 87.5 | 0.859; 66.9 / 60.3 / 76.0 / 77.4 |
| Learned classifier: training videos (with SVP) | 484 (253) | 485 (254) |
| Training CV AUROC, logistic / boosting; selected | 0.605 / 0.583; logistic | 0.607 / 0.610; boosting |
| Validation AUROC | 0.818 | 0.830 (0.645 to 0.973) |
| Test AUROC | 0.691 (0.594 to 0.782) | 0.728 (0.636 to 0.816) |
| At its threshold: accuracy / recall / specificity / precision (flagged) | 62.7 / 45.6 / 86.0 / 81.6 (38) | 54.2 / 23.5 / 96.0 / 88.9 (18) |
| Test AUROC, clips of at least 24 frames | 0.729 | 0.747 |

Training-set check (485 training videos, 25 fps, AUROC of each summary; no fitting): median_series_peak 0.552, profile_peak_max 0.591, profile_peak_p90 0.570, profile_peak_mean 0.561, pooled_periodogram_peak 0.585, pc1_peak 0.574, profile_peak_fap 0.626. The validation-selected summary (maximum) is also the best of the six on the training videos; the adjusted score is higher than all six.

The change of the learned classifier between the two columns mixes two changes (safeguard series and draw features at 25 fps), and its model choice was a near tie in cross-validation (boosting 0.610 against logistic 0.607); its test AUROC interval overlaps the adjusted score's.

Run time: 15 min (draw features 5 min on four processes, training-free scores 2 min, classifier 5 min, training check 2 min); eight training reruns about 4 min each. Files: `A3/safeguard_*.json`, `A3/safeguard_training_rerun.csv`, `A3/safeguard_per_video_test.csv`, `A3/train_safeguard_rerun/`.

## B4. Semi-synthetic registration test on real keyframes

First annotated keyframe of each test video at 384 px; 40-frame clip warped by `sample_path` (standard: p_jump 0.05, jump scale 8; strong: 0.12, 14) with the simulator's per-frame degradations (`OpticsRanges`); frame 0 is the unwarped, undegraded keyframe. Network with three dropout passes on every frame; every method registers to frame 0; seeds identical across methods. Errors are corner errors against the known transform over frames 1 to 39; a frame without a transform counts as an infinite error. SuperRetina not run (weights not reachable).

**Standard regime** (118 clips).

| Method | Pooled median (px) | Pooled 90th pct (px) | Within 2 px | Median after a jump (px) | Frames without transform | Mean per-clip median (px) | Fused-map AP |
|---|---|---|---|---|---|---|---|
| pf | 1.07 | 4.53 | 73.1% | 2.936 | 0.00% | 2.28 | 0.6009 |
| ecc | 4.85 | 19.84 | 20.4% | 8.669 | 0.00% | 15.94 | 0.4933 |
| icp | 1.80 | 40.75 | 53.3% | 20.704 | 0.07% | 7.74 | 0.5762 |
| sift | 1.23 | 6.65 | 66.1% | 3.229 | 0.91% | 4.78 | 0.5873 |
| none | 18.91 | 37.46 | 0.6% | 28.999 | 0.00% | 20.68 | 0.2960 |

Jump frames (true step above 8 px): 252. Single keyframe AP 0.6646.

| Comparison | Mean A | Mean B | A − B | 95% CI (proxy-patient clustered) | 95% CI (video) | A better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| median_error_ecc_minus_pf | 15.9409 | 2.2786 | 13.6623 | 5.1411 to 24.0029 | 5.2889 to 24.0878 | 0.07 | < 1e-4 |
| ap_pf_minus_ecc | 0.6009 | 0.4933 | 0.1076 | 0.0921 to 0.1242 | 0.0922 to 0.1246 | 0.97 | < 1e-4 |
| median_error_icp_minus_pf | 7.7378 | 2.2786 | 5.4593 | 3.0797 to 8.0066 | 3.0477 to 8.2234 | 0.18 | < 1e-4 |
| ap_pf_minus_icp | 0.6009 | 0.5762 | 0.0247 | 0.0190 to 0.0312 | 0.0189 to 0.0315 | 0.93 | < 1e-4 |
| median_error_sift_minus_pf | 4.7762 | 2.2786 | 2.4977 | -0.7807 to 7.7726 | -0.7954 to 8.2571 | 0.42 | 0.0797 |
| ap_pf_minus_sift | 0.6009 | 0.5873 | 0.0136 | 0.0097 to 0.0179 | 0.0097 to 0.0178 | 0.78 | < 1e-4 |
| median_error_none_minus_pf | 20.6825 | 2.2786 | 18.4039 | 16.3067 to 20.4730 | 16.4600 to 20.4326 | 0.01 | < 1e-4 |
| ap_pf_minus_none | 0.6009 | 0.2960 | 0.3049 | 0.2878 to 0.3216 | 0.2880 to 0.3210 | 0.99 | < 1e-4 |

**Strong regime** (118 clips).

| Method | Pooled median (px) | Pooled 90th pct (px) | Within 2 px | Median after a jump (px) | Frames without transform | Mean per-clip median (px) | Fused-map AP |
|---|---|---|---|---|---|---|---|
| pf | 1.56 | 31.33 | 57.2% | 8.718 | 0.00% | 8.10 | 0.5969 |
| ecc | 13.72 | 102.45 | 11.3% | 23.271 | 0.00% | 32.99 | 0.4568 |
| icp | 49.38 | 115.28 | 20.9% | 67.720 | 0.22% | 55.65 | 0.5066 |
| sift | 1.18 | 9.55 | 65.1% | 6.498 | 2.04% | 8.48 | 0.5955 |
| none | 42.96 | 87.42 | 0.5% | 57.792 | 0.00% | 46.70 | 0.3127 |

Jump frames (true step above 8 px): 554. Single keyframe AP 0.6646.

| Comparison | Mean A | Mean B | A − B | 95% CI (proxy-patient clustered) | 95% CI (video) | A better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| median_error_ecc_minus_pf | 32.9859 | 8.1037 | 24.8822 | 14.8759 to 36.4980 | 15.0215 to 36.3056 | 0.07 | < 1e-4 |
| ap_pf_minus_ecc | 0.5969 | 0.4568 | 0.1401 | 0.1233 to 0.1575 | 0.1231 to 0.1569 | 0.96 | < 1e-4 |
| median_error_icp_minus_pf | 55.6515 | 8.1037 | 47.5478 | 40.2582 to 54.8745 | 40.2507 to 55.0493 | 0.06 | < 1e-4 |
| ap_pf_minus_icp | 0.5969 | 0.5066 | 0.0902 | 0.0758 to 0.1054 | 0.0757 to 0.1047 | 0.97 | < 1e-4 |
| median_error_sift_minus_pf | 8.4775 | 8.1037 | 0.3739 | -7.3248 to 9.1913 | -7.1774 to 9.1308 | 0.66 | 0.0007 |
| ap_pf_minus_sift | 0.5969 | 0.5955 | 0.0013 | -0.0061 to 0.0073 | -0.0057 to 0.0072 | 0.75 | < 1e-4 |
| median_error_none_minus_pf | 46.6996 | 8.1037 | 38.5959 | 33.2751 to 43.5935 | 33.4850 to 43.3420 | 0.06 | < 1e-4 |
| ap_pf_minus_none | 0.5969 | 0.3127 | 0.2842 | 0.2664 to 0.3029 | 0.2658 to 0.3019 | 0.98 | < 1e-4 |

Files: `B4_semisynthetic_registration.json`, `B4_per_video.csv`, raw rows in `B4_raw/`.
