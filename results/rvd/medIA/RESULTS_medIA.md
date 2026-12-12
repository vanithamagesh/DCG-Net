# Medical Image Analysis experiments

Protocol unchanged: 64 frames, stride 3, 384 px, three dropout passes, 256 particles, seed 0, runs_rvd/finetune/model.pt, threshold 0.36.

## A1. Refinement safeguard

`icp_refine` rejects a step whose transform is not finite, is reflected or degenerate, or has |rotation| > 0.6 rad or |log-scale| > 0.32; the last accepted transform is kept. Unit test added; suite 22 passed. Rerun of test video 0003 reproduces the committed transforms, widths and metrics exactly. Run time: under one minute (tests 19 s).

## A3. SVP rescoring at 25 fps (on the committed, pre-safeguard width series)

The video files declare 30 fps (63 test, 19 validation, 280 training videos) or 24 fps (56, 14, 202); two training videos declare 25 fps. The dataset record states 25 fps for all videos. All analyses below repeat the published protocol with 25 fps in place of the file rate. They will be repeated on the safeguard series (A2) when those are complete.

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
