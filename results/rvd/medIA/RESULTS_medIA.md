# Medical Image Analysis experiments

Protocol unchanged: 64 frames, stride 3, 384 px, three dropout passes, 256 particles, seed 0, runs_rvd/finetune/model.pt, threshold 0.36.

## A1. Refinement safeguard

`icp_refine` rejects a step whose transform is not finite, is reflected or degenerate, or has |rotation| > 0.6 rad or |log-scale| > 0.32; the last accepted transform is kept. Unit test added; suite 22 passed. Rerun of test video 0003 reproduces the committed transforms, widths and metrics exactly. Run time: under one minute (tests 19 s).
