# Ablation of the Sequential Monte Carlo components

10 synthetic clips x 40 frames (256 x 256), oracle predictor, reference frame 0.

| setting | median error (px) | 90th pct error (px) | frames within 2 px | AP single frame | AP fused |
|---|---|---|---|---|---|
| full (N=256) | 1.79 | 5.11 | 54% | 0.9774 | 0.9798 |
| N=16 | 1.76 | 5.09 | 58% | 0.9774 | 0.9563 |
| N=64 | 1.96 | 5.62 | 51% | 0.9774 | 0.9697 |
| N=1024 | 1.10 | 3.27 | 72% | 0.9774 | 0.9857 |
| no annealing | 1.49 | 4.45 | 66% | 0.9774 | 0.9749 |
| no rescue | 1.66 | 8.38 | 57% | 0.9774 | 0.9749 |
| no ICP | 3.23 | 13.03 | 38% | 0.9774 | 0.9374 |
| no anchor | 2.14 | 6.74 | 49% | 0.9774 | 0.9574 |
| log-odds pooling | 1.46 | 5.37 | 60% | 0.9774 | 0.9769 |

No registration: median error 20.62 px.
