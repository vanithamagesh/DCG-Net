### All test NEOs (n = 882)

| Model | NLL | RMSE (dex) | Median |ΔD|/D | AUC | Recall @ FPR 10% | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Fixed albedo 0.14 | -0.022 | 0.237 | 38% | 0.979 | 0.935 | 0.025 | 0.024 |
| Population mixture | -0.056 | 0.236 | 43% | 0.979 | 0.935 | 0.023 | 0.025 |
| Averaged colours + GBM | -0.094 | 0.214 | 33% | 0.980 | 0.944 | 0.021 | 0.016 |
| Orbit prior only | -0.154 | 0.217 | 40% | 0.980 | 0.940 | 0.021 | 0.027 |
| NEO-140, catalogue colours | -0.185 | 0.213 | 35% | 0.980 | 0.934 | 0.020 | 0.021 |
| NEO-140, + ZTF pair colour | -0.193 | 0.212 | 35% | 0.978 | 0.932 | 0.020 | 0.019 |
| NEO-140, + raw ZTF | -0.175 | 0.215 | 36% | 0.977 | 0.927 | 0.022 | 0.025 |


### 70–280 m (n = 178)

| Model | NLL | RMSE (dex) | Median |ΔD|/D | AUC | Recall @ FPR 10% | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Fixed albedo 0.14 | -0.146 | 0.201 | 42% | 0.870 | 0.723 | 0.084 | 0.101 |
| Population mixture | -0.174 | 0.216 | 49% | 0.870 | 0.723 | 0.083 | 0.117 |
| Averaged colours + GBM | -0.085 | 0.217 | 45% | 0.875 | 0.685 | 0.079 | 0.104 |
| Orbit prior only | -0.152 | 0.206 | 49% | 0.886 | 0.715 | 0.081 | 0.136 |
| NEO-140, catalogue colours | -0.188 | 0.193 | 38% | 0.888 | 0.700 | 0.075 | 0.117 |
| NEO-140, + ZTF pair colour | -0.161 | 0.197 | 40% | 0.882 | 0.685 | 0.078 | 0.130 |
| NEO-140, + raw ZTF | -0.120 | 0.209 | 43% | 0.879 | 0.685 | 0.085 | 0.143 |


### With photometry (n = 417)

| Model | NLL | RMSE (dex) | Median |ΔD|/D | AUC | Recall @ FPR 10% | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Fixed albedo 0.14 | -0.175 | 0.193 | 35% | 0.989 | 0.960 | 0.010 | 0.013 |
| Population mixture | -0.216 | 0.205 | 43% | 0.989 | 0.960 | 0.011 | 0.019 |
| Averaged colours + GBM | -0.234 | 0.179 | 29% | 0.988 | 0.965 | 0.011 | 0.014 |
| Orbit prior only | -0.267 | 0.188 | 38% | 0.986 | 0.950 | 0.013 | 0.023 |
| NEO-140, catalogue colours | -0.343 | 0.177 | 30% | 0.983 | 0.955 | 0.011 | 0.022 |
| NEO-140, + ZTF pair colour | -0.359 | 0.171 | 29% | 0.983 | 0.962 | 0.012 | 0.022 |
| NEO-140, + raw ZTF | -0.335 | 0.179 | 30% | 0.985 | 0.965 | 0.013 | 0.023 |


### With ZTF pair colour (n = 197)

| Model | NLL | RMSE (dex) | Median |ΔD|/D | AUC | Recall @ FPR 10% | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Fixed albedo 0.14 | -0.167 | 0.197 | 38% | 0.995 | 0.990 | 0.004 | 0.008 |
| Population mixture | -0.216 | 0.209 | 45% | 0.995 | 0.990 | 0.005 | 0.010 |
| Averaged colours + GBM | -0.246 | 0.177 | 31% | 0.991 | 0.990 | 0.006 | 0.012 |
| Orbit prior only | -0.280 | 0.186 | 36% | 0.990 | 0.969 | 0.006 | 0.014 |
| NEO-140, catalogue colours | -0.326 | 0.185 | 31% | 0.990 | 0.969 | 0.005 | 0.012 |
| NEO-140, + ZTF pair colour | -0.368 | 0.171 | 31% | 0.990 | 0.969 | 0.005 | 0.012 |


### Bootstrap differences, NEO-140 + ZTF pair colour minus comparison

| Comparison | Subset | ΔNLL | ΔRecall per 100 | ΔAUC |
|---|---|---|---|---|
| vs Fixed albedo 0.14 | all_test | +0.173 [+0.130, +0.226] | -0.5 [-2.6, +3.0] | -0.001 [-0.008, +0.005] |
| vs Fixed albedo 0.14 | window_70_280m | +0.019 [-0.066, +0.087] | -2.4 [-9.3, +9.2] | +0.013 [-0.017, +0.038] |
| vs Fixed albedo 0.14 | with_colours | +0.184 [+0.130, +0.232] | -0.8 [-9.3, +1.5] | -0.005 [-0.017, +0.002] |
| vs Fixed albedo 0.14 | with_ztf_pair | +0.201 [+0.133, +0.275] | -1.5 [-4.1, +1.0] | -0.004 [-0.026, +0.008] |
| vs Fixed albedo 0.14 | window_with_ztf_pair | +0.251 [+0.101, +0.386] | +0.0 [-23.1, +15.4] | +0.000 [-0.116, +0.134] |
| vs Population mixture | all_test | +0.135 [+0.089, +0.191] | -0.5 [-2.9, +2.9] | -0.000 [-0.009, +0.005] |
| vs Population mixture | window_70_280m | -0.011 [-0.090, +0.056] | -2.3 [-9.8, +10.0] | +0.013 [-0.015, +0.040] |
| vs Population mixture | with_colours | +0.144 [+0.096, +0.188] | -0.8 [-9.6, +1.5] | -0.005 [-0.016, +0.002] |
| vs Population mixture | with_ztf_pair | +0.150 [+0.076, +0.217] | -1.0 [-4.1, +1.0] | -0.003 [-0.026, +0.010] |
| vs Population mixture | window_with_ztf_pair | +0.189 [+0.041, +0.338] | +0.0 [-23.1, +14.3] | +0.000 [-0.133, +0.125] |
| vs Averaged colours + GBM | all_test | +0.099 [+0.047, +0.149] | -0.9 [-4.0, +3.1] | -0.002 [-0.011, +0.004] |
| vs Averaged colours + GBM | window_70_280m | +0.075 [+0.005, +0.146] | -1.5 [-16.9, +9.0] | +0.008 [-0.027, +0.038] |
| vs Averaged colours + GBM | with_colours | +0.126 [+0.074, +0.175] | -0.5 [-12.2, +1.5] | -0.004 [-0.020, +0.005] |
| vs Averaged colours + GBM | with_ztf_pair | +0.123 [+0.047, +0.186] | -1.0 [-4.1, +2.1] | +0.000 [-0.026, +0.017] |
| vs Averaged colours + GBM | window_with_ztf_pair | +0.338 [+0.186, +0.473] | +0.0 [-21.4, +28.6] | +0.038 [-0.125, +0.238] |
| vs Orbit prior only | all_test | +0.039 [+0.016, +0.064] | -0.6 [-3.1, +1.7] | -0.002 [-0.009, +0.002] |
| vs Orbit prior only | window_70_280m | +0.008 [-0.041, +0.055] | -2.4 [-10.7, +5.7] | -0.004 [-0.022, +0.015] |
| vs Orbit prior only | with_colours | +0.090 [+0.055, +0.129] | +0.0 [-6.8, +2.3] | -0.002 [-0.011, +0.004] |
| vs Orbit prior only | with_ztf_pair | +0.090 [+0.033, +0.151] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs Orbit prior only | window_with_ztf_pair | +0.212 [+0.106, +0.310] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs NEO-140, catalogue colours | all_test | +0.008 [-0.007, +0.024] | -0.4 [-1.5, +0.8] | -0.002 [-0.004, +0.000] |
| vs NEO-140, catalogue colours | window_70_280m | -0.027 [-0.062, +0.011] | -1.4 [-5.8, +7.0] | -0.005 [-0.013, +0.001] |
| vs NEO-140, catalogue colours | with_colours | +0.017 [-0.008, +0.043] | +0.2 [-1.5, +1.5] | +0.001 [-0.002, +0.003] |
| vs NEO-140, catalogue colours | with_ztf_pair | +0.042 [-0.002, +0.083] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs NEO-140, catalogue colours | window_with_ztf_pair | +0.046 [-0.049, +0.133] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |


### Ablations (round 1, catalogue colours), full minus ablated

| Ablation (removed) | Subset | ΔNLL | ΔRecall per 100 | ΔAUC |
|---|---|---|---|---|
| Single Gaussian | all_test | +0.105 [+0.069, +0.146] | +1.4 [-1.4, +7.3] | +0.004 [-0.000, +0.008] |
| Single Gaussian | window_70_280m | +0.135 [+0.075, +0.184] | +11.6 [-1.5, +28.4] | +0.028 [+0.008, +0.052] |
| Single Gaussian | with_colours | +0.041 [-0.000, +0.073] | +0.6 [-7.2, +3.9] | +0.002 [-0.008, +0.010] |
| Single Gaussian | spitzer_verified | +0.101 [+0.036, +0.160] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| No H-noise term | all_test | +0.014 [+0.002, +0.027] | +0.8 [-1.1, +2.9] | +0.002 [-0.000, +0.004] |
| No H-noise term | window_70_280m | +0.099 [+0.071, +0.132] | +2.9 [-2.3, +12.1] | +0.013 [+0.003, +0.023] |
| No H-noise term | with_colours | +0.013 [-0.003, +0.029] | +0.0 [-4.6, +1.6] | -0.000 [-0.006, +0.004] |
| No H-noise term | spitzer_verified | +0.039 [+0.015, +0.064] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| No pretraining | all_test | +0.037 [+0.014, +0.059] | -0.2 [-2.5, +2.4] | -0.002 [-0.008, +0.002] |
| No pretraining | window_70_280m | +0.015 [-0.039, +0.062] | -0.8 [-7.4, +7.8] | +0.003 [-0.019, +0.022] |
| No pretraining | with_colours | +0.054 [+0.012, +0.089] | -0.9 [-10.0, +0.3] | -0.006 [-0.020, +0.000] |
| No pretraining | spitzer_verified | +0.053 [-0.009, +0.110] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| Orbit prior only | all_test | +0.031 [+0.008, +0.054] | -0.4 [-2.5, +1.9] | -0.002 [-0.009, +0.002] |
| Orbit prior only | window_70_280m | +0.055 [-0.004, +0.105] | -1.6 [-11.2, +8.3] | +0.000 [-0.020, +0.022] |
| Orbit prior only | with_colours | +0.089 [+0.043, +0.133] | -0.9 [-8.5, +1.3] | -0.004 [-0.016, +0.003] |
| Orbit prior only | spitzer_verified | +0.070 [-0.009, +0.153] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |


### ZTF input variants (ΔNLL, positive = variant better)

| Subset | Raw ZTF tokens − catalogue | ZTF pair colour − catalogue |
|---|---|---|
| all_test | -0.010 [-0.029, +0.010] | +0.008 [-0.007, +0.024] |
| window_70_280m | -0.068 [-0.114, -0.019] | -0.027 [-0.062, +0.011] |
| with_colours | -0.006 [-0.038, +0.021] | +0.017 [-0.008, +0.043] |
| window_with_colours | -0.036 [-0.133, +0.057] | +0.022 [-0.050, +0.094] |
