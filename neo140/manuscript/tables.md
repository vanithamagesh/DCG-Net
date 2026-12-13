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


### ZTF phase-curve configurations

| Model | Subset | NLL | RMSE (dex) | Median |ΔD|/D | AUC | Recall @ FPR 10% | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| NEO-140, + ZTF pair colour | all_test (n = 882) | -0.193 | 0.212 | 35% | 0.978 | 0.932 | 0.020 | 0.019 |
| NEO-140, + ZTF pair colour | window_70_280m (n = 178) | -0.161 | 0.197 | 40% | 0.882 | 0.685 | 0.078 | 0.130 |
| NEO-140, + ZTF pair colour | with_colours (n = 417) | -0.359 | 0.171 | 29% | 0.983 | 0.962 | 0.012 | 0.022 |
| NEO-140, + ZTF pair colour | with_ztf_phys (n = 195) | -0.367 | 0.171 | 32% | 0.990 | 0.979 | 0.004 | 0.012 |
| NEO-140, + ZTF pair colour | window_with_ztf_phys (n = 15) | -0.462 | 0.170 | 38% | 0.962 | 0.923 | 0.036 | 0.105 |
| NEO-140, + ZTF pair colour | spitzer_verified (n = 68) | -0.310 | 0.183 | 43% | 1.000 | 1.000 | 0.011 | 0.032 |
| NEO-140, + phase slope | all_test (n = 882) | -0.206 | 0.209 | 35% | 0.978 | 0.931 | 0.020 | 0.019 |
| NEO-140, + phase slope | window_70_280m (n = 178) | -0.172 | 0.197 | 41% | 0.886 | 0.715 | 0.075 | 0.122 |
| NEO-140, + phase slope | with_colours (n = 417) | -0.405 | 0.164 | 26% | 0.984 | 0.957 | 0.011 | 0.018 |
| NEO-140, + phase slope | with_ztf_phys (n = 195) | -0.466 | 0.154 | 25% | 0.990 | 0.979 | 0.003 | 0.011 |
| NEO-140, + phase slope | window_with_ztf_phys (n = 15) | -0.589 | 0.149 | 32% | 0.962 | 0.923 | 0.024 | 0.086 |
| NEO-140, + phase slope | spitzer_verified (n = 68) | -0.303 | 0.189 | 43% | 1.000 | 1.000 | 0.011 | 0.031 |
| NEO-140, + H fusion | all_test (n = 882) | -0.206 | 0.211 | 35% | 0.979 | 0.932 | 0.020 | 0.022 |
| NEO-140, + H fusion | window_70_280m (n = 178) | -0.160 | 0.197 | 41% | 0.881 | 0.669 | 0.079 | 0.134 |
| NEO-140, + H fusion | with_colours (n = 417) | -0.385 | 0.169 | 29% | 0.985 | 0.965 | 0.011 | 0.026 |
| NEO-140, + H fusion | with_ztf_phys (n = 195) | -0.425 | 0.166 | 30% | 0.997 | 0.995 | 0.003 | 0.008 |
| NEO-140, + H fusion | window_with_ztf_phys (n = 15) | -0.461 | 0.166 | 41% | 0.962 | 0.923 | 0.036 | 0.101 |
| NEO-140, + H fusion | spitzer_verified (n = 68) | -0.319 | 0.181 | 44% | 1.000 | 1.000 | 0.011 | 0.032 |
| NEO-140, + ZTF phase-curve physics | all_test (n = 882) | -0.218 | 0.209 | 35% | 0.979 | 0.937 | 0.020 | 0.020 |
| NEO-140, + ZTF phase-curve physics | window_70_280m (n = 178) | -0.170 | 0.198 | 42% | 0.885 | 0.700 | 0.076 | 0.118 |
| NEO-140, + ZTF phase-curve physics | with_colours (n = 417) | -0.421 | 0.164 | 27% | 0.985 | 0.967 | 0.010 | 0.021 |
| NEO-140, + ZTF phase-curve physics | with_ztf_phys (n = 195) | -0.498 | 0.155 | 25% | 0.997 | 0.995 | 0.002 | 0.007 |
| NEO-140, + ZTF phase-curve physics | window_with_ztf_phys (n = 15) | -0.556 | 0.155 | 31% | 0.962 | 0.923 | 0.023 | 0.089 |
| NEO-140, + ZTF phase-curve physics | spitzer_verified (n = 68) | -0.299 | 0.190 | 43% | 1.000 | 1.000 | 0.010 | 0.031 |


### Bootstrap differences, NEO-140 + ZTF phase-curve physics minus comparison

| Comparison | Subset | ΔNLL | ΔRecall per 100 | ΔAUC |
|---|---|---|---|---|
| vs Fixed albedo 0.14 | all_test | +0.197 [+0.157, +0.242] | +0.1 [-1.6, +3.3] | +0.000 [-0.008, +0.006] |
| vs Fixed albedo 0.14 | window_70_280m | +0.029 [-0.051, +0.095] | -0.8 [-8.8, +10.2] | +0.017 [-0.014, +0.040] |
| vs Fixed albedo 0.14 | with_colours | +0.245 [+0.193, +0.289] | +0.0 [-10.3, +2.0] | -0.003 [-0.016, +0.003] |
| vs Fixed albedo 0.14 | with_ztf_pair | +0.324 [+0.262, +0.381] | +0.0 [-1.6, +1.0] | +0.000 [-0.010, +0.009] |
| vs Fixed albedo 0.14 | window_with_ztf_pair | +0.334 [+0.148, +0.519] | +0.0 [-23.1, +15.4] | +0.000 [-0.116, +0.134] |
| vs Fixed albedo 0.14 | spitzer_verified | +0.124 [+0.008, +0.252] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs Population mixture | all_test | +0.161 [+0.118, +0.210] | +0.1 [-1.7, +3.1] | +0.001 [-0.009, +0.006] |
| vs Population mixture | window_70_280m | -0.001 [-0.076, +0.062] | -0.7 [-8.8, +10.6] | +0.016 [-0.012, +0.043] |
| vs Population mixture | with_colours | +0.206 [+0.158, +0.246] | +0.0 [-10.6, +2.2] | -0.003 [-0.016, +0.004] |
| vs Population mixture | with_ztf_pair | +0.270 [+0.217, +0.326] | +0.0 [-1.5, +1.0] | +0.000 [-0.007, +0.010] |
| vs Population mixture | window_with_ztf_pair | +0.267 [+0.094, +0.461] | +0.0 [-23.1, +14.3] | +0.000 [-0.133, +0.125] |
| vs Population mixture | spitzer_verified | +0.090 [-0.024, +0.196] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs Averaged colours + GBM | all_test | +0.122 [+0.077, +0.172] | -0.2 [-2.6, +3.4] | -0.001 [-0.011, +0.005] |
| vs Averaged colours + GBM | window_70_280m | +0.084 [+0.010, +0.157] | -0.7 [-15.3, +9.6] | +0.011 [-0.025, +0.045] |
| vs Averaged colours + GBM | with_colours | +0.186 [+0.139, +0.234] | +0.3 [-12.8, +2.0] | -0.003 [-0.020, +0.007] |
| vs Averaged colours + GBM | with_ztf_pair | +0.241 [+0.169, +0.309] | +0.0 [-1.6, +2.1] | +0.003 [-0.010, +0.017] |
| vs Averaged colours + GBM | window_with_ztf_pair | +0.422 [+0.220, +0.638] | +0.0 [-21.4, +28.6] | +0.038 [-0.125, +0.238] |
| vs Averaged colours + GBM | spitzer_verified | +0.116 [-0.021, +0.235] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs Orbit prior only | all_test | +0.065 [+0.036, +0.092] | -0.1 [-1.8, +2.3] | -0.001 [-0.008, +0.003] |
| vs Orbit prior only | window_70_280m | +0.019 [-0.027, +0.063] | -1.6 [-8.1, +5.5] | +0.000 [-0.022, +0.016] |
| vs Orbit prior only | with_colours | +0.153 [+0.107, +0.196] | +0.5 [-8.0, +3.3] | -0.000 [-0.012, +0.007] |
| vs Orbit prior only | with_ztf_pair | +0.202 [+0.126, +0.298] | +1.0 [+0.0, +3.1] | +0.003 [+0.000, +0.020] |
| vs Orbit prior only | window_with_ztf_pair | +0.297 [+0.138, +0.443] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs Orbit prior only | spitzer_verified | +0.023 [-0.071, +0.113] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs NEO-140, catalogue colours | all_test | +0.034 [+0.012, +0.054] | +0.1 [-0.9, +1.4] | -0.001 [-0.004, +0.001] |
| vs NEO-140, catalogue colours | window_70_280m | -0.018 [-0.059, +0.021] | +0.0 [-4.5, +5.8] | -0.003 [-0.012, +0.006] |
| vs NEO-140, catalogue colours | with_colours | +0.080 [+0.041, +0.115] | +0.8 [-2.2, +2.1] | +0.002 [-0.003, +0.007] |
| vs NEO-140, catalogue colours | with_ztf_pair | +0.159 [+0.097, +0.232] | +1.0 [+0.0, +3.2] | +0.004 [+0.000, +0.021] |
| vs NEO-140, catalogue colours | window_with_ztf_pair | +0.120 [-0.016, +0.280] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs NEO-140, catalogue colours | spitzer_verified | -0.004 [-0.098, +0.073] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs NEO-140, + ZTF pair colour | all_test | +0.026 [+0.009, +0.045] | +0.5 [-0.3, +2.2] | +0.001 [-0.001, +0.002] |
| vs NEO-140, + ZTF pair colour | window_70_280m | +0.009 [-0.013, +0.033] | +0.8 [-3.1, +6.8] | +0.003 [-0.003, +0.010] |
| vs NEO-140, + ZTF pair colour | with_colours | +0.061 [+0.031, +0.095] | +0.5 [-1.8, +2.3] | +0.002 [-0.002, +0.006] |
| vs NEO-140, + ZTF pair colour | with_ztf_pair | +0.120 [+0.060, +0.178] | +1.0 [+0.0, +3.1] | +0.004 [+0.000, +0.021] |
| vs NEO-140, + ZTF pair colour | window_with_ztf_pair | +0.084 [-0.041, +0.207] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs NEO-140, + ZTF pair colour | spitzer_verified | -0.009 [-0.070, +0.051] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs NEO-140, + phase slope | all_test | +0.012 [+0.004, +0.023] | +0.4 [-0.5, +1.0] | +0.001 [-0.000, +0.002] |
| vs NEO-140, + phase slope | window_70_280m | -0.002 [-0.009, +0.005] | +0.0 [-3.0, +1.6] | -0.001 [-0.005, +0.003] |
| vs NEO-140, + phase slope | with_colours | +0.014 [-0.001, +0.036] | +0.5 [-2.0, +1.8] | +0.001 [-0.003, +0.004] |
| vs NEO-140, + phase slope | with_ztf_pair | +0.029 [-0.003, +0.074] | +1.0 [+0.0, +3.1] | +0.003 [+0.000, +0.024] |
| vs NEO-140, + phase slope | window_with_ztf_pair | -0.030 [-0.060, -0.005] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs NEO-140, + phase slope | spitzer_verified | -0.003 [-0.017, +0.011] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs NEO-140, + H fusion | all_test | +0.013 [-0.002, +0.028] | +0.2 [-0.2, +1.8] | +0.000 [-0.002, +0.002] |
| vs NEO-140, + H fusion | window_70_280m | +0.011 [-0.011, +0.031] | +1.5 [-0.8, +7.6] | +0.003 [-0.003, +0.011] |
| vs NEO-140, + H fusion | with_colours | +0.036 [+0.012, +0.062] | +0.0 [-2.8, +1.8] | +0.000 [-0.003, +0.003] |
| vs NEO-140, + H fusion | with_ztf_pair | +0.062 [+0.022, +0.104] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs NEO-140, + H fusion | window_with_ztf_pair | +0.081 [-0.001, +0.159] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |
| vs NEO-140, + H fusion | spitzer_verified | -0.021 [-0.079, +0.036] | +0.0 [+0.0, +0.0] | +0.000 [+0.000, +0.000] |


### Main-belt comparison with Murray (2023): 114429 training, 28607 held-out asteroids

| Model | Log-albedo MAE | Reduction | D < 5 km | D ≥ 5 km | RMSE log D | NLL |
|---|---|---|---|---|---|---|
| Mean albedo (Murray reference) | 0.278 | 0.0% [0.0, 0.0] | 0.0% | 0.0% | 0.160 | -0.397 |
| Murray (2023) re-implementation | 0.177 | 36.2% [35.6, 36.8] | 34.2% | 41.3% | 0.117 | -0.701 |
| Murray re-implementation + H input | 0.149 | 46.5% [45.9, 47.1] | 48.9% | 40.2% | 0.098 | -0.849 |
| NEO-140, orbit only (osculating) | 0.171 | 38.6% [37.8, 39.4] | 43.3% | 26.5% | 0.122 | -0.914 |
| NEO-140, orbit + proper elements | 0.153 | 45.0% [44.3, 45.7] | 48.2% | 36.5% | 0.111 | -0.988 |
| NEO-140, orbit + proper elements + colours | 0.136 | 51.0% [50.4, 51.6] | 52.0% | 48.6% | 0.098 | -1.047 |

In-sample (Murray protocol): mean MAE 0.278, Murray 0.175, reduction 37.1%.


### Main belt: paired bootstrap against the Murray re-implementation (positive = better)

| Model | ΔMAE vs Murray | ΔNLL vs Murray |
|---|---|---|
| Murray re-implementation + H input | +0.029 [+0.027, +0.030] | +0.148 [+0.143, +0.154] |
| NEO-140, orbit only (osculating) | +0.007 [+0.005, +0.009] | +0.213 [+0.203, +0.223] |
| NEO-140, orbit + proper elements | +0.024 [+0.023, +0.026] | +0.287 [+0.277, +0.296] |
| NEO-140, orbit + proper elements + colours | +0.041 [+0.039, +0.043] | +0.346 [+0.336, +0.357] |


### TabPFN v2 and scoring rules (gain relative to NEO-140 + ZTF phase-curve physics)

| Model | NLL all (Eq. 11) | NLL 70–280 m | NLL with fit | Gain (Eq. 11) | Gain (no convolution) | Cov68 (Eq. 11 / none) | Window AUC | Window recall |
|---|---|---|---|---|---|---|---|---|
| Fixed albedo 0.14 | -0.022 | -0.146 | -0.166 | -0.197 [-0.242, -0.157] | -0.165 [-0.244, -0.094] | 0.74 / 0.66 | 0.870 | 0.723 |
| Averaged colours + GBM | -0.094 | -0.085 | -0.248 | -0.124 [-0.177, -0.084] | -0.061 [-0.147, +0.014] | 0.74 / 0.63 | 0.875 | 0.685 |
| NEO-140, + ZTF pair colour | -0.193 | -0.161 | -0.367 | -0.025 [-0.044, -0.006] | -0.020 [-0.050, +0.011] | 0.72 / 0.55 | 0.882 | 0.685 |
| NEO-140, + ZTF phase-curve physics | -0.218 | -0.170 | -0.498 | (reference) | (reference) | 0.73 / 0.57 | 0.885 | 0.700 |
| TabPFN v2, averaged colours (NEO context) | -0.223 | -0.195 | -0.403 | +0.003 [-0.025, +0.028] | +0.102 [+0.045, +0.155] | 0.76 / 0.65 | 0.892 | 0.708 |
| TabPFN v2, + phase-curve features (NEO context) | -0.239 | -0.205 | -0.462 | +0.021 [-0.007, +0.043] | +0.115 [+0.060, +0.168] | 0.76 / 0.63 | 0.889 | 0.700 |
| Ensemble: phase-curve NEO-140 + TabPFN (NEO context) | -0.244 | -0.203 | -0.498 | +0.026 [+0.012, +0.037] | +0.129 [+0.095, +0.160] | 0.76 / 0.62 | 0.891 | 0.715 |
