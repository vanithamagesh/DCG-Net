# NEO-140: can optical colours tell when an asteroid is larger than 140 m?

A physics-constrained set-transformer that predicts an asteroid's albedo
distribution from its orbit and its individual colour measurements, converts
it to a diameter distribution with the H-albedo-diameter relation, and returns
a calibrated probability that the asteroid is larger than 140 m.

## Architecture (`model.py`)

| Block | What it does | Why |
|---|---|---|
| Orbit prior | MLP(orbit elements, H, dynamical class) → 3-component Gaussian mixture over log10 albedo | The no-colour baseline (NEOMOD / Murray-2023 style) lives inside the model |
| Colour encoder | Set transformer over *individual* colour measurements (value, error, colour index, facility, photometric system, technique), attention pooling | Uses every measurement, any number, any survey; learns survey offsets; earlier work used averaged catalogue colours |
| Colour likelihood | Pooled colours + orbit context → 2-component mixture likelihood in log10 albedo | Bimodal (dark/bright) evidence for ambiguous X-type colours |
| Bayesian update | Analytic product of prior and likelihood mixtures (K×M components); skipped when an object has no colours | Makes "what colour adds beyond orbit" explicit and keeps the model honest when colours are missing |
| Physics layer | log10 D = log10(1329 km) − ½ log10 p − H/5 per component; H noise σ_H² = H_err² + s_sys², with s_sys learned separately for NEOs and non-NEOs | Diameter is never a free output; absolute-magnitude systematics are modelled, not ignored |
| Loss | Errors-in-variables mixture likelihood of the infrared diameter (its own uncertainty added) | Infrared "truth" near 140 m is itself uncertain |

Training: pretrain on ~147 k non-NEO asteroids with infrared diameters,
fine-tune on NEOWISE NEOs, test on NEOs whose diameters come from other
telescopes (mostly Spitzer). No object appears in more than one split.

## Data

* SsODNet best-values table (`ssoBFT-latest_Asteroid.parquet`, ssp.imcce.fr):
  H, diameters, albedos, orbits, and every catalogued colour measurement.
* JPL SBDB query of NEOs with diameters: these are the NEOWISE PDS v2.0 values
  and define the NEOWISE split.

```bash
curl -o ssoBFT.parquet https://ssp.imcce.fr/data/ssoBFT-latest_Asteroid.parquet
```

```bash
curl -o jpl_neo_diam.json "https://ssd-api.jpl.nasa.gov/sbdb_query.api?fields=spkid,pdes,full_name,H,diameter,diameter_sigma,albedo,spec_B,spec_T,class&sb-group=neo&sb-cdata=%7B%22AND%22%3A%5B%22diameter%7CDF%22%5D%7D"
```

## Reproduce

```bash
python build_dataset.py --bft ssoBFT.parquet --jpl jpl_neo_diam.json --out dataset.pt
```

```bash
./run_all.sh dataset.pt runs
```

```bash
python evaluate.py --data dataset.pt --runs runs --out results.json
```

`run_all.sh` trains five configurations (full, orbit_only, single_gauss,
no_hnoise, no_pretrain) for three seeds each, about 1–1.5 h on 4 CPU cores.

## First results (3-seed ensemble, test = 885 NEOs with non-NEOWISE diameters)

NLL = negative log-likelihood of the infrared log10 D (lower is better).
Brackets are bootstrap 95% intervals of the full model's improvement.

| Model | NLL all | NLL with colours (n=338) | Median diameter error, with colours | NLL 70–280 m (n=179) | Recall at 10% FPR, 70–280 m |
|---|---|---|---|---|---|
| Fixed albedo 0.14 | −0.009 | −0.180 | 34% | −0.145 | 0.73 |
| Population mixture | −0.037 | −0.219 | 43% | −0.173 | 0.73 |
| Averaged colours + boosting (Moeyens/Ivezić-style) | −0.076 | −0.253 | 28% | −0.076 | 0.66 |
| Orbit prior only | −0.143 | −0.295 | 38% | −0.132 | 0.72 |
| **Full model** | **−0.174** | **−0.386** | **27%** | **−0.190** | 0.72 |

* Full vs averaged-colour boosting: NLL gain 0.097 [0.052, 0.144] overall,
  0.116 [0.037, 0.183] in the 70–280 m window.
* What colours add beyond orbit (full vs orbit-only), objects with colours:
  NLL gain 0.091 [0.044, 0.132]; median diameter error 38% → 27%.
* Ablations (NLL gain of full model): mixture output vs single Gaussian
  0.139 [0.078, 0.189] in the window (AUC +0.028 [0.009, 0.052]);
  modelling H noise 0.091 [0.052, 0.128] in the window (AUC +0.012
  [0.003, 0.023]); main-belt pretraining 0.058 [0.011, 0.098] with colours.
* **Not achieved yet:** ranking for the 140 m decision. Recall at 10% FPR and
  AUC are statistically indistinguishable from a fixed 0.14 albedo
  (window recall change −1.3 per 100 [−12, +10]), and calibration in the
  window is no better (ECE 0.12 vs 0.10). Only 65 window objects have colours.
* Seed-to-seed variance is large (single-seed test NLL −0.08 to −0.17 for the
  full model); report ensembles.

## Adding ZTF photometry (Fink), retrained

Inputs added: Fink SSOFT g/r phase-curve fits (H_g − H_r, G1, G2 per band;
74 k pretraining asteroids, 265 NEOs) and raw ZTF detections (reduced
magnitude, error, phase angle; 685 NEOs, 218 main-belt asteroids). Test
objects with any photometry rose from 338 to 452. Three test objects also
measured by NEOWISE (PDS v2.0) were excluded; 68 test labels were checked
against the published Spitzer tables (Trilling et al. 2010, 2016) and match.

NLL gain of the ZTF model over the catalogue-only model (positive = ZTF
better; bootstrap 95% intervals, 3-seed ensembles, same splits):

| Subset | n | NLL gain | Recall change per 100 at 10% FPR |
|---|---|---|---|
| All test | 882 | −0.010 [−0.029, +0.010] | −0.7 [−2.4, +0.9] |
| 70–280 m | 178 | **−0.068 [−0.114, −0.019]** | −2.4 [−8.7, +4.9] |
| Objects with ZTF detections | 271 | +0.008 [−0.038, +0.043] | 0.0 [−0.8, +1.1] |
| Spitzer-verified | 68 | +0.031 [−0.032, +0.112] | — |

ZTF photometry, as raw tokens, did not improve the model and made it worse
near 140 m. Likely reasons: single-apparition detections of small NEOs mix
rotation, phase and H error; detection tokens were seen in pretraining for
only 218 main-belt asteroids, so the encoder learned them from ~330 NEOs;
only 26 test objects in the 70–280 m window have detections. Seed-to-seed
spread remains large (single-seed test NLL −0.08 to −0.15).

## Same-night ZTF g−r pair colours, retrained

`ztf_pairs.py` pairs ZTF g and r detections of the same object taken within
72 min, corrects phase reddening (fitted slope 0.47 mmag/deg), takes a
weighted median per object and calibrates to SDSS g−r
(g−r_SDSS = 0.141 + 0.766 g−r_ZTF; 0.06 mag scatter on 31 objects precise in
both). Checks: r = 0.74 against precise SDSS g−r, C-types 0.47 vs S-types 0.61,
r = 0.63 against log albedo for precise colours. Fink's SSOFT H_g − H_r is
uncorrelated with it (r = 0.03), which is probably why the first ZTF attempt
failed. The pair colour enters as an SDSS-scale g−r token; SSOFT and raw
detections are dropped. Test objects with photometry: 338 → 417 (197 with a
pair colour).

NLL gain of the pair-colour model (positive = better; 3-seed ensembles):

| Subset | n | vs catalogue-only | vs orbit-only |
|---|---|---|---|
| All test | 882 | +0.008 [−0.007, +0.024] | +0.039 [+0.016, +0.064] |
| With a ZTF pair colour | 197 | +0.042 [−0.002, +0.083] | +0.090 [+0.033, +0.151] |
| 70–280 m | 178 | −0.027 [−0.062, +0.011] | +0.008 [−0.041, +0.055] |
| 70–280 m with a pair colour | 17 | +0.046 [−0.049, +0.133] | +0.212 [+0.106, +0.310] |

Pair colours remove the harm of raw ZTF detections and give the best overall
NLL so far (−0.193), with a borderline gain where they exist; recall and AUC
for the 140 m decision are unchanged. Seed spread narrowed (−0.12 to −0.18).

## ZTF phase-curve physics, retrained

`augment_physics.py` fits a linear phase curve m_r(φ) = H_z + βφ to each
object's Fink detections (739 objects, 195 test NEOs) and adds (i) the phase
slope β as a token and (ii) an inverse-variance fusion of catalogue H with
H_z + δ inside the physics layer (`--config fuse_hz`; δ and the systematic
error s_z are learned). β correlates with infrared log albedo, r = −0.43, on
training and validation NEOs (`phase_figure.py`, Figure 8).

NLL gain over the pair-colour model (3-seed ensembles, 500 bootstrap resamples):

| Subset | n | + slope | + H fusion | + both |
|---|---|---|---|---|
| All test | 882 | +0.014 [−0.005, +0.028] | +0.013 [+0.005, +0.024] | +0.025 [+0.007, +0.045] |
| With a phase-curve fit | 195 | +0.100 [+0.056, +0.147] | +0.056 [+0.023, +0.101] | +0.132 [+0.069, +0.197] |
| 70–280 m | 178 | +0.012 [−0.010, +0.035] | −0.000 [−0.006, +0.004] | +0.010 [−0.012, +0.030] |

Best overall NLL is now −0.218 (RMSE 0.209 dex); recall and AUC at 140 m are
unchanged.

## Main-belt comparison with Murray (2023) (`mb_compare.py`)

143,036 main-belt asteroids with proper elements; 20% held out.

| Model | log-albedo MAE reduction | NLL (log D) |
|---|---|---|
| Murray re-implementation (proper elements) | 36.2% | −0.701 |
| Murray + H | 46.5% | −0.849 |
| NEO-140, orbit + proper elements | 45.0% | −0.988 |
| NEO-140, + colours | 51.0% | −1.047 |

The re-implementation reproduces Murray's in-sample 37%. With matched
inputs Murray's network is marginally better as a point predictor; NEO-140's
advantage is the predictive distribution (≈0.14 nats per object).

## TabPFN v2 baseline (`tabpfn_baseline.py`, `scoring_rules.py`)

TabPFN v2 (Hollmann et al. 2025; `tabpfn==2.1.3`, weights from Hugging Face) on
the averaged-colour features, with NEOWISE NEOs as context; its 5,000-bin
predictive histogram is converted to a mixture in log D and scored like NEO-140.

| Model | NLL (Eq. 11) | gain vs phase-curve NEO-140, Eq. 11 | gain, no label convolution |
|---|---|---|---|
| TabPFN, averaged colours | −0.223 | +0.003 [−0.025, +0.028] | +0.102 [+0.045, +0.155] |
| TabPFN, + phase-curve features | −0.239 | +0.021 [−0.007, +0.043] | +0.115 [+0.060, +0.168] |
| Mixture NEO-140 + TabPFN | −0.244 | +0.026 [+0.012, +0.037] | +0.129 [+0.095, +0.160] |

TabPFN matches NEO-140 in likelihood (the ranking depends on whether label
noise is convolved); the mixture is best under both rules. The 140 m decision
is unchanged. Note: `tabpfn` 2.1.3 needs scikit-learn < 1.7; the other
baselines were computed with scikit-learn 1.10.0.

## Not yet done

* More objects with pair colours near 140 m (only 17 in the test window):
  ZTF alerts miss many fast movers; Rubin colours are the natural next source.
* Only 68 test labels are verified against published tables; the full
  Trilling et al. 2016 and Hora et al. 2018 machine-readable tables would
  verify the rest.
* TabPFN with non-NEO context (too slow on CPU here).
