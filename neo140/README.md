# NEO-140: can optical colours tell when an asteroid is larger than 140 m?

A physics-constrained set-transformer that predicts an asteroid's albedo
distribution from its orbit and its individual colour measurements, converts
it to a diameter distribution with the H-albedo-diameter relation, and returns
a calibrated probability that the asteroid is larger than 140 m.

## This package

| Folder | Contents |
|---|---|
| `*.py`, `run_all.sh` | All code: data building, model, training, evaluation, baselines, figures |
| `setup_workdir.sh` | Builds the working-directory layout the scripts expect (`out/`, `dl/`, `runs*/`, `mb/`) from the folders below, with symlinks |
| `data/fink/neo`, `data/fink/mba` | ZTF detections of 533 NEO and main-belt query batches from the Fink broker (parquet) |
| `data/catalogue/` | JPL SBDB NEO diameters (`sbdb_neo_diam.json`), query name lists, NEO extract of SsODNet with infrared diameters, cross-match report |
| `data/labels/` | Test-set infrared labels (`ir_labels.csv`), exclusion/verification flags (`test_flags*.csv`, regenerate with `make_flags.py`) |
| `data/ztf/` | Same-night g−r pair colours (`ztf_pairs.csv`), per-object phase-curve fits (`ztf_phase_fits.csv`) |
| `models/runs*/` | Trained checkpoints (`.pt`), training logs and saved test predictions (`.npy`) for every configuration and seed (3 seeds each) |
| `results/neo/`, `results/mainbelt/` | Evaluation outputs behind every table (JSON + text), scoring-rule analysis, TabPFN results, main-belt comparison |
| `predictions/test_predictions.csv` | Per-object test predictions: median diameter, 68% interval and P(D > 140 m) for every model (`export_predictions.py`) |
| `neowise_images.py` | Real NEOWISE infrared images (Figure S3): IRSA moving-object search, frames from IRSA's public AWS bucket, stacks aligned on the asteroid |
| `spitzer_images.py` | Real Spitzer IRAC 4.5 µm images (Figure S4) of test NEOs from the NEOSurvey observations behind their labels: IRSA moving-object search, SIA frame list, Spitzer Heritage Archive frames |
| `ztf_fullframe.py` | Full-frame ZTF science images of an asteroid on one night (Figure S5): camera footprint, full quadrant, track region, per-exposure cutouts |
| `make_animation.py` | Spitzer time-lapse of an asteroid (supplementary videos; GIF and MP4, needs ffmpeg for MP4) |
| `technical_analyses.py` | Section 6.12 and Tables 13–14: H offset and scatter sensitivity, uncertainty budget, residuals by H, validation vs test offset, NEATM beaming-parameter sensitivity |
| `ablation_summary.py` | Table 6: set-transformer ablation (per-colour summaries, config `fuse_hz_summary`) against the phase-curve reference, paired bootstrap under both scoring rules |
| `crossfit_finetune.py` | Selection-aware cross-fitted fine-tuning: continues training the reference model on NEOWISE NEOs plus non-NEOWISE NEOs from 4 of 5 test folds (optionally with a NEOWISE-flag input) and predicts the held-out fold; `control` repeats the extra fine-tuning on NEOWISE NEOs only |
| `eval_crossfit.py` | Evaluation of the cross-fitted models against the reference, TabPFN and their mixtures, both scoring rules, label- and H-defined 140 m windows (Section 6.13 gains, Section 6.2 AUC vs fixed albedo) |
| `selection_check.py` | Albedo shift between test and NEOWISE NEOs by H (Table 15), NEOWISE vs Spitzer diameters for the 35 objects with both, and the metric values of Tables 16–17 |
| `manuscript/` | Manuscript (Markdown, Word, PDF), supplementary tables, all figures |

Checkpoint folders map to the manuscript as follows: `runs1_catalogue_ablations`
(Table 5 ablations), `runs2_catalogue_only` (catalogue colours), `runs3_ztf`
(averaged ZTF colours), `runs4_pair` (same-night pair colours), `runs5_phys`
(phase-curve physics; `phys_full` is the reference model), `runs7_summary` (set-transformer
ablation with per-colour summaries, Table 6), `runs8_crossfit` (cross-fitted
fine-tuning, test predictions only), `runs_orbit` (orbit-only).

### Install

```bash
pip install -r requirements.txt
```

### Rebuild results from the packaged checkpoints

```bash
./setup_workdir.sh work
```

Then download `ssoBFT.parquet` into `work/dl/` (below) and rebuild the datasets
(`build_dataset.py`, `augment_physics.py`, commands under "Full pipeline"); the
`dataset_*.pt` files are 350 MB each and are not shipped. With them,
`evaluate.py`, `scoring_rules.py`, `compare_literature.py`, `figures.py` and
`export_predictions.py` reproduce every table and figure from the shipped
checkpoints without retraining (the TabPFN columns need `runs6/`, regenerated
with `tabpfn_baseline.py`).

### Data not included (download from the source)

| File | Size | Source |
|---|---|---|
| `ssoBFT-latest_Asteroid.parquet` | 574 MB | SsODNet, https://ssp.imcce.fr/data/ssoBFT-latest_Asteroid.parquet |
| `ssoft_shg1g2.parquet` | 82 MB | Fink, `POST https://api.ztf.fink-portal.org/api/v1/ssoft` with `{"flavor":"SHG1G2","output-format":"parquet"}` |
| NEOWISE diameters and albedos V2.0 | 27 MB | PDS Small Bodies Node, https://sbn.psi.edu/pds/resource/neowisediam.html (bundle `neowise_diameters_albedos_V2_0`) |
| Trilling et al. 2016 table source | — | arXiv:1608.03673 source (`neosurvey1.v5.tex`) |
| Trilling et al. 2010 table | — | AJ 140, 770 (journal; not redistributed) |
| `dataset_*.pt` | 350 MB each | Regenerated by `build_dataset.py` / `augment_physics.py` |
| NEOWISE, Spitzer and ZTF frames for Figures S3–S5 | 430 MB | Downloaded by `neowise_images.py`, `spitzer_images.py` and `ztf_fullframe.py` from IRSA (about 10 min) |
| TabPFN predictions (`runs6/`) | 388 MB | Regenerated by `tabpfn_baseline.py` (about 3 min per run on CPU) |

The label inputs are only needed to rebuild `data/labels/ir_labels.csv`, which is shipped.

### Full pipeline

```bash
python fink_fetch.py out/neo_names.txt dl/fink/neo --batch 20 --workers 2
```

```bash
python fink_fetch.py out/mba_names.txt dl/fink/mba --batch 10 --workers 2
```

```bash
python ztf_pairs.py --fink dl/fink/neo dl/fink/mba --bft dl/ssoBFT.parquet --out out/ztf_pairs.csv
```

```bash
python build_dataset.py --bft dl/ssoBFT.parquet --jpl out/sbdb_neo_diam.json --pairs out/ztf_pairs.csv --out out/dataset_pair.pt
```

```bash
python parse_labels.py --neowise dl/neowise_pds/neowise_diameters_albedos_V2_0/data/neowise_neos.csv --t10 TRILLING2010.txt --t16 neosurvey1.v5.tex --out out/ir_labels.csv
```

```bash
python make_flags.py --labels out/ir_labels.csv --names out/neo_query_names.csv --phys out/dataset_phys.pt --out out
```

```bash
python augment_physics.py --data out/dataset_pair.pt --bft dl/ssoBFT.parquet --fink dl/fink/neo dl/fink/mba --pairs out/ztf_pairs.csv --out out/dataset
```

```bash
for s in 0 1 2; do python train.py --data out/dataset_phys.pt --config fuse_hz --seed $s --threads 2 --out runs5/phys_full_s$s; done
```

```bash
for s in 0 1 2; do python train.py --data out/dataset_phys.pt --config fuse_hz_summary --seed $s --threads 1 --out runs7/phys_summary_s$s; done
python ablation_summary.py . out/summary_ablation.json
```

```bash
for c in control mix mix_flag; do for s in 0 1 2; do python crossfit_finetune.py --scratch . --config $c --seed $s --out runs8/cf_${c}_s$s; done; done
python eval_crossfit.py . out/crossfit_eval.json
python selection_check.py . out/selection_check.json
```

```bash
python evaluate.py --data out/dataset_phys.pt --runs runs2 runs4 runs5 runs_orbit --ref phys_full --flags out/test_flags_phys.csv --boot 500 --out out/results_phys.json
```

```bash
python mb_compare.py --part murray --data out/dataset_cat.pt --bft dl/ssoBFT.parquet --out mb --n-nets 10 --max-epochs 300 --patience 20
```

```bash
python mb_compare.py --part neo140 --config orbit_prop --seed 0 --pre-epochs 100 --data out/dataset_cat.pt --bft dl/ssoBFT.parquet --out mb
```

```bash
python mb_compare.py --part eval --data out/dataset_cat.pt --bft dl/ssoBFT.parquet --out mb
```

```bash
python tabpfn_baseline.py --data out/dataset_phys.pt --features avg_phys --context neo --seed 0 --out runs6
```

```bash
python scoring_rules.py work
```

```bash
python export_predictions.py work predictions/test_predictions.csv
```

```bash
python figures.py --scratch work --bft work/dl/ssoBFT.parquet --out manuscript
```

```bash
python neowise_images.py --obj 892304 "2015 GY" --obj 618348 "2016 PN" --obj 363305 "2002 NV16" --obj 524530 "2002 XC91" --cache work/irsa --out manuscript/figures/figS3_neowise_images.png
```

```bash
python spitzer_images.py --obj "2002 VO85" "2002 VO85" --obj 208023 "1999 AQ10" --obj 267940 "2004 EM20" --obj 434734 "2006 FX" --begin 2015-02-01 --end 2016-09-30 --cache work/irsa --out manuscript/figures/figS4_spitzer_images.png
```

```bash
python ztf_fullframe.py --obj 363305 "2002 NV16" --night 2024-11-21 --cache work/ztf --out manuscript/figures/figS5_ztf_fullframe.png
```

```bash
python make_animation.py --obj 434734 "2006 FX" --label "NEOSurvey D 198 m" --begin 2015-02-01 --end 2016-09-30 --cache work/irsa --out manuscript/animations/2006FX_spitzer
python make_animation.py --obj 267940 "2004 EM20" --label "NEOSurvey D 160 m" --begin 2015-02-01 --end 2016-09-30 --cache work/irsa --out manuscript/animations/2004EM20_spitzer
```

```bash
python technical_analyses.py . out/technical.json
```

```bash
python fink_gallery.py --mode window --pred predictions/test_predictions.csv --names data/catalogue/neo_query_names.csv --cache work/cache --out manuscript/figures/figS2_window_gallery.png --n 12
```

Commands run from `work/` with the scripts on the path; each script prints its
options with `--help`. `dataset_cat.pt` is the same `build_dataset.py` command
without `--pairs`; the ZTF-averaged variant adds `--ssoft dl/ssoft/ssoft_shg1g2.parquet
--fink dl/fink/neo dl/fink/mba`. `run_all.sh` trains the catalogue configurations
(Table 5). Main-belt runs: `orbit_osc` and `orbit_prop` with `--pre-epochs 100`,
`full_prop` with the default 6, seeds 0–2, plus `--part murray --with-h`.
TabPFN: `--features avg` and `avg_phys`, seeds 0–2, in the separate environment.
Times on 2–4 CPU threads: one NEO-140 run about 12 min (pretraining 6 × ~110 s; the per-colour-summary ablation about 1 min),
one main-belt `full_prop` run about 10 min, one TabPFN run about 3 min.

### Licence

MIT (`LICENSE`, the same as the parent repository). Data files keep the terms of
their sources (SsODNet, Fink/ZTF, JPL SBDB, PDS); cite them as in the manuscript.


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
