# Proposed follow-up work: Monte Carlo uncertainty for DCG-Net

**Working title.** *How sure is the vessel map? Monte Carlo uncertainty, distribution-free guarantees and biomarker confidence intervals for retinal vessel segmentation across nine fundus datasets*

**One-sentence pitch.** DCG-Net already segments vessels at about 83 % F1. The next paper measures how much the network can be trusted, image by image and pixel by pixel. It compares Monte Carlo approximations of the predictive distribution on nine labelled datasets and five large unlabelled ones. It then carries that uncertainty through to (i) guaranteed thin-vessel recall and (ii) confidence intervals on the vascular biomarkers that clinicians actually use.

---

## 1. Why this is a good next step

* **It reuses what exists.** The DCG-Net architecture, training protocol, EMA, TTA and three-seed ensembles are already in the repository. Deep ensembles and flip-TTA are already Monte Carlo estimators, but the first paper used only their mean.
* **It answers the reviewers' usual question.** A segmentation paper that reports 0.1 % F1 gains on DRIVE is hard to publish. A paper on reliability gives clinically meaningful answers on many datasets and is easier to place in journals such as *Medical Image Analysis*, *IEEE TMI*, *Computers in Biology and Medicine* or *Biomedical Signal Processing and Control*.
* **The datasets make it possible.** Small datasets (DRIVE, CHASE_DB1, STARE) have **second observers**, which supply a ground truth for aleatoric uncertainty. The large FIVES set (800 images) supplies a **calibration set big enough** for conformal guarantees, and EyePACS/EyeQ supply **tens of thousands of real-world images with quality grades** for shift detection.

## 2. Research questions

| # | Question | Main evidence |
|---|---|---|
| RQ1 | Which Monte Carlo approximation (TTA, MC dropout, deep ensemble, SWAG, Laplace, stochastic logits) gives the best-calibrated and most informative uncertainty **per unit of compute**? | ECE, Brier, NLL, error-AUROC, AURC against the number of forward passes *S* |
| RQ2 | Does predicted **aleatoric** uncertainty match **inter-observer disagreement**? | pixel AUROC of aleatoric entropy for the 1st-vs-2nd-observer disagreement mask (DRIVE, CHASE_DB1, STARE) |
| RQ3 | Under **domain shift** (cross-dataset and simulated degradation), does uncertainty rise in step with the error, and can it flag failing images? | Spearman(image uncertainty, image Dice); image-level AUROC for "Dice < 0.7"; agreement with EyeQ quality grades |
| RQ4 | Can we **guarantee** vessel and thin-vessel recall with conformal risk control, and how large must the calibration set be? | test FNR against target α; FNR coverage as a function of calibration size *n* (FIVES lets *n* range from 4 to 200) |
| RQ5 | How much does segmentation uncertainty change **vascular biomarkers** (vessel density, fractal dimension, width, branch points; CRAE/CRVE as an extension)? | Monte Carlo 95 % intervals; coverage of the manual-label value; interval width per disease group |

## 3. Datasets

### 3.1 Labelled (vessel masks)

| Dataset | Images | Resolution | Device / population | Why it is included |
|---|---|---|---|---|
| DRIVE | 40 (20/20) | 565 × 584 | screening, 45° | benchmark; 2nd observer on the test set |
| CHASE_DB1 | 28 (20/8 as in the paper) | 999 × 960 | children, 30° | benchmark; 2nd observer |
| STARE | 20 (4-fold CV) | 700 × 605 | pathology-rich | 2 observers (Hoover, Kouznetsova) |
| HRF | 45 | 3504 × 2336 | 15 healthy, 15 DR, 15 glaucoma | high resolution; disease groups for RQ5 |
| **FIVES** | **800 (600/200)** | 2048 × 2048 | normal, AMD, DR, glaucoma (200 each) | **largest set; big calibration set for RQ4**; image-quality annotations |
| IOSTAR | 30 | 1024 × 1024 | scanning laser ophthalmoscope | modality shift (SLO) |
| DR HAGIS | 40 | up to 4752 × 3168 | UK DR screening, comorbidities | shift to real screening images |
| LES-AV | 22 | ~1.4–2.2 k | 30° and 45° | small, independent test set |
| RITE / ARIA (optional) | 40 / ~140 | – | – | artery/vein labels on DRIVE; further observers |

### 3.2 Unlabelled (shift and quality, no vessel masks needed)

| Dataset | Images | Use |
|---|---|---|
| EyeQ (subset of EyePACS) | 28 792 with Good / Usable / Reject grades | does image-level uncertainty rank quality grades? (RQ3) |
| EyePACS / Kaggle DR | ~88 k | uncertainty distribution at scale; DR grade vs uncertainty |
| APTOS 2019 | 3 662 | other camera and population |
| Messidor-2 | 1 748 | other camera and population |
| IDRiD | 516 | lesion-rich images; uncertainty on exudates and haemorrhages |

All counts above should be re-checked against each dataset's official page when the paper is written. Licence terms differ (several datasets are for research only and some require registration).

### 3.3 Protocols

1. **In-domain:** the official split where one exists. Otherwise fixed and published splits: HRF uses the first 5 images of each group for training and 30 for testing; FIVES uses its official 600/200 split, with 100 training images held out for validation and calibration.
2. **Cross-domain (leave-one-dataset-out):** train on FIVES (and separately on DRIVE) and test on every other labelled set, with no adaptation.
3. **Simulated shift (Monte Carlo):** six degradations × five severities × random parameter draws (`dcgnet/shift.py`): blur, noise, uneven illumination, haze (cataract-like), JPEG and low contrast.

## 4. Methods (Monte Carlo and related)

| Method | What is sampled | Extra training | Samples *S* | Status in repository |
|---|---|---|---|---|
| Deterministic baseline | – | – | 1 | done (`D.predict`, tta=False) |
| MC test-time augmentation | input transforms (4 flips → 8 dihedral + intensity jitter) | none | 4–16 | flips done; dihedral and jitter to add |
| **MC dropout** | dropout masks (Dropout2d p = 0.1 after MDC and decoder blocks) | retrain with `--dropout 0.1` | 10–50 | **done** (`model.py`, `uncertainty.mc_predict`) |
| **Deep ensemble** | network weights (seeds) | 5 seeds | 5 | done (3 seeds released) |
| SWAG | Gaussian over SGD iterates of the last 25 % of training | none (collect moments during training) | 20–30 | to add |
| Last-layer Laplace | Gaussian over head weights (GGN/KFAC) | none (post hoc) | 20–50 | to add |
| Stochastic segmentation head | low-rank Gaussian over logits (aleatoric) | head swap, retrain | 20–100 | to add |
| Combined (ensemble × dropout × TTA) | all of the above | – | up to 400 | **done** (any combination in `mc_predict`) |

**Uncertainty decomposition** (all methods): total = H[p̄], aleatoric = E_s H[p_s], epistemic = mutual information. Variance is reported as well.

**Post-hoc steps:** temperature scaling on the calibration images (a baseline for calibration), and **conformal risk control** of the vessel and thin-vessel false-negative rate (Angelopoulos et al., 2022). The conformal step picks the largest threshold *t* with (n/(n+1))·mean FNR_i(t) + 1/(n+1) ≤ α, which guarantees E[FNR] ≤ α on exchangeable new images. Note the floor α ≥ 1/(n+1): with DRIVE's 4 calibration images α must be at least 0.2, so **FIVES is what makes useful guarantees (α = 0.05) possible**.

**Monte Carlo biomarker propagation:** each kept sample is thresholded and the biomarkers are computed per sample. Their 2.5 and 97.5 percentiles form the interval, which is checked against the value computed from the manual label (coverage).

**Statistics** (resampling): image-level bootstrap with 10 000 resamples for every pooled metric, a paired bootstrap for method differences with Holm correction, and a Friedman test with a Nemenyi post hoc test for method ranks across datasets. Seeds are reported as mean ± SD.

## 5. Metrics

* **Segmentation:** F1, Se, Sp, Acc, AUC, PR-AUC, thin-vessel Se, clDice / Betti errors (topology).
* **Calibration:** ECE (15 bins), Brier score, NLL and reliability diagrams, over FOV pixels.
* **Uncertainty quality:** error-detection AUROC, AURC (risk–coverage), Spearman(image uncertainty, Dice), and the AUROC for observer disagreement (RQ2).
* **Conformal:** realised test FNR against α, its spread over random calibration/test splits (Monte Carlo over 100 splits), and the precision lost relative to the F1-optimal threshold.
* **Biomarkers:** interval width, coverage of the reference value and between-group differences (healthy, DR, glaucoma, AMD).
* **Cost:** forward passes, seconds per image on a T4, and parameters.

## 6. Experiments and compute budget (NVIDIA T4, ~19 min per 6000-step model)

| Block | Models | GPU time |
|---|---|---|
| Training: DRIVE, CHASE_DB1, HRF and FIVES × 5 seeds × {no dropout, dropout 0.1} | 40 | ≈ 13 h |
| Training: STARE 4 folds × 5 seeds × {no dropout, dropout} | 40 | ≈ 13 h (optional) |
| Stochastic segmentation head, 4 datasets × 3 seeds | 12 | ≈ 4 h |
| SWAG / Laplace | post hoc from the runs above | < 1 h |
| Inference sweep *S* ∈ {1, 2, 4, 8, 16, 32, 64} on DRIVE and CHASE_DB1 | – | ≈ 3 h |
| FIVES test (200 × 2048², *S* = 32, ≈ 1.3 s per pass) | – | ≈ 2.5 h |
| Simulated shift: 6 kinds × 5 severities on DRIVE, CHASE_DB1 and FIVES (*S* = 16) | – | ≈ 6 h |
| EyeQ and other unlabelled sets (downscaled, *S* = 8) | – | ≈ 10 h |
| **Total** | | **≈ 50 T4-hours**, which fits free Colab or Kaggle quotas over 2–3 weeks |

## 7. Expected contributions

1. A systematic benchmark of Monte Carlo uncertainty methods for retinal vessel segmentation on nine labelled and five unlabelled datasets, with cost-matched comparisons (RQ1).
2. Evidence on whether model uncertainty tracks human inter-observer disagreement in thin and peripheral vessels (RQ2).
3. Image-level failure detection under real and simulated shift (RQ3).
4. Conformal thin-vessel recall guarantees, with the calibration-set size they require (RQ4).
5. Monte Carlo confidence intervals on vascular biomarkers, a step towards reporting "vessel density 0.121 [0.115, 0.127]" instead of a bare number (RQ5).
6. Open code (this repository) and all predictive samples.

**Novelty check before writing.** Uncertainty for vessel segmentation, conformal segmentation and biomarker extraction have each been studied on their own. Before claiming novelty, search arXiv, IEEE Xplore and Google Scholar for "retinal vessel segmentation uncertainty", "conformal risk control segmentation", "vessel biomarker uncertainty" and "FIVES dataset". A quick PubMed search found almost nothing because most of this literature is in CS venues. The combination of contributions 2, 4 and 5 on FIVES-scale data is the most likely distinctive angle.

## 8. Paper outline

1. Introduction: reliability, not another 0.1 % of F1.
2. Related work: vessel segmentation; Bayesian deep learning (MC dropout, ensembles, SWAG, Laplace); calibration; conformal prediction; retinal biomarkers.
3. Method: DCG-Net recap, the Monte Carlo predictive distribution and its decomposition, conformal risk control, biomarker propagation.
4. Datasets and protocols.
5. Results: RQ1 to RQ5, one subsection each, with the cost–quality Pareto plot as the central figure.
6. Discussion: when to use which method; limitations (exchangeability, label noise, pixel-level vs. structure-level guarantees).
7. Conclusion.

## 9. Timeline (12 weeks)

| Weeks | Work |
|---|---|
| 1–2 | dataset download and loaders (HRF, FIVES, IOSTAR, DR HAGIS, LES-AV); split files; verify FOV masks |
| 3–5 | training runs (dropout and no-dropout, 5 seeds); SWAG moment collection |
| 5–6 | Laplace and stochastic-head variants; S-sweep |
| 7–8 | cross-dataset, simulated-shift and EyeQ experiments |
| 9 | conformal and biomarker experiments; Monte Carlo over calibration splits |
| 10 | statistics, figures |
| 11–12 | writing, internal review, submission |

## 10. Risks and mitigations

* **MC dropout may lower F1.** Keep p small (0.05–0.1) and report the F1 cost explicitly. If the cost is large, use ensembles of the original model.
* **Inference cost on 2048² images.** Use the S-sweep to pick the smallest adequate *S*, and use batched views and fp16.
* **Second-observer labels differ in style** (e.g. STARE). Analyse per dataset and do not pool.
* **Conformal guarantees are marginal**, holding on average over images rather than per image. State this clearly, and add group-conditional (per disease) calibration on FIVES as an extension.
* **Biomarkers in pixel units.** Use relative comparisons within each dataset, or calibrate pixel size per camera where the dataset provides it.

## 11. How to run the parts that already exist

```bash
# 1. uncertainty of the released ensemble (deep ensemble x flip-TTA = 12 Monte Carlo samples)
python scripts/uncertainty_eval.py --dataset DRIVE --data data/sgl/dataset \
    --weights weights/dcgnet_drive_seed*.pt --out unc/drive_ens --shift blur:3 haze:3 illumination:3

# 2. train MC-dropout models (separate output folder), then add 10 dropout draws per model and view
python scripts/train_eval.py --data data/sgl/dataset --dataset DRIVE --out runs_mcd --dropout 0.1
python scripts/uncertainty_eval.py --dataset DRIVE --data data/sgl/dataset \
    --weights runs_mcd/DRIVE/seed*/model.pt --samples 10 --out unc/drive_mcd

# 3. any folder dataset, e.g. HRF at half resolution with separate calibration images
python scripts/uncertainty_eval.py --dataset FOLDER --images HRF/test/images --labels HRF/test/manual1 \
    --masks HRF/test/mask --calib-images HRF/val/images --calib-labels HRF/val/manual1 --calib-masks HRF/val/mask \
    --scale 0.5 --weights runs/FIVES/seed*/model.pt --out unc/hrf_from_fives
```

Outputs: `uncertainty_results.json`, which contains, for each setting (clean and each shift), the metrics, bootstrap CIs, ECE, Brier, NLL, reliability table, error-AUROC, AURC, Spearman correlation and conformal thresholds. The run also writes `biomarkers.csv`, with each biomarker's reference value, Monte Carlo mean and 95 % interval for every image.

Still to implement: SWAG, Laplace, the stochastic segmentation head, training on folder datasets (`train_eval.py` currently supports DRIVE and CHASE_DB1 only), the second-observer loaders (RQ2) and the EyeQ pipeline.
