---
title: "Probabilistic sizing of near-Earth asteroids from multi-survey colours and ZTF phase curves: what changes at 140 m?"
author: "[Author names and affiliations to be completed by the authors]"
date: "Draft manuscript"
---

# Abstract

NEO surveys are judged by completeness above 140 m, yet most near-Earth objects (NEOs) lack thermal-infrared data and are sized from their absolute magnitude H with a fixed albedo near 0.14. We ask how much orbits, multi-survey colours and Zwicky Transient Facility (ZTF) phase curves narrow the diameter distribution of individual NEOs, and whether this changes the 140 m decision. ZTF same-night colours and phase-curve fits, with individual catalogue colours, feed two probabilistic models: NEO-140, a physics-constrained set transformer pretrained on 147,157 non-NEO asteroids, and TabPFN v2, a pretrained tabular model. Both learn from 1,245 NEOWISE-sized NEOs and are tested on 882 NEOs with mostly Spitzer diameters. NEO-140 improves the log-likelihood of the infrared diameter by 0.197 nats per object over a fixed albedo and by 0.122 over gradient boosting on averaged colours, and reduces log-diameter error from 0.237 to 0.209 dex. The phase slope correlates with albedo (r = −0.43) and adds 0.132 nats where a fit exists. TabPFN matches NEO-140; their average beats both. Test NEOs, unsized by NEOWISE, have higher albedos than NEOWISE NEOs of similar H; cross-fitted fine-tuning on other test objects absorbs part of this shift, adding 0.034 nats. For H between 20.5 and 23.5, both models rank sizes better than a fixed albedo (AUC 0.85 against 0.82), but recall at 140 m does not change significantly. Colours and phase curves are rare near that size, albedo dominates the remaining uncertainty, and test diameters carry 0.13 dex of uncertainty from an assumed beaming parameter.

**Keywords:** near-Earth objects; diameter estimation; asteroid albedo; phase curves; Zwicky Transient Facility; planetary defence; probabilistic prediction; thermal modelling; tabular foundation models

# 1 Introduction

Planetary-defence programmes measure survey completeness in terms of size rather than brightness. In the United States the survey goal set by Congress in 2005 is to catalogue 90% of NEOs larger than 140 m [VERIFY: George E. Brown, Jr. Near-Earth Object Survey Act]. Programmes such as the NEO Surveyor mission and the Vera C. Rubin Observatory Legacy Survey of Space and Time (LSST) are planned and judged against this threshold [VERIFY: Mainzer et al. 2023; Ivezić et al. 2019]. Yet a telescope observing in reflected light measures brightness, not size. An optical survey reports the absolute magnitude H, which depends on both diameter D and geometric albedo p:

$$D = \frac{1329\ \mathrm{km}}{\sqrt{p}}\,10^{-H/5}. \qquad (1)$$

When thermal-infrared photometry is available, diameter and albedo can be fitted jointly with a thermal model. NEOWISE and the Spitzer Space Telescope have done this for several thousand NEOs [VERIFY: Mainzer et al. 2011; Masiero et al. 2017; Trilling et al. 2010; Trilling et al. 2016]. Spitzer's IRAC camera alone observed 2,175 NEOs during the warm mission (Hora et al. 2025). Most known NEOs, and most of those discovered near 140 m, still have only optical data. For these objects, diameters are routinely obtained from Eq. (1) with an assumed albedo. The mean albedo inferred from a debiased NEO population model is 0.147 (Morbidelli et al. 2020), and 0.14 is the conventional choice.

At 140 m a fixed albedo produces errors large enough to matter. NEO albedos span roughly 0.02 to above 0.5. A factor of ten in albedo corresponds to a factor of 3.2 in diameter at fixed H. Absolute magnitudes of small NEOs are also uncertain by tenths of a magnitude, because they come from few observations at large phase angles. An error of 0.3 mag in H changes the inferred diameter by 15%. The object 2000 WP19 shows how these effects combine. Its catalogued H of 22.93 corresponds to 92 m at albedo 0.14, and an earlier value of 22.70 to 102 m. Spitzer measured 176 m, which implies an albedo near 0.04. A fixed-albedo survey estimate would place this object well below 140 m when it is above it.

Optical colours carry information about albedo because they track composition. C-complex asteroids are spectrally neutral and dark, while S-complex asteroids are redder and brighter. Moeyens, Myhrvold and Ivezić (2020) showed that Sloan Digital Sky Survey (SDSS) colours, combined with WISE-based albedos, can estimate main-belt asteroid sizes to about 17% relative to WISE (as summarised by Ivezić and Ivezić 2020). Ivezić and Ivezić (2020) extended this with data-driven models and predicted about 15% precision for LSST. Murray (2023) showed that main-belt albedos are predictable from proper orbital elements alone. These results suggest that colours and orbits together should narrow the albedo distribution of an NEO and so the distribution of its diameter.

Phase curves offer a second albedo indicator that does not require colour. Dark asteroids dim more steeply with phase angle than bright ones (Belskaya and Shevchenko 2000). The intercept of a phase curve is an absolute magnitude measured independently of the catalogue H. A survey that observes an NEO repeatedly over a range of phase angles therefore measures both quantities, in principle even for objects that have no colour at all.

Three features of the NEO problem make it harder to use colours, orbits and phase curves for sizing than these results suggest.

- **Sparse, mixed colour data.** Colours for small NEOs are sparse and come from many sources. An object may have one SDSS colour, a few spectrophotometric points from a dedicated programme, survey photometry in another system, or nothing. Averaging colours into a fixed feature vector discards the measurement errors and survey identities that show how far each value can be trusted. Wide-field surveys such as ZTF observe many more small NEOs, but as single detections at changing phase angles and rotational phases, not as colours.
- **Ambiguous colours.** Colour does not determine albedo uniquely. X-complex colours are shared by dark P-types and bright E-types, so the albedo distribution for a given colour can have two peaks.
- **Noisy inputs and labels.** Near 140 m both the inputs and the ground truth are uncertain. Absolute magnitudes of small NEOs are uncertain by tenths of a magnitude. The infrared diameters used as labels depend on thermal-model assumptions that differ between instruments: warm-Spitzer diameters, for example, rest on a single thermal band and an assumed beaming parameter (Trilling et al. 2016).

A model trained and tested on diameters from one instrument, with labels treated as exact, would overstate how well sizes can be predicted where the decision is made.

This study addresses one research question: **how much do orbits, multi-survey colour measurements and ZTF phase curves reduce the uncertainty of an individual NEO's diameter relative to a fixed-albedo conversion, and does that reduction change the decision whether the object exceeds 140 m?** We pursue two connected objectives. The first is to turn photometry that surveys already provide into albedo evidence that a probabilistic model can use. That evidence comprises:

- individual catalogue colours with their errors and survey identities;
- same-night g−r colours from ZTF detections;
- the slope and intercept of ZTF phase curves.

The second objective is to measure, against an independent infrared instrument, how much this evidence improves the predictive distribution of diameter and the 140 m decision, and to identify what limits it.

We use two probabilistic models with the same inputs. NEO-140 (Figure 1) keeps the physics of Eq. (1) explicit. An orbit-conditioned mixture prior over log albedo is combined analytically with evidence from a set transformer that reads individual colour and phase-slope measurements. A physics layer maps each albedo component to diameter, adds learned absolute-magnitude noise and, where a phase-curve fit exists, fuses the catalogue H with the phase-curve intercept. TabPFN v2 (Hollmann et al. 2025), a tabular foundation model with no built-in physics, serves as a strong generic alternative.

The models are tuned on NEOWISE diameters and tested on 882 NEOs whose diameters come from other instruments, mostly Spitzer, so instrument and population both change between training and test. We report the predictive likelihood, the 140 m decision and calibration separately, with bootstrap intervals and controlled ablations. We then trace the remaining error through the H–albedo–diameter relation and the thermal model behind the labels. On main-belt asteroids we also compare with a re-implementation of the orbital-element network of Murray (2023). Finally, we ask whether the shift between the NEOs that NEOWISE sized and those it did not can be learned, by fine-tuning on part of the test set and predicting the rest.

The results support five conclusions.

1. The improvement comes mainly from the inputs, not the architecture. Both models give a better diameter distribution than a fixed albedo or regression on averaged colours, the ZTF phase-curve features improve both, and their average is better than either. Replacing NEO-140's set transformer by per-colour summaries costs only 0.02 nats per object and nothing near 140 m.
2. A better diameter distribution changes the 140 m decision only modestly. Among objects selected by H to lie near the threshold, both models rank sizes better than the fixed albedo (AUC higher by 0.036–0.040), but recall at a fixed false-positive rate does not differ significantly. In a window selected by the measured diameter, neither ranking nor recall improves. Three factors explain why.
   Colours and phase curves are scarce for objects near 140 m, albedo rather than H dominates the remaining uncertainty, and the test diameters are themselves uncertain by about 0.13 dex because their beaming parameter was assumed.
3. How label noise enters the scoring rule decides which of two comparable models ranks first. This applies to any evaluation against infrared diameters.
4. On the main belt, most of NEO-140's advantage in point accuracy over Murray (2023) comes from its use of H. Its own advantage lies in the predictive distribution.
5. Part of the remaining error is a selection effect. NEOs without NEOWISE diameters have higher albedos than NEOWISE NEOs of similar H, and objects measured by both instruments show no calibration offset. Fine-tuning on other test objects, with every object predicted by a model that never saw its label, absorbs part of this shift: it improves the likelihood by 0.034 nats per object and by 0.031 near 140 m, and removes a third of the systematic offset in diameter.

Together, these results indicate what LSST and NEO Surveyor data will need to provide before sizes near 140 m can be predicted reliably from optical data.

# 2 Related work

**Albedo from thermal infrared.** Thermal models such as the near-Earth asteroid thermal model fit diameter and albedo from infrared fluxes and H [VERIFY: Harris 1998]. NEOWISE provides the largest homogeneous set of NEO diameters and albedos [VERIFY: Mainzer et al. 2011; Masiero et al. 2017; Nugent et al. 2015]. The ExploreNEOs and NEOSurvey programmes on warm Spitzer provide a complementary sample that extends to fainter targets (Trilling et al. 2010, 2016). NEOSurvey reported 80 NEOs in its first paper and was designed as a flux-limited survey of 597 targets, most too faint for NEOWISE (Trilling et al. 2016). Gustafsson et al. (2019) analysed 1,505 Spitzer-observed NEOs. They found that about 8% have nominal albedos above 0.5 and attributed part of this tail to light-curve variability and inaccurate H. Hora et al. (2018) showed that diameters and albedos derived at light-curve maxima and minima agree with the published values. These results define what we use as ground truth and indicate its error budget. Spitzer diameters derived from 4.5 µm fluxes alone carry uncertainties of roughly 20% [VERIFY] and depend on H. We therefore treat infrared diameters as noisy labels rather than exact values.

**Population albedo models.** Debiased NEO population models provide an albedo distribution conditioned on orbit (Morbidelli et al. 2020; [VERIFY: Nesvorný et al. 2024, NEOMOD]). Morbidelli et al. (2020) found a mean albedo of 0.147, no significant size dependence of the albedo distribution, and evidence that dark NEOs are preferentially disrupted at small perihelion distances. Population models describe the ensemble and are not designed to estimate individual objects. Murray (2023) trained neural-network ensembles to predict NEOWISE albedos of main-belt asteroids from proper elements and found significant correlations with position in the belt and with families. His networks take only the three proper elements and are trained by least squares, so they give a point estimate of albedo without a predictive distribution. A recent study fitted the albedo distribution of WISE-observed near-Earth asteroids as a function of orbital elements [VERIFY: authors and venue; ResearchGate record 399750656]. NEOs lack proper elements and have been transported from several source regions, so orbital information should constrain their albedos less than it constrains main-belt albedos. The orbit-only configuration of our model is the NEO analogue of these approaches. Section 6.10 compares our architecture with Murray's directly on the main belt. It serves as the reference for measuring what colours add.

**Albedo from colours.** The correlation between SDSS colours and albedo has been used to estimate sizes from optical data alone. Moeyens, Myhrvold and Ivezić (2020) reported about 17% size precision relative to WISE for main-belt asteroids [VERIFY: publication details], and Ivezić and Ivezić (2020) predicted about 15% for LSST. These studies used averaged catalogue colours of comparatively bright main-belt objects, with labels from the same survey (WISE) that defines the comparison. Our averaged-colour gradient-boosting baseline follows this design and applies it to NEOs. Tang et al. (2025) used transformer networks for taxonomy and albedo estimation from reflectance spectra. Their input is a complete spectrum of a single object. Ours is a sparse, variable set of broadband measurements from many surveys. The closest recent work is a catalogue of asteroid types, albedos and diameters inferred from Gaia DR3 data by a learned model that fuses reflectance spectra with orbital and physical parameters, supervised by infrared measurements [VERIFY: *ApJS* 2025, doi:10.3847/1538-4365/adefe1; authors, sample and validation protocol]. That study shares our aim of fusing several information sources. It differs in input, since Gaia DR3 provides reflectance spectra for comparatively few NEOs, and, as far as we could determine, in producing point estimates rather than a calibrated distribution of diameter. We are not aware of a study that combines individual colour measurements from multiple surveys, with their errors and survey identities, in a probabilistic model of NEO diameter evaluated against an independent infrared instrument. This claim is limited to the literature we searched and should be rechecked before submission.

**Phase curves and albedo.** The brightness of an asteroid falls with phase angle at a rate that depends on surface properties. Over the linear part of the phase curve, beyond the opposition surge, dark asteroids tend to have steeper slopes than bright ones (Belskaya and Shevchenko 2000). Mahlke, Carry and Denneau (2021) fitted phase curves to ATLAS photometry of about 95,000 asteroids [VERIFY: number] and showed that the phase-curve parameters differ systematically between taxonomic complexes. Survey phase curves therefore carry albedo information, in addition to providing an absolute magnitude. Because NEOs are observed over wide phase-angle ranges in a single apparition, the linear slope can be measured for many objects that lack precise colours.

**Sets and mixture outputs in machine learning.** Set-based networks process inputs of variable size without assuming an order [VERIFY: Zaheer et al. 2017; Lee et al. 2019]. Attention-based pooling of a learned seed vector over the set elements is the mechanism of the Set Transformer [VERIFY: Lee et al. 2019]. Mixture density networks output a Gaussian mixture and so can represent multimodal conditional distributions [VERIFY: Bishop 1994]. We inherit both components unchanged. What we add is their arrangement. The orbit prior and the colour term are separate mixtures combined by an exact Gaussian product, so the contribution of colour can be switched off and measured, and an object without colours returns the prior exactly. The diameter is never a free output; it is a deterministic transform of the albedo mixture through Eq. (1). A different route to probabilistic prediction on small tabular datasets is in-context learning by a transformer pretrained on synthetic tasks, as in TabPFN v2 (Hollmann et al. 2025). It needs no task-specific training and outputs a full predictive distribution, so we use it as a strong general-purpose baseline.

**Errors in inputs and labels.** Errors-in-variables likelihoods add the label variance to the predictive variance when scoring a probabilistic prediction. They are standard in astronomical regression but rarely used in learned asteroid-property models. Proper scoring rules such as the logarithmic score assess calibration and sharpness together [VERIFY: Gneiting and Raftery 2007]. We use the log score as the training objective and the primary metric. Because a planetary-defence user acts on a threshold, we also report decision metrics and reliability.

**ZTF photometry of asteroids.** ZTF observes the northern sky in g and r [VERIFY: Bellm et al. 2019]. The Fink broker associates its alerts with known solar-system objects and publishes phase-curve fits per band [VERIFY: Möller et al. 2021; Carry et al. 2024]. Colours from phase-curve fits depend on how well each band's curve is sampled. For NEOs observed during a single apparition at changing geometry, rotation and phase effects can dominate. We test raw detections, a simpler product, g−r colours from g and r exposures of the same object taken within 72 minutes, and the slope and intercept of a linear phase curve fitted to the detections.

# 3 Data

## 3.1 Sources and label definitions

Table 1 summarises the data. Orbital elements, absolute magnitudes, infrared diameters and albedos, and all catalogued colour measurements were taken from the SsODNet best-values table (ssoBFT) [VERIFY: Berthier et al. 2023]. For each asteroid it lists H with its uncertainty and orbital elements. It also lists a selected diameter and albedo with their sources and uncertainties, and every colour measurement with its colour index, value, error, facility, photometric system and technique. NEOs with NEOWISE diameters were identified through the JPL Small-Body Database query interface. For 10 of 10 objects checked against the NEOWISE PDS v2.0 archive, the JPL diameters equal the archived values. For these NEOs the NEOWISE diameter is the label. For all other NEOs the label is the SsODNet selected diameter, which for most objects comes from warm Spitzer programmes (ExploreNEOs and NEOSurvey) and for some from radar or other sources. Section 6.12 describes how these labels are derived and what that implies for their uncertainty. Figures S3 and S4 show NEOWISE and Spitzer images of objects with each type of label.

Each label has an uncertainty $\sigma_y$ in $y = \log_{10} D$. We take the reported fractional diameter error, impose a floor of 10%, and convert it with $\sigma_y = (\delta D / D)/\ln 10$. Where H has no reported uncertainty we assume 0.3 mag, and we impose a floor of 0.05 mag.

**Table 1.** Data used in this study. Diameters are medians of the infrared labels.

| Set | Objects | Label source | Median D | Role |
|---|---|---|---|---|
| Pretraining | 147,157 | SsODNet selected diameter, mostly NEOWISE | 3.9 km | Learn colour, orbit and albedo relations for non-NEOs |
| NEO training | 999 | NEOWISE (JPL / PDS v2.0) | 654 m | Fine-tuning |
| NEO validation | 246 | NEOWISE (JPL / PDS v2.0) | 556 m | Early stopping, baseline scatter |
| NEO test | 885 (882 evaluated) | Non-NEOWISE, mostly Spitzer | 520 m | All reported results |
| ZTF detections (Fink) | 685 NEOs, 218 main-belt | 37,256 and 33,632 detections | — | Raw ZTF input; same-night colours |
| ZTF same-night g−r | 746 objects | 10,966 g–r pairs | — | 274 training, 57 validation, 197 test NEOs; 218 main-belt |
| ZTF phase-curve fits | 739 objects | Linear fit per object | — | 272 training, 55 validation, 195 test NEOs; 217 non-NEOs |
| Main-belt benchmark | 143,036 | SsODNet, mostly NEOWISE | — | 114,429 training, 28,607 held out; comparison with Murray (2023) only |

## 3.2 Splits and label validation

Non-NEO asteroids form the pretraining set. NEOs with a NEOWISE diameter were assigned at random to training (80%) and validation (20%). NEOs whose diameter comes from any other source form the test set. The split therefore separates NEOs by the instrument that measured them, not at random. The model is tuned on NEOWISE diameters and evaluated on an independent instrument with different thermal modelling assumptions, so systematic differences between the two surveys count against the model. No object appears in more than one split, and the splits are identical in every dataset version used below.

We checked the test labels in three ways. First, we cross-matched the test set against the NEOWISE PDS v2.0 tables, which were combined per object by inverse-variance weighting. Three test objects also have NEOWISE diameters and were excluded, which leaves 882 evaluated objects. Second, we parsed the published Spitzer tables of Trilling et al. (2010) and Trilling et al. (2016). For the 68 test objects that appear in these tables, the test label equals the published diameter, with a ratio of 1.000. These 68 objects form the "Spitzer-verified" subset. Third, we confirmed that JPL diameters for the training NEOs match the NEOWISE archive, as noted above. The remaining 814 test labels were not individually verified against primary tables. The machine-readable tables of NEOSurvey and the full Spitzer flux catalogue (Hora et al. 2025) would allow this.

Of the 882 evaluated test objects, 76 are smaller than 140 m. The window 70 m ≤ D < 280 m, a factor of two either side of the threshold, contains 178 objects, of which 130 are larger than 140 m. (Five objects with labels of exactly 280 m fall outside it.) We use this window throughout as the decision-relevant subset. Because it selects objects by their measured diameter, it conditions on the outcome being predicted. We therefore also report a window defined by catalogue H alone, 20.5 ≤ H ≤ 23.5, which corresponds to 70–280 m at an albedo of 0.14. It contains 175 objects, of which 128 are larger than 140 m, and selects objects as an operational filter would, before any diameter is known.

## 3.3 Colour measurements

Each colour measurement becomes a token with three numerical features and four categorical identifiers. The numerical features are the standardised colour value, the base-10 logarithm of its error, and the phase angle divided by 30°. The identifiers are colour index, facility, photometric system and technique. Values are standardised per colour index by the median and a clipped standard deviation computed on the pretraining and NEO training sets. Categories that occur fewer than 20 times among training objects are merged into an "other" class. This leaves 35 colour indices, 38 facilities, 6 photometric systems and 7 techniques. Each object carries up to 16 catalogue colours, and up to 48 tokens when ZTF inputs are included.

Catalogue colours are concentrated on large objects. Figure 2b shows that the fraction of labelled NEOs with any colour measurement is about 10% in the smallest diameter bin (below about 50 m) and about 80% in the largest (above about 5 km). In the bins either side of 140 m it is 18–30% for catalogue colours and 21–34% when ZTF pair colours are included. Before modelling, a feasibility cross-match found 2,152 NEOs with infrared or radar diameters. Of the 172 between 100 and 200 m, only 22 had survey colours, with a median colour error of 0.20 mag. Among the 5,934 known NEOs with H between 21.5 and 23, the magnitudes most relevant to 140 m, only 114 had survey colours. Scarce colours near the threshold, rather than the network, are the main constraint on what this study could show.

![**Figure 2.** Labelled NEOs and colour coverage. (a) Infrared diameters of the 1,245 NEOWISE training and validation NEOs (filled blue) and of the 882 evaluated test NEOs with non-NEOWISE diameters (red outline); the dashed line marks 140 m. (b) Fraction of labelled NEOs with at least one catalogue colour (grey) and with a catalogue colour or a ZTF same-night g−r colour (green), in diameter bins with edges at 10, 70, 140, 280, 500, 1,000, 3,000 and 40,000 m; numbers give the NEOs per bin. The three test objects that also have NEOWISE diameters are excluded from both panels.](figures/fig2_data.png)

## 3.4 ZTF photometry

We retrieved ZTF detections of solar-system objects from the Fink broker for every NEO in the training, validation and test sets with a known association, and for a sample of main-belt asteroids for pretraining. This gave 37,256 detections of 685 NEOs and 33,632 detections of 218 main-belt asteroids. Each detection has a time, filter, PSF magnitude and error, together with ephemeris quantities. From these we computed reduced magnitudes and phase angles. We also retrieved Fink's sHG1G2 phase-curve fits (192,586 objects), which give H separately in g and r.

In the first ZTF experiment we added three kinds of tokens. These were the phase-curve fit parameters, the difference $H_g - H_r$, and up to 26 individual detections per object with reduced magnitude, error and phase angle. In the second experiment we replaced all of these with a single same-night colour, constructed as follows.

1. Each g detection was paired with the nearest r detection of the same object taken within 0.05 days (72 minutes). Over this interval the change in geometry is negligible and rotation contributes scatter rather than bias.
2. A phase-reddening slope was fitted across all pairs after removing per-object means; it was 0.47 mmag per degree. Each pair colour was corrected to zero phase.
3. For each object we took the inverse-variance-weighted median of pair colours. Its uncertainty was the largest of the robust standard error (MAD/√n), the photometric error and 0.02 mag.
4. ZTF colours were mapped to the SDSS g−r scale with a linear relation fitted to the 31 objects whose SDSS g−r error is below 0.05 mag and whose ZTF pair error is below 0.03 mag: $(g-r)_{\mathrm{SDSS}} = 0.141 + 0.766\,(g-r)_{\mathrm{ZTF}}$, with 0.06 mag scatter.

The result is a g−r colour for 746 objects from 10,966 pairs, with a median of 10 pairs per object, a median uncertainty of 0.042 mag and a median phase angle of 26°. The colour enters the model as an ordinary g−r token on the SDSS scale with its own facility and technique labels.

Two checks indicate that the pair colour measures composition (Figure 3). For the 54 objects with precise colours in both surveys, the ZTF pair colour correlates with SDSS g−r (r = 0.73). For the 260 objects with an infrared albedo and a precise pair colour, the colour separates C-complex from S-complex taxonomies and correlates with log albedo (r = 0.68). Fink's $H_g - H_r$, by contrast, is uncorrelated with the pair colour (r = 0.03). Because the two quantities should agree for well-sampled phase curves, this indicates that the band-by-band fits are not yet reliable for these NEOs.

![**Figure 3.** ZTF same-night g−r colours. (a) Pair colour at zero phase against SDSS g−r for the 54 objects with precise values in both (error bars are 1σ); the line is the calibration fitted on the 31 most precise objects. (b) Infrared albedo against the calibrated pair colour for 260 objects with precise colours, coloured by taxonomic complex from SsODNet; grey points have no taxonomy.](figures/fig3_ztf_colours.png)

Figure 4 shows the actual ZTF images behind two of these pair colours. The asteroid appears in the science exposure and in the difference image, but not in the reference image, which was built from earlier exposures when it was elsewhere on the sky.

![**Figure 4.** ZTF images of two test NEOs, retrieved from the Fink broker: the 63 × 63-pixel (about 1 arcmin) science exposure, the reference image and their difference, centred on the alert position (orange circle). For each asteroid the rows are the g and r exposures of the same-night pair with the smallest combined photometric error. 2002 NV16 (infrared diameter 144 m): g = 19.70 ± 0.15 and r = 19.30 ± 0.13, taken 39 minutes apart on 2024-12-21. 2002 XC91 (325 m): g = 19.76 ± 0.17 and r = 19.55 ± 0.11, 69 minutes apart on 2020-04-23. The residuals beside 2002 NV16 in the r-band difference image come from imperfect subtraction of a bright star. Display stretch is linear and referenced to the background; difference images use a symmetric red–blue scale. The third example object, 2000 WP19, has no ZTF detections (Section 6.7).](figures/fig8_ztf_images.png)

## 3.5 ZTF phase-curve fits

From the same Fink detections we fitted one phase curve per object. Reduced g magnitudes were shifted onto the r band using the object's pair colour, or 0.55 mag where it had none. A straight line in phase angle, with intercept $H_z$ and slope $\beta$ (Eq. 12 in Section 4.8), was then fitted to the reduced magnitudes. The fit was weighted by the photometric errors, with a floor of 0.03 mag, and repeated three times with 3σ clipping. Parameter uncertainties were scaled by the robust residual scatter, with a floor of 0.05 mag, so that rotation and other unmodelled variation enlarge them. An object was fitted if it had at least eight detections spanning at least 8° of phase. NEOs are usually observed far from opposition, where the curve is close to linear. The intercept $H_z$ therefore omits the opposition surge and is not a standard absolute magnitude; the model learns the offset between $H_z$ and the catalogue H (Section 4.8).

This produced fits for 739 objects in the dataset: 272 NEO training, 55 validation and 195 test objects, and 217 non-NEOs. The median slope was 0.033 mag per degree, with a median uncertainty of 0.002 mag per degree. The median uncertainty of $H_z$ was 0.04 mag. Fits use only ZTF photometry and no infrared labels, so they can be computed for test objects without leakage.

# 4 Method

## 4.1 Problem setting

For asteroid $i$ we observe an orbit vector $\mathbf{o}_i$, an absolute magnitude $H_i$ with uncertainty $\sigma_{H,i}^{\mathrm{rep}}$, and a set of $n_i \ge 0$ colour tokens $\mathcal{C}_i = \{\mathbf{c}_{ij}\}_{j=1}^{n_i}$. The target is $y_i = \log_{10} D_i$ from an infrared measurement with uncertainty $\sigma_{y,i}$. The model outputs a predictive density $q(y \mid \mathbf{o}_i, H_i, \mathcal{C}_i)$ for the true log diameter and the probability $P_i = \Pr(D_i > 140\ \mathrm{m})$. Taking logarithms of Eq. (1) gives the identity that the physics layer enforces:

$$y = \log_{10}(1.329\times10^{6}\ \mathrm{m}) - \tfrac{1}{2}\,\ell - H/5, \qquad \ell = \log_{10} p. \qquad (2)$$

Learning is restricted to a distribution over $\ell$. Diameter, its uncertainty and the 140 m probability follow from Eq. (2). Figure 1 shows the architecture.

![**Figure 1.** NEO-140 architecture. Orbit features produce a K = 3 Gaussian-mixture prior over log albedo. A set transformer encodes any number of colour tokens and, with the orbit context, produces an M = 2 mixture term. Their analytic product (K × M components) is mapped to log diameter by Eq. (2), with absolute-magnitude noise added. Objects without colours receive the prior unchanged.](figures/fig1_architecture.png)

## 4.2 Orbit prior

The orbit vector has 18 features: $\log_{10} a$, $e$, $\sin i$, $\log_{10} q$, the Tisserand parameter with respect to Jupiter divided by 3, $(H-15)/4$, and a one-hot encoding of 12 dynamical classes (NEO, Mars-crosser, Hungaria, Phocaea, inner, middle and outer main belt, Hilda, Cybele, Trojan, trans-Neptunian and Centaur). A two-layer perceptron with width $d = 64$ maps it to a context vector $\mathbf{h}^{o}_i$, and a linear head maps the context to a $K$-component Gaussian mixture over log albedo:

$$\pi(\ell \mid \mathbf{o}_i) = \sum_{k=1}^{K} \alpha_{ik}\,\mathcal{N}\!\left(\ell;\ m_{ik},\ s_{ik}^{2}\right). \qquad (3)$$

Weights come from a softmax, and standard deviations from a softplus with a floor of 0.02 dex. We use $K = 3$. The component means are initialised at −1.3, −0.6 and −0.3, corresponding to albedos 0.05, 0.25 and 0.50. The prior includes H through the orbit vector because the albedo distribution of a magnitude-limited sample depends on H.

## 4.3 Colour encoder

Token $j$ of object $i$ is embedded as

$$\mathbf{e}_{ij} = \mathbf{W}\,[z_{ij},\ \log_{10}\sigma_{ij},\ \phi_{ij}/30^{\circ}]^{\top} + \mathbf{E}^{\mathrm{idx}}[\kappa_{ij}] + \mathbf{E}^{\mathrm{fac}}[f_{ij}] + \mathbf{E}^{\mathrm{sys}}[s_{ij}] + \mathbf{E}^{\mathrm{tech}}[t_{ij}], \qquad (4)$$

Here $z$ is the standardised value, $\sigma$ the reported error, $\phi$ the phase angle, and $\kappa, f, s, t$ the colour index, facility, photometric system and technique. Each $\mathbf{E}$ is a learned embedding table. Adding embeddings instead of concatenating them lets the model learn a per-survey offset in the same space as the value. Calibration between surveys can therefore be absorbed without hand-built transformations.

Two pre-norm transformer encoder layers with four heads, a feed-forward width of $2d$ and GELU activations let tokens attend to one another. This allows the model, for example, to down-weight an imprecise value that conflicts with a precise one. The set is pooled by multi-head attention from a learned seed vector:

$$\mathbf{h}^{c}_i = \mathrm{LayerNorm}\!\left(\sum_{j} a_{ij}\,\mathbf{V}\mathbf{u}_{ij}\right), \qquad a_{ij} = \operatorname{softmax}_j\!\left(\frac{(\mathbf{Q}\mathbf{s})^{\top}\mathbf{K}\mathbf{u}_{ij}}{\sqrt{d}}\right), \qquad (5)$$

Here $\mathbf{u}_{ij}$ are the encoded tokens and $\mathbf{s}$ is the seed. Padding is masked. The encoding does not depend on token order and accepts any number of tokens.

## 4.4 Colour term and analytic update

The pooled colour vector is concatenated with the orbit context. A one-layer perceptron and a linear head map them to an $M$-component mixture over $\ell$:

$$\lambda(\ell \mid \mathcal{C}_i, \mathbf{o}_i) = \sum_{m=1}^{M} \beta_{im}\,\mathcal{N}\!\left(\ell;\ n_{im},\ t_{im}^{2}\right). \qquad (6)$$

We use $M = 2$, with means initialised at albedos 0.06 and 0.32 and a standard-deviation floor of 0.03 dex. Two components let the model represent the dark-or-bright ambiguity of X-complex colours. The albedo posterior is the normalised product of Eqs. (3) and (6). Gaussian products are closed, so this posterior is again a mixture, with $K \times M$ components:

$$w_{ikm} \propto \alpha_{ik}\,\beta_{im}\,\mathcal{N}\!\left(m_{ik};\ n_{im},\ s_{ik}^{2}+t_{im}^{2}\right), \qquad (7a)$$

$$v_{ikm} = \left(s_{ik}^{-2}+t_{im}^{-2}\right)^{-1}, \qquad \mu_{ikm} = v_{ikm}\left(\frac{m_{ik}}{s_{ik}^{2}}+\frac{n_{im}}{t_{im}^{2}}\right). \qquad (7b)$$

The weights are normalised in log space. For an object without colours the update is skipped, and the posterior equals the prior in Eq. (3). The difference between the posterior and the prior thus measures what colour contributes for each object.

The colour term receives the orbit context. Eq. (6) is therefore a learned evidence term that may itself depend on the orbit, not a likelihood in the strict sense. The factorisation fixes the structure of the computation but does not force the colour term to ignore orbital information. We use "likelihood" for this term as shorthand and return to the point in Section 7.

## 4.5 Physics layer with absolute-magnitude noise

Each albedo component is mapped to a log-diameter component through Eq. (2). Its variance combines the albedo variance with the absolute-magnitude variance:

$$\mu^{D}_{ikm} = \log_{10}(1.329\times10^{6}) - \tfrac{1}{2}\mu_{ikm} - H_i/5, \qquad (8a)$$

$$\left(\sigma^{D}_{ikm}\right)^{2} = \tfrac{1}{4}v_{ikm} + \tfrac{1}{25}\left[\left(\sigma_{H,i}^{\mathrm{rep}}\right)^{2} + s_{\mathrm{sys},g(i)}^{2}\right]. \qquad (8b)$$

Here $s_{\mathrm{sys},g}$ is a learned systematic H error for group $g$, either NEO or non-NEO, initialised at 0.15 mag. Reported H uncertainties for small NEOs are often too small, or replaced by a default value, so the extra term lets the training data determine how much additional H noise is present. The predictive density for the true log diameter is

$$q(y \mid \cdot) = \sum_{k,m} w_{ikm}\,\mathcal{N}\!\left(y;\ \mu^{D}_{ikm},\ (\sigma^{D}_{ikm})^{2}\right), \qquad (9)$$

and the probability of exceeding 140 m is

$$P_i = \sum_{k,m} w_{ikm}\,\Phi\!\left(\frac{\mu^{D}_{ikm} - \log_{10}140}{\sigma^{D}_{ikm}}\right). \qquad (10)$$

## 4.6 Errors-in-variables training objective

The infrared label $\tilde y_i$ is a noisy measurement of $y_i$ with standard deviation $\sigma_{y,i}$. Convolving Eq. (9) with the label noise gives the training loss:

$$\mathcal{L}_i = -\log \sum_{k,m} w_{ikm}\,\mathcal{N}\!\left(\tilde y_i;\ \mu^{D}_{ikm},\ (\sigma^{D}_{ikm})^{2} + \sigma_{y,i}^{2}\right). \qquad (11)$$

Without the label term, the model would be pushed to widen its predictive distribution to cover label noise, and its stated uncertainty for the true diameter would be too large. With the label term, $q$ describes the true diameter, while the loss scores the model against what was actually measured. We report the same quantity, averaged over objects, as the test negative log-likelihood (NLL) in nats per object of $\log_{10} D$. Lower values are better, and a density in dex units can produce negative values.

## 4.7 Training

Training has two stages (Algorithm 1). In pretraining, all parameters are trained on 147,157 non-NEO asteroids for six epochs. We use AdamW with learning rate $2\times10^{-3}$, weight decay $10^{-4}$, batch size 512, cosine learning-rate decay and gradient clipping at norm 5. A random subset of the pretraining set is held out to select the best epoch. In fine-tuning, all parameters are trained on the 999 NEO training objects with learning rate $5\times10^{-4}$ and batch size 128 for up to 80 epochs. Training stops when the validation NLL on the 246 NEO validation objects has not improved for 10 epochs, and the best validation checkpoint is kept. Dropout is 0.1 throughout. The model has 112,465 parameters. Each configuration is trained with three random seeds. Predictions are combined by averaging the three mixtures with equal weights, which gives a mixture of $3KM$ components.

```
Algorithm 1  NEO-140 training and prediction
Input: pretraining set P (non-NEOs), NEO training set T, NEO validation set V
for seed in {0, 1, 2}:
    initialise θ (orbit MLP, prior head, colour encoder, colour head, s_sys)
    PRETRAIN: for 6 epochs over P: minimise mean L_i (Eq. 11) with AdamW, lr 2e-3
    FINE-TUNE: for up to 80 epochs over T: minimise mean L_i, lr 5e-4
               evaluate mean L_i on V; keep best; stop after 10 epochs without improvement
    store θ_seed
Predict for object i:
    prior   (α, m, s)   ← PriorHead(OrbitMLP(o_i))                       Eq. 3
    if n_i > 0:
        h_c             ← AttentionPool(Transformer(Embed(C_i)))         Eqs. 4–5
        (β, n, t)       ← ColourHead([h_c, OrbitMLP(o_i)])               Eq. 6
        (w, μ, v)       ← GaussianProduct(prior, colour term)            Eq. 7
    else: (w, μ, v) ← prior
    (μ^D, σ^D)          ← PhysicsLayer(μ, v, H_i, σ~H~,i, s_sys)          Eq. 8
    average mixtures over seeds; return q(y) (Eq. 9) and P_i (Eq. 10)
```

## 4.8 Phase-curve extension

The phase-curve fits of Section 3.5 enter the model in two places, which we test separately and together. Each fit has the form

$$m_{r}(\phi) = H_z + \beta\,\phi, \qquad (12)$$

where $m_r$ is the reduced r-band magnitude, $\phi$ the phase angle, $\beta$ the linear phase slope and $H_z$ the intercept.

**Phase-slope token.** The slope is an albedo indicator (Section 2), so it enters the colour encoder as one more token. Its value is standardised as $z_\beta = (\beta - 0.031)/0.008$, using the median and spread of the slopes. Its error feature is $\log_{10}$ of the slope uncertainty, with a floor of 0.002 mag per degree, divided by 0.008 and multiplied by 0.1 to bring it into the range of colour errors. Its phase feature is the mean phase angle of the fit divided by 30°. The token receives a new category in each of the four vocabularies of Eq. (4), so the encoder learns its meaning from the data rather than treating it as a colour. No other part of the model changes.

**Fusion of the phase-curve magnitude.** The intercept is an absolute magnitude measured independently of the catalogue H. For objects with a fit, the physics layer replaces $H_i$ and its variance in Eq. (8) by their inverse-variance combination with the shifted intercept:

$$v_H = \left(\sigma_{H,i}^{\mathrm{rep}}\right)^2 + s_{\mathrm{sys},g(i)}^2, \qquad v_z = \sigma_{z,i}^2 + s_z^2, \qquad (13a)$$

$$\tilde H_i = \frac{H_i/v_H + (H_{z,i} + \delta)/v_z}{1/v_H + 1/v_z}, \qquad \tilde v_i = \left(\frac{1}{v_H} + \frac{1}{v_z}\right)^{-1}. \qquad (13b)$$

Here $\sigma_{z,i}$ is the fitted uncertainty of $H_z$, $\delta$ a learned offset between the intercept and the catalogue scale (initialised at zero), and $s_z$ a learned systematic error of the intercept (initialised at 0.3 mag). The offset absorbs both the colour difference between the r and V bands and the omission of the opposition surge by a linear fit, which act in opposite directions. Objects without a fit keep Eq. (8) unchanged. The fusion adds two parameters. Training and the loss are otherwise unchanged.

# 5 Experimental design

## 5.1 Model configurations

We trained eleven configurations, three seeds each, on the same splits.

- **NEO-140, catalogue colours** (the full model of the first round, also retrained as "catalogue-only" for the ZTF comparisons). Catalogue colour tokens only.
- **Orbit prior only.** The colour encoder and update are removed, so the prediction is Eq. (3) passed through Eq. (8).
- **Single Gaussian.** $K = M = 1$.
- **No H-noise term.** $s_{\mathrm{sys}}$ fixed at zero, so only the reported H error enters Eq. (8).
- **No pretraining.** Fine-tuning from random initialisation.
- **NEO-140 + raw ZTF.** Catalogue colours plus Fink phase-curve parameters, $H_g - H_r$ and up to 26 individual ZTF detections.
- **NEO-140 + ZTF pair colour.** Catalogue colours plus the same-night g−r token.
- **+ phase slope.** The pair-colour model plus the phase-slope token of Section 4.8.
- **+ H fusion.** The pair-colour model with the fusion of Eq. (13), without the slope token.
- **+ ZTF phase-curve physics.** Both the phase-slope token and H fusion.
- **Per-colour summaries (set-transformer ablation).** The phase-curve physics model with the set transformer of Section 4.3 replaced by fixed summaries.
  - **Summary features.** For each of the 35 colour indices, including the phase-slope token, the measurements are reduced to five values:
    - their inverse-variance mean;
    - the combined log error;
    - the mean phase angle;
    - $\log(1 + n)$ for $n$ measurements;
    - a presence flag.
  - **Discarded information.** Facility, photometric system and technique are discarded, as in averaged-colour regression. A ZTF pair colour is therefore averaged with any catalogue g−r.
  - **Network.** A multilayer perceptron with two hidden layers maps the 175 summary values to the same 64-dimensional vector that the set transformer passes to the colour term of Eq. (6). It has 20,032 parameters, against 89,792 in the set transformer.
  - **Phase-slope token.** The phase slope is a single measurement, so its summary equals its input.
  - **Unchanged components.** The orbit prior, mixture output, phase-curve fusion, physics layer, loss, pretraining and fine-tuning schedule, splits and seeds are those of the reference model.

The first five use the round-one dataset. The ZTF configurations use datasets built with the same splits, the same catalogue tokens and the same seeds, so differences between them isolate the ZTF input. The three phase-curve configurations add their inputs to the pair-colour dataset and are compared with the pair-colour model. The per-colour-summary configuration is compared with the phase-curve physics model. Each ablation removes exactly one component. The single-Gaussian ablation changes both the prior and the colour term together, and we attribute its effect to the mixture output as a whole.

**Cross-fitted fine-tuning (Section 6.13).** Three further variants continue the fine-tuning of the three seeds of the phase-curve physics model.

- **Folds.** The test set is divided once into five folds by a fixed random permutation, the same for every seed and variant.
- **Training pool.** For each fold, the model is fine-tuned on the NEOWISE training NEOs together with the test objects of the other four folds, and then predicts the held-out fold. Every test prediction therefore comes from a model that never saw that object's label, although it has seen labels of other objects from the same instruments and population. The three test objects that also have NEOWISE diameters are never used.
- **Schedule.** Early stopping uses the NEOWISE validation NEOs together with 15% of the test objects in the training pool. The learning rate is 3 × 10⁻⁴, the batch size 128, the patience 10 epochs and the maximum 80 epochs.
- **Variants.** *Cross-fitted* uses this pool unchanged. *Cross-fitted + flag* adds one input to the orbit prior, equal to 1 for objects with a NEOWISE diameter (and for the pretraining asteroids) and 0 otherwise. Whether NEOWISE sized an object is known at prediction time, so the flag lets the model learn the selection difference between the two groups without seeing the test label. Its weights are initialised to zero, so fine-tuning starts from the reference model. The *control* repeats the same continued fine-tuning on the NEOWISE NEOs alone, to separate the effect of the test labels from that of further training.

## 5.2 Baselines

- **Fixed albedo 0.14.** Eq. (2) with $p = 0.14$. The predictive distribution is Gaussian, with standard deviation equal to the scatter of the residuals on the NEO training set.
- **Population mixture.** A three-component Gaussian mixture fitted to the implied log albedos of the NEO training set, applied to every object through Eq. (2). It represents a population albedo distribution that ignores the individual orbit and colours.
- **Averaged colours with gradient boosting.** Following the averaged-colour approach of Moeyens et al. (2020) and Ivezić and Ivezić (2020), this baseline averages each object's standardised colours per index for the eight most common indices. A histogram gradient-boosting regressor (400 iterations, learning rate 0.05) predicts log albedo from these averages and the 18 orbit features. It is trained on 60,000 pretraining objects and the NEO training set, with NEO examples up-weighted twenty-fold. Its predictive distribution is Gaussian, with scatter equal to the residual standard deviation on the NEO validation set.

- **TabPFN v2.** A transformer pretrained on synthetic tabular data that performs regression by in-context learning, without gradient training on the task (Hollmann et al. 2025). It receives the features of the averaged-colour baseline, in which the ZTF pair colour is averaged with other g−r values. A second variant also receives the phase slope and $H_z - H$. The context set is the 1,245 NEOWISE training and validation NEOs, and the target is the implied log albedo. TabPFN outputs a histogram over the target with 5,000 bins. We convert each bin to a Gaussian component in log diameter with the bin's mean and variance, which reproduces TabPFN's predictive mean to within 0.008 in log albedo. We used version 2.1.3 of the `tabpfn` package with eight internal estimators and three random seeds, ensembled like NEO-140.

All baselines use the same H values, splits and labels as NEO-140.

## 5.3 Metrics

We report four groups of metrics.

1. **Probabilistic accuracy:** the test NLL of Eq. (11).
2. **Point accuracy:** the root-mean-square error of the predictive mean of $\log_{10} D$ (in dex) and the median absolute fractional diameter error $|10^{\hat y - \tilde y} - 1|$.
3. **The 140 m decision:** the area under the ROC curve (AUC) and recall at a 10% false-positive rate. Hard labels are $\tilde D > 140$ m.
4. **Calibration of $P_i$:** the Brier score and the expected calibration error (ECE, ten equal-width bins), both computed against soft labels $\Phi((\tilde y - \log_{10} 140)/\sigma_y)$. Soft labels avoid penalising a model for disagreeing with a label that is itself uncertain near the threshold.

Results are given for the whole test set (882 objects) and for subsets: the 70–280 m window (178), the H-defined window 20.5 ≤ H ≤ 23.5 (175; Sections 6.2 and 6.13), objects with any colour photometry (417 for the pair-colour dataset, 336 for catalogue colours only), objects with a ZTF pair colour (197), window objects with a pair colour (17), objects with a ZTF phase-curve fit (195), window objects with a fit (15), and the Spitzer-verified objects (68).

## 5.4 Uncertainty of comparisons

Model differences are evaluated with a paired bootstrap over test objects (500 resamples). We report the median difference and the 2.5th and 97.5th percentiles. For NLL we report the reference model's improvement, the NLL of the comparison minus the NLL of the reference, so positive values favour the reference. A comparison is called significant when the 95% interval excludes zero. The bootstrap covers sampling of test objects but not training randomness. We therefore also report single-seed NLLs to show the variation between seeds.

## 5.5 Main-belt comparison with Murray (2023)

Murray (2023) is the closest published method for orbit-based albedo prediction, but it was evaluated on main-belt asteroids, where orbits carry much more albedo information than for NEOs. To compare the architectures directly, we built a main-belt benchmark from the pretraining set. It contains asteroids classified as main belt, Hungaria or Phocaea that have proper elements and an infrared albedo between 0.001 and 1, 143,036 objects in total. A random 20% (28,607 objects, 19,622 of them smaller than 5 km) was held out for testing, and the remaining 114,429 were used for training.

We re-implemented Murray's method from his description. The inputs are the standardised proper semi-major axis, eccentricity and sine of inclination. Each network has six hidden layers of 64 ReLU units and is trained on log albedo with a root-mean-square loss. Before training, every network draws a new set of albedos, each sampled within its reported error from a normal distribution truncated to (0, 1]. Each network uses a random 20% of its training set for early stopping, with Adam at learning rate $10^{-3}$, batch size 1024 and a patience of 20 epochs. The prediction is the mean of ten networks. The hidden width and optimiser settings are our choices where the description left them open. As a control for input information, we trained the same ensemble with H as a fourth input ("Murray + H"). NEO-140 has H in its orbit vector, so this control isolates the architecture from the inputs.

We trained three NEO-140 variants on the same training objects, with three seeds each and no NEO fine-tuning. The first uses the standard 18 osculating-orbit features. The second appends the same standardised proper elements and a flag for their availability. The third adds catalogue colour tokens. The orbit variants were trained for up to 100 epochs with early stopping (patience 3), and the colour variant for the six pretraining epochs of Section 4.7. Their point estimate of log albedo is the median of the albedo posterior.

Following Murray (2023), the primary metric is the mean absolute error in $\log_{10} p$ and its reduction relative to predicting the mean training log albedo. We also report it separately for objects smaller and larger than 5 km, together with the RMSE and NLL of log diameter. Murray's networks give point estimates. To score them by likelihood, we assign each a Gaussian in log diameter whose width is the standard deviation of its training residuals. Differences are evaluated by a paired bootstrap over the held-out objects (1000 resamples). We also reproduced Murray's own protocol, in which the error is computed on the objects used for fitting.

## 5.6 Computation

All experiments ran on CPUs in a cloud container. A pretraining epoch over 147,157 objects took about 47 s with four threads, and about 117 s with two threads when 48 tokens were allowed per object. Training five configurations with three seeds each took about 1–1.5 hours on four cores. Inference is a single forward pass and takes well under a millisecond per object. The three phase-curve configurations took about as long as the pair-colour model. A TabPFN fit with prediction for the validation and test NEOs took about 2.5–3.5 minutes on four threads. A variant whose context added 3,755 non-NEOs did not finish within an hour and was stopped. In the main-belt comparison, each Murray network trained for 120–170 epochs, and the NEO-140 orbit variants stopped after about 20 epochs. Retrieving the Fink ZTF data required batched queries with retries, because large requests timed out at the gateway.

# 6 Results

## 6.1 Does NEO-140 improve the diameter distribution relative to the baselines?

Table 2 gives the results for the whole test set and for the 70–280 m window. On the whole test set, NEO-140 with ZTF pair colours reaches an NLL of −0.193, compared with −0.022 for the fixed albedo of 0.14. The paired improvement is 0.173 nats per object, with a 95% interval of 0.130 to 0.226 (Table 4). The improvement over the population mixture is 0.135 (0.089 to 0.191). Over the averaged-colour gradient-boosting baseline it is 0.099 (0.047 to 0.149), and over the orbit-only configuration 0.039 (0.016 to 0.064). Every one of these intervals excludes zero. Adding the ZTF phase-curve features of Section 4.8 improves the whole-test NLL further, to −0.218, and the RMSE to 0.209 dex (Section 6.6). Against the fixed albedo this model gains 0.197 (0.157 to 0.242), and against the averaged-colour baseline 0.122 (0.077 to 0.172). Tables 2–4 otherwise use the pair-colour model as the reference, because the ablations of Section 6.4 were run for it and its catalogue-colour counterpart.

Point accuracy improves less than probabilistic accuracy. The RMSE of log diameter falls from 0.237 dex with a fixed albedo to 0.212 dex. The median fractional diameter error falls from 38% to 35%. The averaged-colour baseline reaches a lower median fractional error (33%) at a similar RMSE (0.214 dex) but a much worse NLL (−0.094). Its predictive distribution has a single width for every object, so it cannot express that some objects are well constrained and others are not. Most of NEO-140's advantage lies in the shape and width of each predictive distribution, not in the position of its centre.

Figure 5 shows the predicted against the infrared diameters. With a fixed albedo, objects with colours (blue) lie mostly above the diagonal, and objects without colours (grey) mostly below. Colours are measured preferentially for bright, high-albedo objects, so a single albedo overestimates their size and underestimates the rest. NEO-140 removes most of this split. The largest remaining underestimates are objects without colours, which by Eq. (1) must be much darker than the orbit prior expects or have erroneous H values.

**Table 2.** Test-set performance. NLL is the negative log-likelihood of the infrared log diameter in nats per object (lower is better); RMSE is in dex; MFE is the median absolute fractional diameter error; recall is at a 10% false-positive rate for D > 140 m; Brier score and ECE are computed against soft labels. All NEO-140 rows are three-seed ensembles.

| Model | NLL | RMSE | MFE | AUC | Recall | Brier | ECE |
|---|---|---|---|---|---|---|---|
| *All test NEOs (n = 882)* | | | | | | | |
| Fixed albedo 0.14 | −0.022 | 0.237 | 38% | 0.979 | 0.935 | 0.025 | 0.024 |
| Population mixture | −0.056 | 0.236 | 43% | 0.979 | 0.935 | 0.023 | 0.025 |
| Averaged colours + GBM | −0.094 | 0.214 | 33% | 0.980 | 0.944 | 0.021 | 0.016 |
| Orbit prior only | −0.154 | 0.217 | 40% | 0.980 | 0.940 | 0.021 | 0.027 |
| NEO-140, catalogue colours | −0.185 | 0.213 | 35% | 0.980 | 0.934 | 0.020 | 0.021 |
| NEO-140, + raw ZTF | −0.175 | 0.215 | 36% | 0.977 | 0.927 | 0.022 | 0.025 |
| NEO-140, + ZTF pair colour | −0.193 | 0.212 | 35% | 0.978 | 0.932 | **0.020** | 0.019 |
| NEO-140, + ZTF phase-curve physics | **−0.218** | **0.209** | 35% | 0.979 | 0.937 | **0.020** | 0.020 |
| *70–280 m (n = 178)* | | | | | | | |
| Fixed albedo 0.14 | −0.146 | 0.201 | 42% | 0.870 | **0.723** | 0.084 | **0.101** |
| Population mixture | −0.174 | 0.216 | 49% | 0.870 | **0.723** | 0.083 | 0.117 |
| Averaged colours + GBM | −0.085 | 0.217 | 45% | 0.875 | 0.685 | 0.079 | 0.104 |
| Orbit prior only | −0.152 | 0.206 | 49% | 0.886 | 0.715 | 0.081 | 0.136 |
| NEO-140, catalogue colours | **−0.188** | **0.193** | **38%** | **0.888** | 0.700 | **0.075** | 0.117 |
| NEO-140, + raw ZTF | −0.120 | 0.209 | 43% | 0.879 | 0.685 | 0.085 | 0.143 |
| NEO-140, + ZTF pair colour | −0.161 | 0.197 | 40% | 0.882 | 0.685 | 0.078 | 0.130 |
| NEO-140, + ZTF phase-curve physics | −0.170 | 0.198 | 42% | 0.885 | 0.700 | 0.076 | 0.118 |

![**Figure 5.** Predicted against infrared diameter for the 882 test NEOs. (a) Fixed albedo 0.14. (b) NEO-140 with ZTF pair colours (predictive mean of the three-seed ensemble). Blue points have at least one colour measurement, grey points none. Dashed lines mark 140 m; the solid line is equality.](figures/fig4_pred_vs_ir.png)

## 6.2 Does the improvement change the 140 m decision?

Only modestly, and only for ranking. On the whole test set, the AUC is 0.978 for NEO-140 with pair colours and 0.979 for the fixed albedo. Recall at a 10% false-positive rate is 0.932 and 0.935. Neither paired difference is distinguishable from zero: −0.001 (−0.008 to 0.005) for AUC and −0.5 (−2.6 to 3.0) objects per hundred for recall (Table 4). These values are high because most test objects are far from 140 m, where any method classifies correctly. In the 70–280 m window the task is harder. The fixed albedo reaches an AUC of 0.870 and a recall of 0.723. The best NEO-140 configuration reaches an AUC of 0.888 and a recall of 0.700, and the configuration with pair colours 0.882 and 0.685. The recall difference relative to the fixed albedo is −2.4 per hundred (−9.3 to 9.2). The interval is wide enough to include a gain or a loss of about nine objects per hundred, so we can neither claim nor exclude a modest effect.

The label-defined window selects objects by the quantity being predicted, whereas an operational filter can select only on H. In the H-defined window (20.5 ≤ H ≤ 23.5, 175 objects) the picture changes. The fixed albedo reaches an AUC of 0.816 and a recall of 0.586 at a 10% false-positive rate. NEO-140 with ZTF phase-curve physics reaches 0.852 and 0.570, TabPFN 0.856 and 0.609, and averaged-colour gradient boosting 0.835 and 0.516. The AUC gain over the fixed albedo is +0.036 (0.004 to 0.073) for NEO-140 and +0.040 (0.011 to 0.071) for TabPFN. That of gradient boosting, +0.021 (−0.021 to 0.057), is not distinguishable from zero, and neither is any recall difference: +0.7 per hundred (−10.2 to 16.5) for NEO-140. The NLL gain over the fixed albedo is larger here than in the label window, 0.204 nats (from +0.154 to −0.050), partly because the fixed albedo underestimates diameters in this window by a median of 0.085 dex. In a narrower window chosen after inspecting these results, 21 ≤ H ≤ 23 (107 objects), the AUC gain of NEO-140 is +0.096 (0.031 to 0.164); we report it as exploratory. NEO-140 therefore orders objects near the threshold better than H alone does. At an operating point of 10% false positives, with 128 objects larger than 140 m, the improvement is too small to detect.

The probabilistic gain in the window is also smaller and less certain than on the whole test set. NEO-140 with catalogue colours has the best window NLL (−0.188), which is 0.042 better than the fixed albedo. With pair colours the window NLL is −0.161, a non-significant gain of 0.019 (−0.066 to 0.087) over the fixed albedo, and slightly worse than with catalogue colours alone (−0.027, −0.062 to 0.011). In this window the population mixture (−0.174) performs about as well as the colour models. For an object near 140 m, the information in its colours, when it has any, is weak relative to the uncertainty contributed by albedo, H and the label itself.

Figure 6 shows the reliability of $P_i$. Over the whole test set, both NEO-140 variants follow the diagonal more closely than the fixed albedo, which predicts too low a probability between 0.2 and 0.6. The ECE is 0.019 for pair colours and 0.024 for the fixed albedo. In the window all methods are miscalibrated. NEO-140 underestimates the probability of exceeding 140 m for objects it considers unlikely to exceed it (predicted 0.1, observed about 0.34) and overestimates it near 0.5 (observed about 0.34). Its window ECE (0.117–0.130) is no better than the fixed albedo's (0.101). With 178 objects spread over five bins the curves are noisy. They do not, however, support a claim that NEO-140 is better calibrated for the decision.

![**Figure 6.** Reliability of the predicted probability that D > 140 m, against the mean soft label, in five equal-width bins of predicted probability; bins with fewer than five objects are omitted. (a) All 882 test NEOs. (b) The 178 test NEOs between 70 and 280 m. Dotted lines mark perfect calibration.](figures/fig6_reliability.png)

## 6.3 What do colours add beyond the orbit?

The orbit-only configuration isolates the orbit prior and the physics layer, so comparing it with the full model measures the contribution of colour. On the whole test set the full model with pair colours improves NLL by 0.039 (0.016 to 0.064) over orbit only. Most test objects have no colours and receive the same prediction from both, which dilutes the gain. For the 417 objects with any colour measurement the gain is 0.090 (0.055 to 0.129). It is also 0.090 (0.033 to 0.151) for the 197 objects with a pair colour, and 0.212 (0.106 to 0.310) for the 17 window objects with a pair colour (Table 3). Among objects with colours, RMSE falls from 0.188 to 0.171 dex and median fractional error from 38% to 29%. For the 17 window objects with a pair colour the gain is large, but its recall and AUC differences are exactly zero: the colour sharpened the diameter distribution without moving any of these objects across the decision boundary.

The orbit prior on its own is also informative. Orbit only improves NLL by 0.132 over the fixed albedo on the whole test set (−0.154 against −0.022). Part of this gain comes from the learned H noise and from a mixture rather than a single Gaussian, and only part from the orbit. The ablations in Section 6.4 separate these effects.

**Table 3.** Performance on subsets with colour photometry (pair-colour dataset). Columns as in Table 2.

| Model | NLL | RMSE | MFE | AUC | Recall |
|---|---|---|---|---|---|
| *With any colour photometry (n = 417)* | | | | | |
| Fixed albedo 0.14 | −0.175 | 0.193 | 35% | 0.989 | 0.960 |
| Averaged colours + GBM | −0.234 | 0.179 | 29% | 0.988 | 0.965 |
| Orbit prior only | −0.267 | 0.188 | 38% | 0.986 | 0.950 |
| NEO-140, catalogue colours | −0.343 | 0.177 | 30% | 0.983 | 0.955 |
| NEO-140, + ZTF pair colour | −0.359 | 0.171 | 29% | 0.983 | 0.962 |
| NEO-140, + ZTF phase-curve physics | **−0.421** | **0.164** | **27%** | 0.985 | 0.967 |
| *With a ZTF pair colour (n = 197)* | | | | | |
| Fixed albedo 0.14 | −0.167 | 0.197 | 38% | 0.995 | 0.990 |
| Averaged colours + GBM | −0.246 | 0.177 | 31% | 0.991 | 0.990 |
| Orbit prior only | −0.280 | 0.186 | 36% | 0.990 | 0.969 |
| NEO-140, catalogue colours | −0.326 | 0.185 | 31% | 0.990 | 0.969 |
| NEO-140, + ZTF pair colour | −0.368 | 0.171 | 31% | 0.990 | 0.969 |
| NEO-140, + ZTF phase-curve physics | **−0.487** | **0.160** | **27%** | 0.995 | 0.985 |
| *70–280 m with a ZTF pair colour (n = 17)* | | | | | |
| Orbit prior only | −0.247 | — | — | — | — |
| NEO-140, catalogue colours | −0.414 | — | — | — | — |
| NEO-140, + ZTF pair colour | −0.456 | — | — | — | — |
| NEO-140, + ZTF phase-curve physics | **−0.539** | — | — | — | — |

## 6.4 Which components account for the improvement?

Table 4 lists the bootstrap comparisons, and Table 5 and Figure 7b the ablations. Values are the improvement of the full model, with catalogue colours, over the ablated configuration. Table 6 tests the set transformer itself in the phase-curve model.

Replacing the mixtures by single Gaussians has the largest effect. NLL worsens by 0.105 (0.069 to 0.146) on the whole test set, 0.135 (0.075 to 0.184) in the window and 0.101 (0.036 to 0.160) on the Spitzer-verified objects. It is also the only ablation that clearly changes the decision metrics. Without the mixture the window AUC falls by 0.028 (0.008 to 0.052), and recall falls by 11.6 per hundred, although that interval (−1.5 to 28.4) includes zero. A unimodal albedo distribution cannot place mass on both a dark and a bright solution. Near 140 m these two solutions correspond to diameters on opposite sides of the threshold.

Removing the H-noise term matters little overall (0.014; 0.002 to 0.027) but strongly in the window (0.099; 0.071 to 0.132), and it lowers window AUC by 0.013 (0.003 to 0.023). The learned systematic H error converges to about 0.15 mag for NEOs and 0.07 mag for non-NEOs. The difference is consistent with absolute magnitudes of small NEOs being less reliable than those of main-belt asteroids. Near 140 m an error of 0.15 mag in H corresponds to a 7% diameter error. That is enough to move objects across the threshold, so ignoring it makes the model overconfident where it matters most.

Main-belt pretraining improves NLL by 0.037 (0.014 to 0.059) overall and by 0.054 (0.012 to 0.089) for objects with colours, but not significantly in the window (0.015; −0.039 to 0.062). With fewer than a thousand NEO training objects, the colour encoder benefits from the much larger set of main-belt colour–albedo pairs. The relation transfers mainly for large NEOs with good colours. Removing the colour encoder (orbit prior only) costs 0.031 (0.008 to 0.054) overall and 0.089 (0.043 to 0.133) for objects with colours, consistent with Section 6.3.

**Table 4.** Paired bootstrap comparisons for NEO-140 with ZTF pair colours (positive ΔNLL favours NEO-140). Median and 95% interval over 500 resamples. Recall differences are per 100 objects larger than 140 m.

| Comparison | Subset (n) | ΔNLL | ΔRecall | ΔAUC |
|---|---|---|---|---|
| vs fixed albedo 0.14 | All (882) | +0.173 [+0.130, +0.226] | −0.5 [−2.6, +3.0] | −0.001 [−0.008, +0.005] |
| | 70–280 m (178) | +0.019 [−0.066, +0.087] | −2.4 [−9.3, +9.2] | +0.013 [−0.017, +0.038] |
| | With pair colour (197) | +0.201 [+0.133, +0.275] | −1.5 [−4.1, +1.0] | −0.004 [−0.026, +0.008] |
| vs population mixture | All | +0.135 [+0.089, +0.191] | −0.5 [−2.9, +2.9] | −0.000 [−0.009, +0.005] |
| | 70–280 m | −0.011 [−0.090, +0.056] | −2.3 [−9.8, +10.0] | +0.013 [−0.015, +0.040] |
| vs averaged colours + GBM | All | +0.099 [+0.047, +0.149] | −0.9 [−4.0, +3.1] | −0.002 [−0.011, +0.004] |
| | 70–280 m | +0.075 [+0.005, +0.146] | −1.5 [−16.9, +9.0] | +0.008 [−0.027, +0.038] |
| | With photometry (417) | +0.126 [+0.074, +0.175] | −0.5 [−12.2, +1.5] | −0.004 [−0.020, +0.005] |
| vs orbit prior only | All | +0.039 [+0.016, +0.064] | −0.6 [−3.1, +1.7] | −0.002 [−0.009, +0.002] |
| | 70–280 m | +0.008 [−0.041, +0.055] | −2.4 [−10.7, +5.7] | −0.004 [−0.022, +0.015] |
| | With photometry (417) | +0.090 [+0.055, +0.129] | +0.0 [−6.8, +2.3] | −0.002 [−0.011, +0.004] |
| | 70–280 m with pair colour (17) | +0.212 [+0.106, +0.310] | 0.0 | 0.000 |
| vs NEO-140, catalogue colours | All | +0.008 [−0.007, +0.024] | −0.4 [−1.5, +0.8] | −0.002 [−0.004, +0.000] |
| | 70–280 m | −0.027 [−0.062, +0.011] | −1.4 [−5.8, +7.0] | −0.005 [−0.013, +0.001] |
| | With pair colour (197) | +0.042 [−0.002, +0.083] | 0.0 | 0.000 |

**Table 5.** Ablations (first-round dataset, catalogue colours). ΔNLL is the improvement of the full model over the ablated model; positive values mean the removed component helps. Spitzer-verified: 68 test objects whose labels match published Spitzer tables.

| Removed component | All (882) | 70–280 m (178) | With colours (336) | Spitzer-verified (68) |
|---|---|---|---|---|
| Mixture (single Gaussian) | +0.105 [+0.069, +0.146] | +0.135 [+0.075, +0.184] | +0.041 [−0.000, +0.073] | +0.101 [+0.036, +0.160] |
| H-noise term | +0.014 [+0.002, +0.027] | +0.099 [+0.071, +0.132] | +0.013 [−0.003, +0.029] | +0.039 [+0.015, +0.064] |
| Main-belt pretraining | +0.037 [+0.014, +0.059] | +0.015 [−0.039, +0.062] | +0.054 [+0.012, +0.089] | +0.053 [−0.009, +0.110] |
| Colour encoder (orbit only) | +0.031 [+0.008, +0.054] | +0.055 [−0.004, +0.105] | +0.089 [+0.043, +0.133] | +0.070 [−0.009, +0.153] |
| *Window AUC change, single Gaussian* | | +0.028 [+0.008, +0.052] | | |
| *Window AUC change, no H-noise* | | +0.013 [+0.003, +0.023] | | |

**Does the set transformer itself help?** The ablations above remove the colour encoder entirely. To test the encoder's design rather than the presence of colour, we replaced the set transformer in the phase-curve physics model by fixed per-colour summaries (Section 5.1). The phase inputs, mixture output, physics layer, loss and splits were unchanged (Table 6).

Under the standard rule (Eq. 11) the set transformer is better on the whole test set by 0.020 nats per object (0.002 to 0.038). The gain is concentrated where measurements exist:

- 0.054 (0.007 to 0.099) for the 195 objects with a phase-curve fit;
- 0.030 (−0.000 to 0.061) for the 417 objects with colour measurements;
- 0.038 (−0.002 to 0.086) for the 197 objects with a ZTF pair colour.

For objects with a phase-curve fit, RMSE falls from 0.169 to 0.155 dex. Across seeds the set transformer is better for two of three and equal for the third.

Three results limit this conclusion.

- **Scoring rule.** Without label convolution none of these gains is significant: 0.012 (−0.025 to 0.046) on the whole test set.
- **Decision window.** In the 70–280 m window the summary model is at least as good. Its NLL is −0.200 against −0.170, a difference in its favour of 0.032 (−0.003 to 0.068) under Eq. (11) and 0.083 (0.022 to 0.147) without convolution. Window AUC is 0.885 for both, and recall at a 10% false-positive rate does not differ (0.0 per hundred, −5.5 to 6.8).
- **Objects without colours.** These receive the orbit prior, which was trained jointly with each encoder. Their difference, 0.012 (−0.004 to 0.030), therefore reflects training, not the use of colour.

The set transformer adds a small, scoring-rule-dependent improvement for objects with photometry, with about four times as many encoder parameters. It does not improve the decision near 140 m, where most objects have no colour. This agrees with Section 6.11: the inputs account for the gains more than the encoder does.

**Table 6.** Set-transformer ablation: NEO-140 with ZTF phase-curve physics (set transformer) against the same model with per-colour summaries. Gain is the NLL improvement of the set transformer (positive favours it), median and 95% interval over 500 paired bootstrap resamples, under Eq. (11) and without label convolution. "With colours" counts objects with at least one catalogue or ZTF pair colour, excluding the phase-slope token. Three-seed ensembles.

| Subset (n) | NLL, set transformer | NLL, per-colour summaries | Gain (Eq. 11) | Gain (no convolution) | RMSE (set / summaries) |
|---|---|---|---|---|---|
| All (882) | −0.218 | −0.198 | +0.020 [+0.002, +0.038] | +0.012 [−0.025, +0.046] | 0.209 / 0.211 |
| 70–280 m (178) | −0.170 | −0.200 | −0.032 [−0.068, +0.003] | −0.083 [−0.147, −0.022] | 0.198 / 0.194 |
| With colours (417) | −0.421 | −0.391 | +0.030 [−0.000, +0.061] | −0.016 [−0.077, +0.047] | 0.164 / 0.172 |
| Without colours (465) | −0.037 | −0.025 | +0.012 [−0.004, +0.030] | +0.035 [+0.001, +0.074] | 0.242 / 0.241 |
| With ZTF pair colour (197) | −0.487 | −0.446 | +0.038 [−0.002, +0.086] | −0.021 [−0.103, +0.073] | 0.160 / 0.171 |
| With phase-curve fit (195) | −0.498 | −0.445 | +0.054 [+0.007, +0.099] | +0.013 [−0.095, +0.115] | 0.155 / 0.169 |
| Spitzer-verified (68) | −0.299 | −0.320 | −0.024 [−0.087, +0.055] | −0.076 [−0.190, +0.053] | 0.190 / 0.185 |
| *Single seeds, all (Eq. 11)* | −0.201, −0.178, −0.173 | −0.177, −0.178, −0.135 | | | |

![**Figure 7.** Paired bootstrap differences in NLL (median and 95% interval, 500 resamples over test objects). (a) NEO-140 with ZTF pair colours against each baseline, on four subsets; positive values favour NEO-140. (b) Ablations of the catalogue-colour model (positive: the removed component helps) and the two ZTF variants against the catalogue-only model (positive: the ZTF variant is better). Colours mark the subset: all test (black), 70–280 m (orange), with photometry (blue), with a ZTF pair colour (green).](figures/fig5_forest.png)

## 6.5 Does ZTF photometry help, and in what form?

Adding raw ZTF inputs (phase-curve fit parameters, $H_g - H_r$ and individual detections) raised the number of test objects with some photometry from 338 to 452. It did not improve the model. Relative to the catalogue-only model, the change in NLL was −0.010 (−0.029 to 0.010) on the whole test set and +0.008 (−0.038 to 0.043) for the 271 objects with ZTF detections. In the window the raw ZTF model was significantly worse, by 0.068 (0.019 to 0.114) (Table 7). We see three likely reasons. First, the detections of a small NEO in a single apparition mix rotation, phase and H error, so individual reduced magnitudes carry little albedo information. Second, detection tokens were seen in pretraining for only 218 main-belt asteroids, so the encoder learned to interpret them from about 330 NEOs. Third, Fink's $H_g - H_r$ does not track the colour we measure from same-night pairs (r = 0.03), so the most colour-like raw input was mainly noise.

The same-night pair colour removes this harm. Relative to the catalogue-only model, the change is +0.008 (−0.007 to 0.024) on the whole test set and +0.042 (−0.002 to 0.083) for the 197 objects with a pair colour. In the window it is −0.027 (−0.062 to 0.011), which is not significant but points in the wrong direction. Among configurations without phase-curve inputs, the pair-colour model has the best overall NLL (−0.193), with the smallest spread between seeds (Section 6.8). Its gain over catalogue colours alone is borderline where pair colours exist and absent elsewhere. Only 17 window objects have a pair colour, and the corresponding comparison (+0.046; −0.049 to 0.133) cannot resolve an effect of the size seen elsewhere.

**Table 7.** ZTF input variants compared with the catalogue-only model (ΔNLL, positive = ZTF variant better).

| Subset | Raw ZTF − catalogue | Pair colour − catalogue |
|---|---|---|
| All test (882) | −0.010 [−0.029, +0.010] | +0.008 [−0.007, +0.024] |
| 70–280 m (178) | **−0.068 [−0.114, −0.019]** | −0.027 [−0.062, +0.011] |
| With colours (catalogue or ZTF) | −0.006 [−0.038, +0.021] | +0.017 [−0.008, +0.043] |
| 70–280 m with colours | −0.036 [−0.133, +0.057] | +0.022 [−0.050, +0.094] |

## 6.6 Do ZTF phase-curve features help?

The phase slope carries albedo information that is independent of colour. Among training and validation NEOs with well-sampled fits (at least 15 detections and a slope uncertainty below 0.004 mag per degree), the slope correlates with infrared log albedo with r = −0.43 (n = 262; Figure 8a). Dark objects have steeper phase curves, as expected from the literature on asteroid phase curves (Section 2). The relation is not only a proxy for colour. For training and validation objects with both a pair colour and a fit, adding the slope to a linear regression of log albedo on colour reduced the residual scatter from 0.348 to 0.319 dex. The slope correlated with the colour-only residual at r = −0.39. The intercept $H_z$ differs from the catalogue H by 0.30–0.35 mag (standard deviation). This difference correlates with the residual of the fixed-albedo diameter (r = 0.24), which suggests that part of it reflects errors in the catalogue H. All of these diagnostics used training and validation objects only.

Both features improve the model where they exist (Table 8). With the slope token and H fusion together, the whole-test NLL improves from −0.193 to −0.218, a gain of 0.025 (0.007 to 0.045) over the pair-colour model. The gain is concentrated in the 195 test objects with a phase-curve fit. Their NLL improves from −0.367 to −0.498, a gain of 0.132 (0.069 to 0.197). For the other 687 objects it does not change (−0.004; −0.020 to 0.011). On the objects with a fit, RMSE falls from 0.171 to 0.155 dex and the median fractional error from 32% to 25%. With precise colours, the error in log albedo is 37% smaller than predicting the mean log albedo, against 31% for the pair-colour model (Section 6.9).

Most of the gain comes from the slope token. On its own it improves the objects with a fit by 0.100 (0.056 to 0.147), against 0.056 (0.023 to 0.101) for H fusion on its own. Together they are better than either alone on the whole test set. In the trained models the offset $\delta$ converged to between −0.07 and −0.03 mag, and the systematic error $s_z$ to 0.24–0.26 mag. With the systematic H error of about 0.15 mag for NEOs (Section 6.4), the intercept therefore receives a weight comparable to that of the catalogue H for a typical NEO.

The 140 m decision did not change in the label-defined window (Section 6.2 gives the H-defined window). In the 70–280 m window the gain over the pair-colour model is 0.010 (−0.012 to 0.030). The NLL of −0.170 there remains worse than that of the catalogue-only model (−0.188), and recall at a 10% false-positive rate is 0.700, against 0.723 for the fixed albedo. Only 15 window objects have a phase-curve fit. For them the slope token alone gives a gain of 0.129 (0.006 to 0.241), but their recall and AUC are identical across all models. On the 68 Spitzer-verified objects none of the phase-curve variants differs from the pair-colour model. The single-seed NLLs of the full phase-curve model range from −0.188 to −0.161, narrower than the pair-colour model's −0.181 to −0.118 (Table 9). Its seed-1 model, however, is worse than the pair-colour seed-1 model, so the gain does not hold for every seed.

**Table 8.** Phase-curve configurations compared with the NEO-140 pair-colour model: improvement in NLL (positive favours the phase-curve configuration), median and 95% interval over 500 paired bootstrap resamples. The last row gives the NLL of each configuration on the 195 test objects with a phase-curve fit.

| Subset (n) | + phase slope | + H fusion | + both (ZTF phase-curve physics) |
|---|---|---|---|
| All test (882) | +0.014 [−0.005, +0.028] | +0.013 [+0.005, +0.024] | **+0.025 [+0.007, +0.045]** |
| With a phase-curve fit (195) | **+0.100 [+0.056, +0.147]** | **+0.056 [+0.023, +0.101]** | **+0.132 [+0.069, +0.197]** |
| Without a fit (687) | −0.010 [−0.028, +0.005] | +0.000 [−0.001, +0.002] | −0.004 [−0.020, +0.011] |
| 70–280 m (178) | +0.012 [−0.010, +0.035] | −0.000 [−0.006, +0.004] | +0.010 [−0.012, +0.030] |
| 70–280 m with a fit (15) | **+0.129 [+0.006, +0.241]** | +0.001 [−0.045, +0.044] | +0.087 [−0.037, +0.237] |
| Spitzer-verified (68) | −0.007 [−0.066, +0.055] | +0.008 [−0.007, +0.026] | −0.011 [−0.073, +0.053] |
| *NLL with a fit (pair colour: −0.367)* | −0.466 | −0.425 | −0.498 |

![**Figure 8.** ZTF phase-curve features. (a) Linear phase slope β (Eq. 12) against infrared albedo for the 262 training and validation NEOs with at least 15 detections and a slope uncertainty below 0.004 mag per degree (error bars 1σ); the red line is the running median in seven albedo bins. Test objects are not shown. (b) Phase curve of the test object 2002 NV16 from 31 ZTF detections, with g magnitudes shifted by its pair colour onto the r band. The line is the clipped linear fit; the open square is its intercept $H_z$. The shallow slope agrees with its infrared albedo of 0.23.](figures/fig9_phase.png)

## 6.7 Individual objects

Figure 9 shows the prior and posterior diameter distributions for three test objects. The figure uses the seed-0 pair-colour model; the probabilities quoted below are three-seed ensemble values. Panel (a) shows 2002 NV16, the object whose NLL improved most when colour evidence was added. It is an S-type with a Spitzer diameter of 144 m and albedo 0.23. Its ZTF pair colour, 0.64 ± 0.08 mag on the SDSS scale from four pairs, is typical of S-types. The orbit prior is broad and centred near 200 m. With the colour, the posterior narrows around the infrared diameter, and the ensemble mean moves from 209 m (orbit only) to 165 m. Because the object lies almost exactly on the threshold, its probability of exceeding 140 m is 0.71, which correctly expresses that the decision is close.

Panel (b) shows 2002 XC91, the object whose NLL worsened most. Its only colour is a ZTF pair colour of 0.46 ± 0.10 mag from three pairs at a mean phase angle of 41°, which is neutral enough to suggest a C-type. Its Spitzer albedo is 0.22, more typical of S-types. The colour pulled the posterior toward dark albedos and diameters larger than the infrared value of 325 m. The probability of exceeding 140 m remained 1.00, so the decision was unaffected. The example shows that a colour based on few pairs at large phase angle can mislead even when its stated error is moderate. The phase-reddening correction of 0.47 mmag per degree is a population average and may not suit every object.

Panel (c) shows 2000 WP19, the dark object described in the introduction. It has no colours, so its prediction is the orbit prior. It also has no ZTF detections, so it does not appear in Figure 4. An IMCCE Miriade ephemeris for March 2018 to December 2026 gives its brightest predicted magnitude as V ≈ 20.5, reached around 24 December 2019 at 0.15 au and 36° phase. That is at ZTF's single-exposure limit, and Fink holds no alerts for the object. The lack of colours for this object follows from its faintness, the same limitation that affects most objects near 140 m. The prior peaks near the fixed-albedo diameter of 92 m but has a tail extending past 176 m, and the probability of exceeding 140 m is 0.25, against 0.20 for the fixed albedo. Without colour information the model cannot identify this object as large. It can assign it a non-negligible probability, which matters if follow-up is prioritised by probability rather than by a point estimate.

![**Figure 9.** Predicted diameter distributions for three test NEOs. Grey: orbit prior; green: posterior after the colour update; black: infrared diameter; dashed: 140 m. (a) 2002 NV16, the largest NLL improvement from colour. (b) 2002 XC91, the largest degradation. (c) 2000 WP19, which has no colours; the dash-dotted line marks the fixed-albedo diameter. Densities are for the seed-0 model and are scaled to a common peak height.](figures/fig7_examples.png)

## 6.8 Variation between seeds and the verified subset

Single-seed test NLLs vary considerably (Table 9). For the first-round full model they range from −0.079 to −0.171. For the catalogue-only retraining they range from −0.080 to −0.153, for the raw ZTF model from −0.096 to −0.154, for the pair-colour model from −0.118 to −0.181, and for the full phase-curve model from −0.161 to −0.188. Seed 2 is the weakest for every configuration. The spread between seeds is comparable to the differences between configurations, which is why we report three-seed ensembles and paired bootstrap intervals. The bootstrap intervals do not include training randomness, so differences of a few hundredths of a nat between NEO-140 variants should be treated as provisional. The differences between NEO-140 and the baselines are several times larger than the spread between seeds.

On the 68 Spitzer-verified objects the ablation results agree in sign with the whole test set (Table 5). The single-Gaussian and H-noise effects are significant there. The raw ZTF model's difference from the catalogue-only model on this subset was +0.031 (−0.032 to 0.112).

**Table 9.** Single-seed test NLL (all 882 test objects).

| Configuration | Seed 0 | Seed 1 | Seed 2 | Ensemble |
|---|---|---|---|---|
| NEO-140, first round (catalogue colours) | −0.171 | −0.140 | −0.079 | −0.174* |
| NEO-140, catalogue colours (retrained) | −0.143 | −0.153 | −0.080 | −0.185 |
| NEO-140, + raw ZTF | −0.108 | −0.154 | −0.096 | −0.175 |
| NEO-140, + ZTF pair colour | −0.161 | −0.181 | −0.118 | −0.193 |
| NEO-140, + phase slope | −0.176 | −0.164 | −0.134 | −0.206 |
| NEO-140, + H fusion | −0.170 | −0.195 | −0.139 | −0.206 |
| NEO-140, + ZTF phase-curve physics | −0.188 | −0.168 | −0.161 | −0.218 |

\*Evaluated on all 885 test objects before the three NEOWISE overlaps were excluded.

## 6.9 Comparison with published work

Table 10 places the results next to those of related studies. Only the rows marked "this work" use identical objects, labels and H values. The other studies differ in population, input data or reference instrument, so their values indicate scale and are not head-to-head comparisons. Section 6.10 gives a head-to-head comparison for the closest method. To make Table 10 as direct as possible, we recomputed on our test set the quantities those studies report. The first is the mean absolute error in $\log_{10} p$ and its reduction relative to predicting the mean log albedo of the training set, as used by Murray (2023). For NEOs the reference is the mean log albedo of the NEOWISE training NEOs; their median albedo, 0.138, is close to the 0.147 of Morbidelli et al. (2020). The second is the fractional size scatter relative to the infrared diameter. We measure it robustly as $\sigma_G = 0.741\times$ the interquartile range of $\ln(\hat D/D_{\mathrm{IR}})$. The exact definition of the precision quoted by Moeyens et al. (2020) and Ivezić and Ivezić (2020) should be checked before submission.

**Table 10.** Comparison with published work. Values for other studies are as reported in their abstracts or text; values for this work are computed on our NEO test set unless marked "main belt". "Precise colours" are the 183 test objects with a colour error below 0.05 mag. The averaged-colour baseline is our implementation of the design of Moeyens et al. (2020) and Ivezić and Ivezić (2020) on the same NEO data.

| Study | Population and input | Reference | Reported quantity | Published value | This work, same quantity |
|---|---|---|---|---|---|
| Morbidelli et al. (2020) | Debiased NEO population model | NEOWISE | Mean albedo for converting H to D | 0.147 | Median NEOWISE NEO albedo 0.138; fixed 0.14 baseline |
| Murray (2023) | Main belt; proper elements | NEOWISE | Reduction of log-albedo MAE vs the mean log albedo | 37% (0.182 vs 0.291) | Main belt, held out: re-implementation 36%, NEO-140 51% (Table 11). NEOs: orbit prior only 8% (all 882), 15% (precise colours) |
| Moeyens et al. (2020), as summarised by Ivezić and Ivezić (2020) | Main belt; SDSS colours | WISE | Size precision relative to WISE | ~17% | σ~G~ 26% (precise colours), 33% (417 with photometry), against Spitzer-dominated labels |
| Ivezić and Ivezić (2020) | Main belt; predicted for LSST colours | WISE | Predicted size precision; implied absolute accuracy | ~15%; 21–25% | No LSST data yet; see text for the effect of label noise |
| Tang et al. (2025) | Reflectance spectra; S-types | Not stated in the abstract | Mean absolute albedo error, S-types | 0.031 | 0.095 for all types with precise broadband colours; different input, not comparable |
| This work: averaged colours + GBM | NEOs; orbit + averaged colours | Spitzer (test) | Log-albedo MAE reduction; σ~G~; NLL | — | 24% and σ~G~ 37% (precise colours); NLL 0.122 worse than the phase-curve model (all) |
| This work: NEO-140 + pair colour | NEOs; orbit + individual colours + ZTF pairs | Spitzer (test) | As above | — | 31% and σ~G~ 31% (precise colours); 14% (all) |
| This work: NEO-140 + ZTF phase-curve physics | As above + phase slope and H fusion | Spitzer (test) | As above | — | 37% and σ~G~ 26% (precise colours); 26% (417 with photometry); 15% (all); RMS fractional error 33% vs 44% for fixed albedo (precise colours) |
| This work: TabPFN v2 + phase curve | Same derived features as NEO-140 | Spitzer (test) | As above | — | 34% and σ~G~ 30% (precise colours); 25% (417 with photometry); 17% (all); RMS fractional error 34% (precise colours) |
| This work: NEO-140, cross-fitted + flag (Section 6.13) | As above; fine-tuned with labels of other test folds | Spitzer (test) | As above | — | 42% and σ~G~ 24% (precise colours); 30% (417 with photometry); 18% (all); RMS fractional error 31% (precise colours) |

Three points follow. First, orbits are much less informative for NEOs than for main-belt asteroids, and the difference lies in the population, not in the method. Murray (2023) reduced the log-albedo error by 37% with main-belt proper elements, and our re-implementation reproduces this (Section 6.10). Our orbit prior reduces it by 8% for NEOs, whose osculating orbits mix material from several source regions. This is consistent with the small difference we found between the orbit prior and the population mixture in the 70–280 m window. For NEOs, the colour and phase-curve evidence bring the reduction to 37% on objects with precise colours, the same fraction that proper elements give in the main belt. This reference is not a strict baseline on that subset. Objects with precise colours are brighter than the average training NEO, so a fixed albedo of 0.14 already reduces their error by 12%. With cross-fitted fine-tuning (Section 6.13) the reduction rises to 42%, but that model has seen labels from the test instruments.

Second, our size scatter for NEOs with precise colours, 26% for the phase-curve model, is larger than the 15–17% reported for main-belt asteroids with SDSS colours. Part of the difference is label noise. The precisions of Moeyens et al. (2020) and Ivezić and Ivezić (2020) are relative to WISE, the survey used to calibrate them. Ours are relative to Spitzer diameters carrying their own uncertainty of roughly 20% [VERIFY], and were tuned on a different instrument. If independent label errors of 20% were removed in quadrature, the remaining scatter would be about 17%. That is within the range reported for main-belt asteroids and below the 21–25% absolute accuracy that Ivezić and Ivezić (2020) infer for optical size estimates. This adjustment is an interpretation, not a measurement: it assumes the label errors are independent and correctly sized.

Third, for objects with any photometry the robust scatter $\sigma_G$ barely changes between the fixed albedo (34%) and NEO-140 (33%), while the root-mean-square fractional error falls from 44% to 38%. The gain there comes mainly from fewer large errors, the dark or bright objects that a fixed albedo misplaces by a factor of two or more, not from tightening the core of the error distribution. This matches the finding in Section 6.4 that the multimodal output is the most important component. Only with precise colours does the core tighten, from 31% to 26%. Against our own implementation of the averaged-colour design on identical data, NEO-140 gives a better log-likelihood (by 0.122 nats overall) and a smaller albedo error and size scatter on objects with precise colours. This is the NEO comparison on which a claim of improvement over prior approaches can rest.

## 6.10 Head-to-head comparison with Murray (2023) on the main belt

Our re-implementation reproduces Murray's result. Under his protocol, with errors computed on the objects used for fitting, the mean log albedo gives an MAE of 0.278 and the network ensemble 0.175, a reduction of 37.1%. Murray reported 0.291, 0.182 and 37% for 122,309 asteroids. On the 28,607 held-out objects the reduction is 36.2% (Table 11).

Without controls, NEO-140 appears clearly better: its orbit-and-proper-element variant reduces the error by 45.0% and the variant with colours by 51.0%. Part of this lead, however, comes from an input rather than the architecture. NEO-140 receives H, and H carries albedo information in a magnitude-limited sample: at a given size, bright objects have smaller H and enter the sample more easily. When Murray's network receives H as well, it reduces the error by 46.5%. The interval is 45.9–47.1%, against 44.3–45.7% for NEO-140 with the same inputs. With matched inputs, Murray's network is therefore slightly better as a point predictor of albedo, by 0.004 in MAE. It is also better for objects larger than 5 km (40.2% against 36.5%). NEO-140 with osculating elements only is worse than Murray's original network for large objects (26.5% against 41.3%), which shows that proper elements matter for the main belt.

The probabilistic comparison favours NEO-140 by a wide margin. The NLL of log diameter is −0.988 for NEO-140 with proper elements and −0.849 for Murray + H, a difference of 0.14 nats per object. Against Murray's original network the gain is 0.287 (0.277 to 0.296). Even the osculating-only variant, which has a worse point error than Murray + H, has a better NLL (−0.914). The difference arises because NEO-140 gives each object its own predictive width, and a mixture where needed, while a point predictor scored with a constant width cannot express which objects are well constrained. Colours add a further 6 percentage points of error reduction (to 51.0%) and 0.06 nats. They are the only input that puts NEO-140 ahead of Murray + H in point error, by 0.013 in MAE.

**Table 11.** Main-belt comparison on 28,607 held-out asteroids. MAE is the mean absolute error of $\log_{10} p$; the reduction is relative to the mean training log albedo (MAE 0.278), with 95% bootstrap interval, and is given separately for D < 5 km (19,622 objects) and D ≥ 5 km. RMSE and NLL are for $\log_{10} D$; for Murray's networks the NLL uses a Gaussian with the width of the training residuals. NEO-140 rows are three-seed ensembles; Murray rows are ten-network ensembles.

| Model | Inputs | MAE | Reduction | D < 5 km | D ≥ 5 km | RMSE | NLL |
|---|---|---|---|---|---|---|---|
| Mean log albedo | — | 0.278 | — | — | — | 0.160 | −0.397 |
| Murray (2023), re-implementation | Proper elements | 0.177 | 36.2% [35.6, 36.8] | 34.2% | 41.3% | 0.117 | −0.701 |
| Murray + H | Proper elements, H | 0.149 | 46.5% [45.9, 47.1] | 48.9% | 40.2% | **0.098** | −0.849 |
| NEO-140, orbit only | Osculating orbit, H | 0.171 | 38.6% [37.8, 39.4] | 43.3% | 26.5% | 0.122 | −0.914 |
| NEO-140, + proper elements | Osculating and proper orbit, H | 0.153 | 45.0% [44.3, 45.7] | 48.2% | 36.5% | 0.111 | −0.988 |
| NEO-140, + proper elements + colours | As above + colour tokens | **0.136** | **51.0% [50.4, 51.6]** | **52.0%** | **48.6%** | **0.098** | **−1.047** |

## 6.11 How does a pretrained tabular foundation model compare?

TabPFN v2, given the averaged colours, orbit features and H, performs as well as the best NEO-140 configuration in log-likelihood (Table 12). Its predictive distribution has the same format as ours, so we scored it in the same way. Under the standard scoring rule (Eq. 11), its NLL on the whole test set is −0.223 without phase-curve features and −0.239 with them, against −0.218 for NEO-140 with phase-curve physics. Neither difference is significant (+0.003, −0.025 to +0.028; +0.021, −0.007 to +0.043). The comparison differs by subset. TabPFN is better on the 687 objects without a phase-curve fit (+0.036, 0.007 to 0.062, with phase-curve features). NEO-140 is better on the 195 objects with one, significantly so against TabPFN without phase-curve features (0.090, 0.028 to 0.162). Point accuracy is similar: RMSE is 0.206–0.208 dex for TabPFN and 0.209 dex for NEO-140.

The scoring rule matters for this comparison. Eq. (11) convolves each predictive density with the reported label error, which is correct for NEO-140 because it models the true diameter. TabPFN, like the residual-width baselines, is fitted to noisy labels, so its distribution already contains label noise, and Eq. (11) counts that noise twice. The alternative rule, which scores every density against the label without convolution, has the opposite bias: it treats NEO-140's distribution for the true diameter as if it described the measured one. Under that rule TabPFN is better than NEO-140 by 0.115 (0.060 to 0.168). Interval coverage shows that the truth lies between the two rules. The test labels carry large reported errors, a median of 0.13 dex against 0.05 dex for the NEOWISE training labels. With convolution, every model's central 68% interval contains 72–76% of test objects, so the convolved densities are too wide. Without it, TabPFN covers 63% and NEO-140 57%, both too narrow. We therefore regard the two models as comparable in likelihood, with TabPFN probably somewhat ahead on objects without phase curves.

The two models are complementary. An equal-weight mixture of NEO-140 with phase-curve physics and TabPFN with phase-curve features is significantly better than either component under both rules. Under Eq. (11) its gain over NEO-140 is 0.026 (0.012 to 0.037) on the whole test set and 0.032 (0.007 to 0.062) in the 70–280 m window. It is the only significant likelihood gain in the window found in this study. The mixture also has the lowest RMSE, 0.205 dex. The 140 m decision is unchanged. In the window, recall at a 10% false-positive rate is 0.700–0.715 for TabPFN and the mixture, against 0.723 for the fixed albedo, and AUC is 0.889–0.892, against 0.885 for NEO-140.

**Table 12.** Comparison with TabPFN v2 on the NEO test set. NLL under the standard rule (Eq. 11, label-convolved) and without convolution; gain is the improvement over NEO-140 with ZTF phase-curve physics (positive favours the row), median and 95% interval over 500 paired bootstrap resamples. Cov68 is the fraction of test objects inside the central 68% predictive interval under each rule. "Fit" denotes the 195 objects with a ZTF phase-curve fit. TabPFN and mixture rows are three-seed ensembles.

| Model | NLL all (Eq. 11) | NLL 70–280 m | NLL fit | Gain all (Eq. 11) | Gain all (no convolution) | Cov68 (Eq. 11 / none) | RMSE | Window AUC | Window recall |
|---|---|---|---|---|---|---|---|---|---|
| Fixed albedo 0.14 | −0.022 | −0.146 | −0.166 | −0.197 [−0.242, −0.157] | −0.165 [−0.244, −0.094] | 0.74 / 0.66 | 0.237 | 0.870 | **0.723** |
| Averaged colours + GBM | −0.094 | −0.085 | −0.248 | −0.124 [−0.177, −0.084] | −0.061 [−0.147, +0.014] | 0.74 / 0.63 | 0.214 | 0.875 | 0.685 |
| NEO-140, + ZTF phase-curve physics | −0.218 | −0.170 | **−0.498** | (reference) | (reference) | 0.73 / 0.57 | 0.209 | 0.885 | 0.700 |
| TabPFN v2, averaged colours | −0.223 | −0.195 | −0.403 | +0.003 [−0.025, +0.028] | +0.102 [+0.045, +0.155] | 0.76 / 0.65 | 0.208 | **0.892** | 0.708 |
| TabPFN v2, + phase-curve features | −0.239 | **−0.205** | −0.462 | +0.021 [−0.007, +0.043] | +0.115 [+0.060, +0.168] | 0.76 / 0.63 | 0.206 | 0.889 | 0.700 |
| Mixture of NEO-140 and TabPFN (+ phase-curve) | **−0.244** | −0.203 | **−0.498** | **+0.026 [+0.012, +0.037]** | **+0.129 [+0.095, +0.160]** | 0.76 / 0.62 | **0.205** | 0.891 | 0.715 |

## 6.12 How do the label measurement chain and errors in H limit these results?

Every diameter in this study depends on H. Predictions pass through Eq. (1), and infrared labels pass through a thermal model that uses H to separate albedo from size. This section quantifies three consequences: how uncertain the test labels are, given how they were measured; how sensitive the predictions are to errors in catalogue H; and how the predictive uncertainty divides between H and albedo. All analyses use the three-seed NEO-140 ensemble with ZTF phase-curve physics and are produced by `technical_analyses.py`.

**How the test labels were measured.** Most test labels come from the warm-Spitzer programmes ExploreNEOs and NEOSurvey. Both observed with IRAC and fit only the 4.5 µm flux, because the 3.6 µm flux of an NEO is dominated by reflected sunlight (Figure S4; Trilling et al. 2016). The training labels come from NEOWISE, a different instrument with its own fitting procedure (Figure S3). NEOSurvey fits the near-Earth asteroid thermal model (NEATM; Harris 1998). In NEATM the day side of the asteroid has the temperature distribution

$$T(\theta) = T_{\mathrm{ss}}\cos^{1/4}\theta, \qquad T_{\mathrm{ss}} = \left[\frac{(1-A)\,S_\odot}{\eta\,\varepsilon\,\sigma\,r^{2}}\right]^{1/4}, \qquad (14)$$

where $\theta$ is the angular distance from the subsolar point, $A = q\,p_V$ the Bond albedo with $q = 0.290 + 0.684\,G$, $S_\odot$ the solar constant at 1 au, $\varepsilon$ the emissivity, $\sigma$ the Stefan–Boltzmann constant, $r$ the heliocentric distance in au and $\eta$ the beaming parameter. With one thermal band, $\eta$ cannot be fitted. NEOSurvey takes it from a relation with phase angle, $\eta(\alpha) = 0.01\,\mathrm{deg}^{-1}\,\alpha + 0.87$, and gives a 1σ range of −0.3 to +0.55 about it. It also makes three further assumptions (Trilling et al. 2016):

- reflected light is subtracted using an infrared-to-optical reflectance ratio of 1.6 ± 0.3;
- H is taken from ASTDyS with statistical corrections;
- for H > 20, H is made fainter by 0.3 mag and given a 0.3 mag uncertainty.

At 4.5 µm and NEO temperatures the emission lies on the Wien side of the Planck function. The measured flux then varies approximately as $D^{2}e^{-x}$, where $x = hc/(\lambda k T_{\mathrm{ss}})$, and $x \propto \eta^{1/4}$ by Eq. (14). Holding the flux fixed gives

$$\frac{\partial \ln D}{\partial \ln \eta} \approx \frac{x}{8}. \qquad (15)$$

Consider an NEO at r = 1.1 au with $p_V$ = 0.25. Its $T_{\mathrm{ss}}$ is 340–360 K, so x ≈ 9 and a 10% error in η becomes an 11–12% error in D. We also integrated the NEATM numerically over the day side, with D = 150 m, Δ = 0.3 au, ε = 0.9 and G = 0.15. The slope ∂ln D/∂ln η is 1.23, 1.31 and 1.37 for η = 1.4, 1.8 and 2.2. These values are slightly steeper than Eq. (15) because cooler regions of the surface contribute. Over NEOSurvey's 1σ η range the fitted diameter changes by −0.12 to +0.18 dex at α = 55° and by −0.15 to +0.21 dex at α = 30°, a half-width of 0.15–0.18 dex. For comparison, the reported uncertainties of the test labels have a median of 0.131 dex, about 35% in D, against 0.049 dex (12%) for the NEOWISE training labels. The η assumption alone is thus enough to account for the larger uncertainty of the test labels. This is consistent with Trilling et al. (2016), who identify η as the largest source of error in their diameters.

This has two consequences for the evaluation. First, label noise in the test set is comparable to the model's predictive width (median 0.18 dex). The scoring rule therefore matters. Whether the label uncertainty is convolved into the likelihood changes the gain of TabPFN over NEO-140 from +0.003 nats, which is not significant, to +0.102 nats, which is (Table 12). Second, an error in the η–phase relation, or in its assumed scatter, would shift many test labels together. A model trained on NEOWISE diameters cannot learn such a shift.

**Sensitivity to catalogue H.** At fixed albedo, Eq. (1) gives ∂log D/∂H = −0.2. To measure the model's actual sensitivity, we re-ran the three models with catalogue H shifted by ΔH everywhere the model reads it: the H input of the orbit prior and the physics layer of Eq. (8). The ZTF intercept $H_z$ was left unchanged. Separately, we added random Gaussian errors σ~H~, with 20 draws per value (Table 13).

The median predicted log D changes by −0.186 dex per magnitude for objects without a phase-curve fit and by −0.140 dex per magnitude for objects with one. The fusion of Eq. (13) thus reduces sensitivity to catalogue H by a quarter. For objects without a fit, the H input of the orbit prior offsets a small part of the −0.2 expected from Eq. (1).

A uniform shift in H leaves the ranking almost unchanged: window AUC stays between 0.882 and 0.885, and recall at a 10% false-positive rate between 0.70 and 0.71. It does change the calibration. The mean P(D > 140 m) in the window falls from 0.82 at ΔH = −0.3 to 0.71 at ΔH = +0.3, against an observed fraction of 0.73. Recall at P > 0.5 trades against precision, from 0.96 and 0.83 to 0.90 and 0.89.

The test NLL is lowest at ΔH = +0.1 to +0.2 mag. A shift of +0.2 mag also reduces the median bias from +0.048 to +0.015 dex. This shift was found on the test set, so we report it as a sensitivity and do not apply it as a correction.

Random errors in H affect the ranking more than a uniform shift does. With σ~H~ = 0.3 mag, window AUC falls to 0.875 ± 0.009, recall at a 10% false-positive rate to 0.64 ± 0.06, and the NLL rises by 0.043 nats. With σ~H~ = 0.1 mag, all three are unchanged.

**Table 13.** Sensitivity of NEO-140 with ZTF phase-curve physics to errors in catalogue H. Upper rows: a uniform offset ΔH (positive = fainter) applied wherever the model reads H. The ZTF intercept is unchanged. Lower rows: random Gaussian errors σ~H~, mean ± standard deviation over 20 draws. NLL is under Eq. (11). The bias is the median of predicted minus labelled log D over all 882 objects. Window statistics are for the 178 objects with labels in the 70–280 m window. The observed fraction above 140 m in the window is 0.73. Because the window is selected on the label, its residuals are biased towards positive values, and the window bias (+0.124 dex at ΔH = 0) is not a model property alone.

| H perturbation | NLL all | NLL fit | Median bias (dex) | Window NLL | Window ECE | Window mean P | Window recall / precision at P > 0.5 | Window AUC | Window recall at 10% FPR |
|---|---|---|---|---|---|---|---|---|---|
| ΔH = −0.3 | −0.134 | −0.387 | +0.098 | +0.053 | 0.162 | 0.82 | 0.96 / 0.83 | 0.882 | 0.708 |
| ΔH = −0.2 | −0.173 | −0.434 | +0.081 | −0.034 | 0.149 | 0.80 | 0.95 / 0.84 | 0.882 | 0.708 |
| ΔH = −0.1 | −0.200 | −0.471 | +0.065 | −0.109 | 0.137 | 0.79 | 0.95 / 0.85 | 0.884 | 0.708 |
| ΔH = 0 (as published) | −0.218 | −0.498 | +0.048 | −0.170 | 0.118 | 0.77 | 0.93 / 0.86 | 0.885 | 0.700 |
| ΔH = +0.1 | −0.227 | −0.515 | +0.032 | −0.220 | 0.107 | 0.75 | 0.93 / 0.87 | 0.883 | 0.700 |
| ΔH = +0.2 | −0.226 | −0.523 | +0.015 | −0.258 | 0.097 | 0.73 | 0.91 / 0.87 | 0.885 | 0.700 |
| ΔH = +0.3 | −0.216 | −0.523 | −0.003 | −0.284 | 0.084 | 0.71 | 0.90 / 0.89 | 0.885 | 0.700 |
| σ~H~ = 0.1 | −0.214 | — | — | — | — | — | — | 0.886 ± 0.003 | 0.70 ± 0.02 |
| σ~H~ = 0.2 | −0.201 | — | — | — | — | — | — | 0.881 ± 0.007 | 0.68 ± 0.02 |
| σ~H~ = 0.3 | −0.175 | — | — | — | — | — | — | 0.875 ± 0.009 | 0.64 ± 0.06 |

**Uncertainty budget.** Eq. (8b) separates the predictive variance of each component into an albedo part, $v/4$, and an H part, $v_H/25$. For objects with a phase-curve fit, $\tilde v$ from Eq. (13b) replaces $v_H$. Taking the H part as a share of the total variance of the mixture, including the spread between components, shows where the uncertainty comes from (Table 14).

H contributes a median of 0.033 dex in log D, equivalent to 0.16 mag. That is 3.3% of the predictive variance over the test set, 4.9% for objects with colours and 4.5% for objects with a phase-curve fit. For the last group, fusion lowers the H term to 0.028 dex.

Albedo dominates the uncertainty everywhere. A perfectly known H would narrow the predictive distribution by less than 3% in standard deviation. For catalogued NEOs at current H accuracy, the 140 m decision therefore depends on albedo information (colours, phase curves or thermal data), not on better H. Table 13 shows that this conclusion would change for objects whose H errors approach 0.3 mag.

**Table 14.** Median uncertainties in log D (dex) on the test set. "H term" is the H contribution to the predictive standard deviation after fusion; "H share" is its median share of the predictive variance. "Label" is the reported label uncertainty.

| Subset | Objects | Predictive sd | H term | H share | Label |
|---|---|---|---|---|---|
| All test objects | 882 | 0.181 | 0.033 | 3.3% | 0.131 |
| Without colour | 457 | 0.205 | 0.033 | 2.7% | 0.138 |
| With colour | 425 | 0.140 | 0.033 | 4.9% | 0.122 |
| With ZTF phase-curve fit | 195 | 0.132 | 0.028 | 4.5% | 0.119 |
| 70–280 m window | 178 | 0.192 | 0.033 | 3.3% | 0.121 |
| NEOWISE training labels | 999 | — | — | — | 0.049 |

**Is the bias on the test set an effect of H?** The model overestimates test diameters by a median of 0.048 dex (95% interval 0.033–0.064), about 12%. NEOSurvey's correction for faint H suggests a hypothesis: if catalogue H is too bright for faint NEOs, predictions should be too large mainly at H > 20. The residuals do not support this. The median residual is +0.031 dex (95% interval +0.009 to +0.052) for H < 18 and +0.068 (+0.050 to +0.082) for 18–20. For 20–21, 21–22.5 and above 22.5 it is +0.049, +0.005 and +0.026. The intervals for the three faint bins all include zero and the overall value.

The NEOWISE-labelled validation set gives a more direct test, because it shares the catalogue H source. There the median residual is −0.012 dex (−0.038 to +0.029), and +0.004, +0.033 and −0.079 dex for H < 18, 18–20 and > 20. The offset of about 0.06 dex (15% in D) therefore appears when the label system changes, at every H. Errors in the H that the model reads do not explain it.

Two explanations are possible:

- a calibration difference between NEOWISE and warm-Spitzer diameters, which the η sensitivity above makes plausible in size;
- a difference between the populations measured by the two surveys that the model's inputs do not capture.

The validation set was used for early stopping, which may slightly favour it.

**Calibration or selection?** Two further checks favour selection.

- **Objects measured by both instruments.** Thirty-five NEOs have both a NEOWISE and a warm-Spitzer diameter in our label table. Their median log ratio, Spitzer to NEOWISE, is +0.023 dex (95% interval −0.058 to +0.093). A calibration explanation of the bias would require about −0.048 dex. The median has the opposite sign, although the interval is wide enough to just include that value. These objects are large, with a median NEOWISE diameter of 1.75 km, so the check constrains the calibration at large sizes only.
- **Albedo at fixed H.** The test NEOs differ from the NEOWISE NEOs in implied albedo, $2(\log_{10} 1329\ \mathrm{km} - H/5 - \log_{10} D)$, at the same H (Table 15). The difference is concentrated at 18 ≤ H < 20. There the median test albedo is 0.177 and the median NEOWISE albedo 0.126, a shift of +0.149 dex in log albedo (+0.075 to +0.245). Over all objects the shift is +0.084 dex (+0.033 to +0.138). At fixed H, an albedo higher by 0.084 dex implies a diameter smaller by 0.042 dex, close to the 0.048 dex bias of the model. The bias is also concentrated where the shift is: the median residual is +0.068 dex at H 18–20 and +0.004 dex in the H-defined window.

**Table 15.** Implied albedo of test NEOs and NEOWISE-labelled NEOs (training and validation) by catalogue H. Δ log p is the difference of median log₁₀ albedo, test minus NEOWISE, with a 95% bootstrap interval (2,000 resamples).

| H range | Test NEOs | NEOWISE NEOs | Median albedo, test | Median albedo, NEOWISE | Δ log p (dex) |
|---|---|---|---|---|---|
| H < 18 | 198 | 391 | 0.178 | 0.190 | −0.027 (−0.080 to +0.033) |
| 18 ≤ H < 20 | 402 | 438 | 0.177 | 0.126 | +0.149 (+0.075 to +0.245) |
| 20 ≤ H < 22 | 200 | 271 | 0.117 | 0.102 | +0.062 (−0.036 to +0.216) |
| H ≥ 22 | 82 | 145 | 0.088 | 0.102 | −0.065 (−0.195 to +0.156) |
| All | 882 | 1,245 | 0.163 | 0.135 | +0.084 (+0.033 to +0.138) |

A selection of this kind follows from how the test set was built. It contains NEOs that NEOWISE did not size, and at a given H a darker object is larger, emits more thermal flux and is more likely to have been sized by NEOWISE. The objects left for other instruments are therefore brighter in albedo. We offer this as an interpretation: the data show the albedo difference, not its cause. Section 6.13 tests whether a model can learn it.

## 6.13 Can the model learn the shift between the training and test populations?

If the offset is a selection effect, a model that sees labels from the test population should absorb it. We tested this by cross-fitted fine-tuning (Section 5.1). Each reference model is fine-tuned again on the NEOWISE NEOs together with four of five folds of the test set, and predicts the fifth. Every test object is thus predicted by a model that never saw its label. The *flag* variant also receives a binary input saying whether NEOWISE sized the object, which is known for any NEO at prediction time. Tables 16 and 17 give the results.

**Table 16.** Cross-fitted fine-tuning on all 882 test objects (three-seed ensembles). Gains are improvements in NLL (Eq. 11) over the reference model, NEO-140 with ZTF phase-curve physics, with 95% paired-bootstrap intervals (500 resamples). "Bias" is the median of predicted minus label log D. "+ TabPFN" rows average the two predictive distributions with equal weights.

| Model | NLL | Gain over reference | RMSE (dex) | Median error | Brier | ECE | Bias (dex) |
|---|---|---|---|---|---|---|---|
| Fixed albedo 0.14 | −0.022 | — | 0.237 | 38% | 0.0245 | 0.024 | +0.033 |
| Averaged colours + GBM | −0.094 | — | 0.214 | 33% | 0.0213 | 0.016 | +0.050 |
| NEO-140, reference | −0.218 | 0 | 0.209 | 35% | 0.0198 | 0.020 | +0.048 |
| TabPFN (+ phase curve) | −0.239 | +0.021 (−0.007 to +0.043) | 0.206 | 32% | 0.0200 | 0.019 | +0.048 |
| Control (NEOWISE only) | −0.225 | +0.007 (+0.001 to +0.013) | 0.208 | 33% | 0.0195 | 0.021 | +0.046 |
| Cross-fitted | −0.249 | +0.031 (+0.022 to +0.040) | 0.206 | 32% | 0.0191 | 0.018 | +0.031 |
| Cross-fitted + flag | −0.252 | +0.034 (+0.026 to +0.044) | 0.206 | 32% | 0.0190 | 0.017 | +0.030 |
| Reference + TabPFN | −0.244 | +0.026 (+0.012 to +0.037) | 0.205 | 33% | 0.0195 | 0.021 | +0.047 |
| Cross-fitted + flag + TabPFN | −0.261 | +0.042 (+0.028 to +0.056) | 0.204 | 31% | 0.0191 | 0.019 | +0.038 |

**Table 17.** The same models in the H-defined window (20.5 ≤ H ≤ 23.5; 175 objects, 128 larger than 140 m). ΔAUC is relative to the fixed albedo, with a 95% bootstrap interval; it was computed for the four models compared in Section 6.2 and for the flag variant.

| Model | NLL | Gain over reference | AUC | ΔAUC vs fixed albedo | Recall at 10% FPR | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Fixed albedo 0.14 | +0.154 | — | 0.816 | — | 0.586 | 0.1031 | 0.085 |
| Averaged colours + GBM | +0.035 | — | 0.835 | +0.021 (−0.021 to +0.057) | 0.516 | 0.0901 | 0.059 |
| NEO-140, reference | −0.050 | 0 | 0.852 | +0.036 (+0.004 to +0.073) | 0.570 | 0.0816 | 0.071 |
| TabPFN (+ phase curve) | −0.061 | +0.012 (−0.062 to +0.076) | 0.856 | +0.040 (+0.011 to +0.071) | 0.609 | 0.0837 | 0.066 |
| Control (NEOWISE only) | −0.049 | −0.001 (−0.013 to +0.010) | 0.853 | — | 0.594 | 0.0807 | 0.075 |
| Cross-fitted | −0.068 | +0.019 (−0.001 to +0.037) | 0.853 | — | 0.562 | 0.0784 | 0.065 |
| Cross-fitted + flag | −0.081 | +0.031 (+0.011 to +0.055) | 0.853 | +0.038 (−0.001 to +0.081) | 0.555 | 0.0783 | 0.062 |
| Reference + TabPFN | −0.077 | +0.027 (+0.002 to +0.062) | 0.856 | — | 0.609 | 0.0811 | 0.076 |
| Cross-fitted + flag + TabPFN | −0.092 | +0.042 (+0.013 to +0.081) | 0.857 | — | 0.648 | 0.0794 | 0.066 |

**The shift can be partly learned.** The control, which only continues training on NEOWISE NEOs, gains 0.007 nats per object. Adding the other test folds gains 0.031, and the flag 0.034 (0.026 to 0.044). Without label convolution the gain of the flag variant is +0.043 (0.026 to 0.060), against +0.024 without the flag. The improvement is therefore not an artefact of further training or of the scoring rule. It appears in every subset: +0.050 (0.035 to 0.065) for objects with colours, +0.019 (0.007 to 0.030) for objects without, +0.056 (0.036 to 0.076) for objects with a phase-curve fit and +0.071 (0.044 to 0.099) for the Spitzer-verified objects. The median bias falls from +0.048 to +0.030 dex, by about a third, and the ECE from 0.020 to 0.017. Point accuracy changes little: RMSE 0.206 against 0.209 dex, median error 32% against 35%. In the quantities of Table 10, the log-albedo error reduction on objects with precise colours rises from 37% to 42%, $\sigma_G$ falls from 26% to 24%, and the RMS fractional error from 33% to 31%. For the 417 objects with photometry the reduction rises from 26% to 30%, and for all test objects from 15% to 18%.

**Near 140 m.** In the H-defined window the flag variant gains 0.031 nats (0.011 to 0.055), and 0.039 (0.009 to 0.073) without label convolution. Its ranking is unchanged: AUC 0.853 against 0.852 for the reference, and recall 0.555 against 0.570. In the label-defined window the gain is larger, +0.072 (0.051 to 0.092), with AUC and recall again unchanged (ΔAUC −0.001, −0.010 to +0.010; Δrecall −1.5 per hundred, −7.7 to +6.8). Because that window selects on the measured diameter, we take the H-defined value as the estimate for the population a survey faces. The bias in the H-defined window was already small (+0.004 dex), consistent with Table 15, which places the albedo shift at brighter H. Averaging the flag variant with TabPFN gives the best NLL in both views (−0.261 overall, −0.092 in the H-defined window) and the highest window recall, 0.648. Its recall difference from the reference, +4.1 per hundred (−6.2 to +12.6), is not significant.

**What the gain means.** These models use labels from the test instruments, so they do not measure what a pipeline tuned only on NEOWISE achieves. They estimate the benefit of including labels from the target population in training: about 0.03 nats per object, in addition to the 0.197 nats of the reference model over a fixed albedo. They also show that part of the remaining offset is a property of the populations, not of the model. Two caveats apply. The folds were drawn at random, so objects from the same observing programme, which share a thermal-model treatment, appear in both training and prediction; a new instrument or programme could gain less. And a single fold assignment was used with three seeds, so training variability is only partly represented in the intervals.

# 7 Discussion

**What the results support.** The central result is that orbits, heterogeneous colours and an explicit model of H noise together give a better probability distribution for the diameter of an individual NEO than a fixed albedo, a population albedo distribution, or regression on averaged colours. The improvement holds against an independent infrared instrument and on the subset whose labels we verified against published tables. A pretrained tabular model given the same derived features performs comparably (Section 6.11), so this result rests on the inputs and the probabilistic output as much as on the specific architecture. The largest single contributions come from two components that do not involve colour: the multimodal output and the H-noise term. Colour adds a further, measurable improvement for objects that have it, about 0.09 nats per object over the orbit prior, and ZTF same-night colours extend it to more objects. ZTF phase curves add a second, physically distinct source of albedo evidence. For the objects that have them the gain is 0.13 nats, larger than that of the pair colour itself. These are improvements in how well the model describes its uncertainty, more than in where it places its best estimate. The RMSE gain over a fixed albedo is about 12%, from 0.237 to 0.209 dex. Fine-tuning on labels of other test objects adds a further 0.034 nats per object (Section 6.13), which shows that part of the remaining error reflects the difference between the training and test populations.

**Why the 140 m decision improves so little.** A better diameter distribution translates into a modest gain in ranking near 140 m and into no detectable gain in recall. The ranking does improve for objects selected by H: AUC rises from 0.816 to 0.852 in the H-defined window. The label-defined window, in which no improvement is seen, selects objects by the measured diameter and is not the population a survey faces. Three factors limit the gain. First, colours and phase curves are scarce near the threshold. Only about a fifth to a third of labelled NEOs between 100 and 200 m have any colour, only 17 test objects in the 70–280 m window have a ZTF pair colour, and only 15 have a phase-curve fit. Most window objects therefore receive the orbit prior, which differs from a population albedo distribution mainly through H and orbit, and these carry little albedo information for NEOs. Second, where colours do exist for small NEOs they are noisy, with a median catalogue colour error near 0.2 mag in the 100–200 m range. Colour separates C-types from S-types reliably, but within the S-complex alone infrared albedos range from about 0.1 to 0.6 at similar colours (Figure 3b). A factor of four in albedo is a factor of two in diameter, the full width of the decision window. Third, label noise in the window is comparable to the effect being measured. The reported uncertainties of the test labels have a median of 0.131 dex, about 35% in diameter, mostly because the beaming parameter is assumed, not fitted (Section 6.12). A 20% error moves an object from 120 to 144 m, and Gustafsson et al. (2019) attribute part of the high-albedo tail of Spitzer NEOs to light-curve variability and H errors. The window contains 130 objects larger than 140 m. A recall difference of nine per hundred, about twelve objects, lies within the bootstrap interval. The study would not detect an effect of the size that colours could plausibly produce in this regime. The H-defined window, with 128 objects larger than 140 m, has the same limitation.

**Why the averaged-colour baseline loses.** Averaged-colour regression achieves a competitive median error but a poor NLL, and it is worst in the window. A constant predictive width forces it to be either too broad for objects with good colours or too narrow for objects without them. Moeyens et al. (2020) and Ivezić and Ivezić (2020) reported precisions of about 15–17% for main-belt asteroids against WISE. Their setting differs from ours in four ways: brighter objects, SDSS colours of higher signal-to-noise, labels from the same instrument that defined the colour–albedo calibration, and a main-belt rather than NEO population. Our median fractional error for NEOs with colours (29%) is therefore not directly comparable with those values. Section 6.9 compares like quantities and shows that label noise accounts for part of the difference.

**Why raw ZTF photometry fails and pair colours do not.** ZTF magnitudes for small NEOs are taken at large and rapidly changing phase angles, and rotation can produce amplitudes of several tenths of a magnitude. A set of individual detections contains colour information only if the model can separate it from these effects. With a few hundred training NEOs and little relevant pretraining it did not learn to. Pairing g and r exposures taken within 72 minutes removes most rotational and geometric variation before the model sees the data. The model then receives one number in a system it already understands from SDSS. The success of this simple construction, compared with the failure of the raw input, indicates that the limitation lay in the representation, not in the information content of ZTF. The phase-curve features point the same way. A slope and an intercept fitted to the same detections help where the raw detections did not, because the fit separates the phase dependence, which carries albedo information, from the scatter caused by rotation. We interpret this as evidence that, at the current training-set size, physically motivated summaries of survey photometry are preferable to end-to-end learning from detections. With much larger training sets the balance could change.

**What the main-belt comparison shows about the architecture.** On main-belt asteroids, where orbits are informative, NEO-140 reproduces and exceeds the error reduction of Murray (2023). Most of its point-estimate lead, however, comes from receiving H, and a least-squares network given the same inputs is marginally better as a point predictor. The architecture's advantage is in the predictive distribution: about 0.14 nats per object at matched inputs. This distinction matters for the claims of this paper. A mixture output with per-object width and explicit H noise is what we contribute for orbit-based estimation. A better point estimate of albedo from orbits is not. Colours and phase curves are the inputs that improve the point estimate, in the main belt as for NEOs.

**What the TabPFN comparison shows.** A general-purpose model pretrained on synthetic tables, given our derived features and no knowledge of Eq. (1), matches NEO-140 in likelihood and point error. This qualifies the architectural claims of the paper. The evidence that NEO-140's specific structure helps comes from its ablations: the mixture output and the H-noise term each improve on simpler NEO-140 variants (Section 6.4). The set transformer helps less. Replaced by per-colour summaries, it costs 0.020 nats per object overall and 0.054 for objects with a phase-curve fit. Without label convolution, and in the 70–280 m window, the difference disappears or reverses (Table 6). TabPFN shows that a flexible model with a well-calibrated output can capture much of the same benefit without that structure. What both models share is the input representation: averaged catalogue colours, same-night ZTF colours and phase-curve features. These are contributions of this study that do not depend on the architecture. NEO-140 still has three practical advantages. It makes the physics explicit, so the prior and the colour update can be inspected for each object (Figure 9). It uses the individual measurements with their errors and survey identities rather than averages, which helps modestly for objects with photometry. And it pretrains on 147,157 non-NEOs, which TabPFN could not use within our computing budget. The mixture of the two models is better than either, which suggests that their errors differ. A practical system would use both.

**Instrument shift and selection.** We tuned on NEOWISE and tested on Spitzer. Differences in thermal modelling, beaming parameters and wavelengths between the two surveys are therefore part of the test error. This makes the evaluation conservative for the comparison with baselines, because the baseline scatter was also fitted on NEOWISE. It also means that part of the remaining miscalibration in the window may reflect survey systematics, not model error. Section 6.12 measures this directly. On the NEOWISE-labelled validation set the median residual is −0.012 dex, and on the test set it is +0.048 dex. The offset appears at every H, so it reflects the change of label system or population, not catalogue H. The 35 objects measured by both instruments show no offset of the required sign, while the test NEOs have higher albedos than NEOWISE NEOs at H 18–20, where the bias is largest. The offset is therefore more likely a selection effect, because the test set consists of NEOs that NEOWISE did not size. Cross-fitted fine-tuning, which lets the model see this population, removes about a third of it (Section 6.13). A model tuned on one infrared catalogue will therefore be biased for the objects that catalogue missed. Labels from the target population, such as those NEO Surveyor will provide, should be included in training when they exist. The test labels are also about three times as uncertain as the training labels, because the warm-Spitzer programmes fitted a single thermal band with an assumed beaming parameter. A test on held-out NEOWISE NEOs alone would avoid these effects, but it would answer a less relevant question, since NEOWISE and Spitzer both lose sensitivity near 140 m.

**Limitations.** Several limitations constrain the conclusions.

- Only 68 of 882 test labels were verified against primary tables. The remainder rely on the SsODNet selection of diameters, which we did not audit object by object.
- The set-transformer ablation was run once, for the phase-curve model, with the hyperparameters of the reference model; the width of the summary network was not tuned. A tuned summary model might close the remaining gap.
- Three seeds give a limited view of training variability. Seed 2 underperformed in every configuration, which suggests sensitivity to initialisation or to the order of batches that we have not characterised.
- The colour term receives the orbit context, so its separation from the orbit prior is architectural, not statistical. The "what colour adds" comparison is made against a separately trained orbit-only model, not by switching off the colour term inside one model.
- The ZTF pair-colour calibration rests on 31 objects. The phase-reddening slope is a single population value, and 2002 XC91 shows that a few noisy pairs at large phase can mislead.
- The phase curves are linear fits that ignore the opposition surge and rotation. The fitted slope depends on the phase range covered, and the three configurations with phase-curve inputs were trained without a separate validation of the fitting choices (minimum detections, phase range, clipping).
- In the main-belt comparison the network width and optimiser of Murray's method are our choices, and the colour variant of NEO-140 was trained for six epochs while the orbit variants were trained to convergence. Neither choice is expected to favour NEO-140, but both mean the comparison is with our re-implementation, not with Murray's code.
- TabPFN was run only with NEOs as its context. Its context could not include non-NEOs within our computing budget, and its fitting used a different version of scikit-learn (1.6.1, required by the `tabpfn` package) from the other baselines (1.10.0). Its context included the 246 validation NEOs, which NEO-140 used only for early stopping.
- The cross-fitted models of Section 6.13 use labels from the test instruments. They estimate the benefit of training on labels from the target population, not the performance of a pipeline tuned on NEOWISE alone. Their folds were drawn at random rather than by observing programme or discovery date, and a single fold assignment was used.
- The comparison between instruments rests on 35 objects with a median diameter of 1.75 km. It does not constrain the NEOWISE–Spitzer calibration near 140 m, and the selection interpretation of Section 6.12 is inferred from albedo distributions, not demonstrated object by object.
- We did not compare with the Gaia DR3 albedo catalogue of Section 2, which uses different inputs and would require a cross-match of its predictions with our test set.
- We did not evaluate light-curve amplitude or rotation, which affect both the optical H and the infrared diameter.
- The analyses of Section 6.12 perturb H uniformly or with independent Gaussian errors. Errors in real catalogues may depend on survey, magnitude and epoch. The NEATM sensitivity was computed for representative geometries, not for each test object's observing circumstances.
- All results concern known, numbered or multi-opposition NEOs with infrared measurements. Newly discovered objects observed over a few nights have larger H errors and fewer colours, and performance on them is likely to be lower.

**Implications for surveys.** For prioritising follow-up, a calibrated probability is more useful than a point estimate. 2000 WP19 shows the difference: a fixed albedo labels it a 92 m object, while NEO-140 gives a one-in-four chance that it exceeds 140 m. Our results indicate that such probabilities are attainable now but sharpen near the threshold only when colours of small NEOs become common. LSST will measure multi-band colours for most NEOs it detects, and NEO Surveyor will measure thermal diameters for many of them [VERIFY: Ivezić et al. 2019; Mainzer et al. 2023]. LSST will also observe most NEOs over a wide range of phase angles, so phase slopes, which helped most here where they existed, should become available for many small objects. The architecture described here accepts these inputs without modification: new colour indices, facilities and derived quantities become new embeddings. It is therefore positioned to use those data as they arrive.

**Further experiments.** The following experiments were not performed and are proposed:

1. Verify all test labels against the full NEOSurvey and Spitzer tables (Hora et al. 2025) and repeat the evaluation on the verified set.
2. Train ten or more seeds per configuration and include training randomness in the confidence intervals.
3. Add colour measurements from other surveys, for example SkyMapper, MOVIS and dedicated NEO photometry programmes, to raise colour coverage in the 100–200 m range.
4. Replace the population phase-reddening slope with a per-taxon slope, and weight pair colours by phase angle.
5. Replace the linear phase curve by a fit with an opposition term (for example the H, G~1~, G~2~ system) per band, and condition the H-noise term on the number and geometry of observations.
6. Evaluate on NEOs discovered after the training data were frozen, using only the observations available at discovery.
7. Run TabPFN with non-NEO asteroids in its context on a GPU, and test whether its predictive distribution can serve as the orbit prior of NEO-140 or as a third mixture component.
8. Add Gaia DR3 reflectance spectra as tokens, and compare with the Gaia DR3 albedo catalogue on the objects common to both.
9. Extend the comparison of NEOWISE and warm-Spitzer diameters from the 35 large objects of Section 6.12 to small NEOs measured by both, to separate calibration from selection near 140 m. Refit the test labels with the NEOSurvey η distribution propagated per object, to obtain label uncertainties suited to the scoring rule.
10. Repeat the cross-fitted fine-tuning with folds defined by observing programme and by discovery date, and with NEO Surveyor diameters once they are available.

# 8 Conclusion

We asked how much orbits, heterogeneous optical colours and ZTF phase curves reduce the diameter uncertainty of near-Earth objects compared with a fixed albedo of 0.14, and whether this changes the decision about whether an object exceeds 140 m. We combined individual catalogue colours, same-night ZTF colours and ZTF phase-curve fits, and evaluated two probabilistic models tuned on NEOWISE diameters against 882 NEOs measured mostly by Spitzer.

These inputs give a better diameter distribution than a fixed albedo or regression on averaged colours. NEO-140, a physics-constrained set transformer, improves the predictive log-likelihood of the infrared diameter by 0.197 nats per object over a fixed albedo and by 0.122 over averaged-colour gradient boosting, and reduces log-diameter error from 0.237 to 0.209 dex. ZTF phase slopes, which track albedo, add 0.13 nats where a phase-curve fit exists. A pretrained tabular foundation model, TabPFN v2, given the same derived features, performs about as well, and a mixture of the two is better than either. The improvement therefore rests mainly on the inputs and on a probabilistic output. Within NEO-140, the multimodal output and the absolute-magnitude noise term contribute most near the threshold, and reading colours with a set transformer instead of per-colour summaries adds only 0.02 nats per object. On main-belt asteroids NEO-140 reduces the log-albedo error more than a re-implementation of Murray (2023), but with matched inputs its advantage lies in the predictive distribution rather than in the point estimate.

The 140 m decision improves only modestly. For objects selected by H to lie near the threshold, both models rank sizes better than the fixed albedo (AUC 0.852–0.856 against 0.816), but recall at a 10% false-positive rate does not change detectably, and in a window selected by the measured diameter neither ranking nor recall improves. Colours and phase curves are scarce and noisy near 140 m, and the predictive uncertainty is dominated by albedo: H contributes 3–5% of the variance, and fusing it with ZTF phase-curve magnitudes reduces sensitivity to catalogue H by a quarter. The test labels are themselves uncertain by about 0.13 dex, mainly because their beaming parameter was assumed.

Part of the remaining error is a selection effect. The test NEOs, which NEOWISE did not size, have higher albedos than NEOWISE NEOs of similar H, and objects measured by both instruments show no calibration offset of the required sign. Cross-fitted fine-tuning on other test objects absorbs part of this shift, improving the likelihood by a further 0.034 nats per object and removing a third of the diameter bias, although it does not change the ranking near 140 m.

Probabilistic sizing from optical data therefore improves the description of NEO diameter uncertainty now and modestly improves the ranking of objects near 140 m. Whether it improves the decision itself depends on colour and phase-curve coverage of small NEOs and on training labels from the population being sized, both of which LSST and NEO Surveyor are expected to provide.

# Data and code availability

The code for dataset construction, model, training, evaluation, ZTF retrieval, pair-colour construction, phase-curve fitting, the main-belt comparison, the TabPFN baseline, the cross-fitted fine-tuning and figures is in the `neo140` directory of the project repository [repository URL and archived DOI to be added by the authors]. Input data are public:

- the SsODNet best-values table (ssp.imcce.fr);
- the JPL Small-Body Database query API;
- the NEOWISE diameters and albedos v2.0 archive at the Planetary Data System;
- the Fink ZTF solar-system API;
- the published tables of Trilling et al. (2010, 2016);
- the NASA/IPAC Infrared Science Archive (IRSA): NEOWISE single exposures, Spitzer Heritage Archive frames, ZTF science images and the Moving Object Search Tool (Figures S3–S5).

The archived package also contains the retrieved ZTF detections, derived pair colours and phase-curve fits, test labels and flags, every trained checkpoint, the evaluation outputs behind each table, and per-object test predictions (median diameter, 68% interval and P(D > 140 m) for every model). The SsODNet table, the Fink phase-curve table and the NEOWISE archive are not redistributed and are downloaded from their sources.

# Declarations

**Author contributions.** [To be completed by the authors.]

**Funding.** [To be completed by the authors.]

**Competing interests.** [To be completed by the authors.]

**Acknowledgements.** This work uses data from the NEOWISE and Spitzer missions, the Zwicky Transient Facility through the Fink broker, the SsODNet service of IMCCE, the JPL Small-Body Database, and the NASA/IPAC Infrared Science Archive (IRSA). [Standard acknowledgement texts required by ZTF, Fink, NEOWISE, Spitzer and IRSA to be inserted by the authors.]

# References

References marked [VERIFY] were not checked against the primary source in preparing this draft and must be confirmed by the authors. Entries without the mark were checked against arXiv records or the supplied files.

- Belskaya, I. N., & Shevchenko, V. G. (2000). Opposition effect of asteroids. *Icarus*, 147, 94–105. [VERIFY]
- Bellm, E. C., et al. (2019). The Zwicky Transient Facility: system overview, performance, and first results. *Publications of the Astronomical Society of the Pacific*, 131, 018002. [VERIFY]
- Berthier, J., et al. (2023). SsODNet: Solar system Open Database Network. *Astronomy & Astrophysics*, 671, A151. [VERIFY]
- Bishop, C. M. (1994). Mixture density networks. Technical report NCRG/94/004, Aston University. [VERIFY]
- Carry, B., et al. (2024). Combined spin orientation and phase function of asteroids. *Astronomy & Astrophysics*. [VERIFY: volume, article number]
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102, 359–378. [VERIFY]
- Gustafsson, A., Trilling, D. E., Mommert, M., McNeill, A., Hora, J. L., Smith, H. A., et al. (2019). Spitzer albedos of near-Earth objects. arXiv:1906.07284. [VERIFY: journal reference]
- Harris, A. W. (1998). A thermal model for near-Earth asteroids. *Icarus*, 131, 291–301. [VERIFY]
- Hora, J. L., Siraj, A., Mommert, M., McNeill, A., Trilling, D. E., Gustafsson, A., et al. (2018). Infrared lightcurves of near Earth objects. arXiv:1808.07873. [VERIFY: journal reference]
- Hora, J. L., Allen, A. J., Trilling, D. E., Smith, H. A., & McNeill, A. (2025). Infrared fluxes and light curves of near-Earth objects: the full Spitzer sample. arXiv:2503.05433. [VERIFY: journal reference]
- Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). Accurate predictions on small data with a tabular foundation model. *Nature*, 637, 319–326. [VERIFY]
- Ivezić, V., & Ivezić, Ž. (2020). Predicting the accuracy of asteroid size estimation with data from the Rubin Observatory Legacy Survey of Space and Time. arXiv:2007.05600. [VERIFY: journal reference]
- Ivezić, Ž., et al. (2019). LSST: from science drivers to reference design and anticipated data products. *The Astrophysical Journal*, 873, 111. [VERIFY]
- Lee, J., Lee, Y., Kim, J., Kosiorek, A., Choi, S., & Teh, Y. W. (2019). Set Transformer: a framework for attention-based permutation-invariant neural networks. *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97, 3744–3753. [VERIFY]
- Mahlke, M., Carry, B., & Denneau, L. (2021). Asteroid phase curves from ATLAS dual-band photometry. *Icarus*, 354, 114094. arXiv:2009.05129. [VERIFY]
- Mainzer, A., et al. (2011). NEOWISE observations of near-Earth objects: preliminary results. *The Astrophysical Journal*, 743, 156.
- Mainzer, A., et al. (2014). Initial performance of the NEOWISE reactivation mission. *The Astrophysical Journal*, 784, 110. [VERIFY: title]
- Mainzer, A. K., et al. (2023). The Near-Earth Object Surveyor mission. *The Planetary Science Journal*, 4, 224. [VERIFY]
- Masiero, J. R., et al. (2017). NEOWISE reactivation mission year three: asteroid diameters and albedos. *The Astronomical Journal*, 154, 168. [VERIFY: title]
- Moeyens, J., Myhrvold, N., & Ivezić, Ž. (2020). ATM: an open-source tool for asteroid thermal modeling and its application to NEOWISE data. *Icarus*, 341, 113575. [VERIFY: the size-precision result cited here is as summarised by Ivezić & Ivezić 2020]
- Möller, A., et al. (2021). FINK, a new generation of broker for the LSST community. *Monthly Notices of the Royal Astronomical Society*, 501, 3272–3288. [VERIFY]
- Morbidelli, A., Delbo, M., Granvik, M., Bottke, W. F., Jedicke, R., Bolin, B., et al. (2020). Debiased albedo distribution for near Earth objects. arXiv:2001.03550. [VERIFY: journal reference, *Icarus*]
- Murray, Z. (2023). Using neural networks to model main belt asteroid albedos as a function of their proper orbital elements. arXiv:2305.16392. [VERIFY: journal reference]
- Nesvorný, D., et al. (2024). NEOMOD 3: the debiased size distribution of near-Earth objects. *Icarus*. [VERIFY]
- Nugent, C. R., et al. (2015). NEOWISE reactivation mission year one: preliminary asteroid diameters and albedos. *The Astrophysical Journal*, 814, 117. [VERIFY: title]
- Tang, Y., Jiang, Y., Feng, Y., Zhang, X., & Jiang, X. (2025). Transformer-based approach for accurate asteroid spectra taxonomy and albedo estimation. arXiv:2502.16458. [VERIFY: author name order]
- Trilling, D. E., et al. (2010). ExploreNEOs. I. Description and first results from the warm Spitzer near-Earth object survey. *The Astronomical Journal*, 140, 770. doi:10.1088/0004-6256/140/3/770.
- Trilling, D. E., Mommert, M., Hora, J., Chesley, S., Emery, J., Fazio, G., et al. (2016). NEOSurvey 1: initial results from the Warm Spitzer Exploration Science Survey of near Earth object properties. *The Astronomical Journal*, 152, 172.
- United States Congress (2005). George E. Brown, Jr. Near-Earth Object Survey Act, Public Law 109-155, Section 321. [VERIFY]
- [Authors to be completed] (2025). Asteroid types, albedos, and diameters catalog from Gaia DR3: intelligent inversion results via multisource information fusion. *The Astrophysical Journal Supplement Series*. doi:10.3847/1538-4365/adefe1. [VERIFY: authors, volume, article number]
- Zaheer, M., Kottur, S., Ravanbakhsh, S., Póczos, B., Salakhutdinov, R., & Smola, A. J. (2017). Deep sets. *Advances in Neural Information Processing Systems*, 30. [VERIFY]

# Supplementary material

Full results tables for every subset and comparison, generated directly from the evaluation output, are provided in `tables.md`. Figure 4 is produced by `fink_cutouts.py`, Figure 8 by `phase_figure.py`, the phase-curve inputs by `augment_physics.py`, the TabPFN baseline by `tabpfn_baseline.py`, Table 12 by `scoring_rules.py`, the values of Table 10 for this work by `compare_literature.py`, and Table 11 by `mb_compare.py`. Figures S1 and S2 are produced by `fink_gallery.py`, Figure S3 by `neowise_images.py`, Figure S4 by `spitzer_images.py`, Figure S5 by `ztf_fullframe.py`, the analyses of Section 6.12 (Tables 13 and 14) by `technical_analyses.py`, Table 6 by `ablation_summary.py`, Table 15 and the metric values of Tables 16 and 17 by `selection_check.py`, the cross-fitted models by `crossfit_finetune.py`, their bootstrap gains and AUC comparisons by `eval_crossfit.py`, the supplementary videos by `make_animation.py` and the per-object predictions by `export_predictions.py`.

**Supplementary videos (Online Resources 1 and 2).** Time-lapse sequences of the Spitzer IRAC 4.5 µm frames behind Figure S4. Online Resource 1 shows 2006 FX, 66 frames over 2.6 h. Online Resource 2 shows 2004 EM20, 59 frames over 1.8 h. Each frame is centred on the asteroid's predicted position, so the asteroid stays fixed while background stars trail past. Files are provided as MP4 and GIF (`animations/`).

![**Figure S1.** ZTF science images of the test object 2002 NV16 at six phase angles between 13° and 48°, retrieved from the Fink broker (63 × 63 pixels, about 1 arcmin; circle at the alert position). Labels give the band, the apparent PSF magnitude and, in brackets, the magnitude reduced to unit heliocentric and geocentric distance. The apparent brightness is dominated by distance; the reduced r magnitude fades from 21.88 at 13° to 22.91 at 48°, the dimming summarised by the slope in Figure 8b.](figures/figS1_phase_images.png)

![**Figure S2.** ZTF science images of twelve test NEOs with infrared diameters in the 70–280 m decision window, ordered by closeness to 140 m among those with Fink detections. Each panel shows the detection with the smallest photometric error. Labels give the infrared diameter, the median and 68% interval of the phase-curve NEO-140 prediction, its P(D > 140 m), and the band, apparent magnitude and date of the image. Objects below and above 140 m look alike in survey images; the size information comes from H, albedo evidence and the label, not from the image.](figures/figS2_window_gallery.png)

![**Figure S3.** NEOWISE infrared images (IRSA; single exposures from the NEOWISE reactivation mission) of two NEOs whose training diameters come from NEOWISE (2015 GY, 143 m; 2016 PN, 160 m) and two test NEOs with non-NEOWISE infrared diameters (2002 NV16, 144 m; 2002 XC91, 325 m). For each object the visit with the brightest predicted magnitude was taken from IRSA's Moving Object Search Tool; cutouts are 41 × 41 pixels (about 1.9 arcmin), centred on the predicted position. Columns: one 4.6 µm (W2) exposure; the median of all exposures aligned on the sky; the median aligned on the asteroid's predicted motion; the same for 3.4 µm (W1). S/N is a 2-pixel-radius aperture against the surrounding annulus. At 4.6 µm the signal is mostly thermal emission, which is what sets the infrared diameters; at 3.4 µm reflected light and thermal emission are comparable and the objects are fainter. 2002 NV16, with no NEOWISE diameter, is at most marginally detected (S/N 5) even in the stack.](figures/figS3_neowise_images.png)

![**Figure S4.** Spitzer IRAC 4.5 µm images of four test NEOs from the NEOSurvey observations (Trilling et al. 2016) that produced their infrared diameters (113–198 m), retrieved from the Spitzer Heritage Archive at IRSA. The observing request pointed at each object was located with IRSA's Moving Object Search Tool; cutouts are 41 × 41 pixels (49 arcsec) of the basic calibrated frames, centred on the asteroid's predicted position at each frame's mid-exposure time. Columns: one frame; the median of all frames aligned on the sky; the median aligned on the asteroid. Spitzer tracked each asteroid during the observation, so stars are short trails in every frame and the asteroid is a point source, absent from the sky-aligned stack. Each object is detected at its predicted position. These thermal fluxes, with H, set the test diameters against which NEO-140 is scored.](figures/figS4_spitzer_images.png)

![**Figure S5.** Full-frame ZTF science images of 2002 NV16 on 21 November 2024, when it was near V = 18, from IRSA's ZTF archive. IRSA's Moving Object Search Tool listed four exposures of the asteroid that night; three are in the archive and are shown (a fourth, at 07:26:45 UT, is not). (a) Outline of the ZTF camera for the 07:26 UT exposure (field 1296; 16 CCDs of four quadrants each, about 47 deg²), with the quadrant containing the asteroid. (b) That quadrant's full science image, 3072 × 3080 pixels (0.87° on a side), after subtracting a smooth background; the vertical stripes are detector artefacts in this exposure. (c) The 10-arcmin region marked in (b), with the asteroid's predicted positions at the three exposure times; it moves about 7 arcmin in 3.1 h. Bottom: 2-arcmin cutouts of each exposure centred on the predicted position; the background stars change while the asteroid stays centred. The 05:57 UT exposure places the asteroid near the edge of its quadrant (blank area).](figures/figS5_ztf_fullframe.png)

# Author queries

1. **Authorship and declarations.** Author list, affiliations, contributions, funding and competing interests are not filled in.
2. **Unverified references.** References marked [VERIFY] need checking, especially the 140 m mandate citation, the NEOMOD 3 reference and the venue of Moeyens et al. (2020).
3. **Spitzer uncertainty.** The roughly 20% uncertainty for Spitzer diameters in Sections 2 and 7 should be confirmed from the per-object uncertainties in Trilling et al. (2010, 2016). The 20% value was used when parsing the 2010 table.
4. **Novelty claim and closest work.** The claim that no previous study combines individual multi-survey colour measurements in a probabilistic NEO diameter model evaluated on an independent instrument should be checked against the literature from 2024 to 2026. The Gaia DR3 albedo catalogue (*ApJS* 2025) is the closest work we found; its authors, method and whether it provides uncertainties should be confirmed, and the study of NEA albedos versus orbital elements cited in Section 2 needs a full reference.
5. **Label sources.** We did not obtain a breakdown of the label sources for the test set (Spitzer programmes, radar, other). A short table would help readers judge the instrument shift.
6. **ZTF acknowledgements.** ZTF and Fink require specific acknowledgement texts, and the Fink API endpoints and data release used should be cited.
7. **Comparison metrics.** Confirm how Moeyens et al. (2020) and Ivezić and Ivezić (2020) define "size precision" (standard deviation, robust scatter or another measure), and how Murray (2023) defines the "average error in albedo", so that Table 10 compares like with like.
8. **ZTF image credit.** Figure 4 uses ZTF cutouts served by Fink; check the image-use acknowledgement that ZTF requires.
9. **Target journal.** Section lengths and reference style should be adapted to the target journal.
10. **Murray re-implementation.** Murray (2023) does not fix every hyperparameter we needed (hidden width, optimiser, batch size). Our choices are listed in Section 5.5; the authors may wish to confirm them against his code if it is available.
11. **Phase-curve choices.** The phase-curve fitting thresholds (at least eight detections over 8°, 3σ clipping, the 0.55 mag default colour) were set once and not tuned. A sensitivity check would strengthen Section 6.6.
12. **Framing.** Because TabPFN v2 matches NEO-140 in likelihood (Section 6.11), the title, abstract and introduction now present the inputs (multi-survey colours and ZTF phase-curve quantities), the cross-instrument evaluation and the 140 m finding as the main contributions, with NEO-140 as one of two models. The Discussion and Conclusion have been reframed in the same way. Confirm that this framing suits the target journal; a planetary-science venue (for example *PSJ*, *Icarus* or *A&A*) fits it better than a machine-learning venue.
13. **Scoring rule.** The main comparisons use the label-convolved likelihood of Eq. (11). Section 6.11 shows that the ranking of NEO-140 and TabPFN depends on this choice. A reviewer may ask for both rules throughout.
14. **Thermal-model assumptions.** The NEATM sensitivity in Section 6.12 uses the η–phase relation and 1σ range of NEOSurvey (Trilling et al. 2016) and representative geometries (r = 1.1 au, Δ = 0.3 au, α = 30–55°). ExploreNEOs labels used an earlier η treatment that we did not reproduce. Confirm which test labels come from which programme, and whether a typical observing geometry should replace the values used.
15. **Label-system offset.** Section 6.12 now attributes most of the 0.06 dex offset between validation and test residuals to selection, on the evidence of 35 objects measured by both instruments and of the albedo shift at H 18–20. If a published NEOWISE–Spitzer cross-calibration exists, especially for small NEOs, it should be cited and compared.
16. **Cross-fitted models.** Section 6.13 uses test labels from other folds for fine-tuning. Decide whether these results belong in the main text or in the supplementary material, and whether the cross-fitted model should be offered as the recommended predictor. Its numbers should not be compared on equal terms with models tuned on NEOWISE alone.
17. **Decision window.** The H-defined window (20.5 ≤ H ≤ 23.5) was specified before its results were computed. The narrower 21 ≤ H ≤ 23 window was chosen afterwards and is reported as exploratory. Reviewers may prefer the H-defined window as the primary decision subset; Figure 6 and Table 4 still use the label-defined window.
