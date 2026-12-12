---
title: "Sequential Monte Carlo registration and fusion of handheld fundus video for calibrated vessel maps and venous pulsation measurement"
---

*Author names and affiliations: to be added by the authors.*

# Abstract

**Background.** Handheld fundus cameras record video, yet retinal vessel segmentation is still done on single frames, and spontaneous venous pulsation (SVP) is detected with video networks that need labelled clips and return no measurement.

**Methods.** PulseVessel treats a video as repeated noisy observations of one vessel tree. A compact segmentation network (5.9 million parameters) with Monte Carlo dropout predicts every frame. An annealed particle filter registers the frames on their vessel centrelines, and the frames are fused with weights from frame quality and predictive variance. Vein width near the optic disc is followed through the video and scored for pulsation at cardiac frequencies by a Lomb-Scargle analysis, with and without a classifier trained on these measurements. A Monte Carlo simulator provides ground-truth motion. The method was evaluated on the official split of the public RVD dataset (635 videos, 118 test videos) against intensity-based stabilisation with the enhanced correlation coefficient (ECC), SIFT keypoint registration and vessel iterative closest point (ICP) matching, on real video by label transfer and on real keyframes warped with simulated handheld motion.

**Results.** On real keyframes warped with simulated motion, the median registration error was 1.07 pixels with the particle filter, 1.23 with SIFT, 1.80 with vessel ICP and 4.85 with ECC; under strong motion SIFT was more accurate frame by frame (1.18 against 1.56 pixels), and the fused maps were equally accurate. On real video, vessel maps transferred to the annotated keyframe from the other frames reached an average precision of 0.633 with the particle filter, 0.614 with SIFT, 0.609 with vessel ICP, 0.412 with ECC and 0.229 without registration. Fusion did not improve keyframe accuracy (Dice 0.600 against 0.618), but lowered the expected calibration error from 0.0181 to 0.0143, which temperature scaling of single frames did not achieve (0.0183), and uncertainty maps detected misclassified pixels with an AUC of 0.94. On the keyframe benchmark the network reached 70.04% mIoU, against 74.09% for the best published model, which is 37 times larger. The pre-specified training-free SVP score reached an AUC of 0.65 (95% CI 0.55 to 0.76), and a score corrected for clip length, added in a secondary analysis, 0.71 (0.62 to 0.80). A classifier trained on the pipeline's measurements of the 485 training videos reached 0.73 (0.64 to 0.82), with a specificity of 96% and a recall of 24%. The best published network reached 0.656.

**Conclusion.** Vessel-based sequential Monte Carlo registers handheld fundus video far better than intensity-based stabilisation and slightly better than keypoint or vessel ICP registration, but keypoints are more robust to large jumps. Fusion gives better-calibrated vessel probabilities with uncertainty maps but not more accurate segmentation. Pulsation scores must be corrected for clip length before videos can be compared, and measured pulsation is specific but misses many videos labelled SVP.

**Keywords:** retinal vessel segmentation, fundus video, particle filter, sequential Monte Carlo, Monte Carlo dropout, uncertainty, spontaneous venous pulsation

# 1. Introduction

Handheld, smartphone-based fundus cameras make retinal examination possible outside the eye clinic, but their recordings are blurred, unevenly lit and partly out of view, and the retina moves continuously because both the hand and the eye move. Work on such recordings has so far treated them as collections of still images: on the RVD handheld video benchmark [1], segmentation networks are trained and scored on single annotated frames, and the rest of each video is not used.

Video nevertheless carries information that a photograph cannot. Spontaneous retinal venous pulsation (SVP) is a rhythmic change in the calibre of the central retinal vein at the optic disc, locked to the cardiac cycle [2]. Its absence is associated with raised intracranial pressure and with glaucoma progression [2, 3]. SVP is assessed subjectively today, and agreement between observers is limited with handheld devices [34].

Three gaps remain. First, there is no accurate, validated way to register these videos: stabilisation of handheld fundus video has been assessed only by optical-flow variance and a user study [5], so its registration error is unknown. Second, without registration the frames cannot be combined, and single-frame vessel maps carry no measure of how far they can be trusted. Third, SVP detection is a black box: video classifiers reach areas under the ROC curve of 0.52 to 0.66 on RVD [1], or 0.71 to 0.75 with a dedicated masking strategy on another split [4], and none of them measures the vein or states how certain the decision is.

This paper addresses the three gaps with sequential Monte Carlo methods that operate on the output of a segmentation network. We call the framework PulseVessel. It does not depend on a particular network; we use a compact one, PulseVessel-Net, and keyframe segmentation accuracy is not the aim of the work. The contributions are:

1. **Vessel-based registration with measured accuracy.** An annealed particle filter registers every frame to a reference frame on the vessel probability maps themselves. We measure its error on simulated video, on real keyframes warped with known motion and, on real video, with label transfer, a check against the expert annotations that any registration method can be scored with, and compare it with intensity-based, keypoint-based and vessel ICP registration.
2. **Calibrated fusion with uncertainty maps.** The registered frames are fused with weights from frame quality and Monte Carlo dropout variance. The fused map is better calibrated than a single frame, also after temperature scaling, and comes with uncertainty maps that locate its errors.
3. **A Monte Carlo simulator of handheld fundus video**, which supplies clips with known motion and pulsation.
4. **Measurement-based SVP detection.** Vein width near the disc is followed through the video in repeated Monte Carlo draws, and a periodogram decides whether it oscillates at a cardiac frequency. The score needs no SVP labels. We show that such scores depend on clip length and give a correction without fitted parameters. A classifier trained on these measurements relies most on the corrected score.
5. **Evaluation on the official RVD split**, with pixel-level analyses of calibration and uncertainty, breakdowns by clinic, vessel width and clip length, and confidence intervals clustered by patient groups. We also show that keyframe segmentation on RVD stays near 70% mIoU for networks from 5.9 to 107 million parameters, whatever the resolution or pretraining; only the largest published model, with 216 million parameters, exceeds it. Negative results are reported alongside the positive ones.

# 2. Related work

## 2.1 Retinal vessel segmentation

Retinal vessel segmentation has been developed mainly on small sets of benchtop photographs: DRIVE [7], STARE [8] and CHASE_DB1 [9]. Encoder-decoder networks derived from U-Net [10], often with attention gates on the skip connections [11] and topology-aware losses such as clDice [12], dominate these benchmarks, and pipelines such as AutoMorph [39] build on them to quantify vessel morphology from photographs. Performance drops sharply on handheld data. RVD [1] provides 635 smartphone fundus videos from 415 patients in four clinics, with two annotated keyframes per video. Its strongest baseline, Mask2Former [26] with a Swin-L backbone, reaches 74.09% mIoU, and DeepLabV3 [27] reaches 62 to 67%. Artery-vein segmentation on RVD frames without RVD training reaches a Dice of at most 48% [6]. All of these results treat RVD as a set of still images.

## 2.2 Fundus video: stabilisation, fusion and venous pulsation

Sheng et al. [5] stabilise handheld retinal video by detecting the optic disc in every frame, discarding frames with large jitter and aligning the rest by template matching. Köhler et al. [28] fuse frames of a low-cost video fundus camera into a super-resolved mosaic by intensity-based registration. Neither work measures registration error against a reference, and neither fuses segmentation outputs. Keypoint methods match local features between images: SIFT [40] with robust estimation by RANSAC [42] is a standard baseline for retinal image registration, and SuperRetina [41] learns keypoints and descriptors for retinal images.

For SVP, Panahi et al. [3] localise the optic disc with a recurrent U-Net and classify 30-frame clips with a 3D network, and report an AUC of 0.96 on benchtop videos of a private cohort. On handheld RVD video the picture is different. Five video classification networks reach AUCs between 0.52 and 0.66 [1], and context-based masking reaches 0.71 to 0.75 on a different split, with clips cut to the annotated pulsation period [4]. These classifiers do not measure the vein and give no uncertainty.

## 2.3 Uncertainty estimation in segmentation

Monte Carlo dropout interprets dropout at test time as approximate Bayesian inference and gives a predictive distribution from repeated stochastic passes [13]. The predictive entropy splits into a data term and the mutual information between prediction and weights, which reflects model uncertainty [14]. Deep ensembles [15] are a stronger but costlier alternative, and calibration is commonly summarised by the expected calibration error [16]. Leibig et al. [38] showed for diabetic retinopathy grading that setting aside the most uncertain cases raises the accuracy on the rest. We apply the same test at pixel level. In this work the uncertainty is also used inside the method: it weights the registration likelihood and the fusion.

## 2.4 Sequential Monte Carlo methods

Particle filters approximate the posterior of a hidden state by weighted samples that are propagated, weighted by a likelihood and resampled [17, 18]. Annealed particle filtering applies a sequence of tempered likelihoods within each time step, so that the particles concentrate on the dominant mode of a peaked, multimodal likelihood [19]. In retinal imaging, particle filters have been used to trace vessels along their length in still images [29]. We are not aware of earlier work that registers fundus video frames with a particle filter on vessel probability maps, or that carries registration uncertainty into fusion and into a pulsation measurement.

# 3. Methods

## 3.1 Overview

The method has four stages, shown for one test video in Figure 1. A segmentation network gives a vessel probability map and its uncertainty for each frame. A particle filter registers each frame to a reference frame. The registered maps are fused into one vessel map with uncertainty. Vein width near the optic disc is then followed through the video to detect SVP. A simulator of handheld video supports development and validation.

![**Figure 1.** PulseVessel applied to one RVD test video labelled SVP present. Upper row: (1) frames of the video, (2) vessel probability of each frame, (3) the map after particle-filter registration and fusion, (4) its temporal uncertainty. Lower row: (5) cross-sections (dots) in the ring around the optic disc, with the highest-scoring one circled, (6) its width over time, (7) the periodogram of the width with the cardiac band shaded, (8) the resulting pulsation output.](../results/rvd/figures_final/fig_overview.png){width=6.3in}

## 3.2 Per-frame segmentation and uncertainty

**Network.** PulseVessel-Net [35] is an encoder-decoder with five residual levels (32, 64, 128, 256 and 256 channels) and 5.9 million parameters (Figure 2). Its input has five channels: RGB, the green channel after contrast-limited adaptive histogram equalisation (CLAHE) [30], and a gamma-corrected CLAHE grey image. A context block at the bottleneck adds four parallel dilated convolutions, and each skip connection passes through a spatial gate that lets the decoder suppress encoder features that disagree with the coarser context:

$$\mathbf{y} = \mathrm{ReLU}\left(\mathbf{x} + W\left[B_1(\mathbf{x}) \,\|\, B_2(\mathbf{x}) \,\|\, B_4(\mathbf{x}) \,\|\, B_8(\mathbf{x})\right]\right), \qquad \tilde{\mathbf{s}}_i = \mathbf{s}_i \odot \sigma\left(g_i([\mathbf{d}_i, \mathbf{s}_i])\right) \qquad (1)$$

Here $B_r$ is a 3 × 3 convolution with dilation $r$, ‖ is concatenation, $W$ a 1 × 1 convolution, $\mathbf{s}_i$ the encoder feature of level $i$, $\mathbf{d}_i$ the upsampled decoder feature, $g_i$ two 1 × 1 convolutions and $\sigma$ the logistic function.

![**Figure 2.** Architecture of PulseVessel-Net. Blocks show the number of channels and the resolution relative to the input. Dashed arrows are skip connections through the gate of Equation 1. Orange dots mark spatial dropout. Auxiliary outputs are used only in training.](../results/rvd/figures/fig_architecture.png){width=6.3in}

**Loss.** The network outputs a logit map $z$ and, during training, auxiliary maps $z^{(1)}$ to $z^{(3)}$ from the decoder. All terms are restricted to the field of view $\Omega$. With $y$ the annotation and $p = \sigma(z)$, the loss at iteration $s$ of $S$ is

$$\mathcal{L} = \mathcal{L}_{\mathrm{reg}}(z) + \lambda(s)\,\mathcal{L}_{\mathrm{clDice}}(p) + \sum_{i=1}^{3} \alpha_i\, \mathcal{L}_{\mathrm{reg}}\left(z^{(i)}\right), \qquad \mathcal{L}_{\mathrm{reg}}(z) = \mathrm{BCE}_\Omega(z, y) + \tfrac12\left(1 - \frac{2\sum_\Omega p\,y + 1}{\sum_\Omega p + \sum_\Omega y + 1}\right) \qquad (2)$$

with $\alpha = (0.3, 0.2, 0.1)$. The centreline loss compares the soft skeleton of the prediction with the annotation and the reverse [12]. Its weight rises linearly over the first fifth of training, $\lambda(s) = 0.2\min(1, 5s/S)$.

**Monte Carlo dropout.** Spatial dropout with rate 0.1 follows the bottleneck and three decoder blocks. Dropout has no parameters, so weights trained without it load unchanged, and batch-normalisation statistics stay frozen during the stochastic passes. At test time, $T$ stochastic passes give probabilities $p_1$ to $p_T$ per pixel [13], from which we take the mean, the variance and the mutual information [14]:

$$\bar p = \frac{1}{T}\sum_{i=1}^{T} p_i, \qquad v = \frac{1}{T}\sum_{i=1}^{T} (p_i - \bar p)^2, \qquad I = H(\bar p) - \frac{1}{T}\sum_{i=1}^{T} H(p_i), \qquad H(p) = -p\log p - (1-p)\log(1-p) \qquad (3)$$

The mean is the prediction, $H(\bar p)$ the total uncertainty and $I$ the part that comes from the model. The variance $v$ weights registration and fusion.

## 3.3 Monte Carlo simulation of handheld fundus video

The simulator turns a still image with a vessel mask into a labelled clip. The camera pose is a similarity transform with parameters $\theta = (t_x, t_y, \varphi, \log s)$, each following a mean-reverting random walk with occasional large steps that represent saccades:

$$\theta_t = \rho\,\theta_{t-1} + \varepsilon_t, \qquad \varepsilon_t \sim (1-\pi)\,\mathcal N(0, \Sigma) + \pi\,\mathcal N(0, \kappa^2 \Sigma) \qquad (4)$$

with $\rho = 0.98$, $\pi = 0.03$, $\kappa = 8$ and $\Sigma = \mathrm{diag}(2\ \mathrm{px}, 2\ \mathrm{px}, 0.006\ \mathrm{rad}, 0.004)^2$, plus a 9 Hz tremor of 0.8 px. The frame shows 35 to 75% of the field-of-view diameter, as a handheld camera does. Each frame receives defocus blur (Gaussian, 0 to 2.2 px), linear motion blur along the image motion, vignetting, gain and gamma changes, a colour cast, a glare spot with probability 0.35, Gaussian noise (standard deviation 1 to 7 grey levels), JPEG compression (quality 35 to 95) and a circular aperture. With probability 0.5 a clip has SVP, and the vein radius near the disc changes by

$$\delta_t = -a\left(\tfrac12 - \tfrac12\cos\varphi_t\right)^{3/2}, \qquad \varphi_t = 2\pi \sum_{j \le t} f_j / r \qquad (5)$$

where $r$ is the frame rate, the heart rate $f$ is drawn from 0.9 to 1.7 Hz and the amplitude $a$ from 0.4 to 1.6 px. The change is applied to the signed distance field of the vein mask, so mask and image stay consistent. Because the transform of every frame is known, registration error can be measured.

## 3.4 Registration by annealed particle filtering

**State-space model.** The hidden state of frame $t$ is $\theta_t$, the parameters of the transform $A(\theta_t)$ onto the reference frame, and the observation $z_t$ is the vessel centreline of the frame. The posterior follows the recursion

$$p(\theta_t | z_{1:t}) \propto L(z_t | \theta_t) \int p(\theta_t | \theta_{t-1})\, p(\theta_{t-1} | z_{1:t-1})\, d\theta_{t-1}, \qquad p(\theta_t | z_{1:t}) \approx \sum_{i=1}^{N} w_t^{(i)}\, \delta\left(\theta_t - \theta_t^{(i)}\right) \qquad (6)$$

The likelihood is multimodal, because a vessel tree matches itself partially at many offsets, so the posterior is represented by $N = 256$ weighted particles [17, 18]. They are propagated with the random walk of Equation 4 ($\rho = 1$, $\pi = 0.05$, $\kappa = 6$, steps of 3 px, 0.008 rad and 0.004 in log-scale) under a weak Gaussian prior $\pi_0$ on rotation (standard deviation 0.15 rad) and log-scale (0.08), which keeps the estimate physically plausible.

**Likelihood.** The frame contributes the centreline points $x_k$ of its mean probability map, with weights $w_k \propto 1/(v_k + v_0)$, $v_0 = 0.01$. The reference contributes the distance transform $D$ to the centreline of the running fused map and the indicator $C$ of the area covered so far. The cost is a truncated, weighted chamfer distance [23]:

$$c_\tau(\theta) = \frac{\sum_k w_k\, C(A_\theta x_k)\, \min\{D(A_\theta x_k), \tau\}}{\sum_k w_k\, C(A_\theta x_k)} + \lambda \left(1 - \sum_k w_k\, C(A_\theta x_k)\right), \qquad \log L_\tau(\theta) = -\beta\,\frac{\tau_0}{\tau}\, c_\tau(\theta) \qquad (7)$$

with $\beta = 12$, $\tau_0 = 6$ px and $\lambda = 1$. Points outside the covered area pay only the small penalty $\lambda$, which prevents drift as the camera moves.

**Annealing.** Each time step runs $M = 3$ annealing layers followed by the full likelihood [19]:

$$w^{(i)} \leftarrow w^{(i)}\left[L_{\tau_m}(\theta^{(i)})\,\pi_0(\theta^{(i)})\right]^{\phi_m}, \quad \phi_m = \frac{m}{M+1}, \quad \tau_m = \tau_{\max}\left(\frac{\tau_0}{\tau_{\max}}\right)^{(m-1)/M}, \qquad N_{\mathrm{eff}} = \left(\sum_{i=1}^{N} \left(w^{(i)}\right)^2\right)^{-1} \qquad (8)$$

with $\tau_{\max} = 24$ px. After each layer the particles are resampled and jittered with a kernel that shrinks by 0.4. The wide early truncation enlarges the basin of attraction after a saccade. After the last step the particles are resampled systematically [32] when $N_{\mathrm{eff}} < N/2$.

**Refinement.** The weighted-mean transform is refined by eight iterations of trimmed, weighted iterative closest point matching [21] with the closed-form similarity solution [22]:

$$\hat\theta_t = \sum_{i=1}^{N} w^{(i)}\,\theta^{(i)}, \qquad (\hat s, \hat R, \hat{\mathbf t}) = \arg\min_{s,\,R,\,\mathbf t} \sum_{k \in \mathcal K} w_k\, \left\| s R\,\mathbf x_k + \mathbf t - \mathbf n(\mathbf x_k) \right\|^2 \qquad (9)$$

where $\mathbf n(\mathbf x_k)$ is the nearest reference centreline point and $\mathcal K$ the points within the trimming distance. An iteration is rejected, and the previous transform kept, if its transform is not finite or implies a rotation above 0.6 rad or a log-scale above 0.32 in magnitude, four standard deviations of the prior. The whole particle cloud is shifted by the resulting change in parameters, which keeps its spread, and the move is accepted only if it lowers the cost.

**Gate and rescue.** A frame is fused only if its cost passes a gate:

$$c_{\tau_0}(\hat\theta_t) \le g_t, \qquad g_t = \max\left(0.75,\; 1.75 \cdot \mathrm{median}\{c_s : s \text{ processed before } t\}\right) \qquad (10)$$

If the cost exceeds $g_t$, a grid search over translations of ±48 px re-seeds the particles around the 16 best offsets and the update is repeated. The rescued estimate is kept only if it lowers the cost, and frames that still exceed the gate are not fused. The filter runs from the reference frame forward and then backward.

## 3.5 Uncertainty-weighted fusion

Accepted frames are warped onto a canvas, the reference frame padded by 25%. Frame $t$ contributes to pixel $u$ with weight

$$\omega_t(u) = \frac{q_t\, m_t(u)}{v_t(u) + v_0} \qquad (11)$$

where $m_t$ is the warped field-of-view mask, $v_t$ the warped dropout variance and $q_t$ a frame quality score that combines sharpness (variance of the Laplacian of the green channel), the fraction of saturated pixels and the visible field, normalised within the video. The reference frame receives five times its weight, which anchors the canvas. The fused outputs are

$$P(u) = \frac{\sum_t \omega_t\, \bar p_t}{\sum_t \omega_t}, \qquad U_{\mathrm{epi}}(u) = \frac{\sum_t \omega_t\, v_t}{\sum_t \omega_t}, \qquad U_{\mathrm{temp}}(u) = \frac{\sum_t \omega_t\, \bar p_t^{\,2}}{\sum_t \omega_t} - P(u)^2 \qquad (12)$$

$P$ is the fused probability, $U_{\mathrm{epi}}$ the average network uncertainty and $U_{\mathrm{temp}}$ the variance of the registered predictions over frames, which is high where frames disagree through misregistration, blur or a real change such as pulsation. The pooling is a weighted mean and not a product of likelihoods, because consecutive frames are strongly correlated.

## 3.6 Venous pulsation analysis

**Cross-sections and width.** The optic disc is located in the reference frame as the brightest large region. Centreline points in a ring of 0.5 to 1.4 disc radii, on the thicker half of the vessels, are kept as a proxy for veins, and a cross-section is placed every 3 px. Its width is the integral of the probability along the normal:

$$w_j(t) = \int_{-a_j}^{b_j} p_t\left(\mathbf c_j + s\,\mathbf n_j\right)\, ds \qquad (13)$$

over the contiguous run $[-a_j, b_j]$ around the centre $\mathbf c_j$, along the unit normal $\mathbf n_j$, in which the probability exceeds 0.15. This soft width is sub-pixel and does not depend on a hard threshold. For every frame, 16 Monte Carlo draws are taken. Each draw pairs one dropout sample with one particle drawn by weight, maps the cross-sections into the frame with that particle's transform and records the median width over the cross-sections. The spread of the resulting width series carries both segmentation and registration uncertainty.

**Periodicity.** Each series is detrended and analysed with the normalised Lomb-Scargle periodogram [24, 25], which tolerates rejected frames:

$$P(f) = \frac{1}{\sum_j y_j^2}\left[\frac{\left(\sum_j y_j \cos\omega(t_j-\tau)\right)^2}{\sum_j \cos^2\omega(t_j-\tau)} + \frac{\left(\sum_j y_j \sin\omega(t_j-\tau)\right)^2}{\sum_j \sin^2\omega(t_j-\tau)}\right], \qquad \tan 2\omega\tau = \frac{\sum_j \sin 2\omega t_j}{\sum_j \cos 2\omega t_j}, \quad \omega = 2\pi f \qquad (14)$$

$$T = \max_{f \in [0.8,\,2.0]\,\mathrm{Hz}} P(f), \qquad \hat p = \frac{1 + n_{\ge}}{1 + B} \qquad (15)$$

$P(f)$ is the fraction of the variance that a sinusoid of frequency $f$ explains. $n_{\ge}$ is the number of the $B = 100$ block permutations whose statistic is at least $T$. The permutations destroy periodicity but keep short-range correlation. Six features of the draws (median and spread of the log peak power, the fraction of significant draws, the amplitude and its spread, and the valid fraction) feed a logistic regression. The 2.5th and 97.5th percentiles of the amplitude over the draws give an interval, and the median peak frequency estimates the pulsation rate.

**Per-cross-section score.** Pulsation is local and usually involves one or two vein segments, so a median over cross-sections can hide it. We therefore also score each cross-section separately and take the maximum:

$$S_{\mathrm{video}} = \max_{j \in \mathcal J}\; \max_{f \in [0.8,\,2.0]\,\mathrm{Hz}} P_j(f) \qquad (16)$$

where $P_j$ is the periodogram of the draw-averaged width of cross-section $j$ and $\mathcal J$ the cross-sections with at least 80% valid frames. A video with no usable cross-section, or fewer than 16 frames, receives the lowest score.

**Length correction.** The maximum of a periodogram grows as a series gets shorter and as more cross-sections are searched. We therefore also express the score as a false-alarm probability, the probability that Gaussian noise of the same length gives a peak at least as high [25, 36, 37]:

$$\mathrm{FAP} = 1 - \left[1 - \left(1 - S_{\mathrm{video}}\right)^{(n-3)/2}\right]^{N_f\,n_J}, \qquad N_f = \max\left(1,\ (f_{\max} - f_{\min})\,n/r\right), \qquad S_{\mathrm{corr}} = -\log_{10}\mathrm{FAP} \qquad (17)$$

where $n$ is the number of frames, $r$ the sampling rate $N_f$ the number of independent frequencies in the cardiac band and $n_J$ the number of usable cross-sections. Neither score has parameters fitted to SVP labels.

**Learned classifier.** The training videos carry SVP labels that the scores above do not use. We therefore also train a classifier on measurements from the same pipeline. Each video is described by 22 features: the six summaries of the per-cross-section peak powers and the length-corrected score of Equation 17; the number of frames and of usable cross-sections; the frequency of the highest peak; the fraction of frame-to-frame width changes larger than four robust standard deviations, which measures how stable the width measurement is; the highest peak and its corrected score after a three-frame median filter, which removes isolated jumps; the relative amplitude of the best cross-section; the fraction of fused frames and the median registration cost; and the six draw features. Two model families are compared: L2-regularised logistic regression on standardised features, with the regularisation chosen by inner cross-validation, and gradient-boosted trees with fixed settings (depth 3, learning rate 0.05, 200 trees). Missing features are imputed by the training median with an indicator. The clinic and the device are not used, so that the classifier cannot learn site-specific label rates.

## 3.7 Implementation

The network and the particle likelihood are implemented in PyTorch, and all particles of a frame are evaluated in one batch. The ECC and SIFT baselines use OpenCV. The dropout masks of each video are seeded per video, so that every video can be reproduced on its own. On one CPU core, a clip of 64 frames at 384 pixels needs about three minutes for the network with three dropout passes per frame, and about 6 seconds for the particle filter, 3 for SIFT, 2 for ECC and 0.3 for vessel ICP. No step requires a GPU.

# 4. Experimental setup

**Data.** RVD [1] contains 635 fundus videos of 1800 × 1800 pixels, recorded with smartphone-based handheld cameras in four clinics from 415 patients. Each video has two annotated keyframes and a video-level SVP label. We use the official patient-level split (Table 1). Synthetic clips are rendered from procedural fundus images: 40 clips of 75 frames at 256 × 256 pixels for the benchmark, half with SVP, and 20 clips of 40 frames with frequent saccades for the ablation.

Table: **Table 1.** Official RVD split used in this study.

| Subset | Videos | Annotated keyframes | SVP present / absent |
|---|---|---|---|
| Training | 485 | 970 | 254 / 231 |
| Validation | 32 | 64 | 13 / 19 |
| Test | 118 | 236 | 68 / 50 |

**Training.** PulseVessel-Net was initialised from weights trained on DRIVE and fine-tuned on the 970 RVD training keyframes at 512 pixels for 1,500 iterations on batches of four 256 × 256 patches, with AdamW [31], a one-cycle learning rate peaking at 3 × 10⁻⁴ and an exponential moving average of the weights. The checkpoint and the decision threshold were selected by F1 on the validation keyframes. All experiments ran on a four-core CPU, where fine-tuning took 55 minutes, except three training runs at 1,024 pixels on one L4 GPU (12,000 iterations on batches of eight 512 × 512 patches, 90 minutes each; Section 5.2). Results were computed with Python 3.13, PyTorch 2.15 and OpenCV 5.1.

**Keyframe metrics.** RVD reports the mean intersection over union, accuracy and F-score over the two classes background and vessel [1]. We compute them in the same way, at 1800 × 1800 pixels, with pixel counts pooled over the 236 test keyframes:

$$\mathrm{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}, \quad \mathrm{Acc}_c = \frac{TP_c}{TP_c + FN_c}, \quad F_c = \frac{2\,TP_c}{2\,TP_c + FP_c + FN_c}, \qquad \mathrm{mIoU} = \tfrac12 \sum_{c} \mathrm{IoU}_c \qquad (18)$$

For the vessel class alone we also report F1, clDice [12], the expected calibration error [16] and the Brier score:

$$\mathrm{ECE} = \sum_{b=1}^{B} \frac{n_b}{n}\,\left|\,\bar y_b - \bar p_b\,\right|, \qquad \mathrm{Brier} = \frac{1}{n}\sum_{u} (p_u - y_u)^2, \qquad \mathrm{clDice} = \frac{2\,T_{\mathrm{prec}}\,T_{\mathrm{sens}}}{T_{\mathrm{prec}} + T_{\mathrm{sens}}} \qquad (19)$$

where bin $b$ holds $n_b$ pixels with mean prediction $\bar p_b$ and observed vessel fraction $\bar y_b$. An uncertainty map $U$ is judged by its AUC as a detector of misclassified pixels and by the error rate among the pixels that remain when the most uncertain ones are set aside:

$$R(\kappa) = \frac{\sum_u e_u\, \mathbb{1}[U_u \le q_\kappa]}{\sum_u \mathbb{1}[U_u \le q_\kappa]} \qquad (20)$$

where $e_u = 1$ for a misclassified pixel and $q_\kappa$ is the $\kappa$-quantile of $U$. The 95% confidence interval of F1 is obtained by bootstrap over videos. Three models are compared: the network trained on DRIVE and on CHASE_DB1 without adaptation, and the fine-tuned model, each with the decision threshold that maximises F1 on the RVD validation keyframes and with predictions averaged over four flips.

**Video protocol.** For each test video, up to 64 frames are taken with a stride of three frames (6.4 to 8 seconds, depending on the frame rate), starting at the first annotated keyframe, and resized to 384 pixels. Shorter videos are used whole: 71 test videos gave 64 frames and 47 gave fewer (median 29, minimum 8). The keyframe is the reference frame, and each frame is predicted with three dropout passes. Three maps of the keyframe are compared with its annotation: the single frame, stabilise-then-fuse (frames aligned by ECC, then fused with the weights of Section 3.5), and particle-filter fusion. All are scored on the same pixels, inside the field of view and covered by both fusions, and Dice and clDice use the validation threshold of 0.36. Differences are tested across videos with the Wilcoxon signed-rank test [33].

**Registration baselines.** Four other registrations map every frame to the reference frame and use the same fusion: no registration; ECC [20] with a Euclidean model on the CLAHE-enhanced [30] green channel, on two resolution levels, each frame started from the previous estimate; vessel ICP, which applies the refinement of Equation 9 with the same centreline points, weights and safeguard to the centreline of the reference prediction, started from the previous frame's estimate with the trimming distance annealed from 24 to 2 px, without particles; and SIFT [40] on the CLAHE-enhanced green channel inside the field of view, with the ratio test at 0.8 and a similarity transform estimated by RANSAC [42] with a 3 px threshold. A frame without a usable transform is left out of the fusion. The particle filter was also run with uniform centreline weights ($w_k = 1$ in Equation 7). SuperRetina [41] could not be evaluated, because its released weights were not reachable from our computing environment.

**Label transfer.** Real video has no ground-truth motion. As a registration check, the keyframe's vessel map is predicted from the other frames only, without the keyframe and without the reference anchor, and scored against the annotation for each registration method, on the pixels covered by all methods.

**Fusion variants and temperature scaling.** With the particle-filter transforms and gate fixed, the weights of Equation 11 are compared with uniform weights, quality weights alone and inverse-variance weights alone. Temperature scaling [16] divides the logit of a probability map by a scalar fitted by minimising the pixel negative log-likelihood inside the field of view: for single frames on the 64 validation keyframes, for the fused map on the 32 validation videos. Each map's Dice is also given at the threshold that maximises its mean Dice on the validation videos. The expected calibration error uses 15 equal-width bins.

**Semi-synthetic registration test.** To measure registration error on real images and real network outputs, the first annotated keyframe of each test video is turned into a 40-frame clip at 384 pixels: it is warped with the motion model of Equation 4 and degraded frame by frame with the optics of Section 3.3, and frame 0 is the unaltered keyframe. A standard regime uses a jump probability of 0.05 and a jump scale of 8, a strong regime 0.12 and 14. The network predicts every frame with three dropout passes, every method registers the frames to frame 0 with the same random seeds, and the error of Equation 21 is computed against the known transform. A frame without a transform counts as an infinite error, and frames whose true displacement from the previous frame exceeds 8 px count as frames after a jump.

**SVP protocol.** SVP detection is evaluated on the 118 test videos. For the training-free scores, every choice is made on the 32 validation videos. Six summaries of the per-cross-section peaks were compared on the validation videos: the maximum, the 90th percentile, the mean, the peak of the median width series, the peak of the pooled periodogram and the peak of the first principal component. The one with the highest AUC was applied once to the test videos. The draw-median feature and the logistic regression fitted on the validation videos are reported for comparison. After this first evaluation we examined the score by clip length and added the false-alarm probability of Equation 17 as a seventh candidate, selected by the same rule. Because this step followed a look at the test results, it is a secondary analysis. The learned classifier and its selection rule were fixed before any validation or test score was seen. It is trained on the 485 training videos (254 with SVP). The model family is selected by five-fold cross-validation repeated five times on the training videos, and the decision threshold maximises balanced accuracy on their out-of-fold predictions. The validation videos serve as an independent check. The test videos were scored with this rule three times: at the frame rates declared in the video files and at 25 frames per second on the series computed before the refinement safeguard, and on the final series; all three results are reported. RVD states a frame rate of 25 frames per second for all videos, whereas the files declare 24 or 30; all SVP results use 25. The final training series are the stored series of 477 videos and eight videos recomputed with the safeguard: seven whose transforms had drifted beyond its bounds and one whose registration had failed.

**Statistics.** Confidence intervals are 95% percentile intervals from 2,000 bootstrap resamples. The released RVD labels contain no patient identifier, so paired comparisons also resample proxy patients: maximal runs of consecutive video identifiers with the same clinic, sex, diagnosis, device and split, which give 426 groups for 635 videos against 415 patients. The clustered intervals were practically identical to those over videos, and we report the clustered ones for paired comparisons. Sixteen test videos are shorter than three seconds and hold fewer than about three cardiac cycles, so results for the 102 longer videos are also given. Published results are quoted from the RVD paper [1].

**Synthetic protocol.** The registration error is the mean distance of the four frame corners under the estimated and the true transform:

$$e_t = \frac14 \sum_{k=1}^{4} \left\| \hat A_t\, \mathbf c_k - A_t\, \mathbf c_k \right\| \qquad (21)$$

To isolate registration from the network, per-frame probabilities come from an oracle: the true mask, blurred, with randomly missed segments and noise.

# 5. Results

## 5.1 Synthetic clips

On 40 synthetic clips the particle filter reduced the median registration error from 18.22 px to 1.11 px, against 4.69 px for ECC (Table 2), and was more accurate than ECC in 38 clips (Wilcoxon p < 10⁻⁹). Its interquartile range over clips was 0.89 to 1.47 px, against 3.01 to 10.31 px for ECC. Of the 2,960 non-reference frames, 61 triggered the rescue search and 99.9% were accepted for fusion. Fusion raised the average precision of the reference-frame map slightly, from 0.9741 to 0.9764 (p = 0.002), and the gain depended on registration accuracy: in the 30 clips with a median error of at most 1.5 px, fusion improved average precision in 90% of clips, and in the other 10 clips in only 20%. Fusing after ECC lowered it to 0.8386, because registration errors blur the vessels. The temporal variance detected misclassified pixels of the fused map with an AUC of 0.952. Cross-validated SVP detection reached an AUC of 0.86 (0.72 to 0.97), and the median error of the estimated pulse frequency was 0.078 Hz, with 13 of 20 estimates within 0.15 Hz of the simulated heart rate.

Table: **Table 2.** Registration and fusion on 40 synthetic clips of 75 frames.

| Measure | No registration | ECC stabilisation | Particle filter |
|---|---|---|---|
| Median registration error (px) | 18.22 | 4.69 | 1.11 |
| Frames within 2 px (%) | | 25.3 | 77.8 |
| Fused average precision (single frame 0.9741) | | 0.8386 | 0.9764 |

The ablation removed one component at a time (Table 3). The refinement move mattered most: without it the 90th percentile error rose from 4.60 to 11.13 px and the fused map fell below the single frame. Removing the rescue search raised the 90th percentile to 7.87 px. Removing the reference anchor lowered the fused average precision to 0.9651. Accuracy grew with the number of particles, and 1,024 particles gave the best result at about four times the cost.

Table: **Table 3.** Ablation on 20 synthetic clips of 40 frames. Single-frame average precision: 0.9794.

| Setting | Median error (px) | 90th percentile (px) | Fused average precision |
|---|---|---|---|
| Full method, 256 particles | 1.55 | 4.60 | 0.9824 |
| 16 particles | 1.72 | 4.98 | 0.9606 |
| 1,024 particles | 1.20 | 3.23 | 0.9862 |
| No annealing | 1.44 | 4.43 | 0.9763 |
| No rescue search | 1.46 | 7.87 | 0.9754 |
| No refinement move | 2.27 | 11.13 | 0.9512 |
| No reference anchor | 1.90 | 5.37 | 0.9651 |
| Log-odds pooling | 1.28 | 4.36 | 0.9807 |

## 5.2 Keyframe segmentation on RVD

On the 236 test keyframes, the fine-tuned PulseVessel-Net reached 69.60% mIoU, 80.48% mAcc and 78.92% mFscore (Table 4). Its mean accuracy is the highest in the table, and its mIoU is 4.5 points below Mask2Former with a Swin-L backbone. Trained at 1,024 pixels on a GPU, it reached 70.04% mIoU, 80.91% mAcc and 79.34% mFscore as the mean of three runs. It is within 0.2 to 1.2 mIoU points of every Mask2Former model except Swin-L, which have 7 to 18 times more parameters, and 3.5 to 7.9 points above the DeepLabV3 baselines. Trained on CHASE_DB1 alone, without any RVD image, it reached 66.70% mIoU, level with the strongest DeepLabV3 baseline trained on RVD. For the vessel class, the fine-tuned network had a sensitivity of 62.5%, a specificity of 97.6%, an F1 of 59.5% (95% CI 58.2 to 60.7), an AUC of 0.944, an average precision of 0.624, a clDice of 0.584, an expected calibration error of 0.021 and a Brier score of 0.030. F1 varied between clinics from 54.6% to 61.1%. Eight Monte Carlo dropout passes in place of flip averaging left accuracy unchanged (69.50% mIoU). As a detector of misclassified pixels, the dropout variance reached an AUC of 0.920 and the mutual information 0.906 (0.931 and 0.919 for the 1,024-pixel model).

Table: **Table 4.** Binary vessel segmentation on the RVD test set (%). Published values are from the RVD paper [1], as means of three splits. Ours are from the released split: one training run at 512 pixels, three runs at 1,024 pixels (standard deviation of mIoU 0.003) and one run of the larger U-Net. Parameter counts (Params, in millions) of the published models are those of the standard configuration of each method (approximate for DeepLabV3) and are not taken from the RVD paper.

| Method | Backbone | Params (M) | mIoU | mAcc | mFscore |
|------------------------------|-----------------|-----------|--------|--------|----------|
| DeepLabV3 [27] | UNet | 29 | 66.59 | 72.92 | 76.67 |
| DeepLabV3 [27] | ResNet50 | 68 | 62.15 | 65.84 | 70.72 |
| DeepLabV3 [27] | ResNet101 | 87 | 62.89 | 71.45 | 78.45 |
| Mask2Former [26] | ResNet50 | 44 | 70.27 | 77.65 | 79.51 |
| Mask2Former [26] | ResNet101 | 63 | 70.74 | 78.78 | 79.99 |
| Mask2Former [26] | Swin-T | 47 | 70.94 | 78.87 | 80.14 |
| Mask2Former [26] | Swin-S | 69 | 70.27 | 77.55 | 80.14 |
| Mask2Former [26] | Swin-B-1k | 107 | 71.20 | 78.74 | 80.38 |
| Mask2Former [26] | Swin-B-22k | 107 | 70.99 | 78.85 | 80.19 |
| Mask2Former [26] | Swin-L | 216 | 74.09 | 78.70 | 80.63 |
| PulseVessel-Net, DRIVE only | Residual encoder-decoder | 5.9 | 65.58 | 75.34 | 74.84 |
| PulseVessel-Net, CHASE_DB1 only | Residual encoder-decoder | 5.9 | 66.70 | 77.21 | 76.03 |
| PulseVessel-Net, fine-tuned on RVD (512 px) | Residual encoder-decoder | 5.9 | 69.60 | 80.48 | 78.92 |
| PulseVessel-Net, fine-tuned on RVD (1,024 px, three runs) | Residual encoder-decoder | 5.9 | 70.04 | 80.91 | 79.34 |
| PulseVessel-Net, ensemble of the three runs | Residual encoder-decoder | 17.7 | 70.06 | 80.93 | 79.36 |
| U-Net, same training protocol (1,024 px) | ConvNeXt-Small, pretrained | 53.6 | 70.22 | 81.06 | 79.51 |

**Variation between images.** Per keyframe, F1 had a median of 59.0% and ranged from 46.9% at the 10th percentile to 69.5% at the 90th (Figure 3). It was higher in images with a larger annotated vessel area (rank correlation 0.39, p < 10⁻⁹). False positives lie mostly along the edges of detected vessels, and the misses are fine branches.

![**Figure 3.** Test keyframes at the 90th percentile, the median and the 10th percentile of per-image F1. (a) Keyframe. (b) Annotation. (c) Predicted probability. (d) Errors: black, correct vessel; orange, false positive; blue, missed vessel.](../results/rvd/figures/fig_keyframe_examples.png){width=5.6in}

**Vessel width.** Of the annotated vessel pixels, 39% lie on vessels at most 2 pixels wide at 512 pixels, about 7 pixels in the original images. Only 42% of these pixels were detected, against 70 to 80% on wider vessels, and they account for 60% of all missed vessel pixels (Figure 4c). Model uncertainty followed the same order (Figure 4d).

**Calibration and uncertainty.** Pixels predicted as vessel are overconfident (Figure 4a): among the 4.8% of pixels with a probability above 0.5, the mean prediction was 0.83 and the observed vessel fraction 0.59, and these pixels contribute 55% of the calibration error. The network misclassified 4.2% of the pixels. When the 20% most uncertain pixels were set aside, the error rate of the rest was 0.55% with predictive entropy and 0.70% with mutual information (Figure 4b), so 86 to 89% of all errors lie in the most uncertain fifth of the pixels.

![**Figure 4.** The 236 test keyframes. (a) Reliability diagram. (b) Error rate among the retained pixels when the most uncertain are set aside (Equation 20). (c) Detected fraction of vessel pixels by local vessel width. (d) Mean mutual information by vessel width.](../results/rvd/figures/fig_keyframe_uncertainty.png){width=6.0in}

**Resolution.** At 512 pixels the thinnest annotated vessels are about one pixel wide, and on the validation keyframes no decision threshold raised mIoU above 70.9%. Training at a higher resolution helped only a little. Three runs at 1,024 pixels on a GPU reached 70.05, 70.04 and 70.04% mIoU on the test keyframes, with a vessel F1 of 60.2% (95% CI 58.9 to 61.3 in the first run), an AUC of 0.952, a clDice of 0.597 and an expected calibration error of 0.021 (Table 4). The gain over the 512-pixel model is 0.44 mIoU points. Averaging the three networks changed little (70.06% mIoU). A U-Net with an ImageNet-pretrained ConvNeXt-Small encoder, nine times larger and trained with the same data, loss and protocol, reached 70.22% mIoU, 81.06% mAcc and 79.51% mFscore. Neither resolution nor model size and pretraining therefore moved the result by more than half a point. The video experiments below use the 512-pixel model.

## 5.3 Registration and fusion on the RVD test videos

**Registration.** The particle filter accepted 96.7% of the frames of the 118 test videos, and 2.4% needed the rescue search. In label transfer, the map predicted from the other frames reached an average precision of 0.633 with the particle filter, close to the 0.665 of the keyframe's own prediction, against 0.614 with SIFT, 0.609 with vessel ICP, 0.412 with ECC and 0.229 without registration (Table 5, Figure 5). The particle filter was better than ECC in 116 of 118 videos. Its advantage over the keypoint and centreline methods was small but consistent: +0.019 (95% CI 0.014 to 0.025) over SIFT, better in 99 videos, and +0.024 (0.015 to 0.034) over vessel ICP, better in 104 (both p < 10⁻⁴). SIFT gave no transform for 0.35% of the frames and vessel ICP for 0.26%. Uniform centreline weights left the result unchanged (0.633; difference 0.0006, CI −0.0009 to 0.0019). On the validation videos the particle filter, ECC and no registration reached 0.648, 0.444 and 0.246. Figure 6 shows four videos chosen by rule. In the video with the lowest average precision even the keyframe's own prediction scores 0.094, because the annotated tree does not follow the vessels visible in the frame.

Table: **Table 5.** Label transfer on the 118 RVD test videos: the keyframe's vessels predicted from the other frames only, on the pixels covered by all methods.

| Registration | Average precision | Dice | clDice | AUC | Frames without a transform (%) | Particle filter better (videos) |
|---|---|---|---|---|---|---|
| None | 0.229 | 0.220 | 0.187 | 0.827 | 0 | 117 |
| ECC | 0.412 | 0.398 | 0.372 | 0.898 | 0 | 116 |
| Vessel ICP | 0.609 | 0.577 | 0.588 | 0.945 | 0.26 | 104 |
| SIFT | 0.614 | 0.581 | 0.600 | 0.946 | 0.35 | 99 |
| Particle filter, uniform weights | 0.633 | 0.592 | 0.612 | 0.949 | 0 | 64 |
| Particle filter | 0.633 | 0.592 | 0.613 | 0.949 | 0 | |
| Keyframe itself | 0.665 | 0.618 | 0.654 | 0.954 | | |

![**Figure 5.** Registration on the 118 RVD test videos, measured by label transfer. (a) Average precision of the keyframe's vessel map predicted from the other frames, on the pixels covered by all methods. Dots are videos and bars are medians. (b, c) Particle filter against SIFT and against ECC for each video. Points above the dashed line favour the particle filter.](../results/rvd/figures_medIA/fig_registration.png){width=6.5in}

![**Figure 6.** Label transfer in four test videos chosen by rule: the highest, median and lowest average precision of the particle filter, and its largest loss to ECC, one of two videos in which it lost. Columns: keyframe, annotation, single-frame prediction, maps transferred from the other frames with each registration, and errors of the particle-filter map (dark, correct vessel; orange, false positive; blue, missed vessel; grey, outside the scored region).](../results/rvd/medIA/cases/case_figure.png){width=6.5in}

**Known motion on real images.** On real keyframes warped with simulated handheld motion (Table 6, Figure 7), the particle filter had the lowest error in the standard regime: a pooled median of 1.07 px, 73% of frames within 2 px and 2.9 px after jumps, against 1.23 px, 66% and 3.2 px for SIFT, 1.80 px, 53% and 20.7 px for vessel ICP and 4.85 px, 20% and 8.7 px for ECC. Its fused map had the highest average precision, 0.601 against 0.587 for SIFT (difference 0.014, CI 0.010 to 0.018) and 0.576 for vessel ICP. Per clip, its median error was lower than that of SIFT in 58% of the clips, which was not significant (p = 0.08). Under strong motion the order changed. SIFT was more accurate frame by frame, with a pooled median of 1.18 against 1.56 px, a 90th percentile of 9.6 against 31.3 px and 6.5 against 8.7 px after jumps, and had the lower median error in 66% of the clips (p < 0.001). After large jumps the particle filter sometimes lost the track, but the gate kept those frames out of the fusion, and the fused maps were equally accurate (0.597 against 0.596; difference 0.001, CI −0.006 to 0.007). Vessel ICP and ECC failed under strong motion.

Table: **Table 6.** Registration on real test keyframes warped with simulated handheld motion: 118 clips of 40 frames per regime (4,602 registered frames; 252 and 554 after a jump). Errors pooled over frames. Single keyframe average precision 0.665.

| Regime | Registration | Median error (px) | 90th percentile (px) | Within 2 px (%) | Median after a jump (px) | Fused average precision |
|---|---|---|---|---|---|---|
| Standard | None | 18.91 | 37.46 | 0.6 | 29.00 | 0.296 |
| Standard | ECC | 4.85 | 19.84 | 20.4 | 8.67 | 0.493 |
| Standard | Vessel ICP | 1.80 | 40.75 | 53.3 | 20.70 | 0.576 |
| Standard | SIFT | 1.23 | 6.65 | 66.1 | 3.23 | 0.587 |
| Standard | Particle filter | 1.07 | 4.53 | 73.1 | 2.94 | 0.601 |
| Strong | None | 42.96 | 87.42 | 0.5 | 57.79 | 0.313 |
| Strong | ECC | 13.72 | 102.45 | 11.3 | 23.27 | 0.457 |
| Strong | Vessel ICP | 49.38 | 115.28 | 20.9 | 67.72 | 0.507 |
| Strong | SIFT | 1.18 | 9.55 | 65.1 | 6.50 | 0.596 |
| Strong | Particle filter | 1.56 | 31.33 | 57.2 | 8.72 | 0.597 |

![**Figure 7.** Registration on real keyframes warped with known motion. (a, b) Cumulative distribution of the corner error over all registered frames in the standard and the strong regime; the dashed line marks 2 px. (c) Average precision of the fused map; the vertical line is the keyframe's own prediction.](../results/rvd/figures_medIA/fig_semisynthetic.png){width=6.5in}

**Safeguard.** The refinement safeguard rejected 113 steps in 4 of the 118 test videos and 4 steps in 2 of the 32 validation videos. Rerunning these six videos without it, with identical predictions, showed what it prevents: one run failed on a singular transform, the log-scale of two validation videos drifted to 68, and label-transfer average precision fell from 0.676 to 0.576 and from 0.605 to 0.582 in two test videos.

In the example of Figure 8 the estimated camera shift reached 15 pixels, with several abrupt steps. The mean of all frames shows registration quality directly, because misaligned frames blur each other: it kept 61% of the edge strength of the reference frame without registration, 59% after ECC and 88% after particle-filter registration.

![**Figure 8.** Registration of one test video (64 frames). (a) Reference frame around the optic disc. (b to d) Mean of all frames without registration, after ECC and after the particle filter, with edge strength relative to the reference. (e, f) Estimated translation and rotation. (g) Registration cost.](../results/rvd/figures_final/fig_registration_example.png){width=6.3in}

**Fusion.** Fusion did not improve the accuracy of the keyframe map (Table 7, Figure 9). Particle-filter fusion was slightly below the single frame in Dice (0.600 against 0.618), clDice (0.624 against 0.654) and average precision (0.643 against 0.665), and the single frame was better in 85% of the videos (p < 10⁻¹³). The AUC was almost equal (0.952 against 0.954). Fusion did improve calibration: the expected calibration error fell from 0.0181 to 0.0143 and was lower in 94% of the videos (p < 10⁻¹⁷), and the Brier score fell from 0.0280 to 0.0274. The validation videos showed the same pattern: Dice 0.606 against 0.641, and expected calibration error 0.0146 against 0.0175. Stabilise-then-fuse was much less accurate than both, and particle-filter fusion was better than it in 97 to 98% of the videos on Dice, clDice and average precision.

Table: **Table 7.** Vessel map of the annotated keyframe on the 118 RVD test videos (mean over videos).

| Measure | Single frame | Stabilise, then fuse | Particle-filter fusion |
|---|---|---|---|
| Dice | 0.618 | 0.455 | 0.600 |
| clDice | 0.654 | 0.436 | 0.624 |
| Average precision | 0.665 | 0.476 | 0.643 |
| AUC | 0.954 | 0.920 | 0.952 |
| Expected calibration error | 0.0181 | 0.0155 | 0.0143 |
| Brier score | 0.0280 | 0.0327 | 0.0274 |

**Fusion weights and temperature scaling.** With the same transforms and gate, quality weights alone gave the same map as the full rule, whereas uniform weights and inverse-variance weights alone lowered Dice by 0.007 (CI 0.006 to 0.009), in 94% and 96% of the videos (Table 8). The quality score therefore carries the accuracy, and the variance term adds nothing measurable. Temperature scaling did not reproduce the calibration gain of fusion. The temperature fitted on the validation keyframes (T = 1.28) softened the single-frame map and lowered its Brier score from 0.0280 to 0.0273, level with the fused map, but not its calibration error (0.0183, against 0.0143 for fusion; the difference was in favour of fusion in 71% of the videos). A temperature fitted to the fused map (T = 1.11) lowered its calibration error further, to 0.0138. Neither temperature changed the ranking of pixels, and the validation-optimal thresholds raised Dice by at most 0.008.

Table: **Table 8.** Fusion rules and temperature scaling on the 118 test videos, with the particle-filter transforms. Dice at 0.36 and at the validation-optimal threshold (val. thr.) of each map. AP, average precision; T, temperature; Unc. AUC, AUC of the uncertainty map as a detector of misclassified pixels (temporal variance for fused maps, dropout variance for single frames).

| Map | Dice | Dice, val. thr. | clDice | AP | ECE | Brier | Unc. AUC |
|----------------------------------|-------|-------|-------|-------|--------|--------|-------|
| Fusion, Equation 11 | 0.600 | 0.602 | 0.624 | 0.643 | 0.0143 | 0.0274 | 0.936 |
| Fusion, uniform weights | 0.593 | 0.595 | 0.616 | 0.636 | 0.0144 | 0.0276 | 0.936 |
| Fusion, quality weights only | 0.600 | 0.602 | 0.626 | 0.643 | 0.0142 | 0.0273 | 0.936 |
| Fusion, inverse variance only | 0.593 | 0.595 | 0.615 | 0.635 | 0.0145 | 0.0277 | 0.936 |
| Fusion, Equation 11, T = 1.11 | 0.599 | 0.602 | 0.626 | 0.643 | 0.0138 | 0.0272 | 0.937 |
| Single frame | 0.618 | 0.623 | 0.654 | 0.664 | 0.0181 | 0.0280 | 0.929 |
| Single frame, T = 1.28 | 0.615 | 0.623 | 0.658 | 0.664 | 0.0183 | 0.0273 | 0.931 |

![**Figure 9.** Fusion minus single frame on the 118 test videos. (a) Dice. (b) Expected calibration error, where values below zero mean better calibration.](../results/rvd/figures_medIA/fig_fusion.png){width=6.3in}

**Where the calibration gain arises.** Pixel-level reliability was computed on 40 test videos, 39 drawn at random and the example video (Figure 10). Among pixels with a probability above 0.5, the mean prediction of the single frame was 0.82 and the observed vessel fraction 0.60. After fusion the values were 0.78 and 0.62. The contribution of these pixels to the calibration error fell from 0.0118 to 0.0079, while that of the pixels below 0.5 did not change. The gain therefore comes from tempering overconfident vessel predictions. Stabilise-then-fuse had the lowest pooled calibration error (0.0095, against 0.0141 and 0.0178) although its Dice was far lower: misregistration blurs the map and pulls its probabilities towards the middle.

![**Figure 10.** Keyframe maps of 40 test videos, pooled over pixels. (a) Reliability diagram. (b) Contribution of each probability bin to the calibration error. (c) Error rate among retained pixels (Equation 20).](../results/rvd/figures_final/fig_video_calibration.png){width=6.3in}

**Uncertainty maps.** On the fused maps, the averaged dropout variance detected misclassified pixels with an AUC of 0.939 and the temporal variance with 0.936, against 0.929 for the dropout variance of the single frame. With the 20% most uncertain pixels set aside, the error rate fell from 4.3% to 0.45% and 0.47% (Figure 10c). Figure 11 shows one example in detail, and Figure 12 shows the fused map of one video per clinic, the video with the median fused Dice in that clinic.

![**Figure 11.** Example test video. (a) Keyframe. (b) Annotation. (c) Single-frame probability, Dice 0.635. (d) Fused probability, Dice 0.606. (e) Temporal uncertainty. (f) Errors of the fused map.](../results/rvd/figures_final/fig_example.png){width=5.8in}

![**Figure 12.** Fused vessel maps of four test videos, one per clinic. (a) Keyframe. (b) Annotation. (c) Probability after particle-filter fusion. (d) Temporal uncertainty. (e) Errors: black, correct vessel; orange, false positive; blue, missed vessel.](../results/rvd/figures_final/fig_map_gallery.png){width=6.0in}

## 5.4 SVP detection on the RVD test videos

**Draw-median features.** The features that worked on synthetic video did not transfer. The median log peak power over the draws gave an AUC of 0.41 (0.30 to 0.52), and the logistic regression fitted on the validation videos 0.52 (0.41 to 0.63). A median over cross-sections describes the typical vein segment, which in most videos does not pulsate.

**Per-cross-section score.** On the validation videos the maximum over cross-sections had the highest AUC of the six pre-specified summaries, 0.83 (0.67 to 0.97). On the test videos it gave 0.65 (0.55 to 0.76) (Table 9), with higher scores in videos with SVP (one-sided Mann-Whitney p = 0.002), and 0.66 (0.55 to 0.77) on the 102 videos of at least three seconds. The maximum was also the best of the six summaries on the test videos (0.57 to 0.59 for the other five) and on the 485 training videos (0.59, against 0.55 to 0.58), on which it was not selected.

**Dependence on clip length.** The score depended on the length of the clip: its rank correlation with the number of frames was −0.54 (p < 10⁻⁸) on the test videos and −0.38 on the validation videos, because short series produce high peaks by chance (Figure 13a). Within clips of equal length the uncorrected score separated the classes better than in the pooled set: the AUC was 0.73 (0.62 to 0.84) for the 71 clips of 64 frames, against 0.65 overall. The false-alarm probability of Equation 17 weakens this dependence (rank correlation −0.15, p = 0.13). It had the highest validation AUC of the seven candidates, 0.89 (0.73 to 1.00), and reached 0.71 (0.62 to 0.80) on the 118 test videos and 0.73 (0.64 to 0.82) on the 102 videos of at least three seconds (Figure 13b, c). On the training videos it was also above the six summaries (0.63). This result is secondary to the pre-specified one, because the correction was added after the test results had been examined by clip length.

**Learned classifier.** On the training videos, repeated five-fold cross-validation gave AUCs of 0.607 (SD 0.014) for logistic regression and 0.610 (SD 0.011) for gradient-boosted trees, a near tie that selected the trees. The threshold that maximised balanced accuracy on the out-of-fold predictions was 0.80. On the 32 validation videos the classifier reached an AUC of 0.83 (0.65 to 0.97). On the 118 test videos it reached 0.73 (0.64 to 0.82), and 0.75 (0.65 to 0.84) on the 102 videos of at least three seconds (Table 9). At the fixed threshold it flagged 18 test videos, 16 of them correctly: accuracy 54.2%, recall 23.5%, specificity 96.0% and precision 88.9%. By permutation importance on the training videos, the length-corrected score was its most important feature, followed by the peak of the first principal component, the spread of the draw amplitudes and the registration cost. Its features include the length correction, which was designed after the first test evaluation, and the test set had been scored with the same rule twice before, at the declared frame rates (0.675) and at 25 frames per second before the safeguard (0.691), so this result is not an independent confirmation. Its interval overlaps that of the length-corrected score, and its recall is the lowest of our scores.

Table: **Table 9.** SVP recognition on the 118 official RVD test videos. Published networks and our learned classifier were trained on the SVP labels of the training videos [1]. The other PulseVessel scores use no SVP labels.

| Method | AUROC (%) | Accuracy (%) | Recall (%) |
|------------------------------------|------------------|-----------|---------|
| LRCN [1] | 56.79 | 52.68 | 45.00 |
| I3D [1] | 61.83 | 60.71 | 61.67 |
| X3D [1] | 51.60 | 52.68 | 75.00 |
| TSN [1] | 64.39 | 50.89 | 30.00 |
| VTN [1] | 65.58 | 58.93 | 86.67 |
| PulseVessel, draw median | 41.0 (29.9 to 52.1) | | |
| PulseVessel, per-cross-section maximum | 65.5 (55.1 to 75.6) | 58.5 | 44.1 |
| PulseVessel, length-corrected (secondary analysis) | 71.0 (61.6 to 79.8) | 66.9 | 60.3 |
| PulseVessel, learned classifier (485 training videos) | 72.8 (63.6 to 81.6) | 54.2 | 23.5 |

At the threshold chosen on the validation videos, the pre-specified score had an accuracy of 58.5%, a recall of 44.1%, a specificity of 78.0% and a precision of 73.2%. The same threshold gave 84.4% accuracy on the validation videos, so the operating point did not transfer as well as the ranking. The length-corrected score had an accuracy of 66.9%, a recall of 60.3%, a specificity of 76.0% and a precision of 77.4%: it flagged 53 videos and was right in 41. Two choices had little effect. With the frame rates declared in the video files instead of 25 frames per second, the AUCs on the series computed before the safeguard were 0.659, 0.724 and 0.675, against 0.655, 0.713 and 0.691 at 25 frames per second. Treating the widths of frames rejected by the gate as missing, instead of keeping them, lowered the AUC of the length-corrected score from 0.71 to 0.68 and that of the maximum from 0.65 to 0.63; 46 test videos had at least one rejected frame. Figure 14 shows the measurement in six videos chosen by a fixed rule. A clean rhythm, as in Figure 1, is rare: even the highest-scoring video with SVP has an irregular series. Several series change abruptly between frames, such as the drop to zero in Figure 14b and the jumps in Figure 14f, which points to an unstable width measurement on a vessel that is lost in some frames. The video without SVP at the 90th percentile exceeds the threshold and is a false positive. Such measurement failures limit the recall more than the periodicity test does.

![**Figure 13.** SVP scores on the 118 test videos. (a) Uncorrected score against the number of frames. (b) Length-corrected score by label. (c) ROC curves.](../results/rvd/figures_medIA/fig_svp_roc.png){width=6.3in}

![**Figure 14.** Pulsation measurement in six test videos, chosen at the 90th, 50th and 10th percentile of the score among full-length clips with SVP (a to c) and without (d to f). Left: cross-sections around the disc, the highest-scoring one circled. Right: its width over time and its length-corrected score; scores of 0.86 or more are flagged.](../results/rvd/figures_final/fig_svp_gallery.png){width=6.3in}

## 5.5 Robustness across clinics and clip length

Particle-filter registration was the best option in every clinic: the median label-transfer average precision was 0.69, 0.59, 0.59 and 0.64 in clinics P, Q, R and S, against 0.68, 0.56, 0.55 and 0.63 for SIFT and 0.48, 0.50, 0.44 and 0.39 for ECC (Figure 15a). The calibration gain was uniform, with a median change in calibration error between −0.0033 and −0.0038, and fusion lowered the error in 39 of 43, 6 of 6, 14 of 14 and 52 of 55 videos (Figure 15b). The loss of Dice through fusion was slightly smaller when more frames were fused (rank correlation 0.20, p = 0.03) but did not turn into a gain (Figure 15c). The calibration gain did not depend on the number of frames (rank correlation −0.01) and was present in 67 of the 71 full-length clips and in 44 of the 47 shorter ones. SVP detection needs enough cardiac cycles: in the 16 clips shorter than three seconds the AUC was 0.57 (0.33 to 0.82) for the uncorrected and 0.62 (0.35 to 0.86) for the length-corrected score, against 0.84 (0.69 to 0.96) and 0.72 (0.60 to 0.83) for the length-corrected score in clips of 24 to 63 and of 64 frames (Figure 15d). These subgroups were not planned in advance.

![**Figure 15.** Results by clinic and clip length. (a) Label-transfer average precision. (b) Change in calibration error through fusion. (c) Change in Dice against fused frames. (d) SVP AUC by clip length with 95% intervals.](../results/rvd/figures_medIA/fig_subgroups.png){width=6.0in}

# 6. Discussion

## 6.1 Principal findings

The study has five findings, set against the best existing methods in Table 10. Vessel-based particle filtering registers handheld fundus video much better than intensity-based stabilisation and slightly better than keypoint or vessel ICP registration, but keypoint matching is more accurate frame by frame under large simulated jumps, where the particle filter's gate protects the fused map. Fusion over frames improved calibration by about 20%, more than temperature scaling of single frames, but not accuracy. The compact network has the highest mean accuracy of all models at a fraction of their size, but training at twice the resolution raised its mIoU only from 69.60% to 70.04%. A training-free pulsation score reached the level of the best video network trained on 485 labelled videos [1]. Clip length confounds pulsation scores, and a standard correction raised the AUC to 0.71, a figure that needs confirmation because the correction followed a first look at the test results; a classifier trained on the same measurements reached 0.73 at a specificity of 96% and relied most on the corrected score. The improvements are in the video tasks and in sensitivity and model size. The method does not improve keyframe mIoU or mFscore.

Table: **Table 10.** PulseVessel against the best existing method for each task on RVD. Existing SVP and keyframe values are from the RVD paper [1]. Registration baselines are our implementations of ECC, SIFT and vessel ICP. For errors, a negative difference favours PulseVessel.

| Task and measure | Best existing method | PulseVessel | Difference |
|------------------------------------|--------------------------|----------------------|--------------|
| Registration, real video: label-transfer average precision | SIFT, 0.614 | 0.633 | +0.019 |
| Registration, real keyframes, standard motion: median error (px) | SIFT, 1.23 | 1.07 | −0.16 |
| Registration, real keyframes, strong motion: median error (px) | SIFT, 1.18 | 1.56 | +0.38 |
| Registration, synthetic video: median error (px) | ECC, 4.69 | 1.11 | −3.58 |
| Calibration of the keyframe map: ECE | Single frame with temperature scaling, 0.0183 | 0.0143 | −0.0040 |
| SVP: AUROC (%) | VTN, 65.58 | 65.5; 72.8 learned; 71.0 length-corrected | −0.1; +7.2; +5.4 |
| SVP: accuracy (%) | I3D, 60.71 | 58.5; 54.2 learned; 66.9 length-corrected | −2.2; −6.5; +6.2 |
| SVP labels needed for training | 485 videos | None; 485 videos for the learned classifier | |
| Keyframes: mAcc (%) | Mask2Former Swin-T, 78.87 | 80.91 | +2.04 |
| Keyframes: mIoU (%) | Mask2Former Swin-L, 74.09 | 70.04 | −4.05 |
| Keyframes: mFscore (%) | Mask2Former Swin-L, 80.63 | 79.34 | −1.29 |
| Network parameters (M) | 29 to 216 | 5.9 | 5 to 37 times fewer |

## 6.2 Why fusion improved calibration but not accuracy

In the simulator, fusion raised average precision. On RVD it lowered it from 0.665 to 0.643, for three reasons. The keyframes are not typical frames: annotators labelled frames in which the vessels were clearly visible, so fusion averages a good frame with worse ones. Thin vessels are one or two pixels wide at the working resolution, and a residual registration error of one pixel blurs them. And the annotation describes one instant, whereas the fused map estimates the vessel tree over several seconds. Uniform weights lowered accuracy further, so the quality weighting limits but does not remove these losses.

The calibration gain has a simple explanation. Let the registered predictions of one pixel have variance $\sigma^2$ and pairwise correlation $\rho$. The variance of their weighted mean is

$$\mathrm{Var}\left[P(u)\right] = \sigma^2\left(\rho + \frac{1-\rho}{n_{\mathrm{eff}}}\right), \qquad n_{\mathrm{eff}} = \frac{\left(\sum_t \omega_t\right)^2}{\sum_t \omega_t^2} \qquad (22)$$

Averaging removes the part of the error that differs between frames, which is what makes single-frame probabilities too extreme, and leaves the part that all frames share. Because consecutive frames are strongly correlated, the variance approaches $\sigma^2\rho$ after a few frames. This agrees with two observations: the calibration gain was the same in short and in full-length clips, and the shared errors, the thin vessels that every frame misses, were not recovered. Temperature scaling confirms that the gain is not a global softening: one temperature matched the Brier score of the fused map but not its calibration error, because it softens all pixels, whereas fusion tempers mainly the overconfident vessel pixels on which the frames disagree. The value of fusion therefore lies in better-calibrated probabilities, a temporal uncertainty map, a vessel map when no good frame is known in advance, and the registration that the width analysis needs.

## 6.3 What the uncertainty maps add

Uncertainty was used in three places. As a weight, the dropout variance enters the registration likelihood and the fusion (Equations 7 and 11). As an output, the maps locate errors: on keyframes and on fused maps alike, setting aside the most uncertain fifth of the pixels removed about nine in ten errors (Figures 4b and 10c). Leibig et al. [38] found the same at image level for diabetic retinopathy. For vessel analysis it means that measurements such as calibre or tortuosity can be restricted to pixels the model is sure about, at a known cost in coverage. The maps also show what limits accuracy: uncertainty was highest on the thinnest vessels, which make up 60% of all missed pixels. Predictive entropy, which needs only the mean prediction, ranked errors slightly better than the mutual information from eight passes, so sampling is needed for the fusion weights and the width analysis but not to flag unreliable pixels. Two cautions follow. Good calibration is not evidence of a good map: stabilise-then-fuse was the best calibrated because misregistration blurs it. And the temporal variance should be read together with the coverage.

## 6.4 Clip length as a confounder in pulsation scoring

The maximum of a normalised periodogram over a frequency band is not comparable between series of different length: for pure noise it falls roughly in proportion to 1/n. The RVD test clips span 8 to 64 sampled frames, so an uncorrected score ranks videos partly by duration. The false-alarm probability is the standard remedy for unevenly sampled series [25, 36, 37] and has no parameter to fit. We draw two conclusions. Width-based pulsation scores should be reported as false-alarm probabilities, and clips with fewer than about three cardiac cycles should be treated as ungradable. Learned video classifiers can use clip duration as a shortcut whenever it is correlated with the label. Our own classifier, given both the raw scores and the clip length, relied most on the corrected score.

## 6.5 Comparison with published work

The strongest keyframe results on RVD come from Mask2Former with Swin backbones [1, 26]. Our network is below them on mIoU and above them on mean accuracy: it finds more vessel pixels at the cost of more false positives. We do not claim state-of-the-art segmentation. Under our protocol the score saturates near 70%, and the gap to Swin-L is not explained by resolution, size or pretraining; it may lie in the design of Mask2Former or in the evaluation protocols. For SVP, the video networks on the official split reach AUCs of 51.6 to 65.6% [1]. Our pre-specified score is at the upper end of this range, and the length-corrected score and the learned classifier are above it, although every confidence interval still includes the best published value. Unlike the networks, our scores name the cross-section that pulsates, its frequency and its amplitude. Sheng et al. [4] report AUCs of 0.71 to 0.75 on RVD with context-based masking, on their own split and with test clips cut by the temporal SVP annotations, and Panahi et al. [3] report 0.96 on benchtop videos of a private cohort, where the camera is fixed. These figures are not directly comparable with ours. For registration, keypoint matching is a strong baseline that earlier work on handheld fundus video did not evaluate: SIFT came within 0.02 average precision of the particle filter on real video and was more robust to large simulated jumps. The particle filter's advantage lies less in accuracy than in what it adds to a transform: a posterior that enters the width measurement, and a cost that keeps unreliable frames out of the fusion.

## 6.6 Strengths of the approach

The segmentation network is parameter-efficient: with 5.9 million parameters it is within 0.2 to 1.2 mIoU points of Mask2Former models 7 to 18 times its size, and its mean accuracy is 2.0 points above the best published value, which matters when the map feeds a width measurement. It trains in 55 minutes on a CPU without pretraining, and the whole video framework runs on a CPU. Registration was better than intensity-based stabilisation in 116 of 118 videos and than SIFT in 99, with a refinement safeguard that prevents degenerate transforms, and every pulsation score names the pulsating cross-section.

## 6.7 Practical implications

Three uses follow from the results. First, the registration can stabilise handheld recordings for viewing or later analysis, and label transfer can test any registration on data with only keyframe annotations. Second, the fused map and its uncertainty allow vessel measurements to be restricted to reliable pixels, which matters for calibre-based biomarkers. Third, the pulsation scores trade recall for precision: a positive result of the learned classifier was correct in 16 of 18 videos, but it missed three in four videos labelled SVP, and the length-corrected score found 60% of them at a precision of 77%. A negative result is therefore not informative, and the scores are not diagnostic tests in their present form.

## 6.8 Limitations

The published RVD values are means over three splits, and ours come from the released split only, from one run at 512 pixels and three at 1,024 pixels, scored with our implementation of the same metrics. The videos were processed at 384 pixels on a CPU. Fusion gave no accuracy gain. The registration advantage over SIFT and vessel ICP on real video is about 0.02 average precision, and under strong simulated motion SIFT was more accurate frame by frame; SuperRetina [41], a learned retinal keypoint method, could not be evaluated. The semi-synthetic test warps a single frame with global similarity transforms and therefore omits parallax and changes of the visible fundus. The SVP evidence is modest: all confidence intervals include the best published value, recall is between 24% and 60%, the training-free choices rest on 32 validation videos, and 17 test videos receive the lowest score without a measurement. The length correction was introduced after the test results had been inspected, and the test set was scored with the classifier rule three times, so both results need confirmation on independent data. The learned classifier saw training videos segmented by a network fine-tuned on their keyframes, so its training features may be cleaner than its test features. RVD gives no patient identifiers, so the clustered intervals rest on proxy patients, and its stated frame rate (25 frames per second) differs from that declared in the files. In one test video the annotation does not match the vessels of its keyframe. The first runs of the pipeline seeded the dropout masks by processing order, so single-frame transforms differed from the final runs by more than 1 px in most videos, while video-level metrics changed by less than 0.001; all results and figures reported here come from the final, per-video seeded runs. Cross-sections are not separated into arteries and veins, so arterial pulsation or residual motion can raise the score in a video without SVP. The simulator makes all veins near the disc pulsate together, whereas real pulsation is local: the draw-median features reached an AUC of 0.86 on synthetic video and chance level on RVD. A similarity transform ignores lens distortion. All real-video results come from one dataset.

## 6.9 Future work

Five steps follow: using keypoint matches as proposals inside the particle filter, which would combine the robustness of keypoints to large jumps with the filter's posterior and gate, and comparing with learned retinal keypoints [41]; finding what limits keyframe accuracy near 70% mIoU, since neither higher resolution nor a larger pretrained encoder raised it (a notebook for GPU training is provided [35]); separating arteries from veins before the width analysis; a more stable width measurement, which limits recall more than the periodicity test does; and confirming the length-corrected score and the learned classifier on other devices.

# 7. Conclusion

PulseVessel treats a handheld fundus video as a sequence of noisy observations of one vessel tree. On the public RVD dataset, an annealed particle filter on vessel centrelines registered real video far better than intensity-based stabilisation, in every clinic, and slightly better than SIFT keypoints and vessel ICP; on real keyframes with known motion it was the most accurate under moderate motion, whereas keypoints were more robust to large jumps. Fusion made the vessel probabilities better calibrated, more than temperature scaling did, and gave uncertainty maps that hold nine in ten errors in the most uncertain fifth of the pixels, but did not make the keyframe segmentation more accurate. The compact network reached the range of published models many times its size and the highest mean accuracy, and stayed 4 mIoU points below the best one, also when trained at twice the resolution. A training-free, interpretable pulsation score matched the best published video network, a correction for clip length raised its AUC from 0.65 to 0.71 in a secondary analysis, and a classifier trained on these measurements reached 0.73 with 96% specificity but low recall. Vessel-based sequential Monte Carlo is a sound registration engine for handheld fundus video. It is not yet a way to improve segmentation accuracy, and SVP detection on handheld video remains an open problem.

# Declarations

**Data availability.** RVD is available from Zenodo (record 8287928) under the CC BY-NC-ND 4.0 licence [1]. DRIVE [7] and CHASE_DB1 [9] are public. No new patient data were collected.

**Code availability.** The implementation, trained weights, scripts and result files are available in the project repository [35].

**Ethics.** The study uses only public, de-identified data. Approval and consent for the original recordings are described in the RVD publication [1].

**To be completed by the authors:** author names and affiliations, author contributions, funding, competing interests, a declaration on the use of generative AI as the journal requires, and acknowledgements.

# References

1. Khan MW, Sheng H, Zhang H, Du H, Wang S, Coroneo MT, et al. RVD: A handheld device-based fundus video dataset for retinal vessel segmentation. Advances in Neural Information Processing Systems 36 (Datasets and Benchmarks Track); 2023. p. 18203–18224.
2. Morgan WH, Hazelton ML, Yu D-Y. Retinal venous pulsation: Expanding our understanding and use of this enigmatic phenomenon. Progress in Retinal and Eye Research. 2016;55:82–107.
3. Panahi A, Rezaee A, Hajati F, Shariflou S, Agar A, Golzan SM. Autonomous assessment of spontaneous retinal venous pulsations in fundus videos using a deep learning framework. Scientific Reports. 2023;13:14445. doi:10.1038/s41598-023-41110-8
4. Sheng H, Yu X, Li X, Golzan M. Context-based masking for spontaneous venous pulsations detection. In: AI 2023: Advances in Artificial Intelligence. Lecture Notes in Artificial Intelligence, vol. 14471. Springer; 2024. p. 520–532. doi:10.1007/978-981-99-8388-9_42
5. Sheng H, Yu X, Wang F, Khan MW, Weng H, Shariflou S, Golzan SM. Autonomous stabilization of retinal videos for streamlining assessment of spontaneous venous pulsations. In: 45th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC); 2023. doi:10.1109/EMBC40787.2023.10341088
6. Fhima J, Van Eijgen J, Beeckmans L, Jacobs T, Freiman M, Nakayama LF, et al. Enhancing retinal vessel segmentation generalization via layout-aware generative modelling. arXiv:2503.01190; 2025.
7. Staal J, Abràmoff MD, Niemeijer M, Viergever MA, van Ginneken B. Ridge-based vessel segmentation in color images of the retina. IEEE Transactions on Medical Imaging. 2004;23(4):501–509.
8. Hoover A, Kouznetsova V, Goldbaum M. Locating blood vessels in retinal images by piecewise threshold probing of a matched filter response. IEEE Transactions on Medical Imaging. 2000;19(3):203–210.
9. Fraz MM, Remagnino P, Hoppe A, Uyyanonvara B, Rudnicka AR, Owen CG, Barman SA. An ensemble classification-based approach applied to retinal blood vessel segmentation. IEEE Transactions on Biomedical Engineering. 2012;59(9):2538–2548.
10. Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation. In: Medical Image Computing and Computer-Assisted Intervention (MICCAI). LNCS 9351. Springer; 2015. p. 234–241.
11. Oktay O, Schlemper J, Le Folgoc L, Lee M, Heinrich M, Misawa K, et al. Attention U-Net: Learning where to look for the pancreas. arXiv:1804.03999; 2018.
12. Shit S, Paetzold JC, Sekuboyina A, Ezhov I, Unger A, Zhylka A, et al. clDice: A novel topology-preserving loss function for tubular structure segmentation. In: IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR); 2021. p. 16560–16569.
13. Gal Y, Ghahramani Z. Dropout as a Bayesian approximation: Representing model uncertainty in deep learning. In: International Conference on Machine Learning (ICML); 2016. p. 1050–1059.
14. Kendall A, Gal Y. What uncertainties do we need in Bayesian deep learning for computer vision? Advances in Neural Information Processing Systems 30; 2017.
15. Lakshminarayanan B, Pritzel A, Blundell C. Simple and scalable predictive uncertainty estimation using deep ensembles. Advances in Neural Information Processing Systems 30; 2017.
16. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. In: International Conference on Machine Learning (ICML); 2017. p. 1321–1330.
17. Gordon NJ, Salmond DJ, Smith AFM. Novel approach to nonlinear/non-Gaussian Bayesian state estimation. IEE Proceedings F (Radar and Signal Processing). 1993;140(2):107–113.
18. Doucet A, de Freitas N, Gordon N, editors. Sequential Monte Carlo Methods in Practice. Springer; 2001.
19. Deutscher J, Blake A, Reid I. Articulated body motion capture by annealed particle filtering. In: IEEE Conference on Computer Vision and Pattern Recognition (CVPR); 2000. vol. 2, p. 126–133.
20. Evangelidis GD, Psarakis EZ. Parametric image alignment using enhanced correlation coefficient maximization. IEEE Transactions on Pattern Analysis and Machine Intelligence. 2008;30(10):1858–1865.
21. Besl PJ, McKay ND. A method for registration of 3-D shapes. IEEE Transactions on Pattern Analysis and Machine Intelligence. 1992;14(2):239–256.
22. Umeyama S. Least-squares estimation of transformation parameters between two point patterns. IEEE Transactions on Pattern Analysis and Machine Intelligence. 1991;13(4):376–380.
23. Borgefors G. Hierarchical chamfer matching: A parametric edge matching algorithm. IEEE Transactions on Pattern Analysis and Machine Intelligence. 1988;10(6):849–865.
24. Lomb NR. Least-squares frequency analysis of unequally spaced data. Astrophysics and Space Science. 1976;39:447–462.
25. Scargle JD. Studies in astronomical time series analysis. II. Statistical aspects of spectral analysis of unevenly spaced data. The Astrophysical Journal. 1982;263:835–853.
26. Cheng B, Misra I, Schwing AG, Kirillov A, Girdhar R. Masked-attention mask transformer for universal image segmentation. In: IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR); 2022. p. 1290–1299.
27. Chen L-C, Papandreou G, Schroff F, Adam H. Rethinking atrous convolution for semantic image segmentation. arXiv:1706.05587; 2017.
28. Köhler T, Heinrich A, Maier A, Hornegger J, Tornow RP. Super-resolved retinal image mosaicing. arXiv:1602.03458; 2016.
29. Uslu F, Bharath AA. A recursive Bayesian approach to describe retinal vasculature geometry. arXiv:1711.10521; 2017.
30. Zuiderveld K. Contrast limited adaptive histogram equalization. In: Heckbert PS, editor. Graphics Gems IV. Academic Press; 1994. p. 474–485.
31. Loshchilov I, Hutter F. Decoupled weight decay regularization. In: International Conference on Learning Representations (ICLR); 2019.
32. Kitagawa G. Monte Carlo filter and smoother for non-Gaussian nonlinear state space models. Journal of Computational and Graphical Statistics. 1996;5(1):1–25.
33. Wilcoxon F. Individual comparisons by ranking methods. Biometrics Bulletin. 1945;1(6):80–83.
34. Laurent C, Hong SC, Cheyne KR, Ogbuehi KC. The detection of spontaneous venous pulsation with smartphone video ophthalmoscopy. Clinical Ophthalmology. 2020;14:331.
35. PulseVessel: source code, trained weights and result files. https://github.com/vanithamagesh/DCG-Net (accessed December 2026).
36. Horne JH, Baliunas SL. A prescription for period analysis of unevenly sampled time series. The Astrophysical Journal. 1986;302:757–763.
37. VanderPlas JT. Understanding the Lomb-Scargle periodogram. The Astrophysical Journal Supplement Series. 2018;236(1):16.
38. Leibig C, Allken V, Ayhan MS, Berens P, Wahl S. Leveraging uncertainty information from deep neural networks for disease detection. Scientific Reports. 2017;7:17816.
39. Zhou Y, Wagner SK, Chia MA, Zhao A, Woodward-Court P, Xu M, et al. AutoMorph: Automated retinal vascular morphology quantification via a deep learning pipeline. Translational Vision Science & Technology. 2022;11(7):12.
40. Lowe DG. Distinctive image features from scale-invariant keypoints. International Journal of Computer Vision. 2004;60(2):91–110.
41. Liu J, Li X, Wei Q, Xu J, Ding D. Semi-supervised keypoint detector and descriptor for retinal image matching. In: European Conference on Computer Vision (ECCV). Springer; 2022.
42. Fischler MA, Bolles RC. Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography. Communications of the ACM. 1981;24(6):381–395.
