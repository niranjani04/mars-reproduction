# Pre-registration: contribution experiments

Written on 10 Dec 2026, **before any of the jobs below were submitted**. The git commit that adds this file is the
timestamp. Any later edit goes
into the "Amendments" section at the bottom, with a date, and leaves the text above untouched.

All numbers are AUROC in %. "Chest" is the chest X-ray covariate-shift benchmark (ChestMNIST → PneumoniaMNIST
train split); "derma" is the dermatoscopy semantic-shift benchmark (DermaMNIST without classes 4 and 5).
Backbone vit_s16, last layer, unless stated otherwise.

## Background (already established, not hypotheses)

- Upstream flattens ChestMNIST's [N, 14] multi-label array (`src/data/dataset.py:101`). The cached label of image i
  is the 0/1 value of disease i mod 14 of image ⌊i/14⌋. Upstream derives `num_classes = 2`; 5.0% of cached labels are
  1; their phi correlation with the image's true "any finding" label is −0.006 (train)
  (`results/label_check/chestmnist.json`).
- ViM's validation accuracy on chest (95.15%) equals always predicting class 0.
- So the four label-using methods (Mahalanobis++, MSP, ODIN, ViM) received no usable supervision on chest, in our
  runs and in the published Table 1 (our Mahalanobis++ reproduces the paper's 93.09 exactly).

## Experiment 1 (primary): label fix

**Intervention.** Replace the cached ChestMNIST labels with the binary label "any finding" (1 if any of the 14
findings is present, else 0), read from `chestmnist_224.npz`. The ID images, splits and cached embeddings are
unchanged (the new cache directory symlinks the original embedding files). Upstream code is unchanged. The OOD set
(PneumoniaMNIST) is unchanged; its labels are never used for scoring.

**Why binary.** It is the smallest change that gives the label-using baselines real per-image supervision. A
multi-label head would change the methods; restricting to single-finding images would change the ID set and MaRS's own
numbers.

**Runs.** On the post-norm cache (the paper's protocol for baselines): MSP, ODIN, ViM with seeds 0–9 under both the
original and the fixed labels; Mahalanobis++ (deterministic) under both. MaRS (pre-norm) seeds 0–9 as the reference.
The paper-protocol numbers are seeds 0–2; seeds 0–9 are for the variance analysis.

**Hypotheses and decision rules.**

- **H1, seed variance.** If the corrupted labels cause the large seed spread on chest (MSP std 14.2, ViM 22.3 over
  seeds 0–2), then with fixed labels the 10-seed std of MSP and ViM drops below 2.0 points each.
  *Supported* if both are below 2.0. *Refuted* if either stays above 5.0. In between: partially supported, reported
  as such. The derma spreads (MSP 0.54, ViM 2.10) are the reference for "normal" spread.
- **H2, validity of the paper's chest comparison.** For each label-using method, compare its fixed-label 10-seed
  mean with MaRS's 10-seed mean (Welch t-test; for deterministic Mahalanobis++, a one-sample t-test of MaRS's seeds
  against its single value), α = 0.05, two-sided.
  - *Outcome A, the paper's ranking holds:* every fixed-label method stays significantly below MaRS. Conclusion: the
    label bug made the published supervised numbers meaningless, but did not change who wins on chest.
  - *Outcome B, the ranking changes:* at least one fixed-label method is significantly above MaRS. Conclusion: the
    paper's chest advantage over supervised baselines is an artefact of the corrupted labels, and the claim that
    "confidence-based detectors underperform on X-ray" does not hold as stated.
  - *Outcome C, inconclusive:* at least one fixed-label method is not significantly different from MaRS, and none is
    significantly above. Conclusion: with real labels, MaRS is not distinguishable from that method on chest.
- **H3, Mahalanobis++.** Real class labels give Mahalanobis++ two meaningful class means (they are 9× further apart
  in Euclidean distance than with corrupted labels). Prediction, low confidence: its chest AUROC changes by less
  than 1 point, because the shift (adult → paediatric) is about the population, not the pathology. A change of 1
  point or more in either direction refutes this.
- **H4, ODIN ≡ MSP.** With two classes, the maximum softmax probability is σ(|z₁ − z₀|/T), monotone in |z₁ − z₀| at
  every temperature. The fix keeps two classes, so ODIN should still match MSP: per-seed AUROC difference below 0.5
  points. A larger difference means ODIN's embedding perturbation, not temperature, is doing the work.
- **Prior expectation, stated so it can be wrong.** About 70% that the outcome is A or C for MSP/ODIN/ViM: confidence
  scores from a "finding vs no finding" head are not designed to detect an age shift. About 50% that Mahalanobis++
  stays within 1 point.

**What will not be concluded.** Nothing about MIDOG or derma (their labels are not affected). Nothing about
MaRS's own numbers (MaRS never reads labels).

## Experiment 2 (secondary): normalisation fairness audit

The paper reports MaRS on pre-norm features (before the final LayerNorm) and every baseline on post-norm features.
A second knob, `--normalize` (per-dimension standardisation with train statistics), defaults to on for MaRS and AE
only. The audit varies both.

**Runs.** MaRS, AE, Mahalanobis++, Residual (PCA), Deep kNN × {pre-norm, post-norm} × {default `--normalize`,
flipped} × {chest, derma}. Seeds 0–2 for MaRS and AE, seed 0 for the deterministic methods. Mahalanobis++ is also run
with the fixed chest labels on both caches and both `--normalize` settings.

**Hypotheses and decision rules.**

- **H5, replicating the paper's Fig. 3 (right).** Averaged over chest and derma, post-norm is better than pre-norm
  for Residual and Mahalanobis++ and worse for MaRS (default `--normalize`). *Replicated* if all three signs match.
  The paper averages over 5 splits including MIDOG; ours covers 2, which is stated as a limitation.
- **H6, like-for-like margin.** For each benchmark, compare MaRS with the best baseline under three protocols:
  (a) the paper's (MaRS pre-norm, baselines post-norm); (b) same cache for all (both caches reported);
  (c) every method at its own best of the 4 cache × `--normalize` settings. The margin "survives" if MaRS is the
  best method under (c) by more than 2 seed standard deviations of MaRS. Otherwise it does not survive.
  Choosing each method's best setting on test data is optimistic for every method alike; this is stated.
- **H7, MaRS vs AE.** The paper presents MaRS vs AE as isolating the scoring rule, but runs them on different caches.
  On the same cache and `--normalize` setting, MaRS beats AE on chest by at least 1 point on both caches. Prediction:
  supported on chest; on derma no prediction (both are near chance).

## Experiment 3: residual-space analysis (the paper's Fig. 2 on new data)

The paper's mechanism (§3.2) is shown on MIDOG + FNAC2019 only. We repeat the analysis on chest and derma with the
trained MaRS autoencoders: eigen-decomposition of the ID train residual covariance; the number of principal
components holding 90% of the variance; and the ratio ρᵢ = E_OOD[(uᵢᵀr)²] / E_ID[(uᵢᵀr)²], averaged over the
high-variance components (first 90% of variance) and the rest. The paper reports a 1.64× larger mean ρ in the
low-variance subspace.

- **H8.** On chest, the residual covariance is anisotropic (90% of variance in fewer than one third of the components)
  and the low-variance/high-variance ρ ratio is above 1. *Supported* if both hold on all three seeds.
- **H9, normalisation.** Pre-norm residuals are more anisotropic than post-norm residuals (fewer components for 90%
  of variance), as the paper's explanation for Fig. 3 (right) requires.
- Derma is reported without a prediction.

## Experiment 4: significance test

The paper's † is a paired Wilcoxon signed-rank test, MaRS vs Mahalanobis++, over 3 seeds × 5 splits (15 pairs),
p < 0.05. We run the same test on 3 seeds × 2 benchmarks (6 pairs; the smallest attainable two-sided p is 0.031),
and on seeds 0–9 × 2 benchmarks (20 pairs), with Mahalanobis++ under original and fixed chest labels. This tests
the paper's claim on the subset we have; it is not the paper's test.

## Experiment 5: backbones (the paper's Fig. 3, left)

MaRS (pre-norm) and Mahalanobis++ (post-norm), seeds 0–2, chest and derma, for vit_b16 and, if the weights can be
downloaded, dinov3_s16 and dinov3_b16. The paper claims MaRS beats Mahalanobis++ in almost all of these
configurations and degrades less from S to B. **H10:** MaRS ≥ Mahalanobis++ on chest for every backbone we can run.
If DINOv3 weights are gated or the extraction does not finish before the deadline, this is reported as not run.

## Amendments

### Amendment 1 (11 Dec 2026, after Experiments 1–5, before the runs below)

**Experiment 2b (exploratory, no prediction).** The Experiment 2 grid repeated for vit_b16, dinov3_s16 and
dinov3_b16, because Experiment 5 showed the dermatoscopy ranking depends on the backbone. Reported with the H6
protocols; no hypothesis, since the decision to run it was made after seeing Experiment 5.

**Experiment 6: can MaRS be improved by choosing the input layer?** MaRS's autoencoder can read any of the 12
cached CLS layers (`--layer`); the paper uses the last. We run MaRS and AE (seeds 0–2) and Mahalanobis++
(deterministic) at layers 0–11, ViT-S/16, both benchmarks, each method at its paper setting (MaRS/AE pre-norm with
standardisation, Mahalanobis++ post-norm without). Note that upstream's AE always reconstructs the last layer, so
at layer l < 11 MaRS scores the error of predicting layer 11 from layer l.

Layer choice is reported three ways:
- *oracle*: best layer per benchmark on the test data (an upper bound, not a usable method);
- *transfer*: the layer that is best on the *other* benchmark (no test data of the target benchmark is used);
- *fixed*: layer 11 (the paper).

- **H11:** oracle-layer MaRS beats layer-11 MaRS by ≥ 1 AUROC point on at least one benchmark.
- **H12:** transfer-selected MaRS is at least as good as layer-11 MaRS on both benchmarks.
- **H13:** with every method at its own oracle layer, MaRS's margin over Mahalanobis++ is at least its layer-11
  margin on chest X-ray (i.e. layer choice does not help the baseline more than it helps MaRS).


### Amendment 2 (11 Dec 2026, after the MIDOG reproduction, before the runs below)

The MIDOG reproduction (`results/midog/summary.md`, paper protocol) is already known. The contribution
experiments are now repeated on MIDOG's 11 test splits (ViT-S/16 unless stated). Columns as in Table 1:
covariate (1b, 1c), near (2–7), far (CCAgT, FNAC2019), each the mean over its splits.

- **Experiment 1 on MIDOG (label fix): not applicable.** MIDOG labels are read as integers from the OpenMIBOOD
  split files (`src/data/midog.py`, three classes 0/1/2, all present in train), with no flattening; the chest
  defect cannot occur. Nothing is run.
- **Experiment 2/2b on MIDOG (exploratory).** The same standardisation grid, all four backbones.
- **Experiment 5 on MIDOG (exploratory).** MaRS vs Mahalanobis++ per backbone, paper protocol.
- **Experiment 3 on MIDOG + FNAC2019, the paper's own Fig. 2 setting.**
  - **H14:** the residual covariance is anisotropic (k90 < D/3) and the low-variance/high-variance ρ ratio is
    ≥ 1.3 (paper: 1.64), on pre-norm features, mean over seeds 0–2.
- **Experiment 6 on MIDOG.** Layers 0–10 added (layer 11 exists).
  - **H15:** MaRS at the layer chosen on chest X-ray + dermatoscopy (best mean AUROC over the two, no MIDOG data
    used) is at least as good as layer-11 MaRS on each of the three MIDOG columns.


### Amendment 3 (11 Dec 2026, after Experiment 6 and its MIDOG repeat, before the runs below)

**Experiment 7: same-layer MaRS.** Upstream's autoencoder always reconstructs the layer-11 CLS token, so in
Experiment 6 "MaRS at layer l" scored the error of predicting layer 11 from layer l, and the residual stayed in
layer-11 space. Experiment 7 makes the autoencoder read *and* reconstruct layer l, so the residual and its
Mahalanobis score live in layer-l space. Upstream code is not modified: a wrapper
(`scripts/main_samelayer.py`) copies layer l into the last-layer slot of the loaded embeddings before
upstream `main.py` runs. Everything else is the paper protocol: ViT-S/16, pre-norm cache, standardisation on,
seeds 0–2, layers 0–10 (at layer 11 the two variants are identical), on chest X-ray, dermatoscopy and the 11
MIDOG splits (columns as in Amendment 2). Outputs go to a separate output tree (`prenorm_samelayer`).

Layer choice as in Amendment 1. *Transfer*: chest uses the layer best on dermatoscopy and vice versa; MIDOG uses
the layer with the best mean over chest and dermatoscopy. Mahalanobis++ values are the existing Experiment 6
results.

- **H16:** same-layer MaRS at the transfer-selected layer beats layer-11 MaRS by ≥ 1 AUROC point on at least
  one of the five columns (chest, dermatoscopy, MIDOG covariate / near / far).
- **H17:** with each method at its own oracle layer, same-layer MaRS is at least as good as Mahalanobis++ on
  chest X-ray and on MIDOG covariate (i.e. the residual step still adds something once the layer is good).
