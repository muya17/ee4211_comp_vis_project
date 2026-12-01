# Maize CNN/ViT baseline — results memo

Run date: 2026-10-26. Colab T4, torch 2.11.0+cu130, timm 1.0.30, seed 4211.
Data: PlantVillage maize subset, 3,852 images. The published color split leaks 216 physical
maize leaves, so the notebook rebuilt a leaf-grouped 64/16/20 split:

| Split | Healthy | Common rust | Gray leaf spot | Northern leaf blight | Total |
|---|---:|---:|---:|---:|---:|
| Train | 737 | 763 | 329 | 624 | 2,453 |
| Validation | 187 | 191 | 84 | 153 | 615 |
| Test | 238 | 238 | 100 | 208 | 784 |

## 1. In-domain results (held-out test, 784 images)

| Model | Condition | Accuracy | Macro-F1 | 95% CI (macro-F1) | GLS F1 | NLB F1 | Errors |
|---|---|---:|---:|---|---:|---:|---:|
| ResNet-18 | standard | 96.43% | 0.9505 | [0.933, 0.967] | 0.873 | 0.931 | 28 |
| DeiT-Tiny | standard | **98.85%** | **0.9830** | [0.971, 0.993] | 0.953 | 0.979 | 9 |
| ResNet-18 | + color jitter | 97.19% | 0.9600 | [0.943, 0.976] | 0.893 | 0.949 | 22 |
| DeiT-Tiny | + color jitter | 98.09% | 0.9724 | [0.958, 0.985] | 0.927 | 0.965 | 15 |

Healthy F1 is 1.000 for every run; Common rust F1 is 0.998–1.000. All of the remaining
error is in the Gray leaf spot (GLS) / Northern leaf blight (NLB) pair.

CIs are 95% percentile intervals from a class-stratified bootstrap over test images
(4,000 resamples). They reflect test-sampling uncertainty only, not training-seed variance.

## 2. Statistical comparisons

Paired exact McNemar tests on the same 784 test images, plus paired bootstrap for macro-F1:

| Comparison | Δ macro-F1 | 95% CI | McNemar p |
|---|---:|---|---:|
| DeiT std − ResNet std | **+0.0325** | [+0.0167, +0.0494] | **0.0002** |
| ResNet jitter − ResNet std | +0.0094 | [−0.0031, +0.0223] | 0.18 |
| DeiT jitter − DeiT std | −0.0106 | [−0.0240, +0.0022] | 0.15 |
| DeiT jitter − ResNet jitter | +0.0125 | [−0.0053, +0.0306] | 0.23 |

Reading:

- DeiT-Tiny is clearly better **in the standard condition** (+2.4 pp accuracy, +3.3 pp
  macro-F1; 22 images only DeiT gets right vs 3 the other way). The effect survives
  Bonferroni correction for the four comparisons.
- The mild color-jitter ablation has **no detectable effect** in either direction, and the
  two models move in opposite directions. Report it as a null result, not as evidence that
  augmentation helps or hurts.
- Under jitter the architecture gap shrinks to +1.25 pp and is no longer significant. The
  "ViT beats CNN" claim is therefore condition-dependent, not unconditional.

## 3. Error analysis

Confusion counts on the test set (true → predicted):

| Run | GLS→NLB | NLB→GLS | Other |
|---|---:|---:|---|
| ResNet-18 std | 7 | 20 | 1 (rust→NLB) |
| DeiT-Tiny std | 8 | 1 | 0 |
| ResNet-18 jitter | 8 | 13 | 1 (rust→GLS) |
| DeiT-Tiny jitter | 11 | 3 | 1 (NLB→rust) |

Restricted to the 308 GLS/NLB test images, accuracy is 91.2% (ResNet std), 97.1%
(DeiT std), 93.2% (ResNet jitter), 95.1% (DeiT jitter). Everything else in the task is
essentially solved.

Qualitative check of DeiT's 9 errors (`figures/deit_standard_errors.png`): 8 are GLS
labelled but predicted NLB, several with long, cigar-shaped tan lesions that look more
like NLB than classic vein-bounded GLS, and some also show rust pustules. This points to
label ambiguity / mixed symptoms in PlantVillage, not only model failure. The ResNet-only
errors (`figures/resnet18_standard_only_errors.png`) are mostly the reverse direction and
look NLB-like, where DeiT is correct.

Error confidence is reasonable: mean max-probability is 0.982 on correct images and 0.774
on errors; only 4 of DeiT's 9 errors are above 0.9 confidence.

## 4. External zero-shot: PlantDoc

The four checkpoints were evaluated on 2026-11-14 without any PlantDoc training on the
verified 376-image maize manifest (350 train + 26 test; detail in `PLANTDOC_ZERO_SHOT.md`). On the official
26-image test, ResNet-18 standard scores 30.8% / 0.348 macro-F1 and DeiT-Tiny standard
23.1% / 0.255. On the larger 350-image probe, ResNet-18 standard scores 31.7% / 0.337 and
DeiT-Tiny standard 27.7% / 0.304. Three-class uniform chance is 33.3%; prior-matched random
is 38.5–39.0%; majority-class baselines are 46.2% / 0.211 (26 images) and 51.4% / 0.226
(350). With the four-class output, the models are **at or below chance on accuracy** while
beating the majority on macro-F1, because they spread predictions across classes. Wilson 95% CIs for ResNet-18 accuracy are [16.5, 50.0] on the 26-image test and
[27.1, 36.8] on the 350-image probe; the 26-image interval overlaps the majority baseline,
so the larger probe carries the stronger claim.

- The in-domain winner is not the external winner: DeiT-Tiny falls from 98.85% to 23–28%,
  ResNet-18 from 96.43% to 31–32%. External McNemar p = 0.15 on the 350 probe and 0.73 on
  the 26-image test, so the ranking reversal is descriptive, not statistically established.
- The error structure is a domain bias, not random noise. On the 350 images, ResNet-18
  predicts Gray leaf spot 193 times for 64 true cases and sends 57 diseased leaves to
  Healthy; Common-rust recall is 0.18 and NLB recall 0.30.
- The C-PD reconstruction (576 crops) does not close the gap: best 26-image 34.6%, probe
  34.3% at parent level; no raw-vs-crop difference is significant. See
  `PLANTDOC_CPD_EVAL.md`.
- **The four-class Healthy output is a confound.** PlantDoc has no Healthy class; removing
  that output raises accuracy to 38.5–42.3% (26) and 38.6–40.9% (350); C-PD parent-level
  reaches 43.1–48.0%, still below the 51.4% majority. A three-class linear probe on frozen
  ResNet features gives raw 38.0 / C-PD parent 45.7 — not better than the forced 4-class
  result. The disease probabilities are already useful; the residual is domain/label/class
  bias. See `PLANTDOC_HEALTHY_DIAGNOSTIC.md`.
- This is **not** comparable to Xiang et al. (2026): their 32.05% is a 21-class leaf-crop
  benchmark (uniform chance 4.76%), while this is a 3-class raw-image benchmark (uniform
  chance 33.3%; prior-matched random 38.5–39.0%). The models are at or below chance on
  accuracy. The numerical similarity is coincidental, not corroboration.
- Caveats: 26-image official test, three cross-split duplicate conflicts, an assumed
  "Corn leaf blight" → NLB mapping, internet-sourced labels, raw images (not the 9,216-crop
  C-PD), no adaptation. The public classification release has 2,578 images (2,342/236),
  13 species and 28 class dirs, versus the paper's 2,598/2,360/238/27; 20 images are missing.
  `results/figures/plantdoc_errors.png` shows high-confidence failures that mix background
  and lesion-scale shortcuts with likely PlantDoc label noise.

## 5. Data-quality checks

- Published split leak: 216 physical maize leaves shared between color_train and
  color_test, because `leaf-map.json` has no `Corn_(maize)` entries. Rebuild fixes it;
  zero leaf overlap was asserted in the run.
- Exact duplicates across splits: 0 groups.
- Perceptual (64-bit aHash, Hamming ≤ 4) cross-split candidates: 292 pairs, 183 of
  which involve test images (86 unique test images). All 86 are classified correctly by
  every model. Removing all 86 from the test set changes accuracy by ≤ 0.5 pp and
  macro-F1 by ≤ 0.002, so they do not drive the results. They are candidates, not confirmed duplicates.
- Test set: 784 images from 622 leaves (max 4 images/leaf). Clustering is mild; McNemar
  p-values are slightly optimistic because images from one leaf are not independent.

## 6. Caveats to state in the report

1. One seed and one split. The CIs above are test-sampling intervals; they do not capture
   training variance. Three seeds for the standard pair would firm up the architecture claim.
2. The external test is PlantDoc, not African field data. The zero-shot drop is large
   (Section 4), but the official maize test is 26 images, three cross-split duplicates have
   conflicting labels, and "Corn leaf blight" is assumed to mean NLB. Do not present it as
   field validation.
3. "Augmented" means mild ColorJitter (brightness/contrast/saturation/hue) only.
   Resize, random crop, and horizontal flip are in **both** conditions. Do not describe
   this as realistic field augmentation.
4. The test set is the rebuilt leaf-grouped split, **not** PlantVillage's published test
   split. The notebook/CSV still use the column name `official_test`; rename it before
   writing the report, or the description will be wrong.
5. Maize `leaf_id`s are derived from filenames because `leaf-map.json` has no
   `Corn_(maize)` entries. The grouping is therefore approximate: it catches `_copy`
   variants and the 216 published-split overlaps, but cannot guarantee that every physical
   leaf is grouped. Say "filename-derived leaf grouping" rather than "official leaf IDs".
6. DeiT's best epoch was 5/5 (still improving); ResNet's was 3/5. The comparison is under
   a 5-epoch budget with early stopping, not at convergence.
7. Latency numbers are batch-32 throughput with AMP on a T4, not single-image or edge
   latency. Do not present them as deployment measurements.

## 7. Suggested next experiments

1. **Target-domain adaptation.** Fine-tune or linear-probe on a PlantDoc training portion
   and evaluate on the untouched PlantDoc test portion. Compare zero-shot, adapted, and
   PlantVillage-only models. With 350 images, use a small held-out split or 5-fold CV and
   expect wide confidence intervals; do not tune on the test portion.
2. **Corruption robustness.** Evaluate the 784 PlantVillage test images under brightness,
   contrast, blur, Gaussian noise, and JPEG compression at two or three severities. This
   separates photometric sensitivity from background/domain shift.
3. **Three seeds** for the standard pair, time permitting, to put error bars on the
   in-domain architecture gap.

## 8. Files

- `test_manifest.csv` — 784 in-domain test rows with image path, leaf ID, label, and
  per-model prediction/confidence/correctness.
- `PLANTDOC_ZERO_SHOT.md` — external protocol, tables, confusion matrices and caveats.
- `plantdoc_zero_shot_predictions.csv` / `plantdoc_zero_shot_summary.csv` — per-image and
  aggregate external results.
- `figures/deit_standard_errors.png` — all 9 DeiT-standard in-domain errors.
- `figures/resnet18_standard_only_errors.png` — six in-domain errors ResNet makes and DeiT fixes.
- `../../maize_cv_results.zip` — source checkpoint/metrics archive for the in-domain run.
- `../data/plantdoc_maize_manifest.tsv` — verified 376-image PlantDoc maize manifest.
