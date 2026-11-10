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

## 4. Data-quality checks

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

## 5. Caveats to state in the report

1. One seed and one split. The CIs above are test-sampling intervals; they do not capture
   training variance. Three seeds for the standard pair would firm up the architecture claim.
2. In-domain only. Nothing here tests the project's core "beyond clean backgrounds"
   question; a separate robustness/external experiment is still needed.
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

## 6. Suggested next experiments

1. **Corruption robustness (cheapest, highest value).** Reload the four saved checkpoints
   and evaluate the same 784 test images under brightness, contrast, blur, Gaussian noise,
   and JPEG compression at 2–3 severities. Report macro-F1 vs severity for all four runs.
   This directly tests the "beyond clean backgrounds" framing and asks whether the
   jitter-trained models are more robust even though clean accuracy is unchanged.
2. **PlantDoc zero-shot (optional, weak).** Only three corn classes map to this label space
   (GLS, leaf blight, rust); PlantDoc's official corn test set has just 26 images
   (4 GLS / 12 blight / 10 rust). All 350 corn images could be used for zero-shot evaluation
   if no PlantDoc training is done, but GLS has only 64 images. Treat as a small external
   probe, not a headline result.
3. **Three seeds** for the standard pair, time permitting, to put error bars on the
   architecture gap.

## 7. Files

- `test_manifest.csv` — 784 test rows with image path, leaf ID, label, and per-model
  prediction/confidence/correctness. This is the mapping needed to regenerate error
  figures or run the corruption benchmark outside the Colab session.
- `figures/deit_standard_errors.png` — all 9 DeiT-standard errors.
- `figures/resnet18_standard_only_errors.png` — six errors ResNet makes and DeiT fixes.
- Source archive: `../../maize_cv_results.zip` (checkpoints, JSON, CSVs).
