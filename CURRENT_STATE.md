# Where we are

Date: 2026-12-01. Resume point for the next session.

## What we found so far

1. In-domain is easy: DeiT-Tiny 98.85% / 0.983, ResNet-18 96.43% / 0.950 on the leaf-grouped
   PlantVillage split. Healthy and rust are near-perfect; error is GLS↔NLB.
2. The published PlantVillage color split leaks 216 filename-derived leaf groups; we rebuilt a
   64/16/20 split by leaf.
3. On PlantDoc, the four-class model is at or below chance: 30.8% / 23.1% (26 test) and
   31.7% / 27.7% (350 probe), vs uniform chance 33.3% and prior-matched 38.5–39.0%.
4. The Healthy output is a large confound (PlantDoc has no Healthy class). Removing it raises
   accuracy 7.7–19.2 points: raw probe 40.9% / 38.6%, C-PD parent 48.0% / 43.1%, still below
   the 51.4% majority.
5. Cropping to the annotated leaf does not fix it: C-PD 34.6% / 26.9% (26) and 34.9% / 25.7%
   (parent). No significant raw-vs-crop difference; tight crops are not easier.
6. A three-class linear probe on frozen ResNet features reaches 45.7% at C-PD parent, below the
   post-hoc 48.0%. The disease head has signal; the residual is class bias (over-predicts GLS,
   under-predicts rust) and label noise.
7. Datasets are mismatched/imperfect:
   - PlantDoc release has 2,578 images (not 2,598), 28 dirs, raw photos (not the 9,216-crop
     C-PD), 3 byte-identical train/test pairs with conflicting labels; "Corn leaf blight"→NLB
     is assumed. Xiang's 32.05% is 21-class leaf crops, not comparable to our 3-class raw.
   - Cameroon: 1,308 images; 844 usable healthy/FAW across six fields; 99 unusable files;
     M2 only C3, M3 only C6; C7 and C9 label conflicts; Directory 2 soft cutout, Directory 3
     not a leaf mask, Directory 7 coarse highlight (not lesion GT); Directory 1 is full-res,
     not 400×400.
8. Vision Banana is not usable (no public weights, no agriculture, high compute). Agriculture's
   generative work is generation-as-data; generation-as-perception on plants is open.

## What it means

We have not found a new method or a win. We found that the standard way of measuring this
problem is broken in several ways, and correcting the measurement recovers most of the
apparent failure but not all. The remaining failure is class bias, label noise and real
appearance shift. The original field question is still unanswered because Cameroon has not
been benchmarked.

## Parked — come back to these

1. Field-disjoint Cameroon benchmark (healthy vs FAW, leave-one-field-out, six fields).
2. Data-integrity audit as a supporting contribution.
3. Selective prediction / risk–coverage on field shift.
4. Method arm: VLM distillation, background/scale-invariant training, or generative real2sim.

## HPC 3-class run (done, 2026-12-01)

The HPC agent ran the notebook's training (A100, torch 2.5.1+cu124) and pushed
`results/3class_run_844420/`. Trained 3-class in-domain: ResNet-18 97.4% acc / 0.965 macro-F1,
DeiT-Tiny 96.3% / 0.952.

PlantDoc, 350-parent probe: ResNet-18 41.1% / 0.367, DeiT-Tiny 40.9% / 0.399. The post-hoc
"remove Healthy" from the 4-class model was 48.0% / 43.1%. **The trained 3-class head does not
beat the post-hoc correction**; it is a few points lower. The residual gap is class bias, label
noise and real appearance shift, not the Healthy output or the head.

## Cameroon zero-shot probe (2026-12-01)

Treating the PlantVillage 4-class checkpoints as a healthy-vs-damaged detector
(damaged = 1 - P(Healthy)) on Cameroon S/M1 gives six-field AUC 0.453 (ResNet) and 0.361
(DeiT) — at or below chance. The models call nearly everything "damaged" (healthy recall
~0.11-0.14). The leaf-close-up model does not transfer to whole-plant field photos, even for
a coarse healthy/damaged split. Script: `scripts/cameroon_zero_shot_probe.py`.

## Cameroon field-disjoint run (ready)

The S/M1 bundle is public at `muya-codes/cameroon-maize-field` (844 images, downscaled to
max 1024). `run_cameroon_field.py` downloads it and runs the six leave-one-field-out folds
for ResNet-18 and DeiT-Tiny (2 classes). Run on GPU: `python run_cameroon_field.py`.
Per-fold accuracy, macro-F1 and AUC are written to `results/cameroon_field_results.json`.

## Cameroon field-disjoint run (done, 2026-12-02)

Fine-tuned ResNet-18 and DeiT-Tiny on Cameroon S vs M1, leave-one-field-out, six fields.
Six-field mean AUC: ResNet-18 0.514, DeiT-Tiny 0.453. Excluding the conflicted C7/C9:
ResNet-18 0.496, DeiT-Tiny 0.454. Accuracy ~0.45-0.46, below the ~0.53 majority.
Per-field AUC (ResNet/DeiT): C2 0.40/0.49, C4 0.49/0.47, C5 0.46/0.41, C7 0.53/0.58,
C8 0.64/0.45, C9 0.57/0.32. Fine-tuning on five fields does not generalize to a new field;
the task is at chance, and the models default to "damaged" in several folds.
`results/cameroon_field_results.json`.

## OVB zero-shot probe (2026-12-02)

The 9B OVB referring-segmentation probe ran on five images. Against the Cameroon Directory 2
foreground masks (alpha), the OVB green mask reaches IoU 0.872 (healthy) and 0.975 (FAW),
precision 0.99. Zero-shot segmentation of field plants is strong. On PlantVillage the leaf
fills the frame (corner pixels are leaf-coloured), so the ~95% green area is consistent with
a correct mask, not over-segmentation. Outputs: `probe_outputs/`.

## Cameroon mask-gated crop (2026-12-03)

Three crop variants on the field-disjoint folds, using the D2 oracle foreground mask:

| crop | ResNet mean AUC | DeiT mean AUC | ResNet excl C7/C9 | DeiT excl C7/C9 |
|---|---|---|---|---|
| none (whole image) | 0.525 | 0.453 | 0.497 | 0.454 |
| rect (bbox crop) | 0.542 | 0.500 | 0.531 | 0.498 |
| masked (bbox + zero background) | **0.714** | **0.617** | **0.661** | **0.550** |

Masked-crop accuracy: ResNet 0.639 (0.614 excl C7/C9), DeiT 0.554 (0.522 excl C7/C9),
against a ~0.53 majority. Zeroing the background outside the leaf recovers a real
healthy-vs-FAW signal; the whole-image baseline was at chance. The rectangular crop alone
is a small gain. Results: `results/cameroon_field_{none,rect,masked}.json`.

## Seed check (2026-12-03)

Three seeds (4211, 17, 1964) on the field-disjoint folds, mean over seeds:

| crop | model | mean AUC | excl C7/C9 | mean acc |
|---|---|---|---|---|
| masked | ResNet | 0.712 ± 0.015 | 0.664 ± 0.002 | 0.610 |
| masked | DeiT | 0.624 ± 0.007 | 0.566 ± 0.012 | 0.527 |
| none | ResNet | 0.541 ± 0.040 | 0.503 ± 0.047 | 0.453 |
| none | DeiT | 0.477 ± 0.020 | 0.460 ± 0.009 | 0.418 |

The masked-crop gain is stable across seeds. C7/C9 are model-specific (ResNet C7 0.874,
C9 0.742; DeiT C9 0.884, C7 0.593) and do not drive the gain: excluding them still gives
0.664 vs 0.503. Single-seed caveat is resolved.

## DINOv2 / SigLIP2 probes (2026-12-03)

Frozen features + logistic regression on the six field-disjoint folds:

| probe | mean AUC | excl C7/C9 | mean acc |
|---|---|---|---|
| DINOv2 linear | **0.796** | 0.769 | 0.596 |
| SigLIP2 linear | 0.629 | 0.676 | 0.528 |
| SigLIP2 zero-shot text | 0.534 | 0.577 | - |

Context: fine-tuned CNN/ViT whole-image 0.53/0.47; masked crop (D2) 0.70/0.62.
DINOv2 frozen features recover the signal that fine-tuning loses. Results:
`results/foundation_{linear,zero_shot}.json`.

## DINOv2 variants and masked crop (2026-12-03)

| run | mean AUC | excl C7/C9 |
|---|---|---|
| base (whole image) | 0.796 | 0.769 |
| large (whole image) | 0.745 | 0.748 |
| registers (whole image) | 0.811 | 0.756 |
| base, D2-masked crop | 0.760 | 0.731 |

Masking does not add to DINOv2; it slightly hurts. The larger `dinov2-large` is worse than
base. `dinov2-with-registers-large` is marginally better on the mean but less even across
fields. The best representation is base/registers at ~0.80. Fine-tuning was the bottleneck;
the mask helps the weak fine-tuned models but not the strong frozen representation.

## FLUX / OVB generator features (2026-12-03)

| representation | mean AUC | excl C7/C9 | mean acc |
|---|---|---|---|
| FLUX VAE | 0.487 | 0.447 | 0.420 |
| FLUX transformer | 0.633 | 0.632 | 0.489 |
| OVB transformer | 0.562 | 0.581 | 0.536 |
| DINOv2 base | **0.796** | **0.769** | 0.596 |

The generator's own features carry some signal (FLUX transformer 0.63) but do not beat the
frozen DINOv2 representation (0.80). The VAE features are at chance. Perception tuning (OVB)
is worse than the base generator, so it does not help classification. DINOv2 remains the
representation to use.

## Next

- Parked directions (see above). The generative/vision-model arm is now active.
- First open-weights probe: run an open image generator zero-shot on a few leaf images and
  compare its segmentation to SAM 2 + DINOv2, before any LoRA tuning.
- The field-disjoint Cameroon benchmark stays as the next experiment once the generative probe
  is decided.

## Files that matter

- `paper/Muya_58494409_CVPR_draft.pdf` — current four-page draft.
- `reports/PLANTDOC_CPD_EVAL.md`, `reports/PLANTDOC_HEALTHY_DIAGNOSTIC.md`,
  `reports/CAMEROON_AUDIT.md`, `reports/GENERATIVE_VISION_PRIOR_WORK.md`.
- `data/cameroon_field_manifest.tsv`, `data/cameroon_lesion_manifest.tsv`.
