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

## Next

- The 3-class fine-tune runs on HPC from `maize_3class_train_eval.ipynb`.
- When the agent pushes results: `git pull`, then read `3class_results.json` and
  `plantdoc_3class_results.json`.
- Decide whether a trained 3-class head beats the post-hoc 48.0%.
- Then start the field-disjoint Cameroon benchmark using `data/cameroon_field_manifest.tsv`.

## Files that matter

- `paper/Muya_58494409_CVPR_draft.pdf` — current four-page draft.
- `reports/PLANTDOC_CPD_EVAL.md`, `reports/PLANTDOC_HEALTHY_DIAGNOSTIC.md`,
  `reports/CAMEROON_AUDIT.md`, `reports/GENERATIVE_VISION_PRIOR_WORK.md`.
- `data/cameroon_field_manifest.tsv`, `data/cameroon_lesion_manifest.tsv`.
