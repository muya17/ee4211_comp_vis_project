# Maize Leaf Disease Recognition: Project Brief

> **Research extension, 2026-11-13:** The course baseline below remains intact. For the broader agriculture and transfer-learning research agenda, dataset and model taxonomy, prior work, and submission planning, see [RESEARCH_PLANNING.md](./RESEARCH_PLANNING.md). The extension is exploratory and does not replace the course requirements.

## 1. Executive summary

This project will investigate whether a computer-vision model trained on existing, labelled maize leaf images can recognize disease symptoms in less controlled images. The application is motivated by smallholder maize farming in Africa, where timely crop-health information can be valuable, but the project itself is a **computer vision study only**.

There will be **no robot, stereo camera, FPGA, sensor system, fertilizer dosing, or requirement to collect a new dataset**. The implementation will use existing public image datasets in a Colab or Jupyter notebook. A pretrained CNN and a pretrained Vision Transformer (ViT) will be fine-tuned and compared under the same data splits and evaluation protocol. If compatible field-like images and labels are available, they will be used for a cross-dataset robustness test and, optionally, a small fine-tuning experiment. A CNN–ViT combination, such as knowledge distillation in either direction (CNN teacher to ViT student, or ViT teacher to CNN student), is a stretch goal if time and compute permit.

**Working title:** *Beyond Clean Backgrounds: Robust Maize Leaf Disease Recognition for African Smallholder Farming*

**Core question:** How well does a model trained on controlled maize leaf images generalize to existing, more varied images, and can realistic augmentation or fine-tuning reduce the performance gap?

**Important framing:** African agriculture motivates the application; it does not establish that a model trained on non-African or controlled images is validated for African farms. The project must report the actual dataset sources and limits honestly.

### Current implementation status

- A Colab notebook is available at [maize_disease_cnn_vit.ipynb](./maize_disease_cnn_vit.ipynb). It audits PlantVillage labels/data, rebuilds a leaf-grouped split because the published split leaks 216 maize leaves, screens duplicates, fine-tunes pretrained ResNet-18 and DeiT-Tiny, and saves checkpoints, metrics, and per-run JSON.
- The notebook was run end-to-end on a Colab T4 on 2026-10-26 (torch 2.11.0+cu130, timm 1.0.30, seed 4211). The baseline is complete: 2,453 train / 615 validation / 784 test images, four runs (two models × standard/color-jitter). The best in-domain result is DeiT-Tiny standard at 98.85% accuracy and 0.9830 macro-F1. Full tables, confidence intervals, error analysis, and caveats are in [results/RESULTS.md](./results/RESULTS.md).
- A zero-shot external test is now complete: the same checkpoints score 30.8% (ResNet-18) and 23.1% (DeiT-Tiny) on the official 26-image PlantDoc maize test, and 31.7% / 27.7% on the 350-image PlantDoc probe, against 96–99% in-domain. Full protocol, tables and caveats are in [results/PLANTDOC_ZERO_SHOT.md](./results/PLANTDOC_ZERO_SHOT.md). This establishes a large domain gap but is not field validation.
- Next: (1) target-domain adaptation on PlantDoc with an untouched held-out portion; (2) corruption robustness on the 784 in-domain test images; (3) multi-seed repeats; (4) complete the four-page course report. The broader research extension is tracked separately in [RESEARCH_PLANNING.md](./RESEARCH_PLANNING.md).

---

## 2. Course fit and deliverables

The EE4211 introduction slides specify:

- A course project applying computer vision, with a topic of the student's choice.
- Source code as a Colab or Jupyter Notebook (`.ipynb`).
- A report limited to **four pages, including figures and tables**, in CVPR style; references may use additional pages.
- Student name and ID in the report.
- Groups of one to three; non-single groups should list member contributions.

The project fits these requirements through image classification, image augmentation, pretrained CNNs and transformers, error analysis, and an evaluation of domain shift. A notebook, trained model/results, and concise report are the planned outputs. Hardware deployment is explicitly outside scope.

---

## 3. Motivation and application context

Maize is an important food and livelihood crop in many African countries. Leaf diseases such as common rust, gray leaf spot, and northern leaf blight are visually recognizable targets that appear in public maize-image datasets. An offline-capable image classifier is a plausible long-term aid for crop monitoring where access to specialist diagnosis may be limited.

The project's practical question is not whether a model can achieve a high score on tidy images. It is whether recognition remains useful when images differ in background, lighting, viewpoint, camera, and symptom severity. This is relevant to the intended setting, while remaining measurable with existing data.

The model will be presented as an **experimental image classifier**, not as a validated agricultural diagnostic service. A photo-only model cannot establish disease prevalence, recommend treatment, or guarantee a diagnosis.

---

## 4. Literature review

### 4.1 Plant disease classification with controlled images

Hughes and Salathé introduced PlantVillage as an open image repository intended to support mobile plant-disease diagnosis. Mohanty, Hughes, and Salathé subsequently trained a deep convolutional network on 54,306 images across 14 crop species and 26 classes, reporting 99.35% accuracy on a held-out test set. This is an influential demonstration that leaf-image classification can work well under the dataset's collection conditions.

However, the PlantVillage images were collected under controlled conditions. High in-dataset accuracy therefore establishes a useful baseline, not reliable performance on arbitrary phone photographs or African farm imagery. A model may learn background, acquisition, or dataset-specific cues alongside disease symptoms.

### 4.2 More varied images and domain shift

Singh et al. introduced PlantDoc to address the shortage of non-laboratory plant-disease imagery. The dataset contains 2,598 images across 13 plant species and up to 17 disease classes. The authors describe images gathered from the internet and report that using PlantDoc data improved classification accuracy by up to 31% in their experiments.

PlantDoc is useful as a more varied-image benchmark and has maize examples, including a gray-leaf-spot class. It is **not** a verified African field dataset: its images were collected from online sources, and the collection location and conditions are not a guarantee of African provenance. Its small size and potentially uneven classes also require checking before use.

Together, these works motivate a small, testable study of domain shift: compare performance within the clean source dataset against performance on a separate field-like source, and test whether augmentation or fine-tuning helps. Such a comparison is only credible after class labels, sample counts, duplicates, and image provenance have been checked.

### 4.3 Relevance and research gap

The sources reviewed here support plant-disease classification as a computer-vision task and identify non-laboratory data as a key challenge. They do **not** establish that the public datasets below represent African maize farms. In this project, the gap is therefore operationalized as:

1. Evaluate a consistent maize classifier on an in-domain test split and a separate, more varied image source.
2. Measure which classes and conditions account for errors.
3. Test a small number of robust training interventions without claiming that synthetic augmentation substitutes for geographically representative data.

An explicit result may be that available public field-like data are too small, noisy, or mismatched to support a meaningful cross-dataset claim. That is a valid limitation to report, not something to conceal.

---

## 5. Candidate existing datasets

| Dataset | Potential role | What is known | Limitations / checks before committing |
|---|---|---|---|
| [PlantVillage (Hugging Face)](https://huggingface.co/datasets/mohanty/PlantVillage) | Main training dataset and reproducible in-domain baseline | The published dataset has 54,306 images across 14 crops and 26 classes. Its maize classes include healthy, common rust, gray leaf spot, and northern leaf blight. The Hub version documents train/test splits and a `leaf_id` feature. | Images are controlled-background rather than representative field photographs. Use the leaf-aware split; never put images of the same physical leaf in both train and test. Check dataset configuration and class counts after loading. |
| [PlantDoc classification dataset](https://github.com/pratikkayal/PlantDoc-Dataset) and [paper](https://doi.org/10.1145/3371158.3371196) | External, more varied-image evaluation; possible optional fine-tuning source | The paper reports 2,598 images across 13 plant species and up to 17 classes, collected from online images. The repository is marked CC BY 4.0 and contains maize categories including gray leaf spot. | Not Africa-specific and not necessarily all images were taken in farms. Verify the actual labels, image counts, class balance, image quality, usage terms, and whether any near-duplicates overlap PlantVillage. Only compare shared labels. |
| [Corn or Maize Leaf Disease Dataset (Kaggle search)](https://www.kaggle.com/search?q=corn%20or%20maize%20leaf%20disease%20dataset) | Possible convenient mirror or supplementary source | Several public Kaggle collections use this name and may expose the common maize disease labels. | A dataset name is not provenance. Inspect the exact owner, source attribution, license, class counts, duplicates, and whether it simply repackages PlantVillage before using it. Do not count a mirror as an independent field test set. |
| Maize streak virus (MSV) image data | Possible extension only if a suitable existing labelled image set is found | MSV is a potentially relevant African-specific disease direction. | This initial review did not verify a suitable, openly accessible, labelled MSV dataset with enough images and clear reuse terms. Do not promise MSV classification until such a dataset is located and inspected. |

### Dataset choice recommendation

Start with **PlantVillage** for a reliable and manageable baseline. Then inspect PlantDoc. If there are enough cleanly labelled PlantDoc examples for at least two or more of the same maize classes, and its terms permit the intended use, use its compatible subset as a **separate external test set**. If not, keep the project to PlantVillage and frame robustness augmentation as a controlled experiment; do not invent a field-validation claim.

The Mendeley link listed in the old blueprint, `tywbtsjrjv`, is the identifier associated with the original PlantVillage image repository. It should not be described as a separately verified “African field” maize dataset. Confirm attribution and reuse requirements from the original dataset and paper before redistribution.

---

## 6. Proposed computer-vision method

### Main task

Classify an image into a shared subset of maize disease classes. The likely target classes are:

- Healthy
- Common rust
- Gray leaf spot
- Northern leaf blight

Finalize the classes only after inspecting actual class support and label compatibility in each chosen dataset. If an external dataset lacks sufficient examples for one class, either remove that class from **all** compared experiments or do not make a cross-dataset comparison.

### Experiments

1. **Data audit:** list labels and counts; inspect examples; verify image readability; check class imbalance; identify exact and perceptual duplicates across sources.
2. **CNN model:** fine-tune a compact pretrained CNN, such as MobileNetV3 or ResNet-18.
3. **ViT model:** fine-tune a pretrained, appropriately sized Vision Transformer, such as DeiT-Tiny or ViT-Tiny, subject to the available Colab compute and implementation. Do not train a ViT from scratch on these datasets.
4. **Controlled architecture comparison:** use the same data splits, class mapping, input resolution where practical, augmentation policy, and evaluation metrics for both models. Record relevant differences in parameter count and inference time only when measured consistently. Compare macro-F1 and per-class results rather than declaring a winner from accuracy alone.
5. **In-domain test:** evaluate both models on the same held-out PlantVillage split, keeping the leaf grouping intact.
6. **External test (conditional):** evaluate both unchanged PlantVillage-trained models on the compatible PlantDoc subset. This is a cross-dataset test, not a test of African deployment.
7. **Robustness intervention:** compare ordinary training with realistic training-only augmentations such as moderate brightness/contrast changes, small rotations, crops, and flips. Avoid transformations that erase or distort diagnostic patterns.
8. **Optional fine-tuning:** if PlantDoc has enough appropriate labelled images, fine-tune on its training portion and evaluate on a separate PlantDoc test portion. Keep the test set untouched throughout model selection.
9. **Stretch goal — can CNN teach ViT, and vice versa?** Investigate knowledge distillation in two separate experiments: a fine-tuned CNN teacher supplies soft class predictions to train a ViT student, and a fine-tuned ViT teacher supplies soft class predictions to train a CNN student. Keep each teacher fixed while training its student using both labelled training images and the teacher's soft predictions. Compare each student against its ordinary fine-tuned counterpart and its teacher under the same splits and evaluation protocol. The question is whether either direction improves macro-F1 or robustness; improvement is not assumed. This is an idea to revisit after the standalone comparison, not a required deliverable.
10. **Error analysis:** show confusion matrices and representative correct/incorrect cases. Explain likely visual ambiguity, occlusion, background, lighting, and label noise.

The core task is **image classification**, not object detection. In this context, “CNN teaches ViT” or “ViT teaches CNN” means classification knowledge distillation: the student learns disease-class probabilities from the teacher. These two directional experiments are distinct from jointly training both models through mutual learning, which could be considered later if time permits. Object detection would require bounding-box labels and a different evaluation task, so it is out of scope unless suitable existing annotations are found and the project is deliberately re-scoped.

### Exploratory notes: video, spatial/temporal patterns, and LBP

- **Possible video extension:** consider applying the image classifiers to consecutive frames of the same leaf or plant, then compare independent frame predictions with simple temporal aggregation of class probabilities. Explore whether multiple views reduce prediction flicker or help with blur, occlusion, and changing lighting before considering a learned temporal model.
- **Spatial and temporal patterns:** investigate spatial cues such as lesion texture, shape, and arrangement within a frame, alongside consistency across consecutive frames. A short video mainly captures viewpoint, motion, and visibility changes; studying disease progression would require observations of the same plant over longer periods.
- **Data and evaluation gate:** no suitable labelled video dataset has been selected yet. Video remains optional, not a new data-collection requirement. Preserve frame order and split by source video and plant where identifiers exist, never randomly by frame, to avoid adjacent-frame leakage. Compare frame-only and temporally aggregated predictions using clip-level macro-F1, prediction consistency, and processing time on the same held-out clips.
- **Summer idea to revisit: Local Binary Patterns (LBP) as a cheap prefilter.** Previously considered using LBP texture features as a lightweight screening step before CNN/ViT inference. Keep this as a hypothesis: define what the filter selects or rejects, and measure its overhead, net compute savings, and missed diseased examples against running the classifier without a filter. Do not assume LBP is disease-specific or that filtering improves performance.

### Evaluation

Report:

- Macro-F1 as the main aggregate metric, plus per-class precision/recall and accuracy.
- Confusion matrix and per-class sample counts.
- In-domain versus external results, if the external comparison passes the data audit.
- CNN versus ViT results under the matched comparison protocol.
- Baseline versus augmentation, and optionally before/after fine-tuning or distillation.
- Model size and inference time only if measured on a clearly named device/runtime.

Do not report only accuracy: class imbalance can hide poor performance on underrepresented diseases. Fix random seeds where feasible. Make all splits before augmentation and never augment validation/test images.

---

## 7. Optional Roboflow learning component

Roboflow is an **optional skills extension**, not a required dependency or a substitute for the notebook deliverable. It can be useful practice with dataset ingestion, class inspection, preprocessing/augmentation, model training workflows, and exporting an inference-ready model.

Possible bounded use:

1. Import a copy of a suitable **already-labelled** public dataset or a subset of PlantDoc; do not collect a new dataset for this project.
2. Inspect class names and class counts, then apply a small, documented set of augmentations.
3. If the available public labels support object detection, optionally compare a small detector; otherwise stay with image classification rather than creating bounding boxes.
4. Export a version and run inference on held-out images in the required Colab/Jupyter notebook.
5. Document the dataset version, settings, export format, and any limits of the free/current Roboflow plan.

Keep a canonical local/Colab evaluation split outside the Roboflow training pipeline where possible. Do not let the test images leak into training or augmentation. Review the source dataset's license and Roboflow's current terms before uploading images; a public platform listing does not automatically grant permission to reuse every image. The core results should remain reproducible without Roboflow.

---

## 8. What remains a problem / risks

1. **African representation:** the two best-established candidate datasets above do not constitute documented African field validation. This is the largest limitation.
2. **Domain shift:** backgrounds, sunlight, camera quality, crop stage, disease severity, and image framing can differ from training data.
3. **Class mismatch:** disease taxonomies and labels may not align perfectly. Map only well-supported shared classes.
4. **Dataset leakage:** duplicate or near-duplicate images may inflate cross-source results; detect and remove overlaps before evaluation.
5. **Label quality:** internet-sourced images may be mislabeled, show multiple conditions, or have uncertain diagnosis.
6. **Class imbalance and small field-like subsets:** macro-F1 and per-class counts are essential; avoid interpreting a tiny test set as definitive.
7. **Disease ambiguity:** different diseases, nutrient stress, and environmental damage can look similar in a single image.
8. **License and attribution:** check the license for the actual image source and dataset version. A repository-level license might not resolve the copyright status of every scraped image.
9. **MSV data availability:** no verified, sufficiently labelled public MSV dataset has been selected so far.
10. **Scope creep:** stereo depth, robot navigation, fertilizer recommendations, FPGA optimization, mobile apps, and crop-yield claims are out of scope.

---

## 9. Feasibility plan

1. **Dataset feasibility gate:** download or load PlantVillage and inspect PlantDoc metadata/images; verify class mapping, counts, terms, duplicates, and whether an external evaluation is viable.
2. **Freeze the question and labels:** write down the final shared class list and split policy before training.
3. **Build notebook pipeline:** reproducible loading, visualization, split, training, metrics, and saved outputs.
4. **Run the baseline and one compact model (done 2026-10-26).**
5. **Run the augmentation comparison (done; null result);** add the external test and optional fine-tuning only if the data audit passes.
6. **Make a concise report:** four-page CVPR-style body with motivation, related work, data/method, results, limitations, and a few legible figures/tables; cited references on additional pages as allowed.
7. **Optional Roboflow exercise:** use only if it fits after the core experiments and does not compromise data governance or deadlines.

### Minimum viable project

- PlantVillage maize subset.
- Correct leaf-aware held-out split.
- One image classifier and macro-F1/confusion matrix.
- One measured augmentation ablation.
- Honest limitations and a working notebook.

### Stretch goals

- Cross-dataset testing on compatible PlantDoc images.
- Fine-tuning on the PlantDoc training subset.
- Optional Roboflow import/export workflow.
- A cautious MSV dataset search, without making it a dependency.
- CNN-to-ViT and ViT-to-CNN knowledge-distillation experiments.
- Video extension using consecutive frames to explore spatial cues and temporal consistency, subject to suitable data.
- Revisit the summer LBP-prefilter idea and test whether it saves compute without unacceptable disease misses.

---

## 10. Baseline results (completed 2026-10-26)

The baseline is complete: pretrained ResNet-18 and DeiT-Tiny were fine-tuned on the PlantVillage maize subset and evaluated on a held-out, leaf-grouped test split. The published PlantVillage split shares 216 physical maize leaves between train and test, so the notebook rebuilt a 64/16/20 split by leaf: 2,453 train / 615 validation / 784 test images. Full tables, confidence intervals, per-class metrics, error figures, and the row-level test manifest are in [results/RESULTS.md](./results/RESULTS.md) and [results/test_manifest.csv](./results/test_manifest.csv).

| Model | Condition | Accuracy | Macro-F1 | GLS F1 | NLB F1 | Test errors |
|---|---|---:|---:|---:|---:|---:|
| ResNet-18 | standard | 96.43% | 0.9505 | 0.873 | 0.931 | 28 |
| DeiT-Tiny | standard | **98.85%** | **0.9830** | 0.953 | 0.979 | 9 |
| ResNet-18 | + color jitter | 97.19% | 0.9600 | 0.893 | 0.949 | 22 |
| DeiT-Tiny | + color jitter | 98.09% | 0.9724 | 0.927 | 0.965 | 15 |

Findings:

- **Architecture comparison:** DeiT-Tiny standard is best, +2.4 pp accuracy and +3.3 pp macro-F1 over ResNet-18 standard. Paired McNemar p = 0.0002; paired bootstrap 95% CI for the macro-F1 gap is [+1.7, +4.9] pp. This is a real difference on this split.
- **Augmentation ablation:** no detectable effect. ResNet-18 +0.94 pp macro-F1 (p = 0.18), DeiT-Tiny −1.06 pp (p = 0.15). Under jitter the architecture gap falls to +1.25 pp and is not significant (p = 0.23). Report this as a null result, not as evidence for or against augmentation.
- **Error structure:** Healthy and Common rust are essentially solved (F1 0.998–1.000). All remaining error is Gray leaf spot (GLS) ↔ Northern leaf blight (NLB). On the 308 GLS/NLB test images, accuracy is 91.2% (ResNet-18), 97.1% (DeiT-Tiny), 93.2% (ResNet-18 + jitter), 95.1% (DeiT-Tiny + jitter).
- **Label quality:** qualitative inspection of DeiT-Tiny's nine errors shows several GLS-labelled images with long, cigar-shaped tan lesions that look more like NLB, and some with rust pustules as well. This suggests label ambiguity or mixed symptoms in PlantVillage, not only model error. Treat the ~99% in-domain ceiling cautiously.
- **Data audit:** zero exact duplicate groups across splits; 292 perceptual-hash candidate pairs across splits (183 involving test images, 86 unique test images), all 86 test images classified correctly, and removing them changes macro-F1 by less than 0.002. They do not drive the results.

Caveats: one seed and one split (the confidence intervals are test-sampling only); the result is in-domain PlantVillage, not field data; the "augmented" condition adds only mild color jitter (crop and flip are in both conditions); the test split is the rebuilt leaf-grouped split, not PlantVillage's published test split; maize leaf IDs come from filenames because `leaf-map.json` omits `Corn_(maize)`, so grouping is approximate; the models were trained for five epochs (DeiT-Tiny's best epoch was the last one), so this is a fixed-budget comparison rather than a converged one; latency was measured at batch 32 on a T4, not on an edge device.

### What "baseline" means here, and the next stage

The baseline already uses transfer learning: both models start from ImageNet-pretrained weights and are fine-tuned on PlantVillage. What has **not** been tested is transfer to a different domain. The next stage is therefore cross-domain transfer:

1. **Robustness evaluation (highest value per unit compute).** Reload the saved checkpoints and evaluate the same 784 test images under brightness, contrast, blur, Gaussian noise, and JPEG compression at two or three severities. Report macro-F1 versus severity for all four runs. This tests whether the jitter-trained models are more robust even though clean accuracy is unchanged, and provides a controlled "beyond clean backgrounds" result without new labels.
2. **PlantDoc zero-shot external test (completed 2026-11-14).** Only three corn classes map to this label space: Gray leaf spot, leaf blight, and rust. The verified manifest has 350 train and 26 test images (4 GLS / 12 blight / 10 rust); the official test is tiny, so the 350-image probe is reported as a larger but non-standard sensitivity check. Headline result: ResNet-18 standard 30.8% / 0.348 macro-F1 on the official 26, and 31.7% / 0.337 on the 350 probe; DeiT-Tiny standard 23.1% / 0.255 and 27.7% / 0.304. The in-domain winner is not the external winner, and with the four-class output the models are at or below chance on 3-class raw PlantDoc (uniform chance 33.3%; prior-matched random 38.5–39.0%). The four-class Healthy output is a confound: removing it raises accuracy to 38.5–42.3% (26) and 38.6–40.9% (350), and C-PD parent-level reaches 43.1–48.0%, still below the 51.4% majority. A trained three-class model is the next test. See [results/PLANTDOC_ZERO_SHOT.md](./results/PLANTDOC_ZERO_SHOT.md). The public classification release is raw images, not the 9,216-crop C-PD; Xiang et al. evaluate leaf crops, so our 31.7% is not comparable to their 32.05%. Do not present this as African field validation; the "Corn leaf blight" → NLB mapping is assumed and three cross-split duplicate images have conflicting labels.
3. **Target-domain fine-tuning (optional).** Fine-tune on a PlantDoc training portion and evaluate on a held-out PlantDoc portion, keeping the test portion untouched. Compare zero-shot, fine-tuned, and PlantVillage-only models. This is the direct test of whether fine-tuning reduces the domain gap; only attempt it if the class counts and license check pass.
4. **Multi-seed repeats.** Run the standard pair with at least three seeds and report mean ± standard deviation for accuracy and macro-F1. This is the cleanest way to firm up the architecture claim.
5. **Stretch goals** remain distillation in both directions, video aggregation, and the LBP prefilter, but none should displace the robustness/external test.

---

## 11. Starter literature and dataset references

1. Hughes, D. P., and Salathé, M. (2015). “An open access repository of images on plant health to enable the development of mobile disease diagnostics.” arXiv:1511.08060. [Paper](https://arxiv.org/abs/1511.08060) · [PlantVillage dataset](https://huggingface.co/datasets/mohanty/PlantVillage).
2. Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). “Using Deep Learning for Image-Based Plant Disease Detection.” *Frontiers in Plant Science*, 7, 1419. [https://doi.org/10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419).
3. Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., and Batra, N. (2020). “PlantDoc: A Dataset for Visual Plant Disease Detection.” *Proceedings of the 7th ACM IKDD CoDS and 25th COMAD*, 249–253. [https://doi.org/10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196) · [Dataset repository](https://github.com/pratikkayal/PlantDoc-Dataset).
4. Course requirements: *EE4211-intro.pdf*, slides 59–60, in the coursework folder.
