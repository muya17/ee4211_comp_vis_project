# Maize leaf disease recognition

An EE4211 computer vision project comparing a convolutional neural network (ResNet-18) and a vision transformer (DeiT-Tiny) for classifying maize leaf images. The four classes are healthy, common rust, gray leaf spot, and northern leaf blight.

The longer-term question is how well models trained on controlled images generalize to more varied images. A zero-shot PlantDoc external test is now included; it does not establish field or African-farm performance and is not a diagnostic tool.

## Project status

The baseline compares both models under standard training and a mild color-jitter augmentation. On the rebuilt, filename-grouped PlantVillage test split, standard DeiT-Tiny achieved 98.85% accuracy and 0.9830 macro-F1. See [the results memo](results/RESULTS.md) for all runs, error analysis, and important limitations.

A zero-shot PlantDoc maize test is reported in [results/PLANTDOC_ZERO_SHOT.md](results/PLANTDOC_ZERO_SHOT.md). The same checkpoints fall to 30.8% (ResNet-18) and 23.1% (DeiT-Tiny) on the official 26-image test, at or below chance on 3-class raw images (uniform chance 33.3%), despite 96–99% in-domain. The public release is raw images, not the 9,216-crop Cropped-PlantDoc; cropping does not significantly change accuracy. Removing the Healthy output raises accuracy by 8–19 points; the best task-aligned result is 48.0%, below the 51.4% majority. See [the Healthy-output diagnostic](reports/PLANTDOC_HEALTHY_DIAGNOSTIC.md). This is a more-varied-image benchmark, not African field validation.

The current four-page CVPR-style draft is [paper/Muya_58494409_CVPR_draft.pdf](paper/Muya_58494409_CVPR_draft.pdf). A trained three-class model and a field-disjoint Cameroon baseline remain. See [the project brief](maize_cv_project_brief.md) for the plan. The exploratory research extension (dataset audits, candidate directions, prior studies) is tracked separately in [RESEARCH_PLANNING.md](RESEARCH_PLANNING.md) and [REPRODUCTION_STATUS.md](REPRODUCTION_STATUS.md); it does not replace the course deliverables.

## Run the notebook

1. Open [maize_disease_cnn_vit.ipynb](maize_disease_cnn_vit.ipynb) in Google Colab.
2. Select a GPU runtime, such as a T4, and run the cells in order. Internet access is needed for the dataset, pretrained weights, and dependency installation.
3. Review the data audit before training. The notebook rebuilds the split when it detects overlap between the published splits; leaf groups are derived from filenames and are approximate.
4. Set `RUN_AUGMENTATION_ABLATION` to `False` to run only the standard model pair. Set `SAVE_TO_DRIVE` to `True` to persist outputs to Google Drive.

The notebook trains each model for up to five epochs by default and selects the best checkpoint using validation macro-F1. Training requires a CUDA GPU.

## Repository contents

- [Project brief](maize_cv_project_brief.md): background, proposed experiments, and next steps.
- [Reproduction status](REPRODUCTION_STATUS.md): collected study resources, data integrity findings, and remaining blockers.
- [Research planning](RESEARCH_PLANNING.md) and [shortlist](RESEARCH_SHORTLIST.md): exploratory research extension; no direction selected.
- [Dataset audit](DATA_AND_GENERATIVE_AUDIT.md) and [prior-model comparison](PRIOR_MODELS_COMPARISON.md): data and prior-work evidence for the extension.
- [Notebook](maize_disease_cnn_vit.ipynb): data audit, training, and evaluation.
- [Results](results/): in-domain summary, PlantDoc zero-shot external evaluation, figures, predictions, and run metadata.
- [Paper draft](paper/Muya_58494409_CVPR_draft.pdf): four-page CVPR-style draft with source in [paper/](paper/).
- [Previous project idea](prev_project_idea.md): earlier project notes.

Datasets and trained checkpoint files (`*.pt`) are excluded from Git. The local results archive may contain checkpoints, but a clone of this repository will not include them.
