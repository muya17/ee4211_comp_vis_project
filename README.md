# Maize leaf disease recognition

An EE4211 computer vision project comparing a convolutional neural network (ResNet-18) and a vision transformer (DeiT-Tiny) for classifying maize leaf images. The four classes are healthy, common rust, gray leaf spot, and northern leaf blight.

The longer-term question is how well models trained on controlled images generalize to more varied images. The current experiments evaluate PlantVillage images only; they do not establish field or African-farm performance and are not a diagnostic tool.

## Project status

The baseline compares both models under standard training and a mild color-jitter augmentation. On the rebuilt, filename-grouped PlantVillage test split, standard DeiT-Tiny achieved 98.85% accuracy and 0.9830 macro-F1. See [the results memo](results/RESULTS.md) for all runs, error analysis, and important limitations.

Robustness testing on corrupted images, an external evaluation if suitable data are available, and the final course report remain to be completed. See [the project brief](maize_cv_project_brief.md) for the full plan.

## Run the notebook

1. Open [maize_disease_cnn_vit.ipynb](maize_disease_cnn_vit.ipynb) in Google Colab.
2. Select a GPU runtime, such as a T4, and run the cells in order. Internet access is needed for the dataset, pretrained weights, and dependency installation.
3. Review the data audit before training. The notebook rebuilds the split when it detects overlap between the published splits; leaf groups are derived from filenames and are approximate.
4. Set `RUN_AUGMENTATION_ABLATION` to `False` to run only the standard model pair. Set `SAVE_TO_DRIVE` to `True` to persist outputs to Google Drive.

The notebook trains each model for up to five epochs by default and selects the best checkpoint using validation macro-F1. Training requires a CUDA GPU.

## Repository contents

- [Project brief](maize_cv_project_brief.md): background, proposed experiments, and next steps.
- [Notebook](maize_disease_cnn_vit.ipynb): data audit, training, and evaluation.
- [Results](results/): baseline summary, figures, predictions, and run metadata.
- [Previous project idea](prev_project_idea.md): earlier project notes.

Datasets and trained checkpoint files (`*.pt`) are excluded from Git. The local results archive may contain checkpoints, but a clone of this repository will not include them.
