# Run the 3-class maize model

`maize_3class_train_eval.ipynb` fine-tunes ResNet-18 and DeiT-Tiny on the three PlantVillage
maize disease classes (Common rust, Gray leaf spot, Northern leaf blight) and evaluates them
zero-shot on the PlantDoc maize raw images and Cropped-PlantDoc crops.

## Data

Downloaded automatically inside the notebook. No uploads and no Google Drive.

- PlantVillage maize subset, streamed from `mohanty/PlantVillage` (~52 MB).
- PlantDoc eval bundle, from the public dataset `muya-codes/plantdoc-maize-eval`
  (562 MB zip: 376 raw images, 576 C-PD crops, `raw.tsv`, `cpd.tsv`, `meta.tsv`).

## Requirements

- Python 3.10+
- torch, torchvision
- `timm>=1.0,<2`
- scikit-learn
- huggingface_hub
- numpy, pillow

```bash
pip install 'timm>=1.0,<2' scikit-learn huggingface_hub
```

## Run

A CUDA GPU is required for training. The notebook runs top to bottom:

- Cells 1-5 download PlantVillage, build the leaf-grouped 3-class split, and train both models.
- Cell 6 downloads the PlantDoc eval bundle from Hugging Face and extracts it.
- Cell 7 evaluates both checkpoints and prints the PlantDoc table.
- Cell 8 packages the outputs.

For a non-interactive machine, convert the code cells to a script or run it with a notebook
runner (papermill or `jupyter nbconvert --execute`). The first five cells are the only part
that needs the GPU.

## Outputs

- `3class_resnet18_best.pt`, `3class_deit_tiny_best.pt`
- `3class_results.json` — PlantVillage 3-class test accuracy and macro-F1
- `plantdoc_3class_results.json` — PlantDoc raw and C-PD accuracy and macro-F1

The question this run answers: does a trained 3-class head beat the post-hoc
"remove Healthy" result of 48.0% at PlantDoc parent level.

## Push the results back

After the run, commit and push these files so the results can be pulled:

- `3class_results.json`
- `plantdoc_3class_results.json`
- `3class_resnet18_best.pt`
- `3class_deit_tiny_best.pt`

The checkpoints are large; if the repo rejects them, push the two JSON files and note the
checkpoint paths in a `run_log.txt`.
