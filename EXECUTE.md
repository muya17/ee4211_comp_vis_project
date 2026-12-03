# Execute the combined notebook and push the executed copy back

On a GPU node:

```bash
pip install -r requirements.txt
pip install nbconvert
jupyter nbconvert --to notebook --execute --inplace maize_disease_project.ipynb
```

This runs all four parts and writes the outputs (prints, figures) into the `.ipynb`.
Part 4 downloads FLUX.2 Klein 9B plus the OVB transformer (~20-30 GB) and needs about
40 GB of GPU VRAM.

After it finishes, commit and push `maize_disease_project.ipynb` so the executed copy
with embedded outputs is in the repo.

## Mask-gated crop runs

The field script now takes `--crop none|rect|masked` and downloads the D2 foreground
masks from the same HF dataset. Run all three so the JSONs sit together:

```bash
python run_cameroon_field.py --crop none   --out results/cameroon_field_none.json
python run_cameroon_field.py --crop rect   --out results/cameroon_field_rect.json
python run_cameroon_field.py --crop masked --out results/cameroon_field_masked.json
```

`rect` crops the real leaf pixels to the mask box; `masked` also blacks out pixels outside
the mask. Both keep the original texture. Commit the three JSON files and push.

## Seed runs (masked vs none)

Two extra seeds, so the masked-vs-baseline comparison has three seeds (4211, 4212, 4213):

```bash
python run_cameroon_field.py --crop masked --seed 4212 --out results/cameroon_field_masked_seed4212.json
python run_cameroon_field.py --crop masked --seed 4213 --out results/cameroon_field_masked_seed4213.json
python run_cameroon_field.py --crop none   --seed 4212 --out results/cameroon_field_none_seed4212.json
python run_cameroon_field.py --crop none   --seed 4213 --out results/cameroon_field_none_seed4213.json
```

Commit the four JSONs and push. The existing `cameroon_field_{none,rect,masked}.json` are seed 4211.
