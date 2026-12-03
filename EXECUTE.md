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

Two extra seeds, so the masked-vs-baseline comparison has three seeds (4211, 17, 1964):

```bash
python run_cameroon_field.py --crop masked --seed 17   --out results/cameroon_field_masked_seed17.json
python run_cameroon_field.py --crop masked --seed 1964 --out results/cameroon_field_masked_seed1964.json
python run_cameroon_field.py --crop none   --seed 17   --out results/cameroon_field_none_seed17.json
python run_cameroon_field.py --crop none   --seed 1964 --out results/cameroon_field_none_seed1964.json
```

Commit the four JSONs and push. The existing `cameroon_field_{none,rect,masked}.json` are seed 4211.

## DINOv2 / SigLIP2 probes

Frozen-feature linear probe on the six field-disjoint folds, plus SigLIP2 zero-shot text:

```bash
python probe_foundation_features.py --mode linear --models dinov2 siglip2
python probe_foundation_features.py --mode zero_shot --models siglip2
```

Outputs `results/foundation_linear.json` and `results/foundation_zero_shot.json`; features are
cached under `features/`. Needs `transformers` (already in `requirements.txt`).

## DINOv2 backbone sweep and masked-crop probe

```bash
python probe_dinov2.py --variant large     --out results/dinov2_large.json
python probe_dinov2.py --variant registers --out results/dinov2_registers.json
python probe_dinov2.py --variant base --crop masked --out results/dinov2_masked.json
```

Frozen DINOv2 features + logistic head, same six folds. Features cached in `features/`.
The first two test larger backbones; the third tests whether the D2 leaf mask adds to the
representation.

## FLUX / OVB feature probe

The generator's own features as a representation (this is the riskiest script: the diffusers
FLUX.2 Klein API is new, so it may need a small adaptation on the node).

```bash
python probe_flux_features.py --backbone flux --features vae --out results/flux_vae.json
python probe_flux_features.py --backbone flux --features transformer --out results/flux_transformer.json
python probe_flux_features.py --backbone ovb  --features transformer --out results/ovb_transformer.json
```

Run the VAE variant first: it is cheap and robust. If the transformer variant errors on
`output_type` or the hook, switch `output_type="latent"` to `"pil"` and ignore the output.
