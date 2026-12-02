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
