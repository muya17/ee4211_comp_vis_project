#!/usr/bin/env bash
#SBATCH --job-name=flux_probe
#SBATCH --partition=stingy
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --ntasks=1

set -euo pipefail

echo "== job $SLURM_JOB_ID on $(hostname) =="

# --- network (CityU proxy) ---
export http_proxy="${http_proxy:-http://proxy.cityu.edu.hk:8080}"
export https_proxy="${https_proxy:-http://proxy.cityu.edu.hk:8080}"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"
export NO_PROXY="localhost,127.0.0.1"
export no_proxy="$NO_PROXY"

PY=/gpfs1/scratch/zmkapya2/maize_project/nb_venv/bin/python
export HF_HOME=/gpfs1/scratch/zmkapya2/maize_project/hf_cache
export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
export HF_HUB_DISABLE_TELEMETRY=1

REPO="$HOME/ee4211_comp_vis_project"
cd "$REPO"

echo "== env =="; "$PY" --version
"$PY" -c "import torch, diffusers; from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'diffusers', diffusers.__version__)"

echo "== run 1/3: FLUX VAE (mandatory) =="
"$PY" probe_flux_features.py --backbone flux --features vae --out results/flux_vae.json

echo "== run 2/3: FLUX transformer (best-effort) =="
set +e
"$PY" probe_flux_features.py --backbone flux --features transformer --out results/flux_transformer.json 2>&1 | tee hpc/flux_transformer_run.log
echo "flux_transformer_exit=${PIPESTATUS[0]}"
set -e

echo "== run 3/3: OVB transformer (best-effort) =="
set +e
"$PY" probe_flux_features.py --backbone ovb --features transformer --out results/ovb_transformer.json 2>&1 | tee hpc/ovb_transformer_run.log
echo "ovb_transformer_exit=${PIPESTATUS[0]}"
set -e

echo "== outputs =="
for f in results/flux_vae.json results/flux_transformer.json results/ovb_transformer.json; do
  echo "--- $f ---"; [ -f "$f" ] && cat "$f" || echo "(missing)"
done
echo "DONE"
