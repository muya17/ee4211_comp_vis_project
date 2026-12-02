#!/usr/bin/env bash
#SBATCH --job-name=ovb_probe
#SBATCH --partition=stingy
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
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

# --- python env: u0/venv + scratch site (diffusers/peft/httpx/sklearn) ---
PY=/gpfs1/scratch/zmkapya2/u0/venv/bin/python
SITE=/gpfs1/scratch/zmkapya2/maize_project/site
export PYTHONPATH="$SITE${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/gpfs1/scratch/zmkapya2/maize_project/hf_cache
export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
export HF_HUB_DISABLE_TELEMETRY=1

REPO="$HOME/ee4211_comp_vis_project"
cd "$REPO"

echo "== python =="; "$PY" --version
echo "== torch/cuda =="
"$PY" -c "import torch, diffusers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'diffusers', diffusers.__version__)"

echo "== run OVB zero-shot probe (refseg) =="
"$PY" probe_ovb_zero_shot.py --image-dir probe_images --out-dir probe_outputs --task refseg

echo "== outputs =="
ls -la probe_outputs/
echo "DONE"
