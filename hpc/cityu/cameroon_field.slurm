#!/usr/bin/env bash
#SBATCH --job-name=cameroon_field
#SBATCH --partition=stingy
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --ntasks=1

set -euo pipefail

echo "== job $SLURM_JOB_ID on $(hostname) =="

# --- network (CityU proxy; both cases for urllib/hf/torch.hub) ---
export http_proxy="${http_proxy:-http://proxy.cityu.edu.hk:8080}"
export https_proxy="${https_proxy:-http://proxy.cityu.edu.hk:8080}"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"
export NO_PROXY="localhost,127.0.0.1"
export no_proxy="$NO_PROXY"

# --- python env: u0/venv (torch/timm/hf) + scratch site (sklearn/scipy) ---
PY=/gpfs1/scratch/zmkapya2/u0/venv/bin/python
SITE=/gpfs1/scratch/zmkapya2/maize_project/site
export PYTHONPATH="$SITE${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/gpfs1/scratch/zmkapya2/maize_project/hf_cache
export TORCH_HOME=/gpfs1/scratch/zmkapya2/maize_project/torch_cache
export HF_HUB_DISABLE_TELEMETRY=1

REPO="$HOME/ee4211_comp_vis_project"
cd "$REPO"

# --- keep dataset extraction off home quota (data/ is gitignored) ---
DATA_SCRATCH=/gpfs1/scratch/zmkapya2/maize_project/cameroon_data
mkdir -p "$DATA_SCRATCH"
if [ ! -e "$REPO/data" ]; then
  ln -s "$DATA_SCRATCH" "$REPO/data"
fi

echo "== python =="; "$PY" --version
echo "== torch/cuda =="
"$PY" -c "import torch; print(torch.__version__, 'cuda=', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

echo "== run run_cameroon_field.py =="
"$PY" run_cameroon_field.py --epochs 8 --batch-size 32

echo "== results =="
cat results/cameroon_field_results.json
echo "DONE"
