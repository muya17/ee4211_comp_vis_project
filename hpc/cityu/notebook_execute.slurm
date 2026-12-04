#!/usr/bin/env bash
#SBATCH --job-name=maize_nb_exec
#SBATCH --partition=stingy
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --exclude=gpu-a100-05

set -euo pipefail

echo "== job $SLURM_JOB_ID on $(hostname) =="

# --- network (CityU proxy) ---
export http_proxy="${http_proxy:-http://proxy.cityu.edu.hk:8080}"
export https_proxy="${https_proxy:-http://proxy.cityu.edu.hk:8080}"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"
export NO_PROXY="localhost,127.0.0.1"
export no_proxy="$NO_PROXY"

# --- isolated scratch venv (so %pip cells cannot touch u0/venv) ---
NB=/gpfs1/scratch/zmkapya2/maize_project/nb_venv/bin
export PATH="$NB:$PATH"
export PYTHONNOUSERSITE=1

export HF_HOME=/gpfs1/scratch/zmkapya2/maize_project/hf_cache
export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
export HF_HUB_DISABLE_TELEMETRY=1

REPO="$HOME/ee4211_comp_vis_project"
cd "$REPO"

echo "== env =="
"$NB/python" -c "import torch, diffusers, transformers, sklearn, pandas, matplotlib, seaborn; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| diffusers', diffusers.__version__, '| transformers', transformers.__version__)"

echo "== execute notebook in place =="
"$NB/python" -m nbconvert --to notebook --execute --inplace \
  maize_disease_project.ipynb \
  --ExecutePreprocessor.kernel_name=nb_venv \
  --ExecutePreprocessor.timeout=-1 \
  --output maize_disease_project.ipynb

echo "== notebook executed =="
ls -la maize_disease_project.ipynb
echo "DONE"
