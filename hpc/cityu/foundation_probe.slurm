#!/usr/bin/env bash
#SBATCH --job-name=found_probe
#SBATCH --partition=stingy
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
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

# --- isolated scratch venv (has transformers/sklearn/torch) ---
PY=/gpfs1/scratch/zmkapya2/maize_project/nb_venv/bin/python
export HF_HOME=/gpfs1/scratch/zmkapya2/maize_project/hf_cache
export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
export HF_HUB_DISABLE_TELEMETRY=1

REPO="$HOME/ee4211_comp_vis_project"
cd "$REPO"

echo "== env =="; "$PY" --version
"$PY" -c "import torch, transformers, sklearn; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| transformers', transformers.__version__)"

echo "== run 1/2: linear probes (dinov2 + siglip2) =="
"$PY" probe_foundation_features.py --mode linear --models dinov2 siglip2

echo "== run 2/2: siglip2 zero-shot =="
"$PY" probe_foundation_features.py --mode zero_shot --models siglip2

echo "== outputs =="
for f in results/foundation_linear.json results/foundation_zero_shot.json; do
  echo "--- $f ---"; cat "$f"
done
echo "DONE"
