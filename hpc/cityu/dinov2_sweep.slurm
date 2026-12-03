#!/usr/bin/env bash
#SBATCH --job-name=dinov2_sweep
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

PY=/gpfs1/scratch/zmkapya2/maize_project/nb_venv/bin/python
export HF_HOME=/gpfs1/scratch/zmkapya2/maize_project/hf_cache
export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
export HF_HUB_DISABLE_TELEMETRY=1

REPO="$HOME/ee4211_comp_vis_project"
cd "$REPO"

echo "== env =="; "$PY" --version
"$PY" -c "import torch, transformers, sklearn; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "== run 1/3: dinov2 large =="
"$PY" probe_dinov2.py --variant large     --out results/dinov2_large.json

echo "== run 2/3: dinov2 registers =="
"$PY" probe_dinov2.py --variant registers --out results/dinov2_registers.json

echo "== run 3/3: dinov2 base masked =="
"$PY" probe_dinov2.py --variant base --crop masked --out results/dinov2_masked.json

echo "== outputs =="
for f in results/dinov2_large.json results/dinov2_registers.json results/dinov2_masked.json; do
  echo "--- $f ---"; cat "$f"
done
echo "DONE"
