#!/usr/bin/env bash
#SBATCH --job-name=cam_seeds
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

# --- python env: u0/venv + scratch site (sklearn/scipy) ---
PY=/gpfs1/scratch/zmkapya2/u0/venv/bin/python
SITE=/gpfs1/scratch/zmkapya2/maize_project/site
export PYTHONPATH="$SITE${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/gpfs1/scratch/zmkapya2/maize_project/hf_cache
export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
export HF_HUB_DISABLE_TELEMETRY=1

REPO="$HOME/ee4211_comp_vis_project"
cd "$REPO"

# keep dataset extraction on scratch (data/ is gitignored)
DATA_SCRATCH=/gpfs1/scratch/zmkapya2/maize_project/cameroon_data
mkdir -p "$DATA_SCRATCH"
if [ ! -e "$REPO/data" ]; then
  ln -s "$DATA_SCRATCH" "$REPO/data"
fi

echo "== env =="; "$PY" --version
"$PY" -c "import torch, sklearn, timm; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'sklearn', sklearn.__version__)"

echo "== run 1/4: masked seed 17 =="
"$PY" run_cameroon_field.py --crop masked --seed 17   --out results/cameroon_field_masked_seed17.json

echo "== run 2/4: masked seed 1964 =="
"$PY" run_cameroon_field.py --crop masked --seed 1964 --out results/cameroon_field_masked_seed1964.json

echo "== run 3/4: none seed 17 =="
"$PY" run_cameroon_field.py --crop none   --seed 17   --out results/cameroon_field_none_seed17.json

echo "== run 4/4: none seed 1964 =="
"$PY" run_cameroon_field.py --crop none   --seed 1964 --out results/cameroon_field_none_seed1964.json

echo "== outputs =="
for f in results/cameroon_field_masked_seed17.json results/cameroon_field_masked_seed1964.json \
         results/cameroon_field_none_seed17.json results/cameroon_field_none_seed1964.json; do
  echo "--- $f ---"
  python3 -c "import json; d=json.load(open('$f')); [print(m, 'auc=%.3f'%d[m]['mean_auc'], 'acc=%.3f'%d[m]['mean_accuracy']) for m in ['resnet18','deit_tiny']]"
done
echo "DONE"
