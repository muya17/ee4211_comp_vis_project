#!/usr/bin/env bash
#SBATCH --job-name=maize_3class
#SBATCH --partition=stingy
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --ntasks=1

set -euo pipefail

echo "== job $SLURM_JOB_ID on $(hostname) =="
echo "alloc: partition=$SLURM_JOB_PARTITION cpus=$SLURM_CPUS_PER_TASK"

# --- network (CityU proxy; both cases for urllib/hf/torch.hub) ---
export http_proxy="${http_proxy:-http://proxy.cityu.edu.hk:8080}"
export https_proxy="${https_proxy:-http://proxy.cityu.edu.hk:8080}"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"
export NO_PROXY="localhost,127.0.0.1"
export no_proxy="$NO_PROXY"

# --- python env: u0/venv (torch/timm/hf) + scratch site (sklearn) ---
PY=/gpfs1/scratch/zmkapya2/u0/venv/bin/python
SITE=/gpfs1/scratch/zmkapya2/maize_project/site
export PYTHONPATH="$SITE${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/gpfs1/scratch/zmkapya2/maize_project/hf_cache
export TORCH_HOME=/gpfs1/scratch/zmkapya2/maize_project/torch_cache
export HF_HUB_DISABLE_TELEMETRY=1

REPO_ROOT="$HOME/ee4211_comp_vis_project"
RUN_DIR="/gpfs1/scratch/zmkapya2/maize_project/runs/${SLURM_JOB_ID}"
RESULT_DIR="$REPO_ROOT/results/3class_run_${SLURM_JOB_ID}"

mkdir -p "$RUN_DIR" "$RESULT_DIR" "$HF_HOME" "$TORCH_HOME"
cd "$RUN_DIR"
cp "$REPO_ROOT/run_3class.py" .

echo "== python =="; "$PY" --version
echo "== torch/cuda =="
"$PY" -c "import torch; print(torch.__version__, 'cuda=', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

echo "== run =="
"$PY" run_3class.py

echo "== copy results to home =="
for f in 3class_results.json plantdoc_3class_results.json \
         3class_resnet18_best.pt 3class_deit_tiny_best.pt \
         maize_3class_outputs.zip; do
  if [ -f "$f" ]; then cp -v "$f" "$RESULT_DIR/"; fi
done

"$PY" - "$RESULT_DIR/run_meta.json" <<'PY'
import json, os, sys, torch
meta = {
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "status": "COMPLETE",
    "node": os.uname().nodename,
    "partition": os.environ.get("SLURM_JOB_PARTITION"),
    "torch": torch.__version__,
    "cuda": torch.cuda.is_available(),
}
json.dump(meta, open(sys.argv[1], "w"), indent=2)
print("wrote run_meta.json")
PY

echo "== summary =="
echo "--- 3class_results.json ---"; head -c 2000 3class_results.json; echo
echo "--- plantdoc_3class_results.json ---"; head -c 2000 plantdoc_3class_results.json; echo
echo "DONE"
