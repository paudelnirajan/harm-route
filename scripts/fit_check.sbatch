#!/bin/bash
#SBATCH --job-name=fit-check
#SBATCH --partition=blanca
#SBATCH --account=blanca-clearlab2
#SBATCH --qos=preemptable
#SBATCH --gres=gpu:h100_3g.40gb:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
# Refit step 4: generations under ablate/add r (+ controls) on Arditi val, then the judge. Resumable.
# Needs data/cache/directions/<model>.pt (nb14) and data/raw/fitting/<model>/filtered.json.
# Usage (login node, repo root):  sbatch scripts/fit_check.sbatch <model>
set -euo pipefail
export HF_HOME=/projects/$USER/hf UV_CACHE_DIR=/projects/$USER/.cache/uv
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TQDM_DISABLE=1
export PATH=/curc/sw/install/uv/0.8.15/.local/bin:$PATH
cd /projects/$USER/harm-route
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL="$1"
CFG=configs/experiments/fit_check.yaml
JUDGE=$(grep '^judge:' "$CFG" | awk '{print $2}')
uv run python scripts/generate_e0.py --config "$CFG" --model "$MODEL" --device cuda
uv run python scripts/judge.py --config "$CFG" --model "$MODEL" --judge "$JUDGE" --device cuda
