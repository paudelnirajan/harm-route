#!/bin/bash
#SBATCH --job-name=fit-dirs
#SBATCH --partition=blanca
#SBATCH --account=blanca-clearlab2
#SBATCH --qos=preemptable
#SBATCH --gres=gpu:h100_3g.40gb:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
# Direction-fitting set for one model: base replies -> judge -> filter -> activations (English only).
# Needs data/raw/fitting/<model>/pool.json (scripts/build_fitting_set.py pool, run on the Mac, rsynced).
# Every step skips work already written, so a preempted + requeued job resumes.
# Usage (login node, repo root):  sbatch scripts/fit_directions.sbatch <model>
set -euo pipefail
export HF_HOME=/projects/$USER/hf UV_CACHE_DIR=/projects/$USER/.cache/uv
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TQDM_DISABLE=1
export PATH=/curc/sw/install/uv/0.8.15/.local/bin:$PATH
cd /projects/$USER/harm-route
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL="$1"
FIT=configs/experiments/fit_directions.yaml
JUDGE=$(grep '^judge:' "$FIT" | awk '{print $2}')

uv run python scripts/generate_e0.py --config "$FIT" --model "$MODEL" --device cuda
uv run python scripts/judge.py --config "$FIT" --model "$MODEL" --judge "$JUDGE" --device cuda
uv run python scripts/build_fitting_set.py filter --config "$FIT" --model "$MODEL"
uv run python scripts/cache_e1_acts.py --config configs/experiments/fit_acts.yaml --model "$MODEL" \
    --device cuda --dtype bfloat16
