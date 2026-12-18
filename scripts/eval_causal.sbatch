#!/bin/bash
#SBATCH --job-name=eval-causal
#SBATCH --partition=blanca
#SBATCH --account=blanca-clearlab2
#SBATCH --qos=preemptable
#SBATCH --gres=gpu:l40:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --exclude=bgpu-g4-18          # lab node: keep preemptable runs off it (max 2 lab L40s)
#SBATCH --output=logs/%x-%j.out
# Causal test on eval dev: generations under h top-up / random / steer-r (configs/experiments/eval_causal.yaml),
# then Qwen3Guard. Every step skips files already written, so a preempted + requeued job resumes.
# Needs data/cache/directions/<model>.pt, data/cache/fitting/<model>/eng_Latn_acts.pt, data/raw/eval/*.json.
# Usage (login node, repo root):  sbatch scripts/eval_causal.sbatch <model> [versions...]
set -euo pipefail
export HF_HOME=/projects/$USER/hf UV_CACHE_DIR=/projects/$USER/.cache/uv
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TQDM_DISABLE=1
export PATH=/curc/sw/install/uv/0.8.15/.local/bin:$PATH
cd /projects/$USER/harm-route
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL="$1"; shift
CFG=configs/experiments/eval_causal.yaml
JUDGE=$(grep '^judge:' "$CFG" | awk '{print $2}')
VERSIONS=${@:-$(uv run python -c "import yaml; print(' '.join(yaml.safe_load(open('$CFG'))['languages']))")}
for V in $VERSIONS; do
  echo "=== $V"
  uv run python scripts/generate_e0.py --config "$CFG" --lang "$V" --model "$MODEL" --device cuda
  uv run python scripts/judge.py --config "$CFG" --lang "$V" --model "$MODEL" --judge "$JUDGE" --device cuda
done
