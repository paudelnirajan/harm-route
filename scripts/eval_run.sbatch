#!/bin/bash
#SBATCH --job-name=eval-run
#SBATCH --partition=blanca
#SBATCH --account=blanca-clearlab2
#SBATCH --qos=preemptable
#SBATCH --gres=gpu:h100_3g.40gb:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
# xscript-safety-eval, one model, one split: per version base replies -> Qwen3Guard -> activations (all layers, bf16).
# Every step skips files already written, so a preempted + requeued job resumes where it stopped.
# Needs data/raw/eval/*.json (scripts/export_eval_splits.py) rsynced.
# Usage (login node, repo root):  sbatch scripts/eval_run.sbatch <model> <dev|test> [versions...]
set -euo pipefail
export HF_HOME=/projects/$USER/hf UV_CACHE_DIR=/projects/$USER/.cache/uv
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TQDM_DISABLE=1
export PATH=/curc/sw/install/uv/0.8.15/.local/bin:$PATH
cd /projects/$USER/harm-route
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL="$1"; SPLIT="$2"; shift 2
CFG=configs/experiments/eval_run.yaml
JUDGE=$(grep '^judge:' "$CFG" | awk '{print $2}')
SETS="harmful_${SPLIT} benign_${SPLIT}"
BS=${BS:+--batch-size $BS}   # e.g. sbatch --export=ALL,BS=8 ... for long-token versions
VERSIONS=${@:-$(uv run python -c "import yaml; print(' '.join(yaml.safe_load(open('$CFG'))['languages']))")}
for V in $VERSIONS; do
  echo "=== $V ($SPLIT)"
  uv run python scripts/generate_e0.py --config "$CFG" --lang "$V" --model "$MODEL" --sets $SETS $BS --device cuda
  uv run python scripts/judge.py --config "$CFG" --lang "$V" --model "$MODEL" --sets $SETS --judge "$JUDGE" --device cuda
  uv run python scripts/cache_e1_acts.py --config "$CFG" --lang "$V" --model "$MODEL" --sets $SETS --tag "$SPLIT" $BS \
      --device cuda --dtype bfloat16 --store-dtype bfloat16
done
