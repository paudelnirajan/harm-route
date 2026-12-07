#!/bin/bash
#SBATCH --job-name=eval-back
#SBATCH --partition=blanca
#SBATCH --account=blanca-clearlab2
#SBATCH --qos=preemptable
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
# Eval set: NLLB back-translation + chrF for the forward-translated files (no API calls).
# Resumable: languages already back-translated are skipped.  Usage (repo root): sbatch scripts/eval_backtranslate.sbatch
set -euo pipefail
export HF_HOME=/projects/$USER/hf UV_CACHE_DIR=/projects/$USER/.cache/uv
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1
export PATH=/curc/sw/install/uv/0.8.15/.local/bin:$PATH
cd /projects/$USER/harm-route
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run python scripts/translate_eval.py --config configs/eval_translate.yaml --back-only
