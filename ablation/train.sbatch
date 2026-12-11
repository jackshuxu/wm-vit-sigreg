#!/usr/bin/env bash
# Train and export one ablation run per array task: line $SLURM_ARRAY_TASK_ID+1 of ablation/runs.txt.
#   cd ~/scratch/wmchallenge/vit && sbatch --array=0-21%4 ablation/train.sbatch
#SBATCH --job-name=vabl
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=ablation/logs/%x_%A_%a.log
set -euo pipefail
ROOT=${ROOT:-$HOME/scratch/wmchallenge}
cd "$ROOT/vit"
RUN=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ablation/runs.txt)
OUT=$ROOT/runs/vit_ablation/$RUN
export PYTHONUNBUFFERED=1 UV_CACHE_DIR=$ROOT/.uv-cache
PY="$ROOT/repo/.venv/bin/python"
echo "run $RUN host $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
if [ ! -f "$OUT/final.pt" ]; then
  rm -rf "$OUT"
  "$PY" train.py --corpus "$ROOT/data/corpus" --out "$OUT" --cfg "$(cat ablation/cfgs/$RUN.json)"
fi
"$PY" export.py "$OUT/final.pt" "$OUT/model.onnx"
