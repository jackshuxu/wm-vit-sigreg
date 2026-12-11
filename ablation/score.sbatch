#!/usr/bin/env bash
# Score one exported ablation run per array task with the calibrated local judge (the old repo's score_onnx.py).
#   cd ~/scratch/wmchallenge/vit && sbatch --array=0-32 ablation/score.sbatch
#SBATCH --job-name=vsc
#SBATCH --partition=batch
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=ablation/logs/%x_%A_%a.log
set -euo pipefail
ROOT=${ROOT:-$HOME/scratch/wmchallenge}
RUN=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$ROOT/vit/ablation/runs.txt")
OUT=$ROOT/runs/vit_ablation/$RUN
cd "$ROOT/wm"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "run $RUN"
"$ROOT/score-venv/bin/python" score_onnx.py "$OUT/model.onnx" --splits A,B --out "$OUT/score.json"
