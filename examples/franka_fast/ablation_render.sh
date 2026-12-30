#!/bin/bash
#SBATCH --job-name=oc-render
#SBATCH --account=shahd
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-94
#SBATCH --output=logs/oc-render-%A-%a
set -euo pipefail
source examples/franka_fast/runtime.sh
exec "$PY" -u examples/franka_fast/ablation_data.py render --index "$SLURM_ARRAY_TASK_ID"
