#!/bin/bash
#SBATCH --job-name=ret-render
#SBATCH --account=shahd
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ret-render-%A-%a
set -euo pipefail
source examples/franka_fast/runtime.sh
methods=(ocbench datafarm tamp)
idx=$SLURM_ARRAY_TASK_ID
first=$((idx/3 * 10))
"$PY" -u examples/franka_fast/retention_data.py render "${methods[idx%3]}" open_microwave "$first" "$((first+10))"
