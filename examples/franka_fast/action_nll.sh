#!/bin/bash
#SBATCH --job-name=fast-nll
#SBATCH --account=shahd
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:55:00
#SBATCH --time-min=00:20:00
#SBATCH --array=0-7
#SBATCH --output=logs/nll-%A-%a
set -euo pipefail
source examples/franka_fast/runtime.sh
export JAX_PLATFORMS=cuda
exec "$PY" -u examples/franka_fast/action_nll.py "$SLURM_ARRAY_TASK_ID" "$@"
