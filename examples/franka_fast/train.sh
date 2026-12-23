#!/bin/bash
#SBATCH --job-name=ff-train
#SBATCH --account=shahd
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=6
#SBATCH --mem=76G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train-%A-%a
set -euo pipefail
source examples/franka_fast/runtime.sh
export JAX_PLATFORMS=cuda
nvidia-smi --query-gpu=name,memory.total --format=csv
exec "$PY" -u examples/franka_fast/train.py "${SLURM_ARRAY_TASK_ID:-0}" "$@"
