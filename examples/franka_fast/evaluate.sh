#!/bin/bash
#SBATCH --job-name=ff-eval
#SBATCH --account=shahd
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=5
#SBATCH --mem=56G
#SBATCH --time=02:00:00
#SBATCH --output=logs/eval-%A-%a
set -euo pipefail
source examples/franka_fast/runtime.sh
export JAX_PLATFORMS=cuda
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
exec "$PY" -u examples/franka_fast/evaluate.py "${SLURM_ARRAY_TASK_ID:-0}" "$@"
