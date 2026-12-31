#!/bin/bash
#SBATCH --job-name=sel-cpu
#SBATCH --account=shahd
#SBATCH --partition=cpu
#SBATCH --mem=6G
#SBATCH --cpus-per-task=2
#SBATCH --time=01:15:00
#SBATCH --array=0-99
#SBATCH --output=logs/sel-%A-%a
set -euo pipefail
source examples/franka_fast/runtime.sh
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
exec "$PY" -u examples/franka_fast/selection_data.py "$1" "$SLURM_ARRAY_TASK_ID" "${@:2}"
