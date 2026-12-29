#!/bin/bash
#SBATCH --job-name=retention
#SBATCH --account=shahd
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=5
#SBATCH --mem=56G
#SBATCH --time=02:00:00
#SBATCH --output=logs/retention-%A-%a
set -euo pipefail
source examples/franka_fast/runtime.sh
export JAX_PLATFORMS=cuda
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
tasks=(block bowl open_drawer open_microwave mug lift push touch reach lift_mug topple
       front_drawer topple_block move_block slide_mug topple_control reach_control two_red two_blue)
exec "$PY" -u examples/franka_fast/retention.py "${tasks[$SLURM_ARRAY_TASK_ID]}" "$@"
