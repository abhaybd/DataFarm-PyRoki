#!/bin/bash
#SBATCH --job-name=sel-nll
#SBATCH --account=shahd
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:10:00
#SBATCH --time-min=00:16:00
#SBATCH --output=logs/nll-%j
set -euo pipefail
source examples/franka_fast/runtime.sh
export JAX_PLATFORMS=cuda
exec "$PY" -u examples/franka_fast/selection_nll.py "$1"
