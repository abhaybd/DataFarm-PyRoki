#!/bin/bash
#SBATCH --job-name=fast-virtual
#SBATCH --account=shahd
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:10:00
#SBATCH --time-min=00:22:00
#SBATCH --array=0-12
#SBATCH --output=logs/virtual-%A-%a
set -euo pipefail
source examples/franka_fast/runtime.sh
export JAX_PLATFORMS=cuda
exec "$PY" -u "${PROBE_CODE:-examples/franka_fast}/virtual_update.py" "$SLURM_ARRAY_TASK_ID" "$@"
