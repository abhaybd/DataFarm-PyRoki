#!/bin/bash
#SBATCH --account=shahd
#SBATCH --job-name=ff-droid
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=01:30:00
#SBATCH --output=logs/droid-%A-%a
set -euo pipefail
source examples/franka_fast/runtime.sh
if [[ "$1" == scan ]]; then
    start=$((32 * SLURM_ARRAY_TASK_ID))
    "$PY" examples/franka_fast/droid.py scan --start "$start" --stop "$((start+32))"
else
    "$PY" examples/franka_fast/droid.py extract
fi
