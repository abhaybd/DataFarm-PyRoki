#!/bin/bash
#SBATCH --job-name=ff-render
#SBATCH --account=shahd
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/render-%A-%a
set -euo pipefail
source examples/franka_fast/runtime.sh
methods=(ocbench datafarm tamp)
tasks=(block bowl open_drawer open_microwave mug)
idx=$SLURM_ARRAY_TASK_ID
if [[ ${3:-} == --timing-pairs ]]; then
    methods=(datafarm datafarm_tiptop)
    exec "$PY" -u examples/franka_fast/prepare.py "${methods[idx%2]}" "${tasks[idx/2]}" "$1" "$2" --timing-pairs
fi
"$PY" -u examples/franka_fast/prepare.py "${methods[idx%3]}" "${tasks[idx/3]}" "$1" "$2"
