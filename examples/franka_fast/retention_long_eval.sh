#!/bin/bash
#SBATCH --job-name=long-eval
#SBATCH --account=shahd
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=5
#SBATCH --mem=56G
#SBATCH --time=01:00:00
#SBATCH --array=0-6%4
#SBATCH --output=logs/long-eval-%A-%a
set -euo pipefail
here=examples/franka_fast
id=$SLURM_ARRAY_TASK_ID
if (( id == 0 )); then
    SLURM_ARRAY_TASK_ID=3 exec bash "$here/retention.sh" --run "$1"
elif (( id <= 3 )); then
    exec bash "$here/retention_rgb.sh" filament bowl --start "$((13000 + 20*(id-1)))" --run "$1"
else
    exec bash "$here/retention_rgb.sh" filament tabletop --start "$((14000 + 20*(id-4)))" --run "$1"
fi
