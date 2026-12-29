#!/bin/bash
#SBATCH --job-name=droid-100
#SBATCH --account=shahd
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=5
#SBATCH --mem=56G
#SBATCH --time=02:00:00
#SBATCH --time-min=00:25:00
#SBATCH --array=0-223%24
#SBATCH --output=logs/droid-100-%A-%a
# Extend the existing 20 microwave and 60+60 placement trials to 100 per task.
set -euo pipefail
here=examples/franka_fast
methods=(ocbench datafarm tamp)
steps=(250 500 750 1000 1500 3000 6000 9000 12000)
id=$SLURM_ARRAY_TASK_ID
(( id >= 0 && id < 224 )) || exit 2
policy=$((id / 8))
shard=$((id % 8))
args=()
if (( policy > 0 )); then
    method=${methods[(policy-1)%3]}
    step=${steps[(policy-1)/3]}
    suffix=long
    if (( step < 1500 )); then suffix=early; fi
    run="droid-$method-open_microwave-50-$suffix-step$step"
    [[ -f runs/$run/complete ]]
    args=(--run "$run")
fi
if (( shard < 4 )); then
    SLURM_ARRAY_TASK_ID=3 exec bash "$here/retention.sh" --start "$((10020 + 20*shard))" "${args[@]}"
elif (( shard < 6 )); then
    exec bash "$here/retention_rgb.sh" filament bowl --start "$((13060 + 20*(shard-4)))" "${args[@]}"
else
    exec bash "$here/retention_rgb.sh" filament tabletop --start "$((14060 + 20*(shard-6)))" "${args[@]}"
fi
