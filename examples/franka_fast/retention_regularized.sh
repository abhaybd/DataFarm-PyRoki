#!/bin/bash
#SBATCH --job-name=droid-reg
#SBATCH --account=shahd
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=5
#SBATCH --mem=56G
#SBATCH --time=02:00:00
#SBATCH --time-min=00:25:00
#SBATCH --array=0-134%24
#SBATCH --output=logs/reg-%A-%a
# Fifteen batches per policy. Vary generator first, then mixture or rank.
set -euo pipefail
here=examples/franka_fast
methods=(ocbench datafarm tamp)
mixes=(0.25 0.5 0.75)
ranks=(4 16 64)
id=$SLURM_ARRAY_TASK_ID
step=${2:?Expected checkpoint step}
batches=15
source_task=3
task=open_microwave
if [[ $1 == matched ]]; then
    task=${4:?Expected training task}
    case "$task" in
        block) source_task=0 ;;
        open_microwave) source_task=3 ;;
        *) exit 2 ;;
    esac
    mapfile -t methods < "work/droid-replay/$task/variants.txt"
    policies=${#methods[@]}
    [[ $step == 750 || $step == 3000 ]]
elif [[ $1 == ablation ]]; then
    mapfile -t methods < work/droid-replay/variants.txt
    if [[ $step == 750 ]]; then batches=5; else [[ $step == 3000 ]]; fi
    policies=${#methods[@]}
else
    policies=9
fi
(( id >= 0 && id < policies * batches )) || exit 2
policy=$((id / batches))
shard=$((id % batches))
base="droid-${methods[policy%3]}-open_microwave-50"
case "$1" in
    matched|ablation)
        case "${3:?Expected training seed}" in
            42) suffix="" ;;
            43) suffix="-s43" ;;
            *) exit 2 ;;
        esac
        args=(--run "droid-${methods[policy]}-$task-50${suffix}-lora64-step$step")
        ;;
    soup)
        [[ $step == 1000 ]]
        args=(--run "$base-early-step$step" --mix "${mixes[policy/3]}")
        ;;
    lora) args=(--run "$base-lora${ranks[policy/3]}-step$step") ;;
    *) exit 2 ;;
esac
[[ -f runs/${args[1]}/complete ]]
if (( shard < 5 )); then
    SLURM_ARRAY_TASK_ID=$source_task exec bash "$here/retention.sh" --start "$((10000 + 20*shard))" "${args[@]}"
elif (( shard < 10 )); then
    exec bash "$here/retention_rgb.sh" filament bowl --start "$((13000 + 20*(shard-5)))" "${args[@]}"
else
    exec bash "$here/retention_rgb.sh" filament tabletop --start "$((14000 + 20*(shard-10)))" "${args[@]}"
fi
