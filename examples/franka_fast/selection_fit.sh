#!/bin/bash
# Launch after the separation checks and symlink verification.
set -euo pipefail
here=examples/franka_fast
task=${1:?Expected block or open_microwave}
[[ $task == block || $task == open_microwave ]]
mapfile -t arms < "work/droid-replay/$task/variants.txt"
[[ ${#arms[@]} == 6 ]]
for seed in 42 43; do
    fit=$(sbatch --parsable --time=02:00:00 --time-min=01:15:00 --array=0-5 \
        --job-name="fit-$task-$seed" "$here/train.sh" --retention --lora 64 \
        --matched-task "$task" --seed "$seed")
    echo "$task train $seed $fit"
    for step in 3000 750; do
        job=$(sbatch --parsable --dependency="afterok:$fit" --kill-on-invalid-dep=yes \
            --array=0-89%24 --job-name="$task-$seed-$step" \
            "$here/retention_regularized.sh" matched "$step" "$seed" "$task")
        echo "$task eval $seed $step $job"
    done
done
