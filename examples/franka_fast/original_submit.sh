#!/bin/bash
# Run from the isolated experiment root on Della.
set -euo pipefail
here=examples/franka_fast
task=${1:?Expected block or open_microwave}
[[ $task == block || $task == open_microwave ]]
mapfile -t modes < "work/droid-replay/$task/variants.txt"
n=${#modes[@]}
(( n > 1 ))
render=$(sbatch --parsable --job-name=orig-rgb --partition=cpu --account=shahd \
    --cpus-per-task=3 --mem=8G --time=02:00:00 --array="0-$((5*n-1))" \
    --output=logs/render-%A-%a --wrap="bash $here/original_render.sh $task")
echo "$task render $render"
for seed in 42 43; do
    fit=$(sbatch --parsable --dependency="afterok:$render" --kill-on-invalid-dep=yes \
        --time=02:00:00 --time-min=01:15:00 --array="0-$((n-1))" --job-name="fit-$task-$seed" \
        "$here/train.sh" --retention --lora 64 --matched-task "$task" --seed "$seed")
    echo "$task train $seed $fit"
    for step in 3000 750; do
        job=$(sbatch --parsable --dependency="afterok:$fit" --kill-on-invalid-dep=yes \
            --array="0-$((15*n-1))%24" --job-name="$task-$seed-$step" \
            "$here/retention_regularized.sh" matched "$step" "$seed" "$task")
        echo "$task eval $seed $step $job"
    done
done
