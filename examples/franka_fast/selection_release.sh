#!/bin/bash
# Let Della evaluate completed 750-step snapshots while the same fits continue.
set -euo pipefail
for task in block open_microwave; do
    [[ -f $task.job ]] || continue
    while read -r source action seed step job; do
        [[ $source == "$task" && $action == eval && $step == 750 ]] || continue
        [[ $seed == 42 || $seed == 43 ]] || exit 1
        suffix=""
        if [[ $seed == 43 ]]; then suffix="-s43"; fi
        mapfile -t arms < "work/droid-replay/$task/variants.txt"
        [[ ${#arms[@]} == 6 ]] || exit 1
        count=0
        for arm in "${arms[@]}"; do
            dir="runs/droid-$arm-$task-50${suffix}-lora64-step750"
            if [[ -f $dir/complete && -s $dir/adapters.npz && -s $dir/manifest.json ]]; then
                count=$((count+1))
            fi
        done
        echo "$task seed $seed has $count/6 snapshots"
        if [[ $count == 6 && ! -e logs/released-$job ]]; then
            state=$(squeue -h -u "$USER" -j "$job" -o "%j %r %Z" | sort -u)
            if [[ $state == "$task-$seed-750 Dependency $PWD" ]]; then
                scontrol update JobId="$job" Dependency=
                date > "logs/released-$job"
                echo "Released $job"
            fi
        fi
    done < "$task.job"
done
