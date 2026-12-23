#!/bin/bash
# Run from the paired timing base root with the DROID root as a sibling.
# Both roots read the same fast-v1 cache. Submit budgets in ascending order.
set -euo pipefail
here=examples/franka_fast
case "$1" in
  10) first=0; k=0;;
  25) first=10; k=12;;
  50) first=25; k=24;;
  100) first=50; k=36;;
  *) echo "Expected 10, 25, 50 or 100" >&2; exit 2;;
esac
droid="${PWD}-droid"
test "$(cat "$droid/initialization.txt")" = pi0_fast_droid
test work/fast-v1 -ef "$droid/work/fast-v1"
deps=()
if [[ -n ${2:-} ]]; then
    deps=("$2")
fi
# Render disjoint ranges of at most ten episodes per CPU worker.
for ((i=first; i<$1; i+=10)); do
    end=$((i+10 < $1 ? i+10 : $1))
    render=$(sbatch --parsable --array=0-9 --job-name=fix-render "$here/render.sh" "$i" "$end" --timing-pairs)
    echo "render $i $end $render"
    deps+=("$render")
done
dependency=$(IFS=:; echo "${deps[*]}")
echo "renders $dependency"
for group in multi single; do
    if [[ $group == multi ]]; then
        indices="$((k+10))-$((k+11))"
        limit=08:00:00
    else
        indices="$k-$((k+9))"
        limit=04:00:00
    fi
    for root in "$PWD" "$droid"; do
        (
            cd "$root"
            train=$(sbatch --parsable --job-name="fix-$group" --time="$limit" \
                --dependency="afterok:$dependency" --array="$indices" "$here/train.sh" --timing-pairs)
            echo "$root $group train $train"
            eval_job=$(sbatch --parsable --job-name=fix-eval --dependency="aftercorr:$train" \
                --array="$indices" "$here/evaluate.sh" --timing-pairs)
            echo "$root $group eval $eval_job"
        )
    done
done
