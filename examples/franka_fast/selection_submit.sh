#!/bin/bash
# Stage generation, CPU validation and likelihood scoring from a fresh DROID root.
set -euo pipefail
here=examples/franka_fast
if [[ $# == 1 ]]; then
    render=$1
else
    generate=$(sbatch --parsable "$here/selection_cpu.sh" generate)
    dep=(--dependency="aftercorr:$generate" --kill-on-invalid-dep=yes)
    render=$(sbatch --parsable "${dep[@]}" "$here/selection_cpu.sh" render)
    robust=$(sbatch --parsable "${dep[@]}" "$here/selection_cpu.sh" robust)
    echo "generate $generate render $render robust $robust"
fi
for shard in {0..19}; do
    deps=afterok
    for offset in {0..4}; do deps+=":${render}_$((5*shard+offset))"; done
    options=()
    if ((shard % 5 == 0)); then options+=(--time=00:50:00); fi
    job=$(sbatch --parsable --dependency="$deps" --kill-on-invalid-dep=yes \
       "${options[@]}" "$here/selection_nll.sh" "$shard")
    echo "nll $shard $job"
done
