#!/bin/bash
# Submit disjoint training arrays from the staged experiment root after rendering.
# For evaluation only, pass Slurm array IDs via eval, e.g. sweep.sh eval JOBID INDICES.
set -euo pipefail
here=examples/franka_fast
mkdir -p logs

case "$1" in
    train)
        # The last three indices of each budget train on all five tasks.
        for k in 0 18 36 54; do
            sbatch --array="$k-$((k+14))%12" "$here/train.sh"
            sbatch --array="$((k+15))-$((k+17))%4" --time=08:00:00 "$here/train.sh"
        done
        ;;
    eval)
        # Each evaluator only waits for the corresponding model.
        sbatch --parsable --dependency="aftercorr:$2" --array="$3%8" "$here/evaluate.sh"
        ;;
    report)
        sbatch --parsable -A shahd --time=00:20:00 --mem=4G --job-name=ff-report \
            --dependency="afterok:$2" --output=logs/report-%j \
            --wrap='bash -c "source examples/franka_fast/runtime.sh; \$PY examples/franka_fast/report.py"'
        ;;
    *) exit 2;;
esac
