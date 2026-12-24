#!/bin/bash
# Submit a single demonstrator and budget for both initializations from the base root.
# Example: bash examples/franka_fast/rerun.sh datafarm 25
set -euo pipefail
here=examples/franka_fast
method=${1:?Expected a demonstrator}
budget=${2:?Expected a budget}
droid="${PWD}-droid"
test "$(cat "$droid/initialization.txt")" = pi0_fast_droid
test ! -e initialization.txt || test "$(cat initialization.txt)" = pi0_fast_base

# Derive the indices from the same grid the training and evaluation workers use.
source "$here/runtime.sh"
indices=$("$PY" - "$method" "$budget" "$droid" <<'PY'
import sys
from pathlib import Path
from study import BUDGETS, GRID, METHODS, PROMPTS, ROOT

method, budget, droid = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
if not ROOT.samefile(droid / ROOT):
    raise ValueError("Both initializations must share the rendered data")
first = max([b for b in BUDGETS if b < budget], default=0)
runs = {i: r for i, r in enumerate(GRID) if r.method == method and r.budget == budget}
if len(runs) != len(PROMPTS) + 1:
    raise ValueError("Unknown method or budget")
for root in (Path.cwd(), droid):
    for run in runs.values():
        if (root / "runs" / run.name).exists():
            raise FileExistsError(root / "runs" / run.name)
for task in PROMPTS:
    for i in range(first):
        path = ROOT / method / task / f"{i:03}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
render = [i * len(METHODS) + METHODS.index(method) for i in range(len(PROMPTS))]
single = [i for i, run in runs.items() if run.task != "all"]
multi, = [i for i, run in runs.items() if run.task == "all"]
print(first, ",".join(map(str, render)), ",".join(map(str, single)), multi)
PY
)
read -r first render single multi <<< "$indices"
mkdir -p logs "$droid/logs"
# Each CPU worker renders at most 10 episodes. The previous budget must be ready.
deps=()
for ((start=first; start<budget; start+=10)); do
    end=$((start+10 < budget ? start+10 : budget))
    job=$(sbatch --parsable --array="$render" "$here/render.sh" "$start" "$end")
    echo "render $start $end $job"
    deps+=("$job")
done
dependency=$(IFS=:; echo "${deps[*]}")
for group in multi single; do
    if [[ $group == multi ]]; then
        ids=$multi
        limit=08:00:00
    else
        ids=$single
        limit=04:00:00
    fi
    for root in "$PWD" "$droid"; do
        (
            cd "$root"
            train=$(sbatch --parsable --time="$limit" --array="$ids" \
                --dependency="afterok:$dependency" "$here/train.sh")
            echo "$root $group train $train $ids"
            eval_job=$(sbatch --parsable --array="$ids" \
                --dependency="aftercorr:$train" "$here/evaluate.sh")
            echo "$root $group eval $eval_job $ids"
        )
    done
done
