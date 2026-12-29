#!/bin/bash
# Run from an isolated DROID root with matched 15 Hz replays.
set -euo pipefail
here=examples/franka_fast
source "$here/runtime.sh"
ids=$("$PY" - <<'PY'
from pathlib import Path
from study import GRID, initialization
from retention_data import matched
if initialization(Path.cwd()) != "pi0_fast_droid":
    raise ValueError("Expected pi0_fast_droid")
matched("open_microwave",50)
for i,r in enumerate(GRID):
    if r.task=="open_microwave" and r.budget==50:
        name="droid-"+r.name
        if (Path("runs")/name).exists():
            raise FileExistsError(name)
        print(i,name)
PY
)
mkdir -p logs
render=$(sbatch --parsable --array=0-14 "$here/retention_render.sh")
echo render "$render"
while read -r idx name; do
    train=$(sbatch --parsable --dependency="afterok:$render" --array="$idx" "$here/train.sh" --retention)
    echo "$name" train "$train"
    sbatch --dependency="afterok:$train" --array=3 "$here/retention.sh" --run "$name"
    for seed in 11000 11020 11040; do
        sbatch --dependency="afterok:$train" --array=8,12,15,16 "$here/retention.sh" --run "$name" --start "$seed"
    done
    for seed in 12000 12020 12040; do
        sbatch --dependency="afterok:$train" --array=17,18 "$here/retention.sh" --run "$name" --start "$seed"
    done
done <<< "$ids"
