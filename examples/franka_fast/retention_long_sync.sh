#!/bin/bash
# Run from the local repository root. Fetch only metadata and completed rollouts.
set -euo pipefail
remote=${1:?Expected a Della experiment directory}
local_root=${2:-work/retention/constant}
mkdir -p "$local_root"
rsync -at --prune-empty-dirs \
    --exclude='params/' --exclude='/cache' --exclude='/work' --exclude='/src' \
    --include='/runs/' --include='/rgb/' --include='/retention/' --include='/logs/' \
    --exclude='/examples/' --include='*/' --include='results.json' --include='manifest.json' \
    --include='loss.jsonl' --include='complete' --include='*job' --include='/logs/*' \
    --exclude='*' "$remote/" "$local_root/"
for log in "$local_root"/runs/*-{long,early}/loss.jsonl; do
    if [[ -f $log ]]; then echo "$log"; tail -1 "$log"; fi
done
