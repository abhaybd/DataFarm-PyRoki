#!/bin/bash
set -euo pipefail
source examples/franka_fast/runtime.sh
exec "$PY" -u examples/franka_fast/original_data.py render --index "$SLURM_ARRAY_TASK_ID" --task "$1"
