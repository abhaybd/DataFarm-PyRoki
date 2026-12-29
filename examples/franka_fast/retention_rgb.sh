#!/bin/bash
#SBATCH --job-name=rgb-test
#SBATCH --account=shahd
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=5
#SBATCH --mem=56G
#SBATCH --time=02:00:00
#SBATCH --output=logs/rgb-test-%A-%a
set -euo pipefail
source examples/franka_fast/runtime.sh
export JAX_PLATFORMS=cuda PYTHONPATH="$PWD/work/mj4-311:$PYTHONPATH"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.72
export LP_NUM_THREADS=4
if [[ $1 == classic ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
fi
renderer=$1
task=$2
shift 2
exec "$PY" -u examples/franka_fast/retention.py "$task" --renderer "$renderer" --scale 4 --output "rgb/$renderer" "$@"
