#!/bin/bash
# Use only for generation with the upstream planner. The port uses the usual JAX environment.
set -euo pipefail
root=$PWD/work/original
export CONDA_PREFIX="$root/tiptop/.pixi/envs/default"
export PATH="$CONDA_PREFIX/bin:$PATH" CUDA_HOME="$CONDA_PREFIX"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/examples:$PWD/examples/franka_fast:$root/sim:$root/cuTAMP:$root/tiptop:$root/curobo/src"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$CONDA_PREFIX/bin/python" -u examples/franka_fast/original_data.py generate "$@"
