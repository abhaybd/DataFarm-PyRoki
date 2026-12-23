# Source from the staged experiment root.
set -euo pipefail
export PYTHONPATH="$PWD/cache/physics:$PWD/examples:$PWD/examples/franka_fast"
export MUJOCO_GL=egl LP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$PWD/../pi0-molmobot/cache/openpi}"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.93
export JAX_COMPILATION_CACHE_DIR="$PWD/cache/jax"
export XDG_CACHE_HOME="$PWD/cache"
export PY="${PY:-$PWD/../pi0-molmobot/bootstrap/.venv/bin/python}"
