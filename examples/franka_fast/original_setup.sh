#!/bin/bash
# Run from the repository root on a CUDA machine. Keep this separate from JAX.
set -euo pipefail
root=$PWD/work/original
mkdir -p "$root"
checkout() {
    local name=$1 commit=$2
    local dir=$root/$name
    if [[ ! -d $dir/.git ]]; then
        git init -q "$dir"
        git -C "$dir" fetch --depth=1 "https://github.com/SamratSahoo/$name.git" "$commit"
        GIT_LFS_SKIP_SMUDGE=1 git -C "$dir" checkout -q --detach FETCH_HEAD
    fi
    [[ $(git -C "$dir" rev-parse HEAD) == "$commit" ]]
    git -C "$dir" diff --quiet HEAD
}
checkout DATAFARM fd403ea6eb16163261a13439fe9bbc10a980f50d
checkout tiptop 013c27a48389db70208f9edb696d137dd5137f02
checkout cuTAMP 3a2e4d000339f7460f1989bde84d32b328ac92f9
checkout curobo 3a90ff49eee169d9636b2a679d98457a2592fb52
(
    cd "$root"
    sha256sum -c <<'WEIGHTS'
e31ef96b6ffc0af8ce890e8774b9b57d3fa6e91c48ba9125d1e3574219c30c5b  DATAFARM/encoder/checkpoints/encoder.pt
f29cdecea3f0e24dd3b49ae1b889e85047aad2f5d9b376d39e959e8499e3c4e5  cuTAMP/cutamp/posture_ref.npz
WEIGHTS
    cd tiptop
    export MAX_JOBS=${MAX_JOBS:-6}
    pixi install --frozen
    pixi run --frozen setup-planners
)
uv pip install --target "$root/sim" --python "$root/tiptop/.pixi/envs/default/bin/python" \
    --no-deps mujoco==3.17.0 glfw==2.11.1 pyopengl==4.0.0 absl-py==2.5.1 etils==1.15.0
