#!/usr/bin/env bash
# Build WTiVo PR #7's Linux modules with BoomerCyb's HIP graph solver.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_WTIVO_ROOT:-"$here/dev/wtivo"}
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python}
comfy=${COMFY_DIR:-/mnt/ssd/ComfyUI}
export ROCM_HOME=${ROCM_HOME:-/opt/rocm}
export PATH="$ROCM_HOME/bin:$PATH" CXX=${CXX:-clang++} MAX_JOBS=${MAX_JOBS:-2}
mkdir -p "$root"
root=$(cd "$root" && pwd)

checkout() {
    local folder="$root/$1" origin="https://github.com/$2.git" revision="$3"
    if [[ ! -d "$folder/.git" ]]; then
        git init -q "$folder"
        git -C "$folder" remote add origin "$origin"
        git -C "$folder" config remote.origin.promisor true
        git -C "$folder" config remote.origin.partialclonefilter blob:none
        if [[ $1 == WTiVo ]]; then
            git -C "$folder" sparse-checkout set --no-cone '/*' '!/build/' '!/examples/' '!/assets/' '!/images/' '!/__pycache__/'
        fi
    fi
    if ! git -C "$folder" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$folder" fetch --depth 1 --filter=blob:none origin "$revision"
        git -C "$folder" checkout --detach FETCH_HEAD
    fi
    if [[ $(git -C "$folder" rev-parse HEAD) != "$revision" ]]; then
        echo "Expected $1 $revision. Set PA_WTIVO_ROOT to a fresh directory." >&2
        exit 1
    fi
}

checkout WTiVo Mstafa-awad/WTiVo-WatertightVoxel-ComfyuiNode 16ee7104e73efb0444d1c7369ae96e7eb29517de
checkout amd BoomerCyb/ComfyUI-WTiVo-WatertightVoxel-AMD ab9a46f3124ff50aea8423f670d79edde99d80de
checkout pixel pixelartistry/PixelArtistry-Watertight-Meshes be44271acfc93ff7a11df00915d0f5857c7bd0e2

cd "$root/WTiVo"
patch="$here/dev/patches/wtivo-components.patch"
if ! git apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
    git apply --unidiff-zero "$patch"
fi
cmake -S . -B _cmake_build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$python" -DCMAKE_CXX_COMPILER="$CXX"
cmake --build _cmake_build --parallel "$MAX_JOBS"

"$python" -u - <<'PY'
import os
from pathlib import Path
import shutil
import sys

import torch
import trimesh
from torch.utils.cpp_extension import load

if not torch.version.hip or not torch.cuda.is_available():
    sys.exit("WTiVo requires ROCm PyTorch with a visible AMD GPU")
os.environ.setdefault("PYTORCH_ROCM_ARCH", torch.cuda.get_device_properties(0).gcnArchName.split(":")[0])
src = Path("../amd/native/gpupr").resolve()
out = Path(".build/gpupr").resolve()
out.mkdir(parents=True, exist_ok=True)
module = load(
    name="wtivo_gpupr",
    sources=[str(src / "wtivo_gpupr_bindings.cpp"), str(src / "gpu_push_relabel_fast.cu")],
    build_directory=str(out), with_cuda=True,
    extra_include_paths=[str(Path(torch.__file__).parent / "include")],
    extra_cflags=["-O2"], extra_cuda_cflags=["-O3", "-std=c++20", "-fno-fast-math"],
)
shutil.copy2(module.__file__, "build/wtivo_gpupr.so")
sys.path.insert(0, "build")
import wtivo_core, wtivo_vdb
print("WTiVo built for", os.environ["PYTORCH_ROCM_ARCH"])
PY

node="$comfy/custom_nodes/WTiVo"
if [[ -d "$comfy/custom_nodes" ]]; then
    if [[ ! -e "$node" && ! -L "$node" ]]; then
        ln -s "$root/WTiVo" "$node"
    elif [[ ! "$node" -ef "$root/WTiVo" ]]; then
        echo "Leaving existing $node untouched. The CLI uses $root/WTiVo." >&2
        exit 1
    fi
    # Load3D requires preview buffers even when the graph only reads the file.
    mkdir -p "$comfy/input/3d"
    if [[ ! -e "$comfy/input/blank64.png" ]]; then
        "$python" -c 'import sys; from PIL import Image; Image.new("RGB", (64, 64)).save(sys.argv[1])' "$comfy/input/blank64.png"
    fi
    echo "Restart ComfyUI to load $node"
fi
echo "Ready for pa.py watertight. PixelArtistry reference workflows in $root/pixel/workflows"
