#!/usr/bin/env bash
# Install cuacd's GPU convex decomposition CLI into an isolated venv.
# Inference needs an NVIDIA driver (libcuda.so.1); kernels ship pre-compiled.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -m "${PA_CUACD_ROOT:-$here/dev/cuacd}")
repo="$root/cuacd-src"
base=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python}
revision=8aa697953cf00d97bd84af61c330dadc42f99383

if [[ ! -d "$repo/.git" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/eliphatfs/cuacd.git
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --depth 1 origin "$revision"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$revision" ]]; then
    echo "Unexpected revision in $repo. Set PA_CUACD_ROOT to a fresh directory." >&2
    exit 1
fi

"$base" -m venv --system-site-packages "$root/.venv"
python="$root/.venv/bin/python"
"$python" -m pip install -q cuacd

"$python" - "$root" <<'PY'
import ctypes.util
import sys
from pathlib import Path

root = Path(sys.argv[1])
if not (root / "cuacd-src" / "README.md").is_file():
    sys.exit("missing pinned cuacd source")
print("cuacd source:", root / "cuacd-src")
if ctypes.util.find_library("cuda") is None:
    print("WARNING: no libcuda.so.1 found. The cuacd CLI needs an NVIDIA driver;")
    print("         staging works here, but decomposition must run on an NVIDIA host.")
PY
echo "Note: cuacd requires an NVIDIA GPU (sm_70+). pa.py cuacd runs on an NVIDIA host."
