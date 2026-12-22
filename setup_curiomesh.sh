#!/usr/bin/env bash
# CurioMesh's standalone TRIAD-Q quad remesher for the rig's ComfyUI Python.
# Clones the pinned source commit and builds the optional Rust speed core.
# pa.py curiomesh then retopologizes any GLB in one process, no Blender needed.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_CURIOMESH_ROOT:-"$here/dev/curiomesh"}
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=8b18fd05501ccee09a264985a543e3752f08b566

if [[ ! -d "$root/.git" ]]; then
    mkdir -p "$root"
    git -C "$root" init -q
    git -C "$root" remote add origin https://github.com/CurioCrafter/CurioMesh.git
fi
if ! git -C "$root" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$root" fetch --depth 1 origin "$revision"
    git -C "$root" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$root" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected CurioMesh $revision in $root. Set PA_CURIOMESH_ROOT to a fresh directory." >&2
    exit 1
fi

# The engine is pure numpy/scipy without the Rust core; that core makes big meshes practical.
# fast_simplification powers the QEM proxy step that shrinks a dense mesh before TRIAD-Q pairing.
if ! "$python" -c 'import fast_simplification' >/dev/null 2>&1; then
    "$python" -m pip install fast-simplification
fi
if ! "$python" -c 'import _curiomesh_turbo' >/dev/null 2>&1; then
    echo "Building the CurioMesh native core (cargo/maturin, ~1 min)..."
    (cd "$root/native" && "$python" -m pip install --no-build-isolation -e .)
fi

"$python" - "$root" <<'PY'
import sys
from pathlib import Path

if sys.version_info[:2] not in ((3, 10), (3, 11), (3, 12)):
    sys.exit("Set COMFY_PYTHON to a Python 3.10-3.12 environment")
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
import numpy, scipy, triadq
from triadq import topology
print(f"CurioMesh {triadq.__file__}")
print(f"  numpy {numpy.__version__}, scipy {scipy.__version__}, native core: {bool(topology._turbo)}")
PY
echo "CurioMesh ready: $root"
