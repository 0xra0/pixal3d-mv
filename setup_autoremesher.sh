#!/usr/bin/env bash
# Build AutoRemesher's CPU CLI using system Qt and TBB.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_AUTOREMESHER_ROOT:-"$here/dev/autoremesher"}
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=1068b15b6297fe530ff4f86a403e1b1365be322e
qmake=${QMAKE:-$(command -v qmake-qt5 || command -v qmake || echo qmake6)}
"$python" -c 'import numpy, scipy, trimesh'
if ! "$python" -c 'import fast_simplification' 2>/dev/null; then
    "$python" -m pip install fast-simplification
fi
if [[ ! -d "$root/src/.git" ]]; then
    git init -q "$root/src"
    git -C "$root/src" remote add origin https://github.com/huxingyi/autoremesher.git
fi
if ! git -C "$root/src" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$root/src" fetch --depth 1 origin "$revision"
    git -C "$root/src" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$root/src" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected AutoRemesher $revision. Set PA_AUTOREMESHER_ROOT to a fresh directory." >&2
    exit 1
fi

mkdir -p "$root/build"
cd "$root/build"
"$qmake" ../src/autoremesher.pro
make -j"${MAX_JOBS:-4}"
QT_QPA_PLATFORM=offscreen ./autoremesher --help | grep -- '--target-quads'
echo "Ready for pa.py autoremesher"
