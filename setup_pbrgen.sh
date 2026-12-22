#!/bin/bash
# One-time setup for `pa.py pbrgen`: pin the AI-free ComfyUI PBR Material Generator source.
# No model weights, no GPU requirements, no ComfyUI restart needed — the maps are pure
# torch tensor math, run standalone in the ComfyUI conda env by pbrgen_runner.py.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
root=$HERE/dev/pbrgen
revision=5f425fc85995a511a31b3f7ab9db760687a760ac
PY=/mnt/ssd/conda-envs/ComfyUI/bin/python

if [[ ! -d "$root/.git" ]]; then
    mkdir -p "$root"
    git -C "$root" init -q
    git -C "$root" remote add origin https://github.com/aimpowerment/ComfyUI-PBR-Material-Generator.git
fi
if ! git -C "$root" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$root" fetch --depth 1 origin "$revision"
    git -C "$root" checkout --detach FETCH_HEAD
fi
read -r have < <(git -C "$root" rev-parse HEAD)
if [[ "$have" != "$revision" ]]; then
    echo "pbrgen source at $have, expected $revision - update setup_pbrgen.sh" >&2
    exit 1
fi

if ! "$PY" -c 'import torch, numpy, PIL' >/dev/null 2>&1; then
    echo "ComfyUI env missing torch/numpy/Pillow - install the ComfyUI env first" >&2
    exit 1
fi
echo "PBR Material Generator ready: $root"
