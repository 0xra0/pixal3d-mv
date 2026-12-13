#!/usr/bin/env bash
# MeshAxiom-Base geometry for the existing ComfyUI Python/ROCm environment.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_MESHAXIOM_ROOT:-"$here/dev/meshaxiom"}
repo="$root/MeshAxiom"
model="$root/MeshAxiom-Base"
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=b4306f101dbca5313c53916e2539a2229cd159d8
patch="$here/dev/patches/meshaxiom-low-vram.patch"

if [[ ! -d "$repo/.git" ]]; then
    mkdir -p "$repo"
    git -C "$repo" init -q
    git -C "$repo" remote add origin https://github.com/AlayaLab/MeshAxiom.git
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --depth 1 origin "$revision"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected MeshAxiom $revision in $repo. Set PA_MESHAXIOM_ROOT to a fresh directory." >&2
    exit 1
fi
if ! git -C "$repo" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$repo" apply "$patch"
fi

# Upstream's geometry extra pins a different torch series. Keep the rig's working GPU build.
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
"$python" - "$model" <<'PY'
import json
import sys
from pathlib import Path

if sys.version_info[:2] not in ((3, 11), (3, 12)):
    sys.exit("Set COMFY_PYTHON to a Python 3.11 or 3.12 environment with GPU PyTorch")
import einops, numba, rembg, torch, torchvision, trimesh
from huggingface_hub import snapshot_download
from transformers import AutoImageProcessor, AutoModel

model = Path(sys.argv[1])
snapshot_download("AlayaLab/MeshAxiom-Base", revision="72356cdea9cc77595b2a7dd3f26e77fa4f0f3c27",
                  local_dir=model, max_workers=3)
config = json.loads((model / "config.json").read_text())
config["runtime"]["geometry_worker_residency"] = "sequential"
(model / "config-sequential.json").write_text(json.dumps(config, indent=2) + "\n")
PY
"$python" -m meshaxiom.cli doctor --config "$model/config-sequential.json" \
    --operation geometry --verify-hashes --runtime-check
