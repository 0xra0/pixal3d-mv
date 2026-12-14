#!/usr/bin/env bash
# Verify the ComfyUI-HY-Motion1 wrapper, its local weights and its Python dependencies.
# The Tencent upstream CLI is reference code; this rig uses the already-installed ComfyUI
# wrapper, whose GGUF text encoder and CPU offload fit 16 GB VRAM.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
comfy=${COMFY_DIR:-/mnt/ssd/ComfyUI}
pack=${PA_HYMOTION_PACK:-"$comfy/custom_nodes/ComfyUI-HY-Motion1"}
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=60843a4d631efa3989b5c512ae547f996c30dcc3

if [[ ! -f "$pack/nodes.py" ]]; then
    echo "Installing ComfyUI-HY-Motion1 into $pack ..."
    mkdir -p "$(dirname "$pack")"
    git init -q "$pack"
    git -C "$pack" remote add origin https://github.com/jtydhr88/ComfyUI-HY-Motion1.git 2>/dev/null || true
    git -C "$pack" fetch --depth 1 origin "$revision"
    git -C "$pack" checkout --detach FETCH_HEAD
fi
have=$(git -C "$pack" rev-parse HEAD 2>/dev/null || echo none)
if [[ "$have" != "$revision" ]]; then
    echo "Warning: $pack is at $have, pinned $revision. Continuing with the installed revision." >&2
fi

"$python" -c 'import torchdiffeq, transforms3d, omegaconf, pygltflib, fbx' 2>/dev/null || \
    "$python" -m pip install -r "$pack/requirements.txt"

base=${PA_HYMOTION_MODELS:-"$comfy/models/HY-Motion/ckpts"}
lite="$base/tencent/HY-Motion-1.0-Lite"
for f in "$lite/config.yml" "$lite/latest.ckpt"; do
    [[ -f "$f" ]] || { echo "Missing $f - download tencent/HY-Motion-1.0 into $base/tencent" >&2; exit 1; }
done
[[ -d "$base/clip-vit-large-patch14" ]] || { echo "Missing CLIP encoder at $base/clip-vit-large-patch14" >&2; exit 1; }
if ! compgen -G "$base/GGUF/*.gguf" >/dev/null && [[ ! -d "$base/Qwen3-8B" ]]; then
    echo "Missing Qwen3 text encoder: place Qwen3-8B-Q4_K_M.gguf in $base/GGUF" >&2
    exit 1
fi

echo "ComfyUI-HY-Motion1 ready at $pack (revision $have)."
echo "Restart ComfyUI to register its nodes, then: $here/pa.py hymotion <name> \"<motion>\""
