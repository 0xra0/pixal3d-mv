#!/usr/bin/env bash
# SUPRA-Tex image-to-3D for the rig's existing Pixal3D-GGUF ROCm environment.
# Pins the ComfyUI-SupraTex source (Python 3.12 / PyTorch 2.11 fixes) and downloads
# the SUPRA-Tex completion weights. External models (DINOv3, Pixal3D flows, MoGe,
# TRELLIS VAEs) are already on this rig under /mnt/ssd/ComfyUI/models.
#
# Full image-to-3D only. The Qwen material adapter needs ~33 GB of Qwen-Image-2.1
# in diffusers layout and is NOT downloaded here; use --albedo/--mra inputs to
# texture a mesh without it (lower material quality, but complete PBR output).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_SUPRATEX_ROOT:-"$here/dev/supra"}
repo="$root/comfy"
weights="$root/weights"
PYTHON=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
comfyrev=fcbd54aa212a6d7e9632defe99a2c3e2e50ceb61
# SUPRA-Tex release revision that supplies completion/ + configs.
hfrepo=supra3d/supra-tex
hfrev=1bc02eb969a8ed0f1418c2bbe1e409a8481f834c

if [[ ! -d "$repo/.git" ]]; then
    mkdir -p "$repo"
    git -C "$repo" init -q
    git -C "$repo" remote add origin https://github.com/thatname/ComfyUI-SupraTex.git
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --depth 1 origin "$comfyrev"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$comfyrev" ]]; then
    echo "Expected ComfyUI-SupraTex $comfyrev in $repo. Set PA_SUPRATEX_ROOT to a fresh directory." >&2
    exit 1
fi

# The local HIP nvdiffrast rasterizer writes an empty buffer. Build the
# torch-rdna2 Wave32 UV rasterizer so texture baking stays on the GPU.
"$PYTHON" "$here/dev/torch-rdna2/scripts/build_raster.py"

mkdir -p "$weights"
echo "Downloading SUPRA-Tex completion weights (~16 GB) into $weights (resumable)..."
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 "$PYTHON" - "$weights" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
dest = Path(sys.argv[1])
p = Path(snapshot_download(
    "supra3d/supra-tex",
    revision="1bc02eb969a8ed0f1418c2bbe1e409a8481f834c",
    allow_patterns=["completion/*", "pipeline.json", "configs/*"],
    local_dir=dest,
    max_workers=4,
))
print("weights ready:", p)
PY
echo "SUPRA-Tex ready: source $repo, weights $weights"
