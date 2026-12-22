#!/usr/bin/env bash
# LATO.2 (LoHhhha/LATO.2) mesh generation for the rig's ROCm gfx1030 GPU.
# Clones the pinned upstream source, installs a HIP spconv-compatible sparse
# backend into the ComfyUI env, and downloads the pinned HF checkpoints plus
# the DINOv2 encoder that conditions V-Flow.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_LATO2_ROOT:-"$here/dev/lato2"}
repo="$root"
deps="$root/deps/spconv_rocm"
ckpt="$root/ckpt"
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=650b48fb1257c83ec1358f0c9f1d95d5cb9c7468
spconv_revision=36172b6ac3fbed8320692ff6783cb2df4dc8e66d
hf_revision=c6d7893da011f279325d81d63ac30820f6706f80

clone_pinned() {
    local path=$1 url=$2 rev=$3
    if [[ ! -d "$path/.git" ]]; then
        mkdir -p "$path"
        git -C "$path" init -q
        git -C "$path" remote add origin "$url"
    fi
    if ! git -C "$path" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$path" fetch --depth 1 origin "$rev"
        git -C "$path" checkout --detach FETCH_HEAD
    fi
    if [[ $(git -C "$path" rev-parse HEAD) != "$rev" ]]; then
        echo "Unexpected revision in $path; set PA_LATO2_ROOT to a fresh directory." >&2
        exit 1
    fi
}

clone_pinned "$repo" https://github.com/LoHhhha/LATO.2.git "$revision"
clone_pinned "$deps" https://github.com/ZJLi2013/spconv_rocm.git "$spconv_revision"

# The upstream setup script has no ROCm wheels for spconv/torch-scatter.
# This fork provides the same spconv.pytorch API with JIT-compiled HIP kernels;
# lato2_compat.py supplies the include paths its JIT needs on this rig.
"$python" - <<'PY' 2>/dev/null || {
import spconv.pytorch as spconv
from pathlib import Path
assert (Path(spconv.__file__).parent.parent / 'csrc_hip' / 'indice_pairs_api.cpp').is_file()
PY
    echo "Installing spconv-rocm into $python ..."
    # Editable install is required: the HIP kernel sources are read at JIT time.
    (cd "$deps" && "$python" -m pip install --no-deps -e .)
}

mkdir -p "$ckpt"
echo "Downloading LATO.2 checkpoints (~3.6 GB) into $ckpt (resumable)..."
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 "$python" - "$ckpt" "$hf_revision" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

dest = Path(sys.argv[1])
p = snapshot_download(
    "0x4c48/LATO.2", revision=sys.argv[2], allow_patterns=["*.pt"],
    local_dir=dest, max_workers=4,
)
print("checkpoints ready:", p)
PY

# Image-to-mesh extras: TRELLIS sparse-structure stage + BiRefNet matting.
echo "Downloading image2mesh extras (~1.7 GB) ..."
"$python" - "$ckpt" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

dest = Path(sys.argv[1])
for name in ("ss_flow_img_dit_L_16l8_fp16", "ss_dec_conv3d_16l8_fp16"):
    for ext in ("json", "safetensors"):
        hf_hub_download("microsoft/TRELLIS-image-large", f"ckpts/{name}.{ext}",
                        revision="25e0d31ffbebe4b5a97464dd851910efc3002d96",
                        local_dir=dest / "trellis")
snapshot_download("ZhengPeng7/BiRefNet",
                  revision="e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
                  allow_patterns=["*.json", "*.py", "*.safetensors"],
                  local_dir=dest / "rembg" / "BiRefNet")
print("image2mesh extras ready")
PY

# Torch.hub caches the model code and weight so inference needs no network.
echo "Caching DINOv2 encoder (~1.1 GB) into $ckpt/dinov2 ..."
PYTHONPATH="$here:${PYTHONPATH:-}" SSL_CERT_FILE=${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt} "$python" - "$ckpt/dinov2" <<'PY'
import os, sys
from pathlib import Path
root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
import torch
from lato2_compat import install

install()
import torch.hub

name = "dinov2_vitl14_reg"  # vflow.pt config dino_version
local = root / "facebookresearch_dinov2_main"
if not local.is_dir():
    torch.hub.load("facebookresearch/dinov2", name, source="github", pretrained=True)
    print("downloaded DINOv2 source to", torch.hub.get_dir())
else:
    torch.hub.load(str(local), name, source="local", pretrained=True)
print("DINOv2 cache ready:", root)
PY

echo "LATO.2 ready: source $repo, checkpoints $ckpt"
