#!/usr/bin/env bash
# Install MeshAnythingV2 with its pinned dependencies and inference weights.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -m "${PA_MESHANYTHINGV2_ROOT:-$here/dev/meshanythingv2}")
repo="$root/MeshAnythingV2"
base=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python}
revision=461d3b6ed750ab3443281b2e4a0e30e8ee98097e
weights_revision=eaa7704d9d0c58456ab415e880e3fb82db9b3c81

clone_pinned() {
    local dest=$1 url=$2 rev=$3
    if [[ ! -d "$dest/.git" ]]; then
        git init -q "$dest"
        git -C "$dest" remote add origin "$url"
    fi
    if ! git -C "$dest" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$dest" fetch --depth 1 origin "$rev"
        git -C "$dest" checkout --detach FETCH_HEAD
    fi
    if [[ $(git -C "$dest" rev-parse HEAD) != "$rev" ]]; then
        echo "Unexpected revision in $dest. Set PA_MESHANYTHINGV2_ROOT to a fresh directory." >&2
        exit 1
    fi
}

clone_pinned "$repo" https://github.com/buaacyw/MeshAnythingV2.git "$revision"
patch="$here/dev/patches/meshanythingv2-inference.patch"
if ! git -C "$repo" apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
    git -C "$repo" apply --unidiff-zero "$patch"
fi

"$base" -m venv --system-site-packages "$root/.venv"
python="$root/.venv/bin/python"
export PYTHONPATH="$here:$repo${PYTHONPATH:+:$PYTHONPATH}"
backend=$("$python" -c 'import torch; print("hip" if torch.version.hip else "cuda" if torch.version.cuda else "cpu")')
if [[ "$backend" == cpu ]]; then
    echo "Set COMFY_PYTHON to a PyTorch environment with ROCm or CUDA." >&2
    exit 1
fi

# Upstream is written against transformers 4.39.3; newer releases removed
# to_bettertransformer and changed the generate() signature. Keep those pins
# in the isolated venv so the rig's system Transformers stays untouched.
"$python" -m pip install -q \
    'transformers==4.39.3' 'accelerate==0.28.0' 'numpy==1.26.4' \
    'einops==0.8.2' einx mesh2sdf 'omegaconf>=2.3' 'optimum==1.18.0' 'huggingface_hub>=0.20'

"$python" - <<'PY'
import importlib.util
import sys
import torch

for name in ('accelerate', 'einops', 'einx', 'mesh2sdf', 'omegaconf', 'optimum', 'skimage', 'trimesh', 'flash_attn'):
    if importlib.util.find_spec(name) is None:
        raise SystemExit(f"missing Python package {name}")
if not torch.cuda.is_available():
    raise SystemExit("MeshAnythingV2 requires a visible AMD or NVIDIA GPU")
from MeshAnything.models.meshanything_v2 import MeshAnythingV2
from mesh_to_pc import process_mesh_to_pc
print("MeshAnythingV2 imports OK on", torch.cuda.get_device_name(0))
PY

HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 "$python" - "$root/weights" "$weights_revision" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import hf_hub_download, snapshot_download

folder = Path(sys.argv[1])
files = ['config.json', 'model.safetensors']
snapshot_download('Yiwen-ntu/meshanythingv2', revision=sys.argv[2], allow_patterns=files,
                  local_dir=folder, max_workers=4)
for name in files:
    path = folder / name
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"Missing {name}. Rerun setup with network access.")
# ShapeOPTConfig is built from the OPT-350M config; cache it so inference can
# run completely offline.
location = hf_hub_download('facebook/opt-350m', 'config.json')
print('cached', location)
PY
echo "MeshAnythingV2 ready ($backend). Run pa.py meshanythingv2 --help for usage."
