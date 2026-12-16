#!/usr/bin/env bash
# Install Qualcomm SwiftTailor (garment-gen) for local text/image -> garment meshes.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -m "${PA_GARMENTGEN_ROOT:-$here/dev/garmentgen}")
repo="$root/garment-gen"
gc="$root/GarmentCode"
base=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python}
revision=59ff6cbd99ee649a1a2cb026c002eebe7ac3f0ff
gc_revision=d449629979028123a5c4dc9e732a2ec19b7fce31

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
        echo "Unexpected revision in $dest. Set PA_GARMENTGEN_ROOT to a fresh directory." >&2
        exit 1
    fi
}

clone_pinned "$repo" https://github.com/Qualcomm-AI-research/garment-gen.git "$revision"
clone_pinned "$gc" https://github.com/maria-korosteleva/GarmentCode.git "$gc_revision"
patch="$here/dev/patches/garmentgen-inference.patch"
if [[ -f "$patch" ]] && ! git -C "$repo" apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
    git -C "$repo" apply --unidiff-zero "$patch"
fi

"$base" -m venv --system-site-packages "$root/.venv"
python="$root/.venv/bin/python"
export SWIFTTAILOR_ROOT="$repo"
export PYTHONPATH="$here:$repo/src:$gc${PYTHONPATH:+:$PYTHONPATH}"
# Conda's older libexpat is loaded globally and hides XML_GetCurrentLineNumber64
# from the system fontconfig that CairoSVG needs. Preload the newer system copy.
export LD_PRELOAD="${LD_PRELOAD:+$LD_PRELOAD:}/usr/lib/libexpat.so.1"
backend=$("$python" -c 'import torch; print("hip" if torch.version.hip else "cuda" if torch.version.cuda else "cpu")')
if [[ "$backend" == cpu ]]; then
    echo "Set COMFY_PYTHON to a PyTorch environment with ROCm or CUDA." >&2
    exit 1
fi

# Upstream pins a CUDA-only wheel set. Inference needs no CUDA runtimes, Warp
# or DeepSpeed, so install only the Python dependencies into an isolated venv
# that inherits the rig's ROCm PyTorch and flash-attn build.
"$python" -m pip install -q \
    'transformers==4.54.0' 'tokenizers==0.21.2' sentencepiece 'accelerate==1.9.0' \
    'peft==0.16.0' 'safetensors==0.5.3' 'hydra-core==1.3.2' 'omegaconf==2.3.0' \
    'antlr4-python3-runtime==4.9.3' 'einops==0.8.1' 'timm==1.0.19' \
    'numpy<2' 'scipy==1.15.3' 'opencv-python==4.10.0.84' 'pillow==11.0.0' \
    'matplotlib==3.10.3' pandas scikit-image scikit-learn attrs tqdm termcolor \
    'requests==2.32.4' 'packaging==25.0' 'pydantic==2.11.7' 'PyYAML==6.0.2' \
    'regex==2024.11.6' 'filelock==3.13.1' 'networkx==3.3' 'sympy==1.13.1' \
    'huggingface-hub==0.34.1' libigl pyrender imagesize CairoSVG cairocffi \
    svgpathtools svgwrite tinycss2 cssselect2 webencodings defusedxml cgal
"$python" -m pip install -q --no-deps -e "$gc"
"$python" -m pip install -q --no-deps -e "$repo"

# Some dependency resolver runs drop a CUDA torch into the venv, shadowing the
# rig's ROCm build. Delete only files physically inside the venv.
venv_site=$("$python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
rm -rf "$venv_site"/torch "$venv_site"/torchgen "$venv_site"/torchvision \
    "$venv_site"/triton "$venv_site"/triton-*.dist-info \
    "$venv_site"/torch-*.dist-info "$venv_site"/torchvision-*.dist-info \
    "$venv_site"/nvidia_*.dist-info "$venv_site"/pynvml*.dist-info \
    "$venv_site"/nvidia

"$python" - <<'PY'
import importlib.util
import sys

import torch

for name in ('hydra', 'transformers', 'accelerate', 'peft', 'timm', 'igl', 'pyrender',
             'cairosvg', 'pygarment', 'swifttailor', 'trimesh'):
    if importlib.util.find_spec(name) is None:
        raise SystemExit(f"missing Python package {name}")
if not torch.cuda.is_available():
    raise SystemExit("SwiftTailor requires a visible AMD or NVIDIA GPU")
from swifttailor.garmentsewer.dpt import DPTGIM
from swifttailor.patternmaker.st_model import SwiftTailorForCausalLM
from pygarment.data_config import Properties
print("SwiftTailor imports OK on", torch.cuda.get_device_name(0))
PY

weights="$repo/weights"
release="https://github.com/Qualcomm-AI-research/garment-gen/releases/download/v1.0.0"
if [[ ! -s "$weights/patternmaker/model.safetensors" || ! -s "$weights/garmentsewer/dpt.pt" ]]; then
    echo "Downloading SwiftTailor weights (~8.6 GB)..."
    cd "$repo"
    for part in weights.tar.part-0{0..4}; do
        [[ -s "$part" ]] || curl -fL --retry 3 -C - -o "$part" "$release/$part"
    done
    cat weights.tar.part-* | tar -xf -
    rm -f weights.tar.part-*
fi
for name in weights/patternmaker/model.safetensors weights/patternmaker/config.json weights/garmentsewer/dpt.pt; do
    [[ -s "$repo/$name" ]] || { echo "Missing $name" >&2; exit 1; }
done

cache="$repo/cache/InternVL3-2B-Instruct"
if [[ ! -s "$cache/tokenizer_config.json" ]]; then
    HF_HUB_DISABLE_XET=1 "$python" - "$cache" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download('OpenGVLab/InternVL3-2B-Instruct', local_dir=sys.argv[1],
                  allow_patterns=['*.json', '*.py', '*.txt'], max_workers=4)
PY
fi
[[ -s "$cache/tokenizer_config.json" ]] || { echo "Missing InternVL tokenizer" >&2; exit 1; }
echo "garment-gen ready ($backend). Run pa.py garmentgen --help for usage."
