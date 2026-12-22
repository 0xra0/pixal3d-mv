#!/usr/bin/env bash
# Install Tencent Hunyuan3D-Part using the project's GPU PyTorch environment.
set -euo pipefail
if [[ $# -gt 1 || (${1:-} != "" && ${1:-} != --xpart) ]]; then
    echo "Usage: ./setup_hunyuanpart.sh [--xpart]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -m "${PA_HUNYUANPART_ROOT:-$here/dev/hunyuanpart}")
repo="$root/Hunyuan3D-Part"
base=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python}
revision=e96be065375438962375b55326416291342958a7
weights=677174466c53571e8bacd5050dff5948734a1a4d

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
        echo "Unexpected revision in $dest. Set PA_HUNYUANPART_ROOT to a fresh directory." >&2
        exit 1
    fi
}

clone_pinned "$repo" https://github.com/Tencent-Hunyuan/Hunyuan3D-Part.git "$revision"
patch="$here/dev/patches/hunyuanpart-inference.patch"
if ! git -C "$repo" apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
    git -C "$repo" apply --unidiff-zero "$patch"
fi

"$base" -m venv --system-site-packages "$root/.venv"
python="$root/.venv/bin/python"
export PYTHONPATH="$here:$repo/P3-SAM/demo:$repo/P3-SAM:$repo/XPart${PYTHONPATH:+:$PYTHONPATH}"
backend=$("$python" -c 'import torch; print("hip" if torch.version.hip else "cuda" if torch.version.cuda else "cpu")')
if [[ "$backend" == cpu ]]; then
    echo "Set COMFY_PYTHON to a PyTorch environment with ROCm or CUDA." >&2
    exit 1
fi
if [[ "$backend" == hip ]] && ! "$python" -c 'import spconv.pytorch' 2>/dev/null; then
    clone_pinned "$root/spconv_rocm" https://github.com/ZJLi2013/spconv_rocm.git 36172b6ac3fbed8320692ff6783cb2df4dc8e66d
    "$python" -m pip install --no-deps -e "$root/spconv_rocm"
fi

"$python" - "${1:-}" <<'PY'
import importlib.util
import subprocess
import sys

extra = sys.argv[1] == "--xpart"
packages = dict(fpsample="fpsample==1.0.2", addict="addict", timm="timm", sklearn="scikit-learn",
                trimesh="trimesh", numba="numba", safetensors="safetensors", huggingface_hub="huggingface_hub")
if extra:
    packages.update(pymeshlab="pymeshlab", skimage="scikit-image", diffusers="diffusers",
                    omegaconf="omegaconf", easydict="easydict", einops="einops")
missing = [pkg for name, pkg in packages.items() if importlib.util.find_spec(name) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
import flash_attn, spconv.pytorch, auto_mask
if extra:
    from partgen.partformer_pipeline import PartFormerPipeline
    from partgen.models.partformer_dit import PartFormerDITPlain
PY

HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 "$python" - "$root/weights" "$weights" "${1:-}" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

folder = Path(sys.argv[1])
files = ["p3sam/p3sam.safetensors"]
if sys.argv[3] == "--xpart":
    for key in ("conditioner", "shapevae", "model"):
        files.extend([f"{key}/config.json", f"{key}/{key}.safetensors"])
    files.append("scheduler/config.json")
snapshot_download("tencent/Hunyuan3D-Part", revision=sys.argv[2], allow_patterns=files, local_dir=folder, max_workers=4)
for name in files:
    if not (folder / name).is_file() or not (folder / name).stat().st_size:
        raise SystemExit(f"Missing {name}. Rerun setup with network access.")
PY
echo "Hunyuan3D-Part ready ($backend). Run pa.py hunyuanpart --help for usage."
