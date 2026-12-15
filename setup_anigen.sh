#!/usr/bin/env bash
# Install VAST-AI AniGen inference with the current GPU PyTorch build.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${PA_ANIGEN_ROOT:-"$here/dev/anigen"}
root=$(realpath -m "$root")
repo="$root/AniGen"
if [[ $# -gt 1 || (${1:-} != "" && $1 != --all-flows) ]]; then
    echo "Usage: ./setup_anigen.sh [--all-flows]" >&2
    exit 2
fi
python=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python3.12}
revision=c49db3d6b466537a02ccf2286688903d77af7e4f
hf_revision=53af954e283b42fcd8d3739a43514196f8093d10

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
        echo "Unexpected revision in $path; set PA_ANIGEN_ROOT to a fresh directory." >&2
        exit 1
    fi
}

clone_pinned "$repo" https://github.com/VAST-AI-Research/AniGen.git "$revision"

clone_pinned "$repo/extensions/DSINE-hub" https://github.com/hugoycj/DSINE-hub.git a6b7d253d515f57404002da58f0c61e90d0387a3

"$python" -m venv --system-site-packages "$root/.venv"
venv_py="$root/.venv/bin/python"
backend=$("$venv_py" -c 'import torch; print("hip" if torch.version.hip else "cuda" if torch.version.cuda else "cpu")')
export PYTHONPATH="$repo:$here${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$root/torch"
if [[ "$backend" == hip ]]; then
    # Reuse the ComfyUI ROCm stack. Only install additional packages into this venv.
    "$venv_py" - <<'PY'
import importlib.util
import subprocess
import sys

# Resolving the whole inherited ComfyUI stack can shadow its working NumPy.
packages = ["geffnet", "open3d", "xatlas", "plyfile", "pygltflib", "easydict", "rembg", "onnxruntime"]
missing = [name for name in packages if importlib.util.find_spec(name) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
PY
    if ! "$venv_py" -c 'import spconv.pytorch' 2>/dev/null; then
        deps="$root/spconv_rocm"
        clone_pinned "$deps" https://github.com/ZJLi2013/spconv_rocm.git 36172b6ac3fbed8320692ff6783cb2df4dc8e66d
        "$venv_py" -m pip install --no-deps -e "$deps"
    fi
    patch="$here/dev/patches/anigen-rocm.patch"
    if ! git -C "$repo" apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
        git -C "$repo" apply --unidiff-zero "$patch"
    fi
    "$venv_py" -c 'import spconv.pytorch, flash_attn, open3d, geffnet'
elif [[ "$backend" == cuda ]]; then
    (cd "$repo" && VIRTUAL_ENV="$root/.venv" ANIGEN_PYTHON="$venv_py" bash -c '. ./setup.sh --basic --flash-attn')
else
    echo "Set COMFY_PYTHON to a Python installation with ROCm or CUDA PyTorch." >&2
    exit 1
fi
(cd "$repo" && "$venv_py" example.py --help >/dev/null)

# Training encoders and VGG are not used by the image pipeline.
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 "$venv_py" - "$repo" "$hf_revision" "${1:-}" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(sys.argv[1])
flows = ["ss_flow_solo", "slat_flow_auto"]
if sys.argv[3] == "--all-flows":
    flows.extend(["ss_flow_duet", "ss_flow_epic", "slat_flow_control"])
required = ["ckpts/dinov2/hubconf.py", "ckpts/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
            "ckpts/dsine/dsine.pt", "ckpts/dsine/tf_efficientnet_b5_ap-9e82fae8.pth"]
for model in [*flows, "ss_dae", "slat_dae"]:
    name = "denoiser.pt" if model in flows else "decoder_final.pt"
    required.extend([f"ckpts/anigen/{model}/config.json", f"ckpts/anigen/{model}/ckpts/{name}"])
snapshot_download("VAST-AI/AniGen", revision=sys.argv[2], allow_patterns=[*required, "ckpts/dinov2/*"],
                  local_dir=root, max_workers=5)
# The Hub can return an incomplete local directory when offline.
for name in required:
    if not (root / name).is_file() or not (root / name).stat().st_size:
        raise SystemExit(f"Missing AniGen file {name}. Rerun setup with network access.")
PY
# geffnet looks for this DSINE backbone in the torch hub cache.
name=tf_efficientnet_b5_ap-9e82fae8.pth
mkdir -p "$TORCH_HOME/hub/checkpoints"
ln -sfn "$repo/ckpts/dsine/$name" "$TORCH_HOME/hub/checkpoints/$name"
echo "AniGen ready ($backend). Run: pa.py anigen owl $repo/assets/cond_images/owl.png"
