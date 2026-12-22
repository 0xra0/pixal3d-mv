#!/usr/bin/env bash
# Install MatLat for local mesh-to-PBR-texture generation on ROCm.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -m "${PA_MATLAT_ROOT:-$here/dev/matlat}")
repo="$root/MatLat"
base=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python}
revision=a0ce5d359bb58cad503099d109955b1c88dbab05

if [[ ! -d "$repo/.git" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/KAIST-Visual-AI-Group/MatLat.git
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --depth 1 origin "$revision"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$revision" ]]; then
    echo "Unexpected revision in $repo. Set PA_MATLAT_ROOT to a fresh directory." >&2
    exit 1
fi
patch="$here/dev/patches/matlat-inference.patch"
if ! git -C "$repo" apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
    git -C "$repo" apply --unidiff-zero "$patch"
fi

"$base" -m venv --system-site-packages "$root/.venv"
python="$root/.venv/bin/python"
export PYTHONPATH="$here:$repo${PYTHONPATH:+:$PYTHONPATH}"
# Conda's nvdiffrast / torch must come from the base env, never a pip wheel.
venv_site=$("$python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
rm -rf "$venv_site"/torch "$venv_site"/torchgen "$venv_site"/torchvision \
    "$venv_site"/triton "$venv_site"/triton-*.dist-info \
    "$venv_site"/nvdiffrast "$venv_site"/nvdiffrast-*.dist-info \
    "$venv_site"/torch-*.dist-info "$venv_site"/torchvision-*.dist-info

# Upstream pins diffusers <0.36, but 0.35/0.36 import torchao's NF4Tensor
# unconditionally and break with this env's torchao; 0.37 is the first that
# tolerates it. The ComfyUI base has 0.38, which also works.
"$python" -m pip install -q \
    'diffusers==0.37.0' 'transformers>=4.57,<4.58' \
    sentencepiece webdataset gltflib OpenEXR wandb multiprocess
# CV-CUDA is NVIDIA-only; the patch uses the OpenCV UV-padding fallback on ROCm.

"$python" - <<'PY'
import importlib.util
import torch
import nvdiffrast.torch as dr
for name in ('diffusers', 'transformers', 'webdataset', 'gltflib', 'OpenEXR',
             'cv2', 'triton', 'spandrel', 'xatlas', 'peft', 'safetensors'):
    if importlib.util.find_spec(name) is None:
        raise SystemExit(f'missing Python package {name}')
dr.RasterizeCudaContext(device='cuda')
import inference
from mcgen.utils.texturing.cv_ops import inpaint_cvc
if importlib.util.find_spec('cvcuda') is None and inpaint_cvc.__module__.endswith('cv_ops'):
    print('CV-CUDA absent: using OpenCV UV-padding fallback')
print('MatLat imports OK on', torch.cuda.get_device_name(0))
PY

if [[ ${PA_MATLAT_SKIP_WEIGHTS:-0} != 1 ]]; then
    echo "Downloading MatVAE and MatDiff checkpoints (~5.7 GB)..."
    HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 "$python" - "$repo/checkpoints" <<'PY'
import sys
from huggingface_hub import snapshot_download
folder = sys.argv[1]
snapshot_download('32V/MatLat', local_dir=folder, revision='v1.0.0', max_workers=4,
                  allow_patterns=['matvae_v.ours.pt', 'matdiff_v.ours.safetensors'])
PY
    echo "Downloading texture post-processing checkpoints..."
    "$python" - "$repo/checkpoints" <<'PY'
import sys
from pathlib import Path
import requests
folder = Path(sys.argv[1])
files = {
    'RealESRGAN_x2plus.pth': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth',
    'big-lama.pt': 'https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt',
}
for name, url in files.items():
    target = folder / name
    if not target.is_file() or target.stat().st_size < 1_000_000:
        with requests.get(url, stream=True, timeout=300) as src:
            src.raise_for_status()
            with open(target.with_suffix('.part'), 'wb') as dst:
                for chunk in src.iter_content(1 << 20):
                    dst.write(chunk)
        target.with_suffix('.part').replace(target)
    print(name, f'{target.stat().st_size / 1e6:.1f} MB')
PY
fi

if [[ ${PA_MATLAT_SKIP_SD35:-0} != 1 ]]; then
    echo "Downloading SD3.5-medium components (~16 GB)..."
    HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 "$python" - \
        "$repo/sd35" "${PA_MATLAT_SD35_REPO:-adamo1139/stable-diffusion-3.5-medium-ungated}" <<'PY'
import sys
from huggingface_hub import snapshot_download
patterns = [
    'transformer/config.json', 'transformer/diffusion_pytorch_model.safetensors',
    'scheduler/scheduler_config.json',
    'tokenizer/*', 'tokenizer_2/*', 'tokenizer_3/*',
    'text_encoder/config.json', 'text_encoder/model.safetensors',
    'text_encoder_2/config.json', 'text_encoder_2/model.safetensors',
    'text_encoder_3/config.json', 'text_encoder_3/model-00001-of-00002.safetensors',
    'text_encoder_3/model-00002-of-00002.safetensors', 'text_encoder_3/model.safetensors.index.json',
    'vae/diffusion_pytorch_model.safetensors',
]
snapshot_download(sys.argv[2], local_dir=sys.argv[1],
                  allow_patterns=patterns, max_workers=4)
PY
    # Upstream's local VAE dir ships only a config; give it the released weights.
    cp -n "$repo/sd35/vae/diffusion_pytorch_model.safetensors" \
        "$repo/vae_sd35/diffusion_pytorch_model.safetensors"
    echo "Caching null prompt embeddings (CPU)..."
    (cd "$repo" && HF_HUB_OFFLINE=1 PA_MATLAT_CPU_TEXT=1 "$python" \
        tools/calculate_prompt_embeds.py --tag null --prompts "" \
        --sd-model "$repo/sd35" --device cpu --dtype float32 \
        --out-dir precomputed_tensors)
fi

echo "MatLat ready ($( "$python" -c 'import torch; print("hip" if torch.version.hip else "cuda")'))."
echo "Run pa.py matlat --help for usage. The runner keeps SD3.5 text encoders on CPU"
echo "by default so the diffusion transformer fits on 16-20 GB GPUs."
