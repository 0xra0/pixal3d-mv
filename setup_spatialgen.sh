#!/usr/bin/env bash
# Install SpatialGen inference assets into an isolated env (NVIDIA required for inference).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -m "${PA_SPATIALGEN_ROOT:-$here/dev/spatialgen}")
repo="$root/SpatialGen"
base=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python}
revision=677c1168b359b00ae4a64a58783bc71048aabcdd

if [[ ! -d "$repo/.git" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/manycore-research/SpatialGen.git
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --depth 1 origin "$revision"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$revision" ]]; then
    echo "Unexpected revision in $repo. Set PA_SPATIALGEN_ROOT to a fresh directory." >&2
    exit 1
fi

"$base" -m venv --system-site-packages "$root/.venv"
python="$root/.venv/bin/python"
# The base env already supplies torch, torchvision, diffusers and transformers;
# never let pip replace them. pytorch3d/xformers/diff-gaussian-rasterization are
# CUDA builds and are not installed here (see the README).
venv_site=$("$python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
rm -rf "$venv_site"/torch "$venv_site"/torchgen "$venv_site"/torchvision \
    "$venv_site"/triton "$venv_site"/triton-*.dist-info \
    "$venv_site"/torch-*.dist-info "$venv_site"/torchvision-*.dist-info

"$python" -m pip install -q \
    omegaconf einops safetensors lpips plyfile imageio imageio-ffmpeg \
    loguru icecream recordclass diptest mapbox-earcut jaxtyping tensorboard image-reward \
    'git+https://github.com/openai/CLIP.git'

if [[ ${PA_SPATIALGEN_SKIP_WEIGHTS:-0} != 1 ]]; then
    echo "Downloading SpatialGen-1.0 weights (~3 GB)..."
    HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 "$python" - "$root/spatialgen_ckpts" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download('manycore-research/SpatialGen-1.0', local_dir=sys.argv[1], max_workers=4)
PY
fi

if [[ ${PA_SPATIALGEN_SKIP_DATA:-0} != 1 ]]; then
    echo "Downloading the SpatialGen test set (~1.3 GB)..."
    HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 "$python" - "$root" <<'PY'
from pathlib import Path
import sys
import zipfile
from huggingface_hub import hf_hub_download

root = Path(sys.argv[1])
archive = hf_hub_download('manycore-research/SpatialGen-Testset', 'scenes.zip',
                          repo_type='dataset', local_dir=root / 'data')
captions = hf_hub_download('manycore-research/SpatialGen-Testset',
                           'test_split_caption.jsonl', repo_type='dataset',
                           local_dir=root / 'data')
target = root / 'SpatialGen-Testset'
if not (target / 'scene_00000').is_dir():
    # zipfile.extractall has no `filter` before Python 3.14; apply the data-filter
    # rules ourselves so a hostile archive cannot escape the extraction root.
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = info.filename
            if (name.startswith('/') or '\\' in name or '..' in Path(name).parts
                    or (info.external_attr >> 16) & 0o170000 in (0o120000, 0o140000)):
                raise SystemExit(f'refusing unsafe archive entry: {name}')
            zf.extract(info, target)
(target / 'test_split_caption.jsonl').write_bytes(Path(captions).read_bytes())
print('test set:', target, len(list(target.glob('scene_*'))), 'scenes')
PY
fi

"$python" - "$root" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1]).resolve()
repo = root / 'SpatialGen'
required = [repo / 'src/inference_sd.py', repo / 'configs/test_spatialgen_sd21.yaml',
            root / 'spatialgen_ckpts/unet/diffusion_pytorch_model.safetensors',
            root / 'spatialgen_ckpts/scm_vae/diffusion_pytorch_model.safetensors',
            root / 'SpatialGen-Testset/scene_00000/cameras.json']
missing = [str(p) for p in required if not p.is_file()]
if missing:
    raise SystemExit('missing: ' + ', '.join(missing))
print('SpatialGen assets ready')
PY
echo "Note: inference needs an NVIDIA GPU with pytorch3d, xformers and diff-gaussian-rasterization;"
echo "those CUDA extensions are not installed on this ROCm host. Run pa.py spatialgen --help for usage."
