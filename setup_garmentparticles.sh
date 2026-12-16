#!/usr/bin/env bash
# Install GarmentParticles for local two-stage garment generation on ROCm.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -m "${PA_GARMENTPARTICLES_ROOT:-$here/dev/garmentparticles}")
repo="$root/GarmentParticles"
base=${COMFY_PYTHON:-/mnt/ssd/conda-envs/ComfyUI/bin/python}
revision=328e9735a46b7638cf6f0348a85c5a146b16cd69

if [[ ! -d "$repo/.git" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/garment-particles/GarmentParticles.git
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --depth 1 origin "$revision"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$revision" ]]; then
    echo "Unexpected revision in $repo. Set PA_GARMENTPARTICLES_ROOT to a fresh directory." >&2
    exit 1
fi
patch="$here/dev/patches/garmentparticles-inference.patch"
if ! git -C "$repo" apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
    git -C "$repo" apply --unidiff-zero "$patch"
fi

"$base" -m venv --system-site-packages "$root/.venv"
python="$root/.venv/bin/python"
export PYTHONPATH="$here:$repo/src${PYTHONPATH:+:$PYTHONPATH}"
# Conda's older libexpat hides a symbol that system fontconfig needs for CairoSVG.
export LD_PRELOAD="${LD_PRELOAD:+$LD_PRELOAD:}/usr/lib/libexpat.so.1"
backend=$("$python" -c 'import torch; print("hip" if torch.version.hip else "cuda" if torch.version.cuda else "cpu")')
if [[ "$backend" == cpu ]]; then
    echo "Set COMFY_PYTHON to a PyTorch environment with ROCm or CUDA." >&2
    exit 1
fi

# Inference does not use the CUDA Earth Mover's Distance extension from
# external/PyTorchEMD; that is only needed by the interactive editing server.
"$python" -m pip install -q \
    'numpy<2' shapely diffusers torchdiffeq omegaconf 'hydra-core==1.3.2' \
    h5py scikit-learn tensorboard wandb timm accelerate safetensors \
    transformers matplotlib termcolor svgpathtools CairoSVG cairocffi
"$python" -m pip install -q --no-deps "$repo/src" 2>/dev/null || true

venv_site=$("$python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
rm -rf "$venv_site"/torch "$venv_site"/torchgen "$venv_site"/torchvision \
    "$venv_site"/triton "$venv_site"/triton-*.dist-info \
    "$venv_site"/torch-*.dist-info "$venv_site"/torchvision-*.dist-info \
    "$venv_site"/nvidia_*.dist-info "$venv_site"/pynvml*.dist-info \
    "$venv_site"/nvidia

"$python" - <<'PY'
import importlib.util
import torch
for name in ('hydra', 'omegaconf', 'h5py', 'shapely', 'diffusers', 'torchdiffeq', 'timm', 'wandb'):
    if importlib.util.find_spec(name) is None:
        raise SystemExit(f"missing Python package {name}")
if not torch.cuda.is_available():
    raise SystemExit("GarmentParticles requires a visible AMD or NVIDIA GPU")
from models.sparse_lightningdit_v3_cross_attn_varlen import SparseLightningDiTV3CrossAttnVarlen
from models.lightningdit_edge_model_varlen import LightningCrossAttnDiTV3EdgeModelVarlen
print("GarmentParticles imports OK on", torch.cuda.get_device_name(0))
PY

if [[ ${PA_GP_SKIP_WEIGHTS:-0} != 1 ]]; then
    echo "Downloading PGF-text and edge checkpoints (~23 GB)..."
    HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 "$python" - "$repo/src/checkpoints" <<'PY'
import sys
from huggingface_hub import snapshot_download
folder = sys.argv[1]
snapshot_download('georgeNakayama/GarmentParticles', local_dir=folder,
                  allow_patterns=['pgf_text/*', 'edge/*'], max_workers=4)
PY
fi

if [[ ${PA_GP_SKIP_DATA:-0} != 1 ]]; then
    echo "Downloading captions, splits and edge vectors (~1.8 GB)..."
    HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 "$python" - "$root/data" "$repo/src/assets/gp_local_split.txt" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import hf_hub_download

folder = Path(sys.argv[1])
files = ['short_captions_v2.json', 'splits/garment_particle_v2_test_11182025.txt',
         'data/panel_edge_vecs.tar']
for name in files:
    target = folder / Path(name).name
    if not target.is_file():
        source = hf_hub_download('georgeNakayama/GarmentParticles', name,
                                 repo_type='dataset', local_dir=folder)
        if Path(source) != target:
            Path(source).replace(target)
if not (folder / 'panel_edge_vecs').is_dir():
    import tarfile
    with tarfile.open(folder / 'panel_edge_vecs.tar') as tar:
        tar.extractall(folder, filter='data')
# One particle shard is enough for a smoke test. Point GP_PARTICLE_SHARDS at
# the released shards to add more.
shard = Path(__import__('os').environ.get('GP_PARTICLE_SHARD', 'data/particles-0000.tar'))
target = folder / shard.name
if not target.is_file():
    source = hf_hub_download('georgeNakayama/GarmentParticles', str(shard),
                             repo_type='dataset', local_dir=folder)
    if Path(source) != target:
        Path(source).replace(target)
if not list(folder.glob('rand_*/garment_particles_*.h5')):
    import tarfile
    with tarfile.open(target) as tar:
        tar.extractall(folder, filter='data')
# Build a small local split from samples that have both particle and edge files.
names = sorted(p.parent.name for p in folder.glob('rand_*/garment_particles_*.h5')
               if (folder / 'panel_edge_vecs' / p.parent.name /
                   f'panel_edge_vecs_{p.parent.name}.npz').is_file()
               and (folder / 'panel_edge_vecs' / p.parent.name /
                    'transformations_11182025.json').is_file())
if not names:
    raise SystemExit('No particle samples with matching edge vectors were found')
split = Path(sys.argv[2])
split.write_text(''.join(f'{name}/garment_particles_{name}.h5\n' for name in names[:16]))
print(f'local split: {split} ({min(len(names), 16)} samples)')
PY
fi
echo "GarmentParticles ready ($backend). Run pa.py garmentparticles --help for usage."
echo "Note: pass --gcd-dir for GarmentCodeData-v2 specs/renders; text and uncond modes work without them."
