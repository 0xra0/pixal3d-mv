#!/usr/bin/env bash
# One-time setup for MIKU (DreamTechAI/MIKU) on the gfx1030 / ROCm rig.
# MIKU is a standalone CUDA pipeline, not a ComfyUI node pack. This clones it under dev/,
# builds its visibility kernel for HIP, and fetches all weights. Idempotent: rerun is safe.
set -euo pipefail

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MIKU="$REPO/dev/miku/MIKU"
WEIGHTS="$MIKU/checkpoints"
PY=/mnt/ssd/conda-envs/ComfyUI/bin/python
DRIVE_ID=1SQHBXVere9HeXhrnrn0aG-2BZ7t-kb7B
# The pinned FLUX.2 Klein 9B Diffusers snapshot is gated; this mirror is an ungated,
# faithful copy (Flux2KleinPipeline / Flux2Transformer2DModel / Qwen3 text encoder).
BASE_REPO=${MIKU_BASE_REPO:-Runware/BFL-FLUX.2-klein-base-9B}
DINO_REPO=showstarpro/dinov2_vitl14_reg4_pretrain

echo "== MIKU source =="
if [ -d "$MIKU/.git" ]; then
    echo "have $MIKU"
else
    mkdir -p "$(dirname "$MIKU")"
    git clone --depth 1 https://github.com/DreamTechAI/MIKU.git "$MIKU"
fi

echo "== HIP visibility kernel patch =="
RASTER="$MIKU/miku/surface/raster.py"
# torch 2.12 on this rig omits its own include root from include_paths(); ROCm 10.2
# has hipcc but lacks hipblaslt.h (which torch's HIPContextLight.h needs), while
# ROCm 7.2 has the header. Inject both include roots into MIKU's lazy load() so the
# unmodified CUDA sources hipify and compile for gfx1030. Always rebuild the patch from
# the pristine .orig so a half-applied or stale patch can never survive a rerun.
"$PY" - "$RASTER" <<'PY'
import ast
import sys
from pathlib import Path
p = Path(sys.argv[1])
orig = p.with_suffix(p.suffix + ".orig")
if orig.exists():
    s = orig.read_text()
    p.write_text(s)  # restore pristine base first
else:
    s = p.read_text()
    orig.write_text(s)
valid = ('extra_include_paths=_extra' in s and
         s.count('"miku_surface_visibility",') == 1)
try:
    ast.parse(s)
except SyntaxError:
    valid = False
if valid:
    print("have ROCm include patch")
else:
    old = '    return load(\n        "miku_surface_visibility",\n'
    new = """    # MIKU_ROCM_INCLUDES: make the hand-written CUDA kernel build under ROCm.
    # torch 2.12's include_paths() omits its own include root, and this rig's
    # ROCm 10.2 has hipcc but no hipblaslt.h (present in the 7.2 tree).
    import torch as _torch
    _tp = os.path.join(os.path.dirname(_torch.__file__), "include")  # noqa: F821
    _extra = [p for p in (_tp, "/opt/rocm-7.2.0/include") if os.path.isdir(p)]  # noqa: F821
    return load(
        "miku_surface_visibility",
        extra_include_paths=_extra,
"""
    assert old in s, "MIKU raster.py changed upstream - re-check this patch"
    s = s.replace(old, new, 1)
    s = s.replace("from functools import lru_cache", "import os\nfrom functools import lru_cache", 1)
    p.write_text(s)
    print("patched", p)
PY

echo "== gfx1030 config =="
# Conservative canvas/offload settings for 16 GB cards. The 2048px canvas is NOT the
# cause of the attention OOM: MIKU's joint context always includes 4096 fixed reference
# tokens, so shrinking the canvas leaves the ~15 GiB math-SDPA score matrix unchanged.
# The real fix is the flash-attn backend shim in dev/miku/sitecustomize.py; this config
# just leaves headroom for activations and keeps weights off the GPU (sequential).
# `pbr_offload` stays `model` because MIKU only accepts model|none there; the same child
# shim redirects that call to sequential offload (the PBR text encoder is ~16 GB).
# The ROCm 512px patch below replaces this with the tiled-decode profile; don't
# regenerate the config on reruns once that patch is in place.
if [ -f "$MIKU/miku/vae_utils.py" ]; then
    echo "have patched gfx1030 config"
else
    "$PY" - "$MIKU" <<'PY'
import sys
from pathlib import Path
miku = Path(sys.argv[1])
src = (miku / 'cfgs' / 'miku.yaml').read_text()
out = miku / 'cfgs' / 'miku_gfx1030.yaml'
text = src.replace('miku_max_canvas_size: 2048', 'miku_max_canvas_size: 1024')
text = text.replace('miku_offload: model', 'miku_offload: sequential')
out.write_text(text)
print('wrote', out)
PY
fi

echo "== 512px tiled VAE decode patch =="
# Without tiled decode, 512px views reach a MIOpen fp16 decoder convolution that
# resets gfx1030 after sampling. The patch adds a 32-latent-pixel (256px output)
# tiled decode scoped to VAE decode only. Idempotent: rerun is safe.
if [ -f "$MIKU/miku/vae_utils.py" ]; then
    echo "have MIKU 512px ROCm patch"
else
    patch -p1 -d "$MIKU" --no-backup-if-mismatch < "$REPO/dev/patches/miku_rocm_512.patch"
    echo "applied MIKU 512px ROCm patch"
fi

echo "== vertex normals export patch =="
# Stock MIKU drops the source vertex normals on OBJ->GLB export, so imported
# meshes render with flat per-face normals. This patch writes explicit vn data
# and preserves it in the GLB. Idempotent.
if grep -q 'include_normals=True' "$MIKU/miku/surface/export.py"; then
    echo "have MIKU vertex normals patch"
else
    git -C "$MIKU" apply "$REPO/dev/patches/miku_rocm_mesh_normals_corrected.patch"
    echo "applied MIKU vertex normals patch"
fi

echo "== build HIP kernel =="
(
    cd "$MIKU"
    ROCM_HOME=/opt/rocm-10.2.0 PYTORCH_ROCM_ARCH=gfx1030 PYTHONPATH="$MIKU${PYTHONPATH:+:$PYTHONPATH}" \
        "$PY" -c 'from miku.surface.raster import native_module; print(native_module().__file__)'
)

echo "== MIKU LoRA weights (Google Drive) =="
mkdir -p "$MIKU/downloads"
# gdown's resume can produce a truncated or over-long safetensors file whose header
# no longer matches its payload (seen on the PBR LoRA: +464 MB of stray bytes). A
# plain -f check accepts it and MIKU then dies on deserialisation, so verify the
# declared tensor span before trusting the download.
check_loras() {
    "$PY" - "$WEIGHTS" <<'PY'
import json, struct, sys
from pathlib import Path
root = Path(sys.argv[1])
files = [root / rel for rel in (
    'albedo/pytorch_lora_weights.safetensors',
    'albedo_turbo/pytorch_lora_weights.safetensors',
    'pbr/pytorch_lora_weights.safetensors',
)]
ok = True
for p in files:
    if not p.is_file():
        print('missing', p)
        ok = False
        continue
    with p.open('rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(size))
    expected = 8 + size + max(v['data_offsets'][1] for k, v in header.items() if k != '__metadata__')
    actual = p.stat().st_size
    if actual != expected:
        print(f'bad safetensors: {p} has {actual} bytes, header expects {expected}')
        ok = False
if not (root / 'pbr/dino_linear.pt').is_file():
    print('missing', root / 'pbr/dino_linear.pt')
    ok = False
print('MIKU LoRAs verified' if ok else 'MIKU LoRAs need download')
sys.exit(0 if ok else 1)
PY
}
if check_loras; then
    echo "have MIKU LoRAs"
else
    # Drop only the bad files from the download cache so gdown re-fetches them.
    for rel in albedo/pytorch_lora_weights.safetensors albedo_turbo/pytorch_lora_weights.safetensors pbr/pytorch_lora_weights.safetensors; do
        bad="$MIKU/downloads/checkpoints/$rel"
        if [ -f "$bad" ]; then
            mv -f "$bad" "$bad.bad"
        fi
    done
    # gdown mirrors the folder structure under checkpoints/; keep downloads in their
    # own directory and copy finished files into place (untrusted data handling).
    "$PY" - "$DRIVE_ID" "$MIKU/downloads" <<'PY'
import sys, gdown
fid, out = sys.argv[1], sys.argv[2]
gdown.download_folder(id=fid, output=out, quiet=False, resume=True, use_cookies=False)
print("downloaded MIKU LoRAs to", out)
PY
    mkdir -p "$WEIGHTS/albedo" "$WEIGHTS/pbr" "$WEIGHTS/albedo_turbo"
    cp "$MIKU/downloads/checkpoints/albedo/pytorch_lora_weights.safetensors" "$WEIGHTS/albedo/" 2>/dev/null || true
    cp "$MIKU/downloads/checkpoints/albedo_turbo/pytorch_lora_weights.safetensors" "$WEIGHTS/albedo_turbo/" 2>/dev/null || true
    cp "$MIKU/downloads/checkpoints/pbr/pytorch_lora_weights.safetensors" "$WEIGHTS/pbr/" 2>/dev/null || true
    cp "$MIKU/downloads/checkpoints/pbr/dino_linear.pt" "$WEIGHTS/pbr/" 2>/dev/null || true
    check_loras || { echo "MIKU LoRA download is corrupt - rerun setup_miku.sh" >&2; exit 1; }
fi

echo "== FLUX.2 Klein 9B backbone (Diffusers snapshot) =="
BASE="$WEIGHTS/flux2-klein-base-9b"
# model_index.json alone is not enough - a killed snapshot leaves the small JSONs but no tensors.
if [ -f "$BASE/model_index.json" ] && \
   [ -f "$BASE/transformer/diffusion_pytorch_model-00001-of-00002.safetensors" ] && \
   [ -f "$BASE/transformer/diffusion_pytorch_model-00002-of-00002.safetensors" ] && \
   [ -f "$BASE/vae/diffusion_pytorch_model.safetensors" ]; then
    echo "have $BASE"
else
    mkdir -p "$BASE"
    "$PY" - "$BASE_REPO" "$BASE" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, out = sys.argv[1], sys.argv[2]
snapshot_download(repo_id=repo, local_dir=out, local_dir_use_symlinks=False,
                  allow_patterns=["*.json", "*.txt", "*.jinja", "*.safetensors", "*.model"])
print("downloaded", repo, "to", out)
PY
fi

echo "== DINOv2 ViT-L/14 reg4 backbone =="
DINO="$WEIGHTS/dinov2/dinov2_vitl14_reg4_pretrain.pth"
if [ -f "$DINO" ]; then
    echo "have $DINO"
else
    mkdir -p "$(dirname "$DINO")"
    "$PY" - "$DINO_REPO" "$DINO" <<'PY'
import sys
from huggingface_hub import hf_hub_download
repo, out = sys.argv[1], sys.argv[2]
p = hf_hub_download(repo_id=repo, filename="dinov2_vitl14_reg4_pretrain.pth")
import shutil
shutil.copy2(p, out)
print("downloaded DINO weights to", out)
PY
fi

echo "== weight check =="
( cd "$MIKU" && PYTHONPATH="$MIKU${PYTHONPATH:+:$PYTHONPATH}" "$PY" tools/check_weights.py )

echo "done. Run: pa.py miku <name> <mesh.glb> <reference.png>"
