# Hi3D v1.0 on the ROCm rig (RX 6800 / gfx1030)

Local Hi3D refinement (hi3d-official/Hi3Dv1.0) via the Aero-Ex ComfyUI node
(`/mnt/ssd/ComfyUI/custom_nodes/ComfyUI-Hi3D`, pure-PyTorch over `comfy.ldm.trellis2`
sparse infra). The official sparc3d pipeline stays CUDA-only (spconv/flash-attn).

Run: `pa.py hi3d <name> --local --resolution 512|1024|1536` or `--chain` (512→1024→1536).
Weights: `checkpoints/hi3d_v1.safetensors` (7.7 GB fp16) + `clip_vision/dinov2-large.safetensors`
+ `clip_vision/clip-vit-large-patch14.safetensors`.

## gfx1030 bugs found and fixed (2026-12-06)

### 1. RemeshMesh wedges the gfx ring → amdgpu mode1 reset (3× desktop disruption)
`RemeshMesh` (narrow-band dual contouring, `comfy_extras/mesh3d/postprocess/remesh.py`)
deterministically hung the gfx ring on the real coarse mesh (305k faces) at both 1024³ and
512³: `Remesh DC` stalled at the post-DC `_filter_components` stage, ring gfx timeout, ring
reset failed, amdgpu MODE1 reset, VRAM lost, `hipErrorLaunchFailure` aborted the server.
Repro'd 3× (1024 and 512, same mesh). A standalone CPU run of the identical pipeline
completes in **6 s at 512** (338k verts / 679k faces out) — pure ROCm kernel bug.

Fix (`dev/patches/comfyui-core-remesh-cpu-gfx1030.patch`, applied to
`/mnt/ssd/ComfyUI/comfy_extras/nodes_mesh_postprocess.py`): on HIP builds the remesh
compute device is forced to CPU (`PA_REMESH_GPU=1` re-enables GPU). The node already
moves tensors in/out per batch item, so this is a two-line change. Server CPU remesh:
~75 s at 512 (slower than standalone due to thread contention, acceptable).

### 2. pa.py single-pass didn't set the RemeshMesh resolution
`hi3d_local()` set `Hi3DRefineStage.resolution` but left RemeshMesh at the workflow's
hardcoded 1024 — a `--resolution 512` run still remeshed at 1024 (the exact hang case).
Fixed: `p["11"]["inputs"]["resolution"] = resolution` (chain already paired 512/512).

### 3. Sampler produced 100% NaN latents → empty Unpool → decode crash
With the node pinned at `227d18f` and fp16 weights, the Hi3D DiT returned all-NaN
latents (74368/74368). Switching weights to bf16 (`PA_HI3D_DTYPE=bf16`) did **not**
fix it: NaN first appeared at transformer block 7 in `SparseCrossAttention` with
x/context/q/k/v all NaN-free — i.e. born inside `dense_attention`'s softmax. Cause:
ComfyUI selected **bf16 weights with fp16 manual cast** (fp16 GEMMs) → overflow →
inf logits → softmax NaN → `Unpool` occupancy all-False → empty sparse tensor →
`cannot reshape tensor of 0 elements`.

**Resolution:** upstream `Aero-Ex/ComfyUI-Hi3D` fixed the root cause in `d1ad696`
("Avoid SageAttention FP8/fp16 NaNs in cross-attention and VAE, guard empty Unpool";
`attn_precision=torch.float32` in SparseCrossAttention, fp32 attention in the VAE,
clear error on empty Unpool). The node here is now updated to `d1ad696` and **stock
fp16 sampling is NaN-free** (`nan 0`, range -6.15..5.86 at 512).

On the old pin, a stopgap that also worked was forcing **fp32 manual cast** on HIP
(bf16 weights, fp32 per-op casts) — kept as reference in git history of this file's
patches; not needed anymore and `hi3d/loader.py` is stock again. `PA_HI3D_DTYPE=
fp16|bf16|fp32` remains available via the loader patch if ever needed.

Diagnostics prints added to `nodes_hi3d.py` (refine-stage mesh/voxelize counts,
sampler/decode NaN checks) are kept — see
`dev/patches/ComfyUI-Hi3D-rocm-gfx1030.patch`.

Debug note: probes calling `.item()` inside the block loop can deadlock the server
(CPU spin, GPU idle) under `comfy.model_prefetch.malloc_graph` — don't put sync probes
inside `SparseFlowTransformer.forward`'s block loop.

## Results (lantern, coarse = Trellis2 mesh `lantern_00007_.glb`, 305k faces)

| mesh        | verts     | faces     | mean edge/bbox | deviation to coarse (mean/p95, × bbox) |
|-------------|-----------|-----------|----------------|----------------------------------------|
| coarse      | 151,639   | 305,232   | 0.0024         | —                                      |
| Hi3D 512    | 196,725   | 394,548   | 0.0021         | 0.0031 / 0.0080                        |
| Hi3D 1536   | 2,049,188 | 4,100,938 | 0.0007         | 0.0033 / 0.0090                        |

- Hi3D stays on the coarse form (sub-1% surface deviation both directions) while
  densifying: 512 → 1.3× faces, 1536 → 13× faces, edge length ÷3.4 at 1536.
- Wall time (server): 512 single pass ≈ 90 s; full chain 512→1024→1536 = 19:21
  (pass 3: ~17 s/step × 25 Heun steps, GPU 99% / 138 W / 65 °C, 11.1 GB VRAM).
- Renders (Blender Workbench, 4 fixed views): `dev/hi3d_cmp/` — `coarse_*`,
  `hi3d512_*`, `hi3d1536_*`. Regenerate with
  `blender -b -P dev/render_glb_views.py -- <glb> <outdir> <tag>`.

## Not done yet
- `pa.py hi3d_local` now backs up the previous result to `lantern_hi3d.glb.prev`
  before overwriting (a rerun must not destroy the last refinement).
- Visual QA of the renders (vision service was 403 during the session) — eyeball
  `dev/hi3d_cmp/` before trusting the refinement.
- 1024 single-pass not benchmarked separately (chain skips its intermediate SaveGLB).
- `pa.py check` Hi3D line; upstream PR for the ComfyUI core remesh fix is open
  (Comfy-Org/ComfyUI#18256).
