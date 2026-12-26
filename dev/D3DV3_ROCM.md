# Direct3D-V3 1.1 on ROCm gfx1030

The standalone `pa.py d3dv3` workflow uses the official 1.1 checkpoints, with geometry stages loaded on demand. Install the pinned upstream code and model files from the Pixal3D-MV root. The full download including optional albedo is about 24.5 GB.

```bash
git clone https://github.com/DreamTechAI/Direct3D-V3 dev/d3dv3/Direct3D-V3-1.1
git -C dev/d3dv3/Direct3D-V3-1.1 checkout --detach 9e5dbb7604f8e641735939c6b53a68f8d451c610
git -C dev/d3dv3/Direct3D-V3-1.1 apply "$PWD/dev/patches/Direct3D-V3-1.1-rocm.patch"
install -m 644 dev/d3dv3/rocm_shim.py dev/d3dv3/cudavoxelize_torch.py \
  dev/d3dv3/cudavoxelize_reference.py dev/d3dv3/Direct3D-V3-1.1/direct3d/utils/
hf download wushuang98/Direct3D-V3-1.1 --revision f0054d67677fdc33b627d7420092ea44764421fa \
  --include config.json model_index.json 'shape_transformers_*/*' 'texture_transformers_1024/*' \
  --local-dir "${COMFY_DIR:-/mnt/ssd/ComfyUI}/models/direct3d_v3/Direct3D-V3-1.1"
```

Use the native voxelizer already built for this checkout or build it with `python dev/torch-rdna2/scripts/build_voxelizer.py`. Use `PA_D3DV3_ENCODER_DIR` to point to the existing local DINOv3 ViT-H+ checkpoint. The CLI also discovers `models/direct3d_v3/Phase5-SSD/encoder` under `COMFY_DIR` when present.

For a 1.0 replay, set `PA_D3DV3_REPO` to `$PWD/dev/d3dv3/Direct3D-V3` and `PA_D3DV3_MODEL_DIR` to the existing 1.0 checkpoint directory, such as `${COMFY_DIR:-/mnt/ssd/ComfyUI}/models/direct3d_v3/Phase5-SSD/model`.

The local ComfyUI node checkout uses visualbruno revision `18f04d8` with the existing [ROCm patch](patches/ComfyUI-Direct3D-V3-rocm-gfx1030.patch). Select `Direct3D-V3-1.1` in the loader with precision `auto` for the official checkpoint.

### Albedo on ROCm

The texture voxelizer builds from the upstream triangle-clipping kernel with PyTorch's HIP translation. On gfx1030, the UV baker uses the existing torch-rdna2 rasterizer with PNG row orientation and overlapping-chart detection. Apply the [texture patch](patches/Direct3D-V3-1.1-texture-rocm.patch) once to the pinned standalone checkout and build the extension in the Python environment used for inference.

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python
repo="$PWD/dev/d3dv3/Direct3D-V3-1.1"
git -C "$repo" apply "$PWD/dev/patches/Direct3D-V3-1.1-texture-rocm.patch"
ROCM_HOME=/opt/rocm PYTORCH_ROCM_ARCH=gfx1030 MAX_JOBS=2 "$py" -m pip install \
  --no-build-isolation --no-deps "$repo/third_party/texture_voxelization"
```

Use the installed torch-rdna2 rasterizer or build it with `"$py" dev/torch-rdna2/scripts/build_raster.py`. For an existing UV-capable mesh and the original reference cutout, run the official albedo-only entry point with the installed model and cached DINOv3 encoder. Omitting `--texture-steps` uses the 15-step checkpoint default.

```bash
export PYTHONPATH="$repo:$PWD/dev/torch-rdna2/python:/mnt/ssd/ComfyUI/.runtime-deps"
HF_HUB_OFFLINE=1 "$py" "$repo/infer.py" \
  --model /mnt/ssd/ComfyUI/models/direct3d_v3/Direct3D-V3-1.1 \
  --image /path/to/reference-cutout.png --texture-mesh /path/to/mesh.glb \
  --texture-size 2048 --seed 1234 --output /path/to/albedo.glb
```

For the ComfyUI checkout, apply only the `direct3d/texture/bake.py` portion of the texture patch and use the same compiled extension in ComfyUI's Python environment. The Texture Mesh node exports base color with the material's default metalness and roughness factors.

The RX 6800 helmet smoke test used one albedo step on the 1024³ grid, an embedded 2048² atlas, and CPU offload of idle transformer blocks and skip activations to fit the 94,829-patch workload. The baked GLB preserved every input triangle's coordinates. The smoke test verifies execution and export. The 15-step appearance has yet to be measured.

### Opt-in gfx1030 performance

The HIP voxelizer sizes its work queue from the actual geometry. On the 10.43 million-triangle helmet checkpoint it reduced peak extra allocation from 4.79 GiB to 0.71 GiB and returned the same 178,760 patches byte for byte. Rebuild the voxelizer after updating the source.

Build the local Fable package to enable packed variable-length FlashAttention on aligned tensor views. The two helmet window layouts each saved about 786 MiB of peak allocation per attention call with bit-identical output. The optional bounded linear path uses the existing widened BF16 projections in batches of at most 16,384 rows. On the 23,904-patch 1.1 control, one 1536 denoising step took 25.06 s versus 40.53 s with the reference projections. The one-step SDF RMSE was 0.00191. The full optimized helmet cascade and its desktop VRAM headroom remain unverified.

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python
"$py" dev/torch-rdna2/scripts/build_voxelizer.py
(
  cd dev/flash-attention-rdna2/package
  ROCM_HOME=/opt/rocm PYTORCH_ROCM_ARCH=gfx1030 MAX_JOBS=2 "$py" setup_linux.py build_ext --inplace --force
)
PA_D3DV3_FABLE_DIR="$PWD/dev/flash-attention-rdna2/package" \
PA_D3DV3_LINEAR=bounded PA_D3DV3_CONTEXT_CACHE_MIB=512 \
  "$py" pa.py d3dv3 lantern /path/to/coarse.glb 1234 --resolution 1536
```

## Version 1.0 benchmarks and VecShape notes

DreamTechAI's Direct3D-V3 (latent-free sparse DiT over raw SDF voxels, 512/1024/1536
cascade) and VecShape (its Stage-1 image -> coarse mesh generator), installed as
ComfyUI nodes (`ComfyUI-Direct3D-V3`, `ComfyUI-VecShape` from visualbruno) plus the
official repos for standalone runs (`dev/d3dv3/`). Weights: `wushuang98/Direct3D-V3`
(~15 GB) and `wushuang98/VecShape` (~17 GB) symlinked into
`models/direct3d_v3/Direct3D-V3` and `models/vecshape`.

The Phase 4 denoiser backend is available through `PA_D3DV3_LINEAR=widened`.
On the local gfx1030 RX 6800, the paired BF16 1536 replay took 294.3 s with
this backend versus 523.6 s with the reference. The full cascade stage total
fell from 744.0 s to 510.4 s. [Phase 4 report and reproduction commands](D3DV3_PHASE4.md)

## What works

**Direct3D-V3 refinement** works end to end on the RX 6800, run standalone
(`dev/d3dv3/run_d3dv3_cascade.py`, wired as `pa.py d3dv3 <name> [mesh] [seed]`):
coarse mesh + RGBA view -> refined geometry. Lantern (Trellis2 coarse, 305k faces):

| stage | dtype | time | output |
|-------|-------|------|--------|
| 512   | fp16  | 21 s  | 336k faces |
| 1024  | fp32  | 830 s | 1.32M faces |
| 1536  | bf16  | 544 s | 2.83M faces |

Quality (normalised frame, vs the Trellis2 coarse): deviation mean 0.0040 /
p95 0.0092 - same tier as Hi3D 1536 (0.0041 / 0.0089) - silhouette IoU vs coarse
0.82-0.90, and **1 connected component** (Hi3D: 3). Proportions preserved
(extents 0.418/0.146/0.954 vs coarse 0.438/0.157/1.0).

Official-demo sanity check (assets 6.png + 6.obj): 512-stage deviation to the
reference coarse 0.005 mean / 0.9% p95.

## gfx1030 failure modes found (and their fixes)

1. **fp16 x0 runaway at 1024/1536** - the sparse denoiser under fp16 autocast
   nondeterministically saturates its x0 output at the +1 clamp (1024-stage
   latents mean 0.996 instead of ~0.3); the mesh collapses to a 13k-face blob.
   Deterministic per-run (the 512 stage is always clean), so it is a precision
   path, not noise. Fix: run the 1024/1536 denoisers in fp32/bf16
   (`STAGE_DTYPE` in run_d3dv3_cascade.py). fp16 at 1024 also NaN'd outright
   when conditioned (real-cond call NaN, zero-cond call clean).
2. **DINOv3 encoder OOM at 1536** - this torch/ROCm build ships **only the math
   SDPA backend** (`enable_flash_sdp`/`mem_efficient` -> "Invalid backend"), so
   1536^2 ViT attention materialises a 6.3 GB matrix. Fix: query-chunked SDPA
   wrapper (2048-token query blocks) around the encoder call. The encoder runs
   fp16 with an fp32 retry on NaN.
3. **BiRefNet background removal is broken on gfx1030** - fp16 autocast gives a
   100% NaN mask; fp32 gives a degenerate all-foreground mask (90% coverage on a
   small object; a trivial red-square test scores IoU 0.065 vs 0.992 on CPU).
   Additionally the whole model is **nondeterministic on GPU** (identical runs
   differ by up to 221 in output; `cudnn.deterministic` does not help; CPU fp32
   is perfect). Workaround: always feed **RGBA** inputs (`background_removed=True`
   / pre-masked views), which skips BiRefNet entirely. Do not trust
   VecShape/D3D-V3 auto background removal on this GPU.
4. **CUDA extensions absent** - `cudavoxelize` (SAT voxelizer) first got a
   pure-torch exact 13-axis SAT replacement, now superseded by the native
   gfx1030 Wave32 HIP operator in `torch_rdna2.voxelize`
   (`csrc/hip/voxelize_gfx1030.hip`; build with
   `python dev/torch-rdna2/scripts/build_voxelizer.py`). The old Python module is
   kept as `cudavoxelize_reference.py` for tests only. AABBs stay float32,
   SAT stays float64 with `-ffp-contract=off` (FMA contraction flipped 5/512³
   boundary voxels), occupancy is a GPU bitset and patch extraction avoids the
   DIM³ dense grid. Verified 0 missing / 0 extra voxels and identical patch
   coords at 512/1024/1536; 2.4/6.2/15.5 s CPU -> 11/38/85 ms GPU. `fillhole_cpp`
   is still an ear-clipping boundary triangulation in the shim (bug fixed: loop
   vertices must be indexed locally, not by global id). Phase 3 profiling
   (`.benchmarks/phase3_fill_holes_profile.json`) found 10 tiny boundary loops
   (max 4 vertices) and 0.4-0.8 ms of SVD+ear clipping on 2.8-3.9 M-face meshes
   (~0.5 s total across the whole cascade), so a GPU hole-filling port is not
   justified; the GPU topology pass and host transfers were measured separately.
5. **1024 fp32 was the cascade bottleneck** - deep profiling
   (`.benchmarks/phase3_d3dv3_deep_profile.json`, `phase3_torchtrace_1024_*.json`)
   measured 15 denoising steps at 716.7 s for 1024 fp32 vs 514.6 s for 1536
   bf16 despite 2.2x fewer tokens. A one-step Chrome trace isolated
   `fa_forward_fp32_k<96,16,16>` at 42.46 s/step, versus 1.54 s for the bf16
   kernel. Paired 1024 runs with identical mesh/image/seed gave 824 s (fp32) vs
   194 s (bf16), the same front IoU (0.841), 0.44% p95 surface deviation and
   finite outputs; 1024 now defaults to bf16.
6. **fable_attn varlen at big shapes** - with a malformed `cu_seqlens` the shim
   raises "invalid configuration argument"; with real multi-window varlen shapes
   it passes parity (all 3300 calls NaN-free in a 1024 run).

## VecShape status: NOT working (root-caused, upstream issue)

VecShape Stage-1 produces plausible-but-wrong shapes (a dome/blob that ignores
the input) on this rig **in every configuration tested**, including:

- the official `VecShapePipeline` code path (not the ComfyUI node), GPU fp16 and
  **CPU fp32** (full 25-step Euler, ~95 min),
- multiple seeds (7, 99, 1234, 2026) and the official Direct3D-V3 demo pair
  (`6.png` vs the repo's own `coarse_meshes/6.obj`): distance 0.149 mean -
  the reference is a coherent object, ours is an unconditioned blob,
- verified-good components: conditioning pixels (white-canvas composite, correct
  crop), DINOv2 features (fp16 == fp32 to 13% on extremes, no NaN), DiT forward
  (GPU fp16 autocast == CPU fp32 reference, corr 0.9999), decoder + SDF field
  (GPU fp32 == CPU fp32, field mean diff 5e-6), sampler conventions (0->1 Euler,
  same as Direct3D-V3's x0 sampler), weights (current HF revision 91ce3b05,
  key-complete strict load).

On GPU fp16, real conditioning NaNs the DiT within 10 steps while zero
conditioning samples cleanly - but CPU fp32 also fails, so fp16 is not the root
cause; the shape is wrong before precision matters. Best current hypothesis: a
checkpoint/code mismatch in the public VecShape release (e.g. conditioning
token layout or a config field the released weights don't match). Worth an
upstream issue with the demo-pair repro; not fixable locally.

Practical consequence: keep Trellis2 as the coarse-mesh generator and use
Direct3D-V3 for refinement (that is also how the official demo runs: it accepts
`--coarse-mesh`).

## Node installs

- `ComfyUI-Direct3D-V3` at `/mnt/ssd/ComfyUI/custom_nodes/` - 5 nodes registered
  (LoadMesh, ModelLoader, RefineMesh, RefineMeshMultiview, VecShapeLoadMesh...);
  `direct3d/pipeline.py` carries the fp32-encoder-NaN retry; `direct3d/utils/`
  carries the ROCm shims.
- `ComfyUI-VecShape` - 3 nodes registered (ModelLoader, RemoveBackground [do not
  use on gfx1030], ImageToMesh). `vecshape/models/{decoder,vecset_dit}.py` carry
  a CPU SDPA fallback for flash_attn; `vecshape/utils/image.py` carries the
  BiRefNet fp32 retry (harmless, still broken on GPU).
- Patches saved under `dev/patches/` when they differ from upstream.

## Renders

`dev/hi3d_cmp/d3dv31536_{front,left,back,right}.png` (Blender, same 4-view rig
as the Hi3D comparison set).

## Phase 5 measurements and controls

The [Phase 5 report](D3DV3_PHASE5.md) has the RX 6800 hardware capture, paired timings, GPU traces and reproduction commands. Through `pa.py d3dv3`, `PA_D3DV3_MODEL_LOAD=staged` selects direct-to-stage-dtype loading, `PA_D3DV3_CONTEXT_CACHE_MIB` sets the optional conditioning cache budget, and `PA_D3DV3_1024_LINEAR=adaptive` loads an explicit hardware-matched `PA_D3DV3_LINEAR_TABLE`. Use `PA_D3DV3_LINEAR=widened` for the Phase 4 1536 projection policy.

`PA_D3DV3_1536_ZERO_CONTEXT=1` enables reuse of the verified cross-attention output for zero CFG conditioning at 1536. [Phase 6 validation and reproduction commands](D3DV3_PHASE6.md)

`PA_D3DV3_1536_MODULATION_CACHE_MIB` sets the per-block decoder modulation cache budget. `PA_D3DV3_1536_WINDOW_CACHE=1` reuses the sparse window partitions for fixed geometry. [Phase 7 timings, memory tradeoffs and reproduction commands](D3DV3_PHASE7.md)

`PA_D3DV3_1536_SEPARATE_QKV=1` enables direct gathers into Fable's separate Q/K/V inputs for 1536 windowed self-attention. [Phase 8 measurements and reproduction commands](D3DV3_PHASE8.md)

`PA_D3DV3_1536_FUSED_TRUNK=1` enables the experimental single-layout BF16 trunk after building its HIP pointwise library. [Phase 9 measurements and reproduction commands](D3DV3_PHASE9.md)

`PA_D3DV3_1536_PREPARED_ATTENTION=1` enables prepared K/V, shared rotary phases, fused D96 rotation and native BF16 head RMSNorm after building the rotary library. [Phase 10 measurements and reproduction commands](D3DV3_PHASE10.md)

`PA_D3DV3_1024_OPTIMIZED=1` enables the combined BF16 profile at 1024 after building the trunk and rotary libraries. It works with either the reference linears or the explicit adaptive table. [Phase 11 comparisons and reproduction commands](D3DV3_PHASE11.md)

`PA_D3DV3_1536_ENCODER_SDPA=rdna2` enables FP16 DINOv3 attention through the existing torch-rdna2 D64 operator on gfx1030. `PA_D3DV3_1536_PACKED_OFFSETS=1` reuses GPU sequence offsets when 1536 uses packed window attention. [Phase 12 cascade measurements, traces and reproduction commands](D3DV3_PHASE12.md)

`PA_D3DV3_1536_BATCH_ZERO_CHECKS=1` is an experimental option for `PA_D3DV3_1536_ZERO_CONTEXT=1`. It batches the finiteness checks for cached zero-context results once per denoiser pass. [Phase 13 measurements and replay validation](D3DV3_PHASE13.md)
