# Direct3D-V3 + VecShape on ROCm gfx1030

DreamTechAI's Direct3D-V3 (latent-free sparse DiT over raw SDF voxels, 512/1024/1536
cascade) and VecShape (its Stage-1 image -> coarse mesh generator), installed as
ComfyUI nodes (`ComfyUI-Direct3D-V3`, `ComfyUI-VecShape` from visualbruno) plus the
official repos for standalone runs (`dev/d3dv3/`). Weights: `wushuang98/Direct3D-V3`
(~15 GB) and `wushuang98/VecShape` (~17 GB) symlinked into
`models/direct3d_v3/Direct3D-V3` and `models/vecshape`.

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
4. **CUDA extensions absent** - `cudavoxelize` (SAT voxelizer) replaced by a
   pure-torch exact 13-axis SAT voxelizer (`direct3d/utils/rocm_shim.py` +
   `cudavoxelize_torch.py`; verified 0 mismatches vs brute force, 2.3 s @ 512,
   1.0 s @ 1024 for a 305k-face mesh); `fillhole_cpp` replaced by an ear-clipping
   boundary triangulation in the same shim (bug fixed: loop vertices must be
   indexed locally, not by global id).
5. **fable_attn varlen at big shapes** - with a malformed `cu_seqlens` the shim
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
