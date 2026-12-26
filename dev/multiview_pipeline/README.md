# Pixal3D-MV geometry-consistent multiview pipeline

Production CLI for geometry-anchored multiview generation + validation + Pixal3D-MV
reconstruction on the RX 6800 (gfx1030) workstation.

## Stage architecture

```
front reference RGBA
   │
   ├─ single-image candidates (ComfyUI): TRELLIS2-4B Q8_0, Pixal3D-GGUF Q8_0
   │        │ measurable front silhouette + symmetry + visual inspection
   │        ▼
   │   geometry anchor (cached GLB, source hash manifest)
   │        │
   │        ├─ deterministic orthographic renderer (Blender Cycles CPU + Open3D raycast)
   │        │     rgb/ depth/ normal_world/ normal_cam/ position/ mask/
   │        │     cameras.json (intrinsics/extrinsics, Z-up, front=-Y, az CCW)
   │        │
   │        ├─ geometry-conditioned view refinement (Ideogram 4.6 Q8_0, 48 steps)
   │        │     reference image = exact anchor render
   │        │     automated validation + rejection/retry + anchor-render fallback
   │        │
   │        └─ Pixal3D-GGUF-MV reconstruction with calibrated camera bundle
   │              4 / 8 / 12 azimuth views, optional top/bottom
   │              generic N-view node (ComfyUI-Trellis2-GGUF, v4.12+)
   │
   └─ automated validation metrics + mesh comparison + benchmark reports
```

### Honest capability audit (installed models)

| Component | Actual conditioning | Supported conditioning |
|---|---|---|
| Pixal3D-GGUF single | projected DINOv3/NAF image features + MoGe-estimated camera | single RGB(A) image; no depth/normal/pose tensors |
| Pixal3D-GGUF-MV | camera-projected DINO/NAF fusion of official multiview ckpts | calibrated RGB(A) views + per-view c2w/fov; our generic node extends to arbitrary N views/elevations |
| TRELLIS.2-4B | image condition (single) or spatial-blended multi-view | image(s); no camera/depth conditioning |
| Ideogram 4.6 Dev (Q8_0) | Qwen3-VL vision+text conditioning (`FL_QwenImageEditStrength`) | reference image in prompt space only; no VAE reference latent; geometry drift on 3/4 views, rejected by validator |
| Qwen-Image-Edit-2511 (Q3_K_M) | reference-latent image edit (`TextEncodeQwenImageEditPlus`, `VAEEncode`, Lightning 4-step LoRA) | default geometry-preserving refiner: full denoise kept 2/4 views; denoise 0.45 kept side/rear views; all 4 accepted with mean silhouette IoU 0.963 |
| Existing image generators / ControlNets | no depth/normal ControlNet installed (`models/controlnet` empty) | none available for true geometry conditioning |
| Existing render/texturing helpers | `dev/Trellis2 RenderMultiView`, `Trellis2MultiViewTexturing` projection | projection texture onto fixed mesh; no mesh geometry generation from depth maps |

Because no installed image generator exposes a depth/normal/camera conditioning tensor,
the pipeline uses a deterministic geometry anchor and **enforces** geometry preservation
with automated view validation + rejection/fallback rather than trusting text prompts.

## CLI

```bash
PY=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
cd /mnt/sata/projects/pixal3d-mv

# 1) deterministic anchor renders (10 views: 8 azimuth + top + bottom)
$PY dev/multiview_pipeline/run_pipeline.py render --name helmet \
    --anchor-glb output/Multiview/helmet/anchor/selected_anchor.glb \
    --views 8 --top --bottom --resolution 1024 --samples 24

# 2a) geometry-preserving refinement with Qwen-Image-Edit-2511 (recommended)
$PY dev/multiview_pipeline/refine_qwen_edit.py \
    --anchor-dir output/Multiview/helmet/anchor \
    --out-dir output/Multiview/helmet/refined_qwen \
    --labels 000,090,180,270 --seed-base 2026 --steps 4

# 2b) Ideogram 4.6 48-step refinement (tested; rejected by geometry validation)
$PY dev/multiview_pipeline/refine_views.py \
    --anchor-dir output/Multiview/helmet/anchor \
    --out-dir output/Multiview/helmet/refined \
    --labels 000,090,180,270 --seed-base 2026 --steps 48

# 3) validation of any view set against anchor geometry
$PY dev/multiview_pipeline/validate_views.py \
    --views-dir output/Multiview/helmet/refined/views \
    --anchor-dir output/Multiview/helmet/anchor \
    --labels 000,090,180,270 --moge \
    --out output/Multiview/helmet/validation/refined.json

# 4) generic N-view Pixal3D-MV reconstruction (requires restarted ComfyUI with generic node)
$PY dev/multiview_pipeline/reconstruct_mv_generic.py \
    --tag D_refined4 --views-dir output/Multiview/helmet/refined/views \
    --labels 000,090,180,270 --pipeline-type 1024_cascade --seed 1234

# 5) mesh comparison A/B/C/D/E
$PY dev/multiview_pipeline/compare_meshes.py --meshes meshes.json \
    --anchor-render-dir output/Multiview/helmet/anchor \
    --out-dir output/Multiview/helmet/recon/comparison
```

`run_pipeline.py` also exposes `all`, `validate`, and `iterate` with manifest caching keyed by
source hash, view labels, resolution, seed, and sampling settings.

## Coordinate-frame boundary fix (Pixal3D-MV export — IMPORTANT)

Pixal3D-MV postprocess/export writes **Z-up** mesh coordinates directly into a GLB
container, while standard glTF/Blender expects **Y-up**; additionally the raw MV
export frame can be inverted relative to the canonical training frame.  Rendering
those GLBs unmodified makes meshes appear laid down or upside-down and invalidates
geometry comparisons.

`fix_export_frame.py` performs the boundary conversion:
- canonical Z-up `q` (source frame, with an optional 180° axis flip `x|y|z`) is
  written to glTF Y-up raw coordinates as `g = (q_x, q_z, -q_y)`;
- standard Blender glTF import then recovers `q = (x, y, z)` upright;
- `reconstruct_mv_generic.py` now records the raw GLB and writes the corrected
  standard-GLB automatically.
- Corrected existing meshes live under `recon/corrected/`.

The deterministic anchor renderer uses **orthographic** cameras for geometric
evaluation/validation.  Pixal3D-MV training/projection cameras are **perspective**
(horizontal FOV 20°); for reconstruction C we render calibrated perspective anchor
views with `render_perspective_views.py` (`camera_type=perspective`, `fov=20°`,
distance matching the generic camera bundle) so image projection and c2w are
consistent.

## Deterministic coordinates and camera rig

- Canonical object space: bbox centered at origin, max extent = 1.0, **Z up**, front faces **-Y**.
- Azimuth increases CCW around +Z; `az=0` camera at `(0, -d, 0)`, `az=90` at `(+d, 0, 0)`.
- Orthographic square canvas 1024², `ortho_scale = 1.15`, camera distance `d = 3.0`.
- `c2w` columns are `(right, up, back)`; camera looks along `-back`; same convention as
  Pixal3D's `_pixal3d_c2w` training cameras.
- Exports per view: RGBA Cycles RGB, float32 depth, world/camera normals, object-space
  positions, silhouette mask; `cameras.json` stores both c2w and w2c and intrinsics.
- Blender-alpha vs raycast silhouette alignment verified ≥ 0.999 on the selected anchor.
