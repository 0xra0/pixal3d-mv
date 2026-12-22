# Pixal3D multiview kit (PixelArtistry method)

> Image-to-3D production pipeline for AMD RX 6800 (gfx1030) / ROCm: Qwen-Image 2.1 multiview sheets, Pixal3D MultiView meshes, PBR baking, LODs and game-engine exports.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Hardware: AMD Radeon RX 6800](https://img.shields.io/badge/GPU-RX%206800%20(gfx1030)-ED1C24.svg)](https://www.amd.com/)
[![ROCm](https://img.shields.io/badge/ROCm-6.x-red.svg)](https://rocm.docs.amd.com/)

**Topics:** `image-to-3d` · `pixal3d` · `multiview` · `rocm` · `amd-gpu` · `comfyui` · `qwen-image` · `blender` · `game-assets` · `pbr` · `3d-generation` · `gfx1030`

Method: github.com/pixelartistry/PixelArtistry-Pixal3D-Multiview. Tuned on the RX 6800 (ROCm) in October 2026.

```
your image ─┐
            ├─► 02 Qwen-Image 2.1 edit ─► 2048×1024 sheet ─► split + rembg ─► 4 RGBA views ─► 03 Pixal3D MV ─► GLB
text ─► 01 front view ┘     (front | left | back | right)                         (1536_cascade)
```

## Production pipeline update

Primary targets are **Cyberpunk 2077** (`--engine cyberpunk`) and **The Witcher 3 Remastered** (`--engine witcher3`). See **[REDENGINE.md](REDENGINE.md)** for WolvenKit/REDkit handoffs and remaining native integration steps. Godot, Unity, Unreal and generic support remains available.

`pa.py mesh` and `pa.py all` now run all seven production stages automatically: component-aware cleanup, high-to-low PBR/normal/AO baking, UV efficiency checks, asset budgets, LODs, collision/engine presets and visual/import quality gates.

Read **[GAME_ASSET_PIPELINE.md](GAME_ASSET_PIPELINE.md)** for current commands, settings and limitations. Use `pa.py asset <name> [input-mesh] --preset prop --engine generic` to build an existing model. Production output is `ComfyUI/output/GameAssets/<name>/`, including `review.html` and `asset_report.json`.

The `prep`/`fix` commands below remain available for the legacy mesh-only pass. Production defaults use the selected asset preset rather than the legacy 40,000-triangle default.

## One-time setup
```bash
bash /mnt/ssd/work/pixal3d-mv/setup_models.sh     # ~10 GB: Qwen3-VL GGUF Q8 text encoder + mmproj
```
Every line should say `have`, `done` or `ok`. Don't use the int8 or w4a8 encoders, which are very slow on this GPU.

## Every session
1. Start ComfyUI **with `--cache-none`**:
   `bash /mnt/ssd/work/pixal3d-mv/launch_comfy_qwen.sh`
   (It sets real NAF by default (`TRELLIS2_REAL_NAF=1 TRELLIS2_NATTEN_IMPL=rocm` — the packaged natten-rocm drop-in, bitwise-identical to the old inline flex shim; pass `TRELLIS2_REAL_NAF=0` for the old bilinear dummy, or `TRELLIS2_NATTEN_IMPL=flex`/`shim` for the inline fallbacks), then runs your normal `launch_best_cpu_vae.sh` plus `--cache-none`; keep the flags there. Extra arguments pass through, e.g. `bash launch_comfy_qwen.sh --verbose`.)
2. Then `$P pa.py check` - it prints one line per thing that can break (all 15 model files, the Pixal3D MultiView fix in the Trellis2-GGUF node, the UltraTex commit, whether the server answers). Exit code 1 means something is wrong. Run it any time a ComfyUI update or a reboot might have reset something.
3. Close big RAM users first: browser tabs, the game and Blender. Otherwise earlyoom kills ComfyUI (exit 144, no error).

   Both the launcher and `pa.py` read `COMFY_PORT` (default 8188). `export COMFY_PORT=8199` once if 8188 is taken; you do not have to edit either file.

## Make a model
```bash
cd /mnt/ssd/work/pixal3d-mv
P=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12

# step by step (recommended: look at each result before the next step)
$P pa.py sheet  lantern  ~/refs/lantern.png  "an iron oil lantern with a glass body"   # ~10 min
$P pa.py split  lantern  /mnt/ssd/ComfyUI/output/PixelArtistry/lantern_02_sheet_00001_.png
$P pa.py mesh   lantern                                                                 # ~12.5 min

# no image? make the front view from text first (~4 min)
$P pa.py front  lantern  "an iron oil lantern with a glass body"

# or everything in one go
$P pa.py all    lantern  ~/refs/lantern.png  "an iron oil lantern with a glass body"
$P pa.py all    lantern  "text:an iron oil lantern with a glass body"  "an iron oil lantern"
```
- `<name>` must be a single word with no spaces. It names every output.
- Each stage prints the seed it used; `front`, `sheet`, `mesh` and `all` take an optional `[seed]` as the last argument to replay a result you like. `PA_MAX_WAIT` (seconds, default 5400) caps one ComfyUI wait before `pa.py` errors instead of hanging.
- The description is a short noun phrase. Name the materials, because the sheet copies them.
- **Input image tips:** use one object only, the whole object in frame, upright, on a plain or white background, seen straight from the front (not at 3/4).

## Where things land
| What | Path |
|---|---|
| Front view / sheet | `/mnt/ssd/ComfyUI/output/PixelArtistry/<name>_01_front_*.png`, `<name>_02_sheet_*.png` |
| 4 views | `/mnt/ssd/ComfyUI/input/<name>_views/{front,left,back,right}.png` |
| Raw mesh | `/mnt/ssd/ComfyUI/output/3D/<name>_*.glb` (original generated mesh) |
| [MeshAxiom single-image mesh](#meshaxiom-base-single-image-geometry) | `/mnt/ssd/ComfyUI/output/3D/<name>_meshaxiom.glb` |
| [MeshAxiom + MIKU](#meshaxiom--miku) | `/mnt/ssd/ComfyUI/output/3D/<name>_meshaxiom_miku.glb` |
| [WorldSculpt scene reconstruction](#worldsculpt-scene-reconstruction) | `/mnt/ssd/ComfyUI/output/3D/<name>_worldsculpt.glb` |
| [WTiVo watertight meshes](#wtivo-watertight-meshes) | `/mnt/ssd/ComfyUI/output/3D/<name>_watertight.glb` (geometry only) |
| [FloodDiffusion2 text to motion](#flooddiffusion2-text-to-motion) | `/mnt/ssd/ComfyUI/output/FloodDiffusion2/<name>/run_*/` (BVH, MP4 and NPZ) |
| [NVIDIA Kimodo motion generation](#nvidia-kimodo-motion-generation) | `ComfyUI/output/Kimodo/<name>/` (NPZ, optional BVH and rig animation) |
| [HY-Motion 1.0 text to motion](#hy-motion-10-text-to-motion) | `output/HYMotion/<name>/` (NPZ, FBX, optional animated GLB and report) |
| [Hunyuan3D-Part mesh decomposition](#hunyuan3d-part-mesh-decomposition) | `ComfyUI/output/Hunyuan3D-Part/<name>/` (P3-SAM segments and optional XPart reconstruction) |
| [MeshAnythingV2 artist-style retopology](#meshanythingv2-artist-style-retopology) | `ComfyUI/output/MeshAnythingV2/<name>/` (low-poly GLB, OBJ and report) |
| [garment-gen / SwiftTailor 3D garments](#garment-gen--swifttailor-3d-garments) | `ComfyUI/output/GarmentGen/<name>/` (garment GLB, OBJ, sewing patterns and report) |
| [GarmentParticles generation](#garmentparticles-generation) | `ComfyUI/output/GarmentParticles/<name>/` (particle PLY, sewing patterns, renders and report) |
| [MatLat PBR texture generation](#matlat-pbr-texture-generation) | `ComfyUI/output/MatLat/<name>/` (PBR-textured GLB, texture strips and report) |
| [Infinigen procedural assets](#infinigen-procedural-assets) | `ComfyUI/output/Infinigen/<name>/` (procedural PBR GLB, optional baked OBJ and report) |
| [SpatialGen scene generation](#spatialgen-scene-generation) | `ComfyUI/output/SpatialGen/<name>/` (multi-view scene point clouds, render grids and report) |
| [cuacd convex decomposition](#cuacd-convex-decomposition) | `ComfyUI/output/CuACD/<name>/` (convex-hull collision GLB and report) |
| [meshoptimizer GLB optimization](#meshoptimizer-glb-optimization) | `ComfyUI/output/MeshOptimizer/<name>/` (optimized GLB and report) |
| [glTF-Validator validation](#gltf-validator-validation) | `ComfyUI/output/glTFValidator/<name>/` (JSON validation report) |
| [motionbricks generation](#motionbricks-generation) | `ComfyUI/output/MotionBricks/<name>/` (NPZ motion clips, BVH for SOMA, report) |
| [AniGen image to rigged mesh](#anigen-image-to-rigged-mesh) | `ComfyUI/output/Anigen/<name>/` (rigged GLB and skeleton preview) |
| [R-DMesh video-guided 4D mesh](#r-dmesh-video-guided-4d-mesh) | `ComfyUI/output/RDMesh/<name>/` (animated GLB and report) |
| [Animate a SkinTokens humanoid](#animate-a-skintokens-humanoid) | `/mnt/ssd/ComfyUI/output/Retarget/<name>/run_*/` (animated GLB and Blender scene) |
| [Sprint3D single-image mesh](#sprint3d-single-image-mesh) | `/mnt/ssd/ComfyUI/output/3D/<name>_sprint3d.glb` |
| [CurioMesh quad retopology](#curiomesh-quad-retopology) | `/mnt/ssd/ComfyUI/output/3D/<name>_curio.glb`, report |
| [AutoRemesher quad remesh](#autoremesher-quad-remesh) | `/mnt/ssd/ComfyUI/output/3D/<name>_autoremesher.obj`, `.glb`, report |
| [PBRGenerator AI-free maps](#pbrmaterial-generator-ai-free-pbr-maps) | `/mnt/ssd/ComfyUI/output/PBRGen/<name>/{base_color,depth,normal,roughness,metalness,ao}.png`, `pbrgen.json` |
| [SUPRA-Tex texture completion](#supra-tex-texture-completion) | `/mnt/ssd/ComfyUI/output/3D/<name>_supratex.glb` |
| [LATO.2 mesh regeneration](#lato2-topology-aware-mesh-regeneration) | `/mnt/ssd/ComfyUI/output/3D/<name>_lato2.glb` + conditioning render |
| [Motion2MixamoRig](#motion2mixamorig) | `/mnt/ssd/ComfyUI/output/Motion2Mixamo/<name>/` (animated GLB, motion data, previews and diagnostics) |
| Processed mesh | `/mnt/ssd/ComfyUI/output/3D/<name>_lp.glb`, report and optional texture sidecars |

## Check before you go on
- **Sheet:** there must be 4 separate panels, and the side views must be real 90° profiles. A thin object should look like a thin line from the side. If a panel shows a 3/4 view or the object rotated, run `sheet` again; each run uses a new random seed, unless you pass a seed that worked.
- **Views:** open the 4 PNGs. They should have a clean cut-out with no white halo, and no piece of a neighbouring panel.
- **Mesh:** an all-black texture is a known random NaN bug (about 2 in 9 runs), so run `mesh` again. A different look per run is normal, because the pipeline is not deterministic.
- **Known limits:** thin tips get cut flat (taper_tip.py in mv_recovered fixes swords), and small round details like a pommel wheel come out blocky.
- **If the Trellis2/Pixal3D node disappears or changes after a ComfyUI update**, run `$P pa.py check` first. Do **not** "fix it" by re-running `/mnt/ssd/ComfyUI/Pixal3D_GGUF_MultiView_Fix/install.sh`: the node installed here already has that fix plus later patches (rocm_safe_bake, camera calibration) that folder predates, so installing from it today would downgrade them. The installer knows this and refuses; only `FORCE=1` overrides it.

## Legacy Blender pass: prep / fix

Blender **4.2 or newer** is required; tested with Blender 5.2.3 LTS. Static props only.
Set `BLENDER_BIN=/absolute/path/to/blender` if Blender is not on PATH.
`COMFY_DIR` and `COMFY_PYTHON` can override the existing ComfyUI paths.

The processing order is:

1. Generate the original Pixal3D GLB and keep it untouched.
2. Repair topology using scale-relative boundary welding, degenerate/duplicate cleanup, separation of overconnected edges and bow-tie vertices, limited closed-hole filling and loose-element removal.
3. Optionally smooth/remesh; triangulate and reduce to the triangle budget.
4. Run cleanup again, recalculate normals and mark sharp shading edges without splitting the mesh.
5. xatlas charts + pack (fold-free; `--uv-method smart` for the old path), or Smart UV Project, normalize island scale, pack with pixel-based spacing, then isolate and repack faces with UV foldovers.
6. Transfer existing standard PBR materials onto the new UVs using CPU baking, or discard materials explicitly before retexturing.
7. Validate UV bounds, zero-area UVs, triangle overlap and topology; export with a JSON report.
8. Optionally run UltraTex using `keep_existing` UVs. Do not unwrap after the final texture bake.

The legacy `prep` command creates `<name>_lp.glb` with a default **40,000-triangle** budget. `mesh` and `all` now use the full production build described above. The original generated GLB remains separate. `PA_NO_FIX=1` explicitly skips production processing for a raw preview.

```bash
# Existing workflows automatically produce a cleaned, unwrapped copy:
$P pa.py mesh medallion
$P pa.py all medallion ~/refs/medallion.png "a metal medallion"

# Reprocess an existing generated mesh (or an external .blend/.obj/.fbx/.ply/.stl/.gltf):
$P pa.py prep medallion /path/to/medallion.blend --faces 40000 --formats glb,fbx,blend

# Preserve the full triangle count; 0 is explicitly forwarded to Blender:
$P pa.py fix medallion /path/to/medallion.blend --materials discard

# Smart UV normally rebakes existing Principled PBR material inputs:
$P pa.py prep lantern --texture-size 2048 --uv-margin-px 4

# Skip CPU texture transfer if you will immediately use UltraTex:
$P pa.py prep lantern --materials discard
$P pa.py texture lantern 2048

# Preserve an already textured model's UVs; errors if no UVs exist:
$P pa.py fix lantern /path/to/textured.glb --unwrap keep

# Sculpt base (Blender/ZBrush/SculptForge): floaters dropped, voxel remesh to one closed
# manifold of even quads, no UVs. Raw Pixal3D output has non-manifold edges, floaters and
# uneven decimated triangles that break brushes and dyntopo. Bake/retexture after sculpting.
$P pa.py sculpt lantern [mesh.glb] [0.001]   # voxel = detail captured (fraction of diagonal)
# -> _sculpt.blend: ~25-45k QuadriFlow quad cage + 3 multires levels holding the detail (sculpt here)
#    _sculpt.glb/.obj: the cage alone, for other sculpt apps (subdivide + project there)
```

Direct Blender use does not need ComfyUI:

```bash
blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
  --python prep_mesh.py -- /path/to/input.blend /path/to/output.glb \
  --faces 40000 --materials discard --formats glb,obj,fbx,blend
```

### Repair controls

| Flag | Default | Purpose |
|---|---|---|
| `--repair off/light/full` | full | Full uses a larger permitted hole-edge count; neither mode deletes nearby thin surfaces |
| `--faces N` | 40000 for prep; 0 for fix | Triangle budget; zero keeps all triangles after cleanup |
| `--angle DEG` | 35 | Sharp shading threshold; zero smooths all edges |
| `--uv-method M` | xatlas | `xatlas` charts and packs triangle meshes in `PA_XATLAS_PYTHON` (default the ComfyUI env), splitting folded faces off until none fold; `smart` = Blender Smart UV. Quad cages (sculpt) always use Smart UV; an xatlas failure falls back to Smart UV and is reported as `uv_method_fallback` |
| `--uv-angle DEG` | 66 | Smart UV projection threshold |
| `--uv-merge-faces N` | 20 | Merge Smart UV islands under N faces into a neighbour; 0 disables |
| `--texture-size N` | 2048 | Texture transfer resolution and UV margin reference |
| `--uv-margin-px N` | 4 | Island spacing at that resolution |
| `--weld-distance N` | 0.000001 | Boundary/loose vertices only, as fraction of diagonal; avoids blind interior welding |
| `--hole-max-edges N` | 12 light / 64 full | Only closed, unbranched boundary loops; zero disables filling |
| `--hole-max-diameter N` | 0.03 | Fraction of diagonal; zero permits any diameter |
| `--min-component-faces N` | 0 | Optional shard deletion; zero preserves small parts and chain links |
| `--source-up auto\|y\|z` | auto | `z` stands up a source that stores Z-up geometry in a Y-up GLB. **Pixal3D multiview outputs do** (they import lying on their back, so GameAssets pivots, engine imports and UltraTex's canonical views are wrong). `auto` picks `z` for glTF written by trimesh (raw ComfyUI/Trellis2 export) and `y` for everything else, so Blender-exported `_lp`/`_sculpt`/GameAssets files are never rotated twice. Pass `y` for a raw plain-Trellis2 (single-view) GLB, which is already Y-up |
| `--yaw DEG` | 0 | Turn the model about its up axis after `--source-up`; positive is counter-clockwise seen from above. Use 180 when Pixal3D reconstructed the model facing away from the front view. Recorded as `options.yaw`; the build log prints `PREP yaw <deg>` |
| `--dust-size F` | 0.015 | Remove open shells smaller than F × diagonal (zero-volume fins on generated surfaces); closed parts such as chain links stay; 0 disables |
| `--materials bake/discard` | bake | Transfer standard Principled PBR inputs, or prepare neutral UV mesh for texturing |
| `--strict` | off | Reject remaining open/non-manifold geometry |

No automatic pass can distinguish every intended opening from a missing face. Large/branched boundaries are left for review by default. `--strict` rejects those models instead of reporting them as closed. Open surfaces can be valid game geometry, so non-strict mode can export them with warnings.

For physically noisy geometry, try mild smoothing first:

```bash
$P pa.py prep medallion /path/to/medallion.blend --smooth-iterations 2 --smooth-factor 0.15 --materials discard
```

For severe intersections, an **opt-in voxel remesh** is available:

```bash
$P pa.py prep medallion /path/to/medallion.blend --voxel-size 0.0015 --materials discard
$P pa.py texture medallion 2048
```

Voxel size is relative to the mesh diagonal. Remeshing destroys old UVs and may erase thin chain links, tips or small holes. It is never enabled automatically. Smoothing can shrink details. Neither operation reconstructs the artist's intended hard-surface design from malformed generated geometry.

### Materials and exports

Smart UV mode transfers Base Color, Alpha, Roughness, Metallic and tangent-space Normal for standard Principled BSDF materials directly connected to Material Output. It uses surviving source UV data after cleanup; newly filled areas and removed details cannot be reconstructed. Nonstandard shaders require `--materials discard` and retexturing. This is not a general shader/material converter.

GLB embeds the resulting textures. Baked PNGs are also written to `<output>_textures/`; keep OBJ/MTL and FBX sidecars together when moving them. `--formats glb,obj,fbx,blend` writes all four. Blender supports both `.blend` input and a cleaned editable `.blend` output.

UV packing uses AABB island bounds for predictable headless performance. It favors reliability over maximum atlas occupancy. UV bounds, zero-area faces and actual triangle overlaps are checked. If Smart UV leaves foldovers, affected triangles get separate islands and are repacked. Subpixel slivers get a small minimum UV height to avoid numerical collapse. This can increase island count and reduce atlas efficiency. The overlap test stops after two million candidate tests; Smart UV export is rejected if validation cannot complete. `--unwrap keep` allows existing texture-reuse overlaps and reports them.

The pass fixes technical mesh problems; it does **not** certify a shipping game asset. Check the silhouette, remaining surface folds, UV texel density, engine scale, material appearance, LODs, collision and rigging requirements for the intended game.

### Reports and failures

Each output gets `<name>.report.json` and, through `pa.py`, `<name>.blender.log`.
The report includes input/output triangle counts, repairs, remaining boundary/non-manifold edges, UV bounds/area/overlaps, material state and exported paths. Reported mesh vertices are Blender topology vertices; game-format exports can have more vertices because UV seams and sharp normals split vertex attributes.
Invalid UVs, collapsed UV triangles, geometric degenerates or a failed strict topology check reject export. A Blender script exception produces a nonzero process exit. The runner requires a fresh successful report and the actual output file; an old file or a progress line cannot masquerade as success.

Coincident duplicate faces are removed. Closed islands consisting entirely of duplicate coincident faces have zero volume and are removed as collapse artifacts; ordinary small closed components are preserved. Isolated flat patches are not capped onto themselves.

### UltraTex

One-time setup: `bash setup_ultratex.sh`. Then `pa.py texture <name> [mesh-path] [1024|2048]`.
The default input prefers `<name>_lp.glb` over the full-resolution `<name>_game.glb`.
External models and older outputs without a current cleanup report are automatically prepared first. UltraTex always receives `uv_mode=keep_existing`, so it textures the Smart UV layout. Outputs remain under `ComfyUI/output/UltraTex/<name>*`.

The reference remains `ComfyUI/input/<name>_views/front.png`. UltraTex needs its existing ComfyUI nodes, weights and reference view. The Blender pass works independently of those GPU dependencies.

### Hi3D v1.0 refinement (optional, CUDA-only — wired, not yet run on a GPU)

[Hi3D v1.0](https://github.com/hi3d-official/Hi3Dv1.0) (Sparc3D-based) refines a coarse mesh's geometry from a reference image: 512 runs one pass, 1024 two, 1536 three, 25 scheduler updates each. Geometry only — no textures; run `texture` afterwards as usual.

```bash
bash setup_hi3d.sh        # repo + weights (10.7 GB, no GPU needed) + python 3.10 env (NVIDIA only); rerunnable
$P pa.py hi3d lantern     # newest raw GLB + input/lantern_views/front.png -> output/3D/lantern_hi3d.glb
$P pa.py prep lantern /mnt/ssd/ComfyUI/output/3D/lantern_hi3d.glb
```

Flags: `[mesh.glb] [seed] --resolution 512|1024|1536 --steps N --cpu-offload --offline`. `PA_HI3D_TIMEOUT` (default 4 h) caps one run. `HI3D ...` progress lines print live; the log is `<name>_hi3d.hi3d.log` and `<name>_hi3d.report.json` sits beside the GLB.

- The runner makes the same calls as the official `demo/refine_mesh.py`, in Hi3D's **own env** (`../Hi3Dv1.0/.venv`, weights in `../Hi3Dv1.0/models/`; `PA_HI3D_PYTHON` / `PA_HI3D_MODEL` override) — never the ComfyUI env. It pins python 3.10, torch 2.5.0+cu124, flash-attn 2.7.4.post1 and spconv-cu120.
- **It cannot run on the RX 6800**: Hi3D needs compute capability 8.0+, and spconv/flash-attn have no ROCm build. `setup_hi3d.sh` downloads the weights here and skips the env; rerun it on the NVIDIA machine. Even there, 1536 was validated only on a 96 GB H20 and no smaller card is established — start with `--resolution 512 --cpu-offload`.
- Hi3D returns every mesh centred on its vertex mean with a radius of one. The runner puts it back into the coarse mesh's frame (centre and size), so the GLB keeps the raw mesh's scale.
- Not verified until the first CUDA run: **axis convention**. The raw Pixal3D GLB is Z-up (it imports lying on its back) and Hi3D voxelizes the coarse mesh as-is, with no documented up/front axis. If the result comes out rotated against the front view, feed a stood-up mesh (`fix` output) as `[mesh.glb]`.

### Direct3D-V3 refinement (local, ROCm — working)

[Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) refines a coarse mesh against a reference view with a sparse DiT over raw SDF voxels (512 → 1024 → 1536 cascade, up to 2.8M faces). Runs on the RX 6800 via `dev/d3dv3/run_d3dv3_cascade.py` (per-stage dtypes: 512 fp16, 1024/1536 bf16 — gfx1030 details in `dev/D3DV3_ROCM.md`):

```bash
$P pa.py d3dv3 lantern        # newest raw GLB + input/lantern_views/front.png -> output/3D/lantern_d3dv3.glb
$P pa.py prep lantern /mnt/ssd/ComfyUI/output/3D/lantern_d3dv3.glb
```

The Phase 5 runner loads each denoiser once in its production dtype and reuses fixed conditioning projections in a bounded GPU cache. The measured adaptive BF16 backend is opt-in. [Phase 5 results and launch commands](dev/D3DV3_PHASE5.md)

The front view must be RGBA (BiRefNet background removal is broken on gfx1030; the pipeline's views are alpha renders, so this is the normal case). One-time setup: clone the repo into `dev/d3dv3/Direct3D-V3`, weights `wushuang98/Direct3D-V3` (~15 GB) into `models/direct3d_v3/Direct3D-V3`, and build the native voxelizer with `python dev/torch-rdna2/scripts/build_voxelizer.py`. `run_d3dv3_cascade.py` installs the gfx1030 Wave32 SAT voxelizer before importing the pipeline and prints per-stage backend diagnostics. It is bit-exact against the former pure-PyTorch path at 512/1024/1536 (0 missing, 0 extra voxels), runs ≈180-270× faster, and uses a 1-bit-per-voxel GPU bitset: 493 MB peak VRAM at 1536³ versus a 3.6 GB dense bool grid (`.benchmarks/phase2_voxelizer_validation.json`). There is no silent CPU fallback. Full 512→1024→1536 refinement on the lantern coarse mesh completed in 22 + 750 + 509 s (3.95 M output faces) — `.benchmarks/phase2_d3dv3_e2e.json`. Deep profiling showed the 1024 stage's fp32 `fa_forward_fp32_k<96,16,16>` cross-attention cost 42.5 s of one 46.8 s step; bf16 runs the same kernel in 1.5 s. A paired 512→1024 A/B with identical mesh/image/seed cut 824 s to 194 s with identical front silhouette IoU (0.841), 0.44% p95 surface deviation and no NaN/Inf, so 1024 now defaults to bf16 (`PA_D3DV3_1024_DTYPE=fp32` restores the old path). A production 512→1024→1536 rerun took 20 + 194 + 688 s (902 s vs 1281 s before; 3.74 M faces, front IoU 0.837 vs 0.838). Using the reference alpha mask (the old brightness threshold hid the dark brass object), front-view IoU is 0.838 — `.benchmarks/phase3_d3dv3_deep_profile.json`, `.benchmarks/phase3_d3dv3_quality.json`.

VecShape (Direct3D-V3's own Stage-1 coarse generator) is installed but **broken upstream** — it ignores conditioning even on CPU fp32; see `dev/D3DV3_ROCM.md` for the root-cause writeup. Keep Trellis2 for coarse meshes.

### BEN3 background removal (local, ROCm — working)

[BEN3](https://github.com/PramaLLC/BEN3) (DINOv3-ViT-B/16 + DPT multi-hypothesis head) cuts the subject out of any RGB image. It replaces the broken-on-gfx1030 BiRefNet:

```bash
$P pa.py cutout lantern path/to/photo.jpg    # -> input/lantern_cutout.png (RGBA), 5 s
```

One-time setup: node pack `ComfyUI-BEN3` in `custom_nodes/` (stock, no patch), weights `PramaLLC/BEN3/ben3.pth` (0.46 GB) into `models/BEN3/`. Hard requirements on this rig: the workflow pins **fp32** (fp16 is nondeterministic on some inputs) and the server needs **`MIOPEN_FIND_MODE=3`** (set in `launch_comfy_qwen.sh`) — gfx1030 MIOpen's default algo cache silently picks wrong convolutions in BEN3's DPT head. With both, mask IoU vs ground-truth alpha is 0.84–0.94 and runs are bit-identical. See `dev/BEN3_ROCM.md`.

### SAFE-Hair strand generation (local, ROCm — working)

[SAFE-Hair](https://safe-hair.github.io/) (NeurIPS 2026) turns a single photo into 3D strand hair with per-vertex colours sampled from the photo, exported as a GLB:

```bash
$P pa.py hair demo path/to/portrait.jpg        # -> output/3D/demo_hair.glb, ~50 s
$P pa.py hair demo path/to/portrait.jpg 42 --strands 8000
```

One-time setup: node pack `ComfyUI-SAFE-Hair` in `custom_nodes/` (needs the ROCm patches from `dev/patches/`), weights `safehair_hair20k.pt` + `curl_bank.npz` into `models/safe_hair/`, and the loader builds the head template once (3.5 GB USC-HairSalon download, deleted after). gfx1030 requirements (`MIOPEN_FIND_MODE=3`, `MEDIAPIPE_DISABLE_GPU=1`, no DISPLAY, mediapipe 0.10.x) are all set in `launch_comfy_qwen.sh`; MIOpen warmup patches make runs deterministic. See `dev/SAFE_HAIR_ROCM.md`. The GLB is in the template-head frame (metres, y up, face +z) — move/scale it onto your character's head.

### Kandinsky ImageSR 2.0 upscaling (local, ROCm — working)

[Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) is a one-step diffusion super-resolution model (x2/x4, tiled — any input size). Works on the RX 6800 unpatched:

```bash
$P pa.py upscale lantern path/to/image.png x2            # -> output/KandinskySR/lantern_sr_x2.png
$P pa.py upscale lantern render.png x4 --creativity 4    # 4 = default strength; 0 = closest to input
```

One-time setup: `kandinsky_image_sr_2.0_fp8.safetensors` (4 GB) into `models/diffusion_models/`, FLUX.1 VAE as `models/vae/flux1_vae.safetensors` (see `dev/KANDINSR_ROCM.md` for the ungated source). x2/creativity-0 is pixel-faithful (+0.23 dB over bicubic measured); deep x4 invents detail by design. ~70 s per 1024-tile run.

### Ideogram 4.6 GGUF text-to-image (local, ROCm)

[Ideogram 4.6 Dev](https://huggingface.co/realrebelai/Ideogram-4.6-Dev_GGUFs) GGUF text-to-image runs locally on the RX 6800 — single-pass generation with the rig's Qwen3-VL-8B text encoder and Flux2 VAE, no API key needed:

```bash
$P ./setup_ideogram.sh                                  # once: GGUF + ComfyUI-GGUF arch patch, then restart ComfyUI
$P pa.py ideo lantern "a glowing paper lantern on a wooden table, cinematic"
$P pa.py ideo poster "a vintage travel poster" 42 --preset quality --size 1024
```

Result: `output/Ideogram46/<name>.png`. Presets: `turbo` (12 steps, default), `default` (20), `quality` (48); structured JSON prompts supported. One-time setup downloads the 11.7 GB Q8_0 GGUF (best quality; override with `IDEOGRAM_QUANT=...` for smaller quants) and adds `"ideogram"` to ComfyUI-GGUF's architecture allowlist — see `dev/IDEOGRAM46_ROCM.md` for details and the required text-encoder/VAE files.

### SAM 3.1 open-vocabulary segmentation (local, ROCm)

[SAM 3.1](https://huggingface.co/Comfy-Org/sam3.1) segments objects in an image from a short text phrase ("guitar", "cake:2, window:4") using ComfyUI's built-in SAM3 nodes — no custom node pack. One-time setup downloads the 1.75 GB fp16 checkpoint, then restart ComfyUI:

```bash
$P ./setup_sam31.sh                                      # once: checkpoint -> models/checkpoints/, then restart ComfyUI
$P pa.py sam31 guitar path/to/photo.jpg "guitar"
$P pa.py sam31 cakes path/to/photo.jpg "cake:2, window:4" --threshold=0.6 --refine=3
```

Result: `input/<name>_sam31.png` (RGBA, original image with everything except the detected object made transparent). The 32-token CLIP prompt accepts comma-separated subjects with `:N` to cap detections per subject. See `dev/SAM31_ROCM.md` for the workflow graph, flags and limitations.

### AlphaAnything text-to-RGBA (local, ROCm)

[AlphaAnything](https://huggingface.co/WLuLi/AlphaAnything) generates a single transparent RGBA layer from a text prompt, using [supElement's native ComfyUI nodes](https://github.com/supElement/ComfyUI_Alpha_Anything) and the FLUX.2 Klein `t2rgba` adapter. One-time setup clones the node pack and downloads the ~495 MB adapter; restart ComfyUI after it finishes:

```bash
$P ./setup_alphaanything.sh                              # once: node pack + adapter, then restart ComfyUI
$P pa.py alpha butterfly "A delicate glass butterfly with translucent wings, isolated on a transparent background."
$P pa.py alpha relic "an ornate bronze astrolabe, isolated on a transparent background" 42 --size 768 --steps 8
```

Result: `output/AlphaAnything/<name>.png` (RGBA). Runs on the rig's existing FLUX.2 Klein Q8_0 GGUF, Qwen3-8B text encoder and Flux2 VAE — no other downloads. See `dev/ALPHAANYTHING_ROCM.md` for the workflow graph, flags and limitations.

### Marigold V2 depth / normals / albedo (local, ROCm)

[Marigold V2](https://github.com/huawei-bayerlab/marigold-v2) predicts depth, surface normals or albedo from a single image in one diffusion step, using [visualbruno's native ComfyUI nodes](https://github.com/visualbruno/ComfyUI-Marigold-v2) on the rig's existing Qwen-Image-Edit GGUF and Qwen VAE:

```bash
$P ./setup_marigold.sh                              # once: nodes + depth LoRA + prompt embeddings, then restart ComfyUI
$P pa.py marigold depthshot photo.png
$P pa.py marigold normalmap photo.png --modality=normals --max-side=768
$P pa.py marigold albedo photo.png --modality=albedo --checkpoint=Log-layered
```

Result: `output/MarigoldV2/<name>.png`. Depth is affine-invariant and shown with `Spectral_r` (warm near, blue far); `--checkpoint` selects any of the seven released depth parameterizations. See `dev/MARIGOLDV2_ROCM.md` for the workflow graph, flags and limitations.

### MoGe monocular geometry (native ComfyUI nodes, ROCm)

[MoGe](https://github.com/microsoft/moge) (CVPR'25) recovers depth, point maps and normals from a single photo. ComfyUI 0.38+ ships the nodes natively — only the [Comfy-Org weights](https://huggingface.co/Comfy-Org/MoGe) need downloading, no custom node pack:

```bash
$P ./setup_moge.sh                                  # once: MoGe checkpoints -> models/geometry_estimation/
$P pa.py moge depthshot photo.png                   # colored depth preview (default)
$P pa.py moge normalmap photo.png --mode=normal     # OpenGL-green normal map
$P pa.py moge meshshot photo.png --mode=mesh --decimation=2
```

Result: `output/MoGe/<name>.png` for `depth_colored`/`depth`/`normal`/`mask`, or `output/MoGe/<name>.glb` for `mesh` (textured, from the predicted point map). Default checkpoint is MoGe-2 VitL (metric scale + normals); `--checkpoint` also accepts the MoGe-1, MoGe-3 VitL and ViTG weights (MoGe-3 is much slower). `--resolution 0..9` trades detail for speed, `--fov DEGREES` overrides the auto-recovered camera FOV, `--threshold` controls depth-discontinuity culling for meshing. See `dev/MOGE_ROCM.md` for details.

### PBRFusion4 baked-texture depth / normal maps (local, ROCm)

[PBRFusion4](https://huggingface.co/NightRaven109/PBRFusion4) turns a baked texture into PBR maps with a single deterministic diffusion pass (no seed): [node pack](https://github.com/Night1099/COMFYUI-PBRFusion4). One command writes all five outputs:

```bash
$P ./setup_pbrfusion4.sh                             # once: node pack + ~4.1 GB checkpoint, then restart ComfyUI
$P pa.py pbrfusion4 brick brick_albedo.png           # 5 PNGs, upstream defaults
$P pa.py pbrfusion4 tile tile_albedo.png --opengl --intensity-blend=0.5 --no-optimize
```

Result: `output/PBRFusion4/<name>_{depth,depth_filtered,normal,normal_scharr,intensity}.png`. Normals default to DirectX (green Y down); `--opengl` flips green for glTF/Blender. `--optimize` (on by default) caps inference at 1024 px and resizes back; `--no-optimize` processes at full resolution. `--bilateral-d`, `--sigma-color`, `--sigma-space` tune depth smoothing and `--scharr` scales the Scharr normal gradient. See `dev/PBRFUSION4_ROCM.md`.

### SkinTokens automatic character rigging (local, ROCm)

**Blender playback** requires an animation clip. SkinTokens adds bones and skin weights. With a static input, the timeline stays still until you keyframe the armature or retarget a compatible animation. To check the rig in Blender, select the armature, enter Pose Mode, select a bone and press `R` to rotate it. Press `Esc` to cancel the test.

Importing a FloodDiffusion2 BVH creates a separate human armature. Use [retarget](#animate-a-skintokens-humanoid) to bake the action onto your character. The giraffe example needs quadruped motion even when its bones have Mixamo names.

[SkinTokens / TokenRig](https://github.com/VAST-AI-Research/SkinTokens) predicts a complete skeleton plus per-vertex skinning weights from a single character mesh. This uses [Aero-Ex's dependency-free ComfyUI port](https://github.com/Aero-Ex/ComfyUI-SkinTokens), which runs on ComfyUI's own model code (no Blender, flash-attn, transformers or diffusers needed) and works on gfx1030:

```bash
$P ./setup_skintokens.sh                              # once: node pack + 1.09 GB checkpoint, then restart ComfyUI
$P pa.py skintokens hero meshes/hero.glb              # rigged GLB, upstream defaults
$P pa.py skintokens hero meshes/hero.glb --bones=mixamo --seed=42 --num-beams=10
$P pa.py skintokens hero hero_rig.glb --use-skeleton --bones=ue5   # keep existing bones, skin only
```

Result: `output/SkinTokens/<name>.glb` — for glTF input only skeleton + skin are added; materials, textures, node hierarchy and animations are preserved. `--bones` chooses `articulated` (default), `mixamo`, `ue5` or `vroid` naming; `--style` selects the rig style (`articulation` default, `vroid`, `rignet`); `--use-skeleton` reuses an existing skeleton; `--postprocess` applies inverse-geodesic weight smoothing. Set `SKINTOKENS_QUANT=int8` before setup to fetch the smaller 0.70 GB INT8 ConvRot checkpoint. See `dev/SKINTOKENS_ROCM.md`.

### Hunyuan3D-Part mesh decomposition

[Tencent Hunyuan3D-Part](https://github.com/Tencent-Hunyuan/Hunyuan3D-Part) takes one static GLB, OBJ, PLY or STL. P3-SAM automatically groups triangles into numbered parts without reference images or a part list. For named parts based on reference views, use the existing `pa.py parts` command.

```bash
./setup_hunyuanpart.sh
$P pa.py hunyuanpart lantern_split output/3D/brasslantern_meshaxiom.glb
$P pa.py hunyuanpart lantern_fast output/3D/brasslantern_meshaxiom.glb --points 24000 --prompts 64 --prompt-bs 2
```

Open `ComfyUI/output/Hunyuan3D-Part/lantern_split/segments.glb` in Blender to select individual objects. `segments_exploded.glb` moves them apart for inspection. Colors identify parts. The workflow discards source materials, UVs, skinning and animation. Splitting the surface can leave open boundaries. `face_labels.npy` follows the triangle order of the flattened input loaded by Trimesh. `run.json` maps labels to object names, bounds and face counts. Faces with negative labels stay in a separate `unassigned` object. Use a fresh output name for each run.

**Optional XPart reconstruction** generates new geometry from the segmentation boxes. Install the larger checkpoints once, then use `--xpart` to create `xpart.glb` and `xpart_exploded.glb` alongside the original segmentation. Inspect the fit and topology before use. The model accepts up to 50 boxes. More parts increase memory use and decoding time.

```bash
./setup_hunyuanpart.sh --xpart
$P pa.py hunyuanpart lamp_rebuilt ~/models/lamp.glb --xpart --steps 50 --resolution 256
```

On a 16 GB Radeon RX 6800, the three-piece lamp test used `--points 24000 --prompts 64 --prompt-bs 3 --xpart --steps 25`. The integration runs the conditioner, transformer and decoder in sequence to limit VRAM use. It also filters the sampled points against each box so a long triangle touching the box cannot supply points from outside it.

- Default sampling uses 50,000 surface points, 128 prompts, batches of 4 and seed 42. Try `--prompt-bs 1` first if memory runs low. Use `--no-postprocess` to skip the final small-region merge. XPart defaults to 50 diffusion steps and resolution 256, with 512 available for finer reconstruction.
- The installer pins [source e96be06](https://github.com/Tencent-Hunyuan/Hunyuan3D-Part/tree/e96be065375438962375b55326416291342958a7) and [weights 6771744](https://huggingface.co/tencent/Hunyuan3D-Part/tree/677174466c53571e8bacd5050dff5948734a1a4d). P3-SAM needs about 451 MB of weights, or 9.5 GB total with XPart. `PA_HUNYUANPART_ROOT` overrides `dev/hunyuanpart`. The isolated environment inherits `COMFY_PYTHON` and needs GPU PyTorch, compatible FlashAttention and spconv. On ROCm, setup reuses the LATO.2 HIP spconv port or installs it locally.
- The integration incorporates the sampling fixes from [PR #6](https://github.com/Tencent-Hunyuan/Hunyuan3D-Part/pull/6) and [PR #18](https://github.com/Tencent-Hunyuan/Hunyuan3D-Part/pull/18). Both modes use the same P3-SAM predictor and batch size. The P3-SAM checkpoint includes Sonata weights, so setup needs no separate Sonata download or root cache. The original upstream demo commands are outside this workflow.
- Review the [Tencent Hunyuan 3D-Part Community License](https://github.com/Tencent-Hunyuan/Hunyuan3D-Part/blob/e96be065375438962375b55326416291342958a7/LICENSE) and [third-party notices](https://github.com/Tencent-Hunyuan/Hunyuan3D-Part/blob/e96be065375438962375b55326416291342958a7/NOTICE). The license excludes the EU, UK and South Korea and has additional commercial and distribution terms.

### MeshAnythingV2 artist-style retopology

[MeshAnythingV2](https://github.com/buaacyw/MeshAnythingV2) (ICCV 2025) turns a dense mesh into a clean, artist-created low-poly mesh using adjacent mesh tokenization. It works best on sharp, watertight geometry from reconstruction or scanning — feed-forward 3D generators can be too soft. Output stays under about 1600 faces. Normals and materials from the source are not kept.

```bash
./setup_meshanythingv2.sh
$P pa.py meshanythingv2 lantern_low output/3D/brasslantern_meshaxiom.glb --mc
$P pa.py meshanythingv2 lantern_detail output/3D/brasslantern_meshaxiom.glb --mc --mc-level 8 --seed 42
```

`--mc` runs Marching Cubes first to match the training domain; level 7 is a 128³ grid and level 8 is 256³. Use a fresh name for each run. Output goes to `ComfyUI/output/MeshAnythingV2/<name>/` as `<name>.glb`, `<name>.obj` and `run.json`; the report records the seed, face count and bounds. `--sampling` enables stochastic decoding instead of greedy decoding.

- On a 16 GB Radeon RX 6800, the brass lantern test with `--mc --seed 42` took about 3.4 minutes and produced 1,660 faces. See `output/MeshAnythingV2/lantern_ma2/` for the GLB, OBJ, report and preview.
- Setup pins [source 461d3b6](https://github.com/buaacyw/MeshAnythingV2/tree/461d3b6ed750ab3443281b2e4a0e30e8ee98097e) and [weights](https://huggingface.co/Yiwen-ntu/meshanythingv2) (`model.safetensors`, about 2 GB, plus `config.json`). `PA_MESHANYTHINGV2_ROOT` overrides `dev/meshanythingv2`.
- The installer creates an isolated venv inheriting the rig's ROCm PyTorch and flash-attn build, and pins Transformers 4.39.3 / Accelerate 0.28.0 because newer releases removed `to_bettertransformer` and changed `generate()`. The OPT-350M config is cached at setup so inference runs offline. A visible AMD or NVIDIA GPU is required.
- The integration patches upstream to load the cached weights and OPT config locally. Upstream's inference script still constructs the point cloud and detokenizes the generated faces; this runner stages one mesh, validates the result and publishes the GLB atomically.
- Upstream code is under the [S-Lab License 1.0](https://github.com/buaacyw/MeshAnythingV2/blob/main/LICENSE.txt), which permits non-commercial use with attribution. Review it before redistributing generated assets.

### garment-gen / SwiftTailor 3D garments

[SwiftTailor](https://github.com/Qualcomm-AI-research/garment-gen) (CVPR 2026) generates a sewing pattern from text and/or a front-view image with PatternMaker (InternVL3-2B + Qwen2), then reconstructs a watertight 3D garment mesh with GarmentSewer. The mesh needs no cloth simulator and is simulation-ready.

```bash
./setup_garmentgen.sh
$P pa.py garmentgen dress_coat --text "a long-sleeve wool coat"
$P pa.py garmentgen dress_photo --image assets/dress.png --text "sleeveless summer dress"
```

Output goes to `ComfyUI/output/GarmentGen/<name>/`: `<name>.glb`, `<name>.obj`, the generated sewing-pattern JSON files and `run.json`. Use a fresh name for each run.

- Setup pins [garment-gen 59ff6cb](https://github.com/Qualcomm-AI-research/garment-gen/tree/59ff6cbd99ee649a1a2cb026c002eebe7ac3f0ff) and [GarmentCode d449629](https://github.com/maria-korosteleva/GarmentCode/tree/d449629979028123a5c4dc9e732a2ec19b7fce31). It fetches the [v1.0.0 release weights](https://github.com/Qualcomm-AI-research/garment-gen/releases/tag/v1.0.0) (~8.6 GB in five parts) and the InternVL3-2B tokenizer, and caches them under `dev/garmentgen`. Set `PA_GARMENTGEN_ROOT` to override that directory.
- The installer uses an isolated venv inheriting the rig's ROCm PyTorch. Inference needs neither the NVIDIA Warp cloth simulator nor DeepSpeed/pytorch3d, so those CUDA-only dependencies are skipped. `--precision` defaults to `bf16`; `--resolution` controls the boxmesh coarseness (larger is faster).
- On a 16 GB Radeon RX 6800, the text test with `--text "a long-sleeve wool coat"` took about 2 minutes and produced 174,637 faces. See `output/GarmentGen/coat_text/` for the GLB, OBJ, sewing pattern, report and preview.
- On this machine the system fontconfig needs a newer expat than Conda's copy exposes, so the runner preloads `/usr/lib/libexpat.so.1` for CairoSVG. PatternMaker uses its eager-attention fallback because the flash-attn varlen path fails to generate with Qwen2 on gfx1030. A visible AMD or NVIDIA GPU is required.
- Upstream is [BSD-3-Clause-Clear](https://github.com/Qualcomm-AI-research/garment-gen/blob/main/LICENSE).

### GarmentParticles generation

[GarmentParticles](https://github.com/garment-particles/GarmentParticles) (SIGGRAPH 2026) generates a 3D garment as a particle cloud (PGF) and then reconstructs its sewing pattern (edge model). Output is a point cloud plus pattern data rather than a triangle mesh; use [garment-gen](#garment-gen--swifttailor-3d-garments) if you need a finished GLB.

```bash
./setup_garmentparticles.sh
$P pa.py garmentparticles coat_particles --text "a long-sleeve wool coat" --samples 1 --steps 50
$P pa.py garmentparticles coat_uncond --mode uncond --samples 1
```

Output goes to `ComfyUI/output/GarmentParticles/<name>/`: generated `pcd_*.ply` clouds (green = inside, red = outside), pattern serializations, `panel_data_*.npz`, preview PNGs, captions and `run.json`. Use a fresh name for each run.

- Setup pins [source 328e973](https://github.com/garment-particles/GarmentParticles/tree/328e9735a46b7638cf6f0348a85c5a146b16cd69) and downloads the PGF-text and edge [DCP checkpoints](https://huggingface.co/georgeNakayama/GarmentParticles) (~23 GB) plus released captions, edge vectors and one particle shard (~2.4 GB) into `dev/garmentparticles`. `PA_GARMENTPARTICLES_ROOT` overrides the root; `PA_GP_SKIP_WEIGHTS=1` and `PA_GP_SKIP_DATA=1` skip the respective downloads.
- The integration patches the dataset to synthesize a minimal conditioning spec and blank renders when the full GarmentCodeData-v2 set is absent, so text and unconditional sampling work without it. Supply real specs/renders with `--gcd-dir` to evaluate against ground truth. Image and sketch conditioning still need the corresponding GCDv2 or line-art datasets and the upstream image/sketch checkpoints.
- `--text` overrides the dataset caption; otherwise the released caption for each sample is used. `--samples` limits how many garments are generated, `--steps` controls diffusion steps, `--backend` selects torch or flash-attn attention, `--dtype` sets the autocast dtype (fp16 by default) and `--tokens` reduces point-cloud tokens for smoke tests. `--naive-attn` switches to a pure-PyTorch varlen attention implementation.
- **GPU limitation:** on the gfx1030 Radeon used here the released checkpoints produce non-finite particle clouds, and the runner rejects them rather than publishing invalid samples. Installation, model loading, dataset preparation and both diffusion stages were verified locally; generating usable garments currently needs an NVIDIA GPU. Use a newer ROCm flash-attn/ckpt combination if retrying on AMD.
- The CUDA Earth Mover's Distance extension is only used by the interactive editing server, so it is not built here. Upstream is [MIT licensed](https://github.com/garment-particles/GarmentParticles/blob/main/LICENSE).

### MatLat PBR texture generation

[MatLat](https://github.com/KAIST-Visual-AI-Group/MatLat) (CVPR 2026 Highlight) generates PBR material maps from a mesh and a text prompt: MatVAE encodes the material latent space and MatDiff renders geometry-conditioned albedo/roughness/metallic maps, which are unprojected back onto the mesh. Unlike [garment-gen](#garment-gen--swifttailor-3d-garments) it textures an existing mesh rather than generating one.

```bash
./setup_matlat.sh
$P pa.py matlat leather_coat input/coat.glb --prompt "worn brown leather with brass buttons" --steps 30
$P pa.py matlat ceramic_vase input/vase.glb --text "glazed blue ceramic" --keep-strips
```

Output goes to `ComfyUI/output/MatLat/<name>/`: a stable `<name>.glb` plus the upstream `<mesh stem>.glb`, optional texture strips/QA renders, `cpsnr.json` and `run.json`. Use a fresh name for each run; the runner refuses to overwrite an existing folder and validates every GLB before publishing.

- Setup pins [source a0ce5d3](https://github.com/KAIST-Visual-AI-Group/MatLat/tree/a0ce5d359bb58cad503099d109955b1c88dbab05) and downloads the [MatVAE and MatDiff checkpoints](https://huggingface.co/32V/MatLat) (~5.7 GB, CC BY-NC 4.0), the RealESRGAN and LaMa post-processing weights, SD3.5-medium (~16 GB, from an ungated mirror because `stabilityai/stable-diffusion-3.5-medium` requires licence approval here) and the null prompt embeddings into `dev/matlat`. `PA_MATLAT_ROOT` overrides the root, `PA_MATLAT_SD35_REPO` the SD3.5 mirror; `PA_MATLAT_SKIP_WEIGHTS=1` and `PA_MATLAT_SKIP_SD35=1` skip the respective downloads.
- The patch makes CV-CUDA optional with an OpenCV inpaint fallback for UV padding (CV-CUDA is NVIDIA-only), keeps the three SD3.5 text encoders on the CPU by default so the diffusion transformer fits in 16-20 GB of VRAM (`--gpu-text` restores GPU encoding), and adds a pure-PyTorch sparse-attention reference path (`--ref-attn`). The Triton kernel and nvdiffrast were both verified working on the RX 6800 here; `--steps`, `--guidance`, `--seed`, `--precision`, `--negative`, `--uv-size` and `--keep-strips` map to the upstream inference flags. The patch also makes LaMa's view-inpaint resolution configurable (`--inpaint-size`, default 512): upstream hardcodes 1024², which OOMs a 16 GB GPU here.
- **VRAM:** verified end-to-end here with `--uv-size 512` on the RX 6800 (16 GB). Upstream's 1024 default OOMs in LaMa's UV-atlas inpainting on this card, so the runner defaults to 512; raise `--uv-size` only on a larger GPU. The 30-step run takes about 10 minutes including model loading and CPU text encoding.
- The upstream repository has no LICENSE file; the released checkpoint weights are [CC BY-NC 4.0](https://huggingface.co/32V/MatLat) (non-commercial).

### Infinigen procedural assets

[Infinigen 2.0](https://github.com/princeton-vl/infinigen) (Princeton VL) composes procedural generators into arbitrary objects, materials and rooms. The runner executes a generator chain with a seed, exports the meshes with Infinigen's baked-texture OBJ exporter and converts them to a PBR GLB. No GPU or downloaded weights are needed — generation is CPU-only Blender.

```bash
./setup_infinigen.sh
$P pa.py infinigen sofa_01 sofa_rand --seed 0
$P pa.py infinigen bricks_01 bricks_rand material_sphere --seed 7 --keep-obj
```

Append any of Infinigen's generators (`chair_rand`, `lamp_rand`, `room_livingroom_rand`, …); `export_obj` is added automatically when the chain has no exporter. Output goes to `ComfyUI/output/Infinigen/<name>/`: `<name>.glb` plus `run.json`, with the baked OBJ/MTL/textures and upstream `metadata.json` when `--keep-obj` is set. Use a fresh name for each run; the runner refuses to overwrite an existing folder and validates every GLB before publishing.

- Setup pins [source 3a33ea7](https://github.com/princeton-vl/infinigen/tree/3a33ea7191a9cece395eb572ee6136643b3c2a80) into `dev/infinigen` and installs it into an isolated Python 3.11 `uv` venv (`bpy` 4.2 and `procfunc` come from the pinned project). `PA_INFINIGEN_ROOT` overrides the root.
- `infinigen_export_glb.py` imports the baked OBJ with Blender (trimesh drops the baked material maps) and exports a GLB. Blender may segfault on interpreter teardown, so the helper exits deliberately after writing the file. `--threads` sets Blender's CPU thread count.
- Infinigen V2 is a preview release; object meshes are dense (a sofa is ~1 M faces and its GLB ~90 MB). Decimate before game use if needed. The upstream code is [BSD-3-Clause](https://github.com/princeton-vl/infinigen/blob/main/LICENSE).

### SpatialGen scene generation

[SpatialGen](https://github.com/manycore-research/SpatialGen) (3DV 2026) generates a 3D indoor scene from a semantic layout, conditioned on a reference image (i2s) or a text description via FLUX-ControlNet (t2s). The runner stages a scene from the released test set, invokes the pinned upstream multi-view diffusion and publishes its per-room point clouds and render grids.

```bash
./setup_spatialgen.sh
$P pa.py spatialgen room_01 --scene scene_00000 --seed 2025
$P pa.py spatialgen styled_01 --mode t2s --prompt "a bright modern living room" --steps 20
```

Output goes to `ComfyUI/output/SpatialGen/<name>/`: `validation/<tag>/<infer_tag>/val/<room>/` with `inference_results.npz`, generated `*.ply` point clouds and preview PNGs, plus `run.json`. Use a fresh name for each run; the runner refuses to overwrite an existing folder.

- Setup pins [source 677c116](https://github.com/manycore-research/SpatialGen/tree/677c1168b359b00ae4a64a58783bc71048aabcdd) into `dev/spatialgen`, installs the pure-Python dependencies into an isolated venv and downloads the [SpatialGen-1.0 weights](https://huggingface.co/manycore-research/SpatialGen-1.0) (~3 GB) and the [SpatialGen test set](https://huggingface.co/datasets/manycore-research/SpatialGen-Testset) (~1.3 GB, 48 rooms). `PA_SPATIALGEN_ROOT` overrides the root; `PA_SPATIALGEN_SKIP_WEIGHTS=1` and `PA_SPATIALGEN_SKIP_DATA=1` skip the downloads.
- **GPU limitation:** inference requires an NVIDIA GPU. `pytorch3d`, `xformers` and the CUDA `diff-gaussian-rasterization` extension used by Sparse-RaDeGS cannot be built on the ROCm host here, so only staging, argument handling and output collection are verified locally; no scene was generated. Install those CUDA extensions on an NVIDIA machine before running a real job. `--mode t2s` additionally needs FLUX.1-dev and the FLUX.1-Wireframe ControlNet LoRA, downloaded on first use.
- The weights are derived from SD 2.1 ([CreativeML Open RAIL++-M](https://github.com/Stability-AI/stablediffusion/blob/main/LICENSE-MODEL)) and the wireframe LoRA is [FLUX.1-dev Non-Commercial](https://github.com/black-forest-labs/flux/blob/main/model_licenses/LICENSE-FLUX1-dev); the upstream repository is [MIT licensed](https://github.com/manycore-research/SpatialGen/blob/main/LICENSE).

### cuacd convex decomposition

[cuacd](https://github.com/eliphatfs/cuacd) (SIGGRAPH Asia 2026) is a fully GPU-resident approximate convex decomposition tool. It splits a mesh into convex hulls that physics engines, motion planners and grasping pipelines can query far faster than a raw triangle soup. The runner uses the upstream CLI and publishes a single GLB with one node per convex part.

```bash
./setup_cuacd.sh
$P pa.py cuacd chair_01 assets/chair.glb --threshold 0.05
$P pa.py cuacd tight_01 assets/chair.glb --threshold 0.02 --preprocess on --parts
```

Output goes to `ComfyUI/output/CuACD/<name>/`: `<name>.glb` (one convex part per node) plus `run.json` with the part count and the parameters used. Lower `--threshold` fits tighter but yields more parts; `--preprocess on` remeshes to a watertight manifold first (upstream `auto` only remeshes when its audit kernel flags the input). `--parts` saves the cut fragments instead of their convex hulls. Use a fresh name for each run; the runner refuses to overwrite an existing folder.

- Setup pins [source 8aa6979](https://github.com/eliphatfs/cuacd/tree/8aa697953cf00d97bd84af61c330dadc42f99383) into `dev/cuacd` and installs the published `cuacd` wheel into an isolated venv. `PA_CUACD_ROOT` overrides the root. No CUDA toolkit, PyTorch or model weights are needed — kernels ship pre-compiled.
- **GPU limitation:** cuacd kernels need an NVIDIA GPU (sm_70+) and `libcuda.so.1`. There is no NVIDIA driver on this ROCm host, so only staging, argument handling and output collection are verified locally; no mesh was decomposed here. Run `pa.py cuacd` on an NVIDIA machine. Upstream is [LGPL-2.1-or-later](https://github.com/eliphatfs/cuacd/blob/main/LICENSE).

### meshoptimizer GLB optimization

[meshoptimizer](https://github.com/zeux/meshoptimizer) provides `gltfpack`, a CLI that optimizes glTF/GLB files for GPU rendering: vertex-cache and vertex-fetch reordering, quantization, and optional mesh compression or simplification. The runner publishes a standard, ready-to-use GLB.

```bash
./setup_meshoptimizer.sh
$P pa.py meshopt chair_01 assets/chair.glb
$P pa.py meshopt small_01 assets/chair.glb --simplify 0.5 --compress --precision 12
```

Output goes to `ComfyUI/output/MeshOptimizer/<name>/`: `<name>.glb` plus `run.json` with the parameters used. By default only the safe optimizations run (vertex-cache/fetch + 16-bit quantization), producing a GLB any loader can read. Use `--compress` for `EXT_meshopt_compression` (smaller file, requires a meshopt decoder downstream), `--simplify R` to target a triangle/point ratio `R` in `(0, 1]`, `--no-quantize` to keep float positions, and `--keep-nodes` to preserve named nodes. Use a fresh name for each run; the runner refuses to overwrite an existing folder.

- Setup pins [source 67a14bf](https://github.com/zeux/meshoptimizer/tree/67a14bf4845963b35b67f857234ab3baf62260d9) into `dev/meshoptimizer`, builds `gltfpack` with the local C++ toolchain (CMake, Release) and places the binary at `dev/meshoptimizer/gltfpack`. `PA_MESHOPT_ROOT` overrides the root. No GPU, Python venv, CUDA toolkit or weights are needed — this integration runs fully on this host, and a real GLB round-trip is covered by the tests. Upstream is [MIT licensed](https://github.com/zeux/meshoptimizer/blob/master/LICENSE.md).

### glTF-Validator validation

[glTF-Validator](https://github.com/KhronosGroup/glTF-Validator) is the Khronos reference validator for glTF 2.0. It checks JSON/GLB structure, buffers and accessors, images and known extensions, and emits a JSON report of errors, warnings, infos and hints.

```bash
./setup_gltfvalidator.sh
$P pa.py gltfval chair_check assets/chair.glb
$P pa.py gltfval strict_check assets/chair.glb --max-issues 20 --fail-on warning
$P pa.py gltfval quiet_check assets/chair.glb --ignore BUFFER_VIEW_TARGET_MISSING
```

Output goes to `ComfyUI/output/glTFValidator/<name>/`: `<name>.report.json` (the full validator report) plus `run.json` with the parameters and issue counts. By default the command is **report-only** — it always publishes the report and exits 0. Use `--fail-on none|error|warning|info|hint` to make it exit non-zero when an issue at or above that severity is found (useful in CI); the report is still written. `--max-issues N` caps reported issues (0 = unlimited) and `--ignore CODE` mutes an issue code (repeatable). Use a fresh name for each run; the runner refuses to overwrite an existing folder.

- Setup pins [source 40a561d](https://github.com/KhronosGroup/glTF-Validator/tree/40a561dad1bfaee4f1adbcb3d0fb0718fdf6b200) into `dev/gltfvalidator` for lineage and installs the matching published npm package `gltf-validator@2.0.0-dev.3.10` into an isolated prefix, with a local Node binary. `PA_GLTFVAL_ROOT` overrides the root. No Dart SDK is needed — the pinned source declares Dart `<3.0.0`, but the npm artifact is compiled to JS, so this integration runs fully on this host (a real GLB validation is covered by the tests). Upstream is [Apache-2.0 licensed](https://github.com/KhronosGroup/glTF-Validator/blob/main/LICENSE).

### motionbricks generation

[motionbricks](https://github.com/NVlabs/motionbricks) (NVIDIA) generates humanoid/robot motion between keyframe poses at 30 Hz: SOMA human and Unitree G1. Upstream requires TensorRT/NVIDIA; we apply the open [AMD/ONNX PR #4](https://github.com/NVlabs/motionbricks/pull/4) locally (`patches/motionbricks-amd-pr4.patch`). That decouples TensorRT and adds ONNX Runtime: on Linux there is no DirectML provider, so inference runs on **CPU**; on Windows an AMD GPU uses DirectML; on NVIDIA TensorRT remains available. This is CPU inference here, not ROCm GPU acceleration.

```bash
./setup_motionbricks.sh                       # ~2 GB clone + LFS models (~1 GB), uv venv
$P pa.py motionbricks walk_01                  # SOMA: NPZ + BVH
$P pa.py motionbricks g1_run --model unitree_g1 --segments 3
```

Output goes to `ComfyUI/output/MotionBricks/<name>/`: `<name>.npz` (one array per chained generation), `<name>.bvh` for SOMA only (G1 uses DOF coordinates, which have no BVH skeleton), and `run.json` with model/layout/frame counts. `--segments N` (1–8) chains generations; `--targets T1,T2,...` sets target times in the source clip; `--clip` overrides the bundled walk clip. Use a fresh name for each run; the runner refuses to overwrite an existing folder.

- Setup pins [source 54fc563](https://github.com/NVlabs/motionbricks/tree/54fc563aeaaf819a753d72cc9fdc6713989cdd43), pulls LFS assets (bundled FP16/FP32 ONNX models), applies PR #4 from `patches/`, and syncs an isolated uv venv (Python 3.12, ONNX Runtime 1.31, warp 1.17). `PA_MOTIONBRICKS_ROOT` overrides the root. `--precision` and `--backend` are recorded for provenance; upstream's `auto` path selects CPU here. Verified end-to-end on this host: CPU generation produced 26- and 50-frame segments, and the exported SOMA BVH round-tripped through upstream's loader. Upstream is [Apache-2.0 / CC-BY-4.0 licensed](https://github.com/NVlabs/motionbricks/blob/main/LICENSE).

### AniGen image to rigged mesh

[VAST-AI AniGen](https://github.com/VAST-AI-Research/AniGen) predicts geometry, a skeleton and skin weights from one image. Use a transparent PNG with the limbs visible. For opaque images, the background remover downloads BiRefNet on first use.

```bash
./setup_anigen.sh
$P pa.py anigen owl dev/anigen/AniGen/assets/cond_images/owl.png
$P pa.py anigen robot ~/refs/robot.png --seed 7
```

Open `ComfyUI/output/Anigen/<name>/mesh.glb` in Blender and select the armature in Pose Mode. The rig starts in its rest pose with no animation clip. `skeleton.glb` is a separate visual preview. The folder also includes `processed_image.png` and `run.json`. Choose a new name for each run.

The default models ran on a 16 GB RX 6800. Check the result before animating. Rotate each limb in Pose Mode and inspect the mesh from the side. On the example owl, most vertices followed one shoulder. A different seed left gaps above the feet. Try another seed for disconnected geometry, or repaint the weights if the skeleton fits but a limb moves the wrong vertices.

Setup pins AniGen at `c49db3d` and the [model files](https://huggingface.co/VAST-AI/AniGen) at `53af954`. The default inference files occupy about 9 GB. Set `PA_ANIGEN_ROOT` to move the checkout, checkpoints and virtual environment from `dev/anigen`. The environment inherits the PyTorch stack from `COMFY_PYTHON`.

- On ROCm, use the project's ComfyUI environment with HIP-compatible `flash_attn` for sparse attention. Setup reuses the LATO.2 HIP spconv installation when available. The ROCm patch releases models between stages and uses SciPy for neighbor queries and Open3D for geometry processing and UV texture baking. It omits upstream's multiview visibility filtering.
- On NVIDIA, setup uses upstream's CUDA installer. Upstream specifies at least 18 GB VRAM. Check [third-party licenses](https://github.com/VAST-AI-Research/AniGen/blob/main/THIRD_PARTY_LICENSES.md) for training extensions.
- Default models are `ss_flow_solo` and `slat_flow_auto`. To control joint density, run `./setup_anigen.sh --all-flows` once, then add `--slat-flow ckpts/anigen/slat_flow_control --joints-density 2`. Density runs from 0 to 4. Inspect deformation after changing it. See `$P pa.py anigen --help` for guidance scales and skin-weight options.

### MeshAxiom-Base single-image geometry

[MeshAxiom](https://github.com/AlayaLab/MeshAxiom) generates an **untextured triangle mesh** from one photo or transparent PNG. This command runs locally without the ComfyUI server, a turnaround sheet or Blender. It leaves the existing `mesh` and `all` workflows unchanged.

```bash
./setup_meshaxiom.sh                     # once, about 21 GB of weights
$P pa.py meshaxiom lamp ~/refs/lamp.png --face-budget 4000 --seed 7
$P pa.py prep lamp --materials discard   # optional cleanup and UVs

# Reproduce the upstream example with its black background
$P pa.py meshaxiom cockpit dev/meshaxiom/MeshAxiom/examples/reference.png --background keep
```

- `--face-budget` is a target between 100 and 30,000. The actual triangle count can differ. The defaults are 4,000 faces and vertex seed 2026082301. Larger meshes need more VRAM.
- `--background auto` uses existing transparency or runs rembg on the CPU for opaque images. The first removal may download U²-Net. Use `alpha` to require transparency, `keep` to preserve the full frame and ignore alpha, or `remove` to force removal.
- Each run keeps the Y-up GLB, Z-up OBJ, arrays and reports under `ComfyUI/output/MeshAxiom/<name>/<run>/`. A successful run also updates `ComfyUI/output/3D/<name>_meshaxiom.glb` for `prep`, `fix` or `asset` by name. Inspect the mesh for open boundaries before using it for collision or printing.

Setup pins the source and [Base weights](https://huggingface.co/AlayaLab/MeshAxiom-Base), verifies checkpoint hashes and writes a separate sequential-worker configuration. On the 16 GB RX 6800 the local patch converts each worker's linear layers to bfloat16 in place to avoid a second full-size transformer allocation. The downloaded weights stay unchanged.

On ROCm the patch runs the model directly with cached attention keys and values. Repeated GPU graph replay crashed in `libhsa-runtime64` on gfx1030 with ROCm 7.2. CUDA builds retain graph replay. During a run, check `status.json` in the printed run directory for the current stage. Reading and verifying the checkpoints can take several minutes on a hard drive before GPU activity starts.

The cockpit example above took about 9 minutes on the RX 6800 with PyTorch 2.12 and ROCm 7.2. Two runs produced identical GLBs with 2,570 vertices and 4,803 triangles. The raw mesh had open boundaries.

The [lantern reference](output/SAM31/lantern_test.png) produced a [raw GLB](output/3D/brasslantern_meshaxiom.glb) with 3,576 triangles at a target of 3,500, seed 7 and `--background alpha`. The [raw preview](output/3D/brasslantern_meshaxiom0.png) shows the opaque panes and bent handle. [Starfall](output/3D/Starfall.png) is a separate Blender rebuild using the generated proportions, with new geometry and materials. Download the [Blender file](output/3D/Starfall.blend) or [finished GLB](output/3D/Starfall.glb).

Use the rig's existing Python 3.11 or 3.12 environment with GPU PyTorch, torchvision, Transformers 4.57.x, einops, NumPy, SciPy, Pillow, PyYAML, trimesh, numba, rembg, ONNX Runtime and huggingface_hub. Set `COMFY_PYTHON` and `PA_MESHAXIOM_ROOT` for both setup and generation to override the interpreter and installation directory (default `dev/meshaxiom/`). The [weight terms](https://huggingface.co/AlayaLab/MeshAxiom-Base/blob/main/LICENSE.md) are separate from the source license.

#### Vampire chestplate test

With one transparent front view, `--background alpha --face-budget 4000 --seed 2026082301`, MeshAxiom generated 2,254 vertices and 4,227 triangles in about 8½ minutes on the RX 6800. The raw mesh faces +X in glTF. The front silhouette overlapped the reference by 92% (intersection over union), but both armholes were capped and fine engraving was lost.

| Sample | Triangles | Blender previews |
|---|---:|---|
| [Raw MeshAxiom GLB](output/3D/vampire_chestplate_meshaxiom.glb) | 4,227 | [Front](output/3D/vampire_chestplate_meshaxiom_front.png) · [Side](output/3D/vampire_chestplate_meshaxiom_side.png) · [Back](output/3D/vampire_chestplate_meshaxiom_back.png) · [Three-quarter](output/3D/vampire_chestplate_meshaxiom_angle.png) |
| [Edited fit-test GLB](output/3D/vampire_chestplate_fit.glb) | 3,938 | [Front](output/3D/vampire_chestplate_fit_front.png) · [Side](output/3D/vampire_chestplate_fit_side.png) · [Back](output/3D/vampire_chestplate_fit_back.png) · [Three-quarter](output/3D/vampire_chestplate_fit_angle.png) |

The separate fit-test copy opens both armholes, removes loose fragments, corrects winding and replaces the malformed central stone with a faceted garnet. It uses simple materials. The armhole rims still need cleanup, and neither version has been fitted or rigged to a character.

### MeshAxiom + MIKU

Add `--miku` to generate a low-poly mesh and bake albedo, metallic and roughness from the same reference. The models run sequentially in separate processes without a ComfyUI server. Use a front-facing cutout for the clearest texture reference.

```bash
./setup_meshaxiom.sh
./setup_miku.sh
$P pa.py meshaxiom cuirass front.png --background alpha --face-budget 4000 --miku
```

MeshAxiom keeps its raw GLB. The handoff removes degenerate and duplicate triangles and corrects winding where possible. Where folded faces cancel a vertex normal, it splits that vertex so each face retains its own normal.

The prepared copy rotates from +X to +Z for MIKU. Use `--front-axis=+z`, `--front-axis=-x` or `--front-axis=-z` if the source faces another way. MIKU generates UVs and bakes the surface. Open boundaries or capped armholes still need geometry work.

To retry just the material pass, use the same reference and the raw GLB from the first run.

```bash
$P pa.py meshaxiom cuirass front.png --miku \
    --reuse-mesh /mnt/ssd/ComfyUI/output/3D/cuirass_meshaxiom.glb \
    --miku-seed 7 --miku-steps 4 --pbr-steps 4 --texture-size 1024
```

- `--seed`, `--face-budget` and `--background` control geometry generation. Omit these when using `--reuse-mesh`.
- `--miku-seed` defaults to 0. The full bake uses 10 albedo steps, 20 PBR steps, `--pbr-mode pack` and a 1024px atlas. Four steps per pass are useful for a quick check.
- The finished GLB goes to `ComfyUI/output/3D/<name>_meshaxiom_miku.glb`. Each run keeps the aligned input, OBJ, GLB, separate PNG maps and camera previews under `output/Miku/<name>/meshaxiom_*/`. The embedded texture uses green for roughness and blue for metallic.

### WorldSculpt scene reconstruction

[AlayaLab/WorldSculpt](https://github.com/AlayaLab/WorldSculpt) reconstructs separate objects from calibrated views and places them together in one geometry-only GLB. It runs without a ComfyUI server. It needs a prepared scene with camera poses, object masks and 3D boxes. A single photo lacks those inputs.

Start with the [Marble demo](https://huggingface.co/datasets/AlayaLab/WorldSculpt_data) and inspect the crops before downloading weights.

```bash
./setup_worldsculpt.sh --demo --prepare-only
scene=dev/worldsculpt/input/Marble/marble_serene_living_room_countryside_view
$P pa.py worldsculpt lounge "$scene" --prepare-only
```

For reconstruction, use the existing Pixal3D Python environment with PyTorch, CuMesh, O-Voxel, FlexGEMM, NATTEN, PEFT and [FlashAttention for gfx1030](dev/FLASH_ATTENTION_GFX1030.md). Setup fetches the [WorldSculpt weights](https://huggingface.co/AlayaLab/WorldSculpt) and the geometry subset of TencentARC/Pixal3D (about 12 GB combined). The first run also needs DINOv3 and NAF. The command uses the local ComfyUI DINOv3 model when available. Set `PA_WORLD_DINO` to override its location.

```bash
./setup_worldsculpt.sh
$P pa.py worldsculpt lamp "$scene" --instances obj12,obj13 --max-views 2 --face-budget 50000
```

- Add `--repair` to close gaps with the MeshLib surface reconstruction used by Sprint3D. It processes each object independently and keeps the original `_scene/scene.glb`. Fine details or intentional narrow openings can change. To repair a saved geometry-only scene without repeating inference, run `$P worldsculpt_repair.py scene.glb scene_repaired.glb 50000`.
- Omit `--instances` to process all visible objects with valid boxes. The default is up to 20 views per object, seed 42 and a target of one million triangles per object. The command uses the official sampler, step 15000 adapters, FlashAttention and low-VRAM loading.
- Each run creates a new directory in `ComfyUI/output/WorldSculpt/<name>/`. Inspect `_crops/objNN/` for camera-aligned images and `_recon/objNN/mesh.pt` for reconstructed meshes. The final GLB goes to `ComfyUI/output/3D/<name>_worldsculpt.glb`. Both GLBs convert the input Blender Z-up coordinates to glTF Y-up.
- For your own scene, supply a directory with `transforms.json` containing `w`, `h`, `fl_x`, `fl_y`, `cx`, `cy`, `frames` (RGB `file_path` and Blender camera-to-world `transform_matrix`) and `instances` (integer `pass_index` and `aabb_world` min/max corners). For instance 12 and the first frame use a white-on-black mask at `masks/obj12/0000.png`. Frame numbers follow the zero-based order in `frames`.

### FloodDiffusion2 text to motion

[AlayaLab/FloodDiffusion2](https://github.com/AlayaLab/FloodDiffusion2) generates a 22-joint human animation from one or more text prompts. This command uses the HumanML3D 60k checkpoint at 20 fps. It runs in the ComfyUI Python environment with the server stopped.

```bash
./setup_flooddiffusion2.sh
$P pa.py flooddiffusion2 jumpingjacks "a person performs jumping jacks repeatedly, jumping with legs apart and raising both arms overhead" --frames 80 --seed 42
$P pa.py flooddiffusion2 sequence "a person walks forward" "a person stops and raises both arms" --frames 120 --seed 12
```

Setup pins the source and verifies the [published weights](https://huggingface.co/AlayaLab/FloodDiffusion2) against the upstream manifest. Allow about 15.3 GB of downloads and 27 GB of free space during extraction. Only the HumanML3D checkpoint and UMT5 encoder assets are installed. Set `PA_FLOODDIFFUSION2_ROOT` to change the installation directory or `COMFY_PYTHON` to select the interpreter. Keep the existing ROCm PyTorch build. Inference uses NumPy, SciPy, OmegaConf, Diffusers, Transformers, ftfy and SentencePiece. Setup uses huggingface_hub. The preview uses OpenCV and FFmpeg with libx264.

`--frames` is the total clip length (default 80, four seconds). Quoted prompts split that time evenly in order. The switch changes the text conditioning, but the character may continue the previous action. In the sequence example above, seed 12 slowed to a stop and missed the arm raise. Preview each result and try another seed or generate separate clips when timing matters. Each run creates a fresh directory under `ComfyUI/output/FloodDiffusion2/<name>/`.

- `<name>.bvh` contains root motion and local rotations. In Blender, import Motion Capture (.bvh) with scale 0.01, -Z forward, Y up and Update Scene FPS enabled. Add `--rig character.glb` to the generation command to also animate a character. The neutral skeleton conversion approximates the generated joint positions, so check foot contact before using the clip in a game.
- `<name>.mp4` previews the BVH skeleton. The left limbs are teal and the right limbs are orange. Use `--no-preview` to skip video encoding.
- `<name>.npz` stores the original `features` (frames × 263), recovered `joints` (frames × 22 × 3, Y up in metres), `prompts`, exclusive segment `ends`, `fps` and `seed`.

This workflow needs no SMPL-H body mesh or training dataset. Path-conditioned and SEED checkpoints are outside this command.

### HY-Motion 1.0 text to motion

[HY-Motion 1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0) (Tencent Hunyuan) is a billion-parameter DiT + flow-matching text-to-motion model. `pa.py hymotion` drives the installed [ComfyUI-HY-Motion1](https://github.com/jtydhr88/ComfyUI-HY-Motion1) wrapper through the ComfyUI API, so it reuses the local checkpoints and needs no second venv. Unlike FloodDiffusion2 it generates SMPL-H motion and always writes an NPZ plus an FBX; with `--rig` it also retargets the clip onto a Mixamo-style GLB and writes an animated GLB. Keep the ComfyUI server running.

```bash
./setup_hymotion.sh                         # once: verify node pack, weights and dependencies
$P pa.py hymotion jog "A person jogs in place, gradually slowing to a stop." --duration 4 --seed 42
$P pa.py hymotion hero_jump "a person jumps and lands in a crouch" --rig output/SkinTokens/hero.glb
```

The default is the 0.46B `HY-Motion-1.0-Lite` checkpoint with a local 5 GB Qwen3-8B Q4_K_M GGUF text encoder running on CPU (`--model standard` selects the 1.0B checkpoint, `--llm int8` the unfused encoder). CPU offload is the default because the node's balanced GPU+CPU mode exhausts both VRAM and RAM on this 16 GB card; `--llm-gpu` opts into that mode anyway. `--duration` (0.5–12 s), `--seed`, `--samples` (1–4), `--cfg` (1–15), `--yaw` and `--scale` map to the Generate/Retarget nodes. Prompts must be English and under 60 words, describing only limb/torso action: animals, props, cameras, multiple people, clothing and loop/in-place modes are not supported.

Output goes to `output/HYMotion/<name>/`: `<name>_*.npz` (SMPL-H `keypoints3d`, `rot6d`, `transl`, root rotations, text, duration and seed), `<name>_*.fbx` (wooden-boy character or a Mixamo FBX), `<name>_*.glb` (only with `--rig`) and `<name>.report.json` (frames, duration and file sizes). Each run stages outputs in a private ComfyUI directory, validates the NPZ and copies only finished files, so a failed run never leaves a partial result. `--rig` expects a Mixamo-bone GLB — for example one produced by `pa.py skintokens … --bones mixamo`; check foot contact and hand placement after retargeting. Set `PA_HYMOTION_PACK`, `PA_HYMOTION_MODELS` or `COMFY_DIR` to override the local paths.

### NVIDIA Kimodo motion generation

[NVIDIA Kimodo](https://github.com/nv-tlabs/kimodo) generates humanoid motion from text, spatial constraints or both. The default [Kimodo-SOMA-RP-v1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) checkpoint downloads about 1.13 GB on first use and produces 77-joint motion at 30 fps. No ComfyUI server is needed.

Run `./setup_kimodo.sh` once. It pins upstream commit `e1c219c`, creates `dev/kimodo/.venv` with its own Transformers 5.1.0 and reuses ComfyUI's ROCm PyTorch. Building the MotionCorrection extension requires GCC/G++, CMake, Python development headers, Eigen and pybind11. Set `PA_KIMODO_ROOT` and `COMFY_PYTHON` to override the defaults.

**Try a path without a text encoder.** The [example constraints](examples/kimodo_walk.json) specify four root positions in metres over 90 frames. The local patch uses Kimodo's empty-prompt mask when only constraints are supplied. The model chooses the gait. Use a fresh name for each run.

```bash
P=/mnt/ssd/conda-envs/ComfyUI/bin/python
$P pa.py kimodo pathwalk --constraints examples/kimodo_walk.json --duration 3 --seed 42 --bvh --bvh-standard-tpose
$P pa.py kimodo hero_walk --constraints examples/kimodo_walk.json --duration 3 --seed 42 --rig character.glb
```

**Text prompts** require a Hugging Face account with access to [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct). After approval, use `hf auth login` with a read token. Allow about 16 GB for the Llama weights plus the LLM2Vec adapters. Text encoding defaults to CPU to fit a 16 GB GPU. Set `TEXT_ENCODER_DEVICE=cuda` to use a larger GPU or `TEXT_ENCODER_MODE=api` and `TEXT_ENCODER_URL` to use an existing Kimodo encoder service. Prompts are never silently dropped if encoder access fails.

```bash
$P pa.py kimodo jog "A person jogs forward, then slows to a stop." --duration 5 --seed 42 --bvh
$P pa.py kimodo walkchain "Walk forward. Turn around and walk back." --duration "4 4" --samples 2
```

- Periods separate timed segments. One duration applies to each segment, or pass a quoted list of durations in seconds. `--samples` accepts 1–4 variants. `--steps` defaults to 100. `--no-postprocess` disables the native motion correction pass.
- The runner validates and publishes `motion.npz` and `run.json` under `ComfyUI/output/Kimodo/<name>/`. Multiple samples use numbered stems such as `motion_00`. SOMA supports `--bvh`. The G1 and SMPL-X models also produce CSV and AMASS data respectively. Some alternate checkpoints require separate access.
- `--rig` uses SOMA's standard T-pose BVH and Blender to animate a Mixamo humanoid. The animated GLB and Blender scene go to `ComfyUI/output/Retarget/<name>/run_*/`. To reuse a clip, run `$P pa.py retarget hero character.glb /mnt/ssd/ComfyUI/output/Kimodo/pathwalk/motion.bvh`. Import a raw BVH into Blender with scale 0.01, -Z forward, Y up and Update Scene FPS enabled.

### R-DMesh video-guided 4D mesh

[Tencent Hunyuan R-DMesh](https://github.com/Tencent-Hunyuan/R-DMesh) transfers motion from an MP4 to a GLB or FBX mesh. It uses the visible mesh at frame zero, so a skeleton and UVs are optional. The output is a GLB with animated shape keys. For reusable bone animation, see [retargeting](#animate-a-skintokens-humanoid).

```bash
./setup_rdmesh.sh
data=dev/rdmesh/R-DMesh/test_data
$P pa.py rdmesh dance "$data/meshes/warrok_w_kurniawan.fbx" "$data/videos/dance7.mp4"
```

- Use the ComfyUI Python environment and Blender with the glTF and FBX importers enabled. Set `BLENDER_BIN` if needed. Setup installs the inference adaptations into a dedicated checkout at `dev/rdmesh` (override with `PA_RDMESH_ROOT`). It pins commit `467cb35` and downloads about 24 GB of R-DMesh and Wan2.2 weights. The video path uses the bundled null text embedding and needs no text model.
- Use a centered subject on a **pure black background**. R-DMesh center-crops the first 64 frames to a square. The public checkpoint requires exactly 64 output frames. Playback is 24 fps, about 2.67 seconds.
- The defaults use a 256-pixel crop, 4,096 trajectories, five adjacency hops, 0.7 hop decay and 1.5 guidance. See `$P pa.py rdmesh --help` for controls. On smaller GPUs try `--num-traj 1024`. The adjacency matrix grows with the square of the vertex count, so simplify dense meshes first.
- Find the GLB and `<name>.report.json` under `ComfyUI/output/RDMesh/<name>/`. Import the GLB in Blender at 24 fps and play frames 1–64. Each visible mesh gets 64 morph targets, so large meshes can produce large files. The original mesh stays untouched.

### Animate a SkinTokens humanoid

Start with an upright humanoid GLB in a T or A pose. Use `--bones mixamo` when rigging it with SkinTokens. The transfer expects a single skinned armature, named limbs and a head above and between the shoulders. Use Blender with the glTF and BVH importers enabled. Set `BLENDER_BIN` if Blender is outside your PATH.

```bash
# Rig once with ComfyUI running. Skip this for an existing Mixamo-style SkinTokens rig.
$P pa.py skintokens hero meshes/hero.glb --bones mixamo

# Reuse an existing FloodDiffusion2 BVH without running inference again.
$P pa.py retarget hero_wave output/SkinTokens/hero.glb path/to/wave.bvh

# Or generate a new motion and apply it in the same command.
$P pa.py flooddiffusion2 hero_jump "a person performs jumping jacks" --frames 80 --rig output/SkinTokens/hero.glb
```

Open the resulting `.blend` in `ComfyUI/output/Retarget/<name>/run_*/` and press Space. The timeline spans the clip at 20 fps. The adjacent `.glb` has the same action baked onto the character. Both commands leave the original rig and motion intact. The FloodDiffusion2 MP4 still previews the source skeleton.

Blender transfers rotations relative to the bind pose, scales travel by leg length and lifts the hips if the mesh sinks below its starting floor. When both toes and the head face backward in the initial FloodDiffusion2 pose, it reverses the depth axis during transfer. Check the result for foot sliding, hand placement and unwanted turns. The 22-joint source does not animate individual fingers or lock feet in place.

### Sprint3D single-image mesh

[Sprint3D](https://github.com/AlayaLab/sprint3d) replaces the four rectified flows of [Pixal3D](https://github.com/TencentARC/Pixal3D) with distilled LoRA students. This rig runs the students against the existing BF16 GGUF Pixal3D bases and ROCm decoders in a standalone process, leaving the `mesh` and `all` workflows untouched. One transparent cut-out is enough; the output is a vertex-colored GLB.

```bash
./setup_sprint3d.sh                     # once, about 4.9 GB of adapters
$P pa.py sprint3d lamp ~/refs/lamp_cutout.png
$P pa.py sprint3d lamp ~/refs/lamp_cutout.png --geometry-only --seed 7
```

- The input must be an opaque subject on a transparent background. Use `pa.py cutout` first; the command refuses fully opaque or empty alpha channels.
- `--resolution` is the fine mesh target: `1024` (default) or `1536`. Higher resolutions need more VRAM and CPU time. `--seed` affects fine shape and texture (default 0). `--geometry-only` skips the texture student.
- The output is `/mnt/ssd/ComfyUI/output/3D/<name>_sprint3d.glb`. On gfx1030 the occupancy decoder and mesh upsamplers run in CPU FP32 for correctness, so expect the final decode to take several minutes even though the flow stages are fast.
- Setup pins the source commit and verifies every adapter against the SHA-256 hashes in `students.json`. Set `COMFY_PYTHON` and `PA_SPRINT3D_ROOT` before both setup and generation to override the interpreter and installation directory (default `dev/sprint3d/`). The [weight terms](https://huggingface.co/AlayaLab/sprint3d/blob/main/README.md) are separate from the source license.

The four conditioners are forced to Pixal3D's official parameterless DINO final norm. Without it, the single-image extractor uses DINO's learned affine instead; every tensor stays finite but the flow collapses to zero occupied voxels. The occupancy logits hash and vertex count are reproducible across geometry-only and color runs.

The exporter uses MeshLib's CPU OpenVDB offsets to rebuild a closed surface before simplifying to at most about one million triangles. A wider pass fills perforations in broad areas. A finer pass keeps more detail around narrow parts such as chain links. The front silhouette guides where the wide pass applies. Fine engraving can soften and very small openings can still close. Inspect the result before retopology.

The color bake uses trilinear sampling inside the texture volume and the nearest occupied voxel for repaired vertices outside it. This avoids black specks without replacing real black paint. Run the topology regression with `$P -m unittest discover -s tests -p test_sprint3d_mesh.py`.

### WTiVo watertight meshes

[WTiVo](https://github.com/Mstafa-awad/WTiVo-WatertightVoxel-ComfyuiNode) reconstructs a closed surface from a triangle mesh. Run it **before texturing or rigging**. The new topology discards UVs, vertex colors, materials, skinning and animation. Narrow gaps may close, and shape defects can survive reconstruction. Existing generation commands are unchanged.

The installer combines [Linux PR #7](https://github.com/Mstafa-awad/WTiVo-WatertightVoxel-ComfyuiNode/pull/7) with [BoomerCyb's AMD HIP solver](https://github.com/BoomerCyb/ComfyUI-WTiVo-WatertightVoxel-AMD). Use Linux x86-64, ROCm with hipcc, a GPU visible to ComfyUI's ROCm PyTorch, NumPy and Trimesh. Building needs Git, CMake 3.24+, Ninja, clang++, Python development headers, pybind11, CGAL, GMP, MPFR, OpenVDB, TBB, Blosc and Boost iostreams. No weights or running server are required.

```bash
./setup_wtivo.sh
P=/mnt/ssd/conda-envs/ComfyUI/bin/python
$P pa.py watertight lamp /mnt/ssd/ComfyUI/output/3D/lamp_worldsculpt.glb
$P pa.py watertight chestplate output/3D/vampire_chestplate_meshaxiom.glb --components largest
```

`wtivo` is an alias. Omit the mesh path to select the newest raw GLB for the name. The CLI rebuilds each scene geometry separately, keeps node transforms and writes `ComfyUI/output/3D/<name>_watertight.glb` only after the edge, winding and volume checks pass. A rerun replaces the previous result. The input must be a different file.

| `--preset` | Input and final resolution | Proxy points | Components |
| --- | ---: | ---: | --- |
| `default` | 512 | 1,000,000 | keep_all |
| `pixel` (PixelArtistry 01 and 02) | 1536 | 12,000,000 | largest |
| `pixel-2k` (PixelArtistry 01b) | 2048 | 25,000,000 | largest |

Override settings with `--resolution`, `--proxy-points`, `--threads` (default 16) or `--components keep_all|auto|largest`. The largest setting drops detached pieces in each geometry. The PixelArtistry presets can need substantial RAM and VRAM. Start at 512 on a 16 GB card. On the RX 6800 the two-object WorldSculpt lamp went from 27 boundary edges and 148 edges shared by more than two faces to zero of each at 512. It grew to 6,020,356 triangles. Use a separate retopology or decimation pass for game assets.

**ComfyUI** — Restart after setup to load `WTiVo - Mesh Watertight` under `3d/mesh/WTiVo`. The [API workflow](workflows/watertight.json) reads `ComfyUI/input/3d/pa_watertight_in.glb` and writes numbered GLBs under `output/3D/`. Its Get 3D Components node merges the scene into one mesh. Use the CLI to retain separate objects. The local patch accepts multiple closed shells in keep-all and auto modes and stops the node on a failed audit.

The installer pins the original [PixelArtistry workflows](https://github.com/pixelartistry/PixelArtistry-Watertight-Meshes) under `dev/wtivo/pixel/workflows/` for reference. Their additional trimmer, baking and export nodes require separate installation. Set `PA_WTIVO_ROOT`, `COMFY_DIR`, `COMFY_PYTHON` and `ROCM_HOME` to override local paths. Keep the WTiVo directory in place because ComfyUI links to it.

### CurioMesh quad retopology

[CurioMesh](https://github.com/CurioCrafter/CurioMesh) is a free automatic quad-retopology add-on for Blender. `pa.py curiomesh` runs its standalone TRIAD-Q engine headlessly in the rig's ComfyUI Python — no Blender and no ComfyUI server. One-time setup clones the pinned source commit (`8b18fd0`), installs `fast-simplification` for the QEM proxy, and builds the optional Rust core (cargo/maturin, ~1 min; the engine also works in pure Python but is much slower on big meshes):

```bash
./setup_curiomesh.sh
$P pa.py curiomesh lamp /mnt/ssd/ComfyUI/output/3D/sprint3d_lantern_fixed_sprint3d.glb --faces 8000
$P pa.py curiomesh sword KnightSword_LP20k_blender.glb --faces 2000 --mode patch --pure-quads
```

The pipeline mirrors the Blender add-on: a QEM decimation proxy shrinks the source to ~`faces/2.2` triangles, then TRIAD-Q pairs triangles into quads and closes them with a locally validated manifold. `--mode` selects `auto|balanced|organic|patch|dirty|texture` (Auto picks a flow by mesh diagnostics); `--pure-quads` forces closure repair when pairing leaves triangles. Vertex colors or UV+material are transferred from the original surface to the retopo mesh. Output goes to `/mnt/ssd/ComfyUI/output/3D/<name>_curio.glb` plus `<name>_curio.report.json` with face counts, quad ratio and topology stats. A 969k-face Sprint3D lantern → 800 target finished in ~5 s and kept its vertex colors (243 vertices / 1,320 triangles, 0 boundary edges); 100 faces paired into quads, the rest stayed triangles. Pairing quality depends on input topology — meshes with coincident vertices or non-manifold edges may pair poorly; clean with `pa.py prep` first if needed.

### AutoRemesher quad remesh

[AutoRemesher](https://github.com/huxingyi/autoremesher) is a CPU quad-dominant remesher. `pa.py autoremesher` drives its headless CLI in offscreen Qt mode — no Blender and no ComfyUI server. One-time setup clones the pinned source commit (`1068b15`), builds the CLI against system Qt5/TBB and installs `fast-simplification` for the QEM proxy:

```bash
./setup_autoremesher.sh
$P pa.py autoremesher chestplate output/3D/chestplate_watertight.glb --target-quads 8000
$P pa.py autoremesher lamp output/3D/lamp_worldsculpt.glb --faces 8000 --proxy-faces 32000 --require-watertight
```

The mesh is remeshed in scene coordinates with UV/normal seams merged first (they would otherwise read as separate islands). `--target-quads` (`--faces`) is an approximate goal; `--proxy-faces` simplifies a dense input with QEM first for speed. `--smooth-normal`, `--sharp-edge`, `--adaptivity`, `--anisotropy` and `--edge-scaling` expose the native controls. Output goes to `/mnt/ssd/ComfyUI/output/3D/<name>_autoremesher.obj` (AutoRemesher's native quads, triangles and pentagons, deduplicated), `<name>_autoremesher.glb` (a triangulated copy for the existing pipeline, vertex colors transferred) and `<name>_autoremesher.report.json` (face counts, boundary/non-manifold edges, winding, surface-area ratio, options). Each run prints the output surface area as a share of the input so major shape loss is visible (e.g. 88% flagged a lantern that lost detail).

AutoRemesher does **not** guarantee a closed result: an untouched watertight input can come back with open edges (the chestplate produced 84, the brass lantern 12). Run `pa.py watertight` (WTiVo) **before** AutoRemesher when a closed surface matters — a WTiVo-first lantern remeshed to 11,353 quads with 0 boundary edges. `--require-watertight` rejects any output with boundary, non-manifold or inconsistently wound edges and leaves the previous files untouched (no partial writes); without it the run still writes the files and prints a warning. Inputs must be a different file from the output names, so a rerun cannot clobber its own source. A rerun replaces the previous result. Set `PA_AUTOREMESHER_ROOT` to override the source/build directory.

### PBRMaterial Generator (AI-free PBR maps)

[ComfyUI PBR Material Generator](https://github.com/aimpowerment/ComfyUI-PBR-Material-Generator) derives six PBR maps from a single image with pure torch tensor math — no model weights, no GPU requirements, no ComfyUI server or restart. The upstream pack's only useful headless part is that map generation; its Three.js preview and GLB/OBJ export are browser-only. `pa.py pbrgen` runs the pinned node file standalone in the ComfyUI conda env with a `folder_paths` stub:

```bash
./setup_pbrgen.sh                              # one-time: pin upstream commit 5f425fc in dev/pbrgen
$P pa.py pbrgen lamp /mnt/ssd/ComfyUI/input/lantern_cutout.png --metalness-strength 0.5 --delight 0.3
```

Outputs `output/PBRGen/<name>/`: `base_color.png`, `depth.png`, `normal.png`, `roughness.png`, `metalness.png`, `ao.png` and `pbrgen.json` (source, options, per-map min/max/std). RGBA input is composited over white so transparent pixels don't become black depth/metalness. All map parameters from the node are exposed as flags: `--delight`, `--depth-contrast`, `--depth-smooth`, `--invert-depth`, `--normal-strength`, `--normal-blur`, `--detail-mix`, `--invert-normal-y`, `--roughness-base`, `--roughness-contrast`, `--no-invert-roughness`, `--metalness-threshold`, `--metalness-strength`, `--ao-strength`, `--ao-radius`. Defaults mirror the node; note `metalness_strength` defaults to 0, so pass a positive value or the metalness map will be black. These maps are deterministic heuristics for inspection and material layering, not AI-inferred ground truth — for photoreal baked textures use `pa.py miku` or `pa.py texture`.

### SUPRA-Tex texture completion

[SUPRA-Tex](https://github.com/Supra-3D/SUPRA-Tex) (Huawei, 2026) completes PBR materials for a mesh that already lines up with a reference image, using a 2.1B Interleaved Flow Transformer. The ComfyUI wrapper is [thatname/ComfyUI-SupraTex](https://github.com/thatname/ComfyUI-SupraTex), whose vendored `supratex/` carries the Python 3.12 / PyTorch 2.11 fixes matching this rig. `pa.py supratex` runs its completion stage standalone on gfx1030 with SDPA attention.

The upstream image-to-3D pipeline also needs Qwen-Image-2.1 (~33 GB in diffusers layout) to predict material maps; that is not installed here. Instead, feed the completion stage AI-free maps from `pa.py pbrgen` (lower material quality, but complete PBR output). All other models — DINOv3, Pixal3D flows, MoGe, TRELLIS.2 VAEs — are already local. Setup pins the source and downloads only the ~16 GB completion weights:

```bash
./setup_supratex.sh                                         # once: pinned source + completion weights
$P pa.py pbrgen lamp /mnt/ssd/ComfyUI/input/lantern_cutout.png --metalness-strength 0.5
$P pa.py supratex lamp output/3D/sprint3d_lantern_fixed_sprint3d.glb /mnt/ssd/ComfyUI/input/lantern_cutout.png
```

`--texture-size` picks the atlas (1024/2048/4096, default 2048), `--pbr-dir` overrides the maps directory, and `--seed` sets the completion seed. The runner converts Sprint3D GLBs from glTF into SUPRA-Tex's canonical Pixal3D frame (`(x,y,z) → (x,-z,y)`), fits the mesh's projected bounding box to the cutout's alpha, and rejects inputs whose silhouette IoU stays below 0.5 — mismatched mesh/image pairs fail early instead of producing textured garbage. This bbox fit is lighter than the ComfyUI node's GPU-rasterized alignment but reaches IoU ≈ 0.97 on the Sprint3D lantern (upstream agrees: 0.963); meshes facing away from the camera still need `alignment fit` in the node. The runner prepends the vendored `runtime/utils3d` from ComfyUI-SupraTex to `sys.path`, because the rig's older site-packages `utils3d` lacks `intrinsics_from_fov_xy` and would crash the flow camera setup. The rig's HIP nvdiffrast build rasterizes an empty buffer, which silently bakes an all-black atlas; the runner detects that at startup and replaces it with the torch-rdna2 **Wave32 HIP UV rasterizer** (`dev/torch-rdna2/csrc/hip/rasterize_gfx1030.hip`), so baking stays entirely on the GPU. Build it once with `python dev/torch-rdna2/scripts/build_raster.py`; production runs reject a silent CPU fallback (`PA_SUPRA_CPU_RASTER=1` is the only opt-in). The runner prints the active backend before and after completion. On a 50k-face production mesh the GPU rasterizer is bit-exact against the former NumPy path: ≈3.4 s → 1.45 ms at 1024², ≈3.6 s → 3.18 ms at 2048², with 0 host copies and 303 MB peak VRAM at 2048² (`.benchmarks/phase1_raster_validation.json`). Failed runs delete their staging directory so a retry needs no manual cleanup; successful runs keep it for debugging. Completion is heavy: upstream validates 24 GB cards with CPU offload; this rig has 46 GB RAM and 16 GB VRAM, so expect several minutes per texture (verified at 1024 and 2048 on the RX 6800: ~3-4 minutes each).

### LATO.2 topology-aware mesh regeneration

[LATO.2](https://github.com/LoHhhha/LATO.2) (Huawei / Meshy AI, 2026) factorizes mesh generation: V-Flow samples a controllable number of vertices around a shared voxel scaffold, then T-Flow predicts connectivity from those vertices. `pa.py lato2` regenerates an existing mesh on gfx1030, preserving the input's general shape while rebuilding topology; it does not transfer the input's texture.

```bash
./setup_lato2.sh                                             # once: pinned source, HIP spconv, ~3.6 GB weights, 1.1 GB DINOv2
$P pa.py lato2 lamp output/3D/sprint3d_lantern_fixed_sprint3d.glb --vert-num 2000
```

Options: `--vert-num` (default 2000, clamped to 200–5000 upstream), `--seed`, `--vflow-steps` (24) and `--tflow-steps` (50). Outputs `output/3D/<name>_lato2.glb` plus `<name>_lato2.png`, the white-model conditioning view V-Flow saw. The generated mesh is untextured and in glTF Y-up coordinates.

Pass an RGBA cutout or plain image instead of a mesh to run upstream's image2mesh path: TRELLIS sparse-structure flow builds a 64³ scaffold, then the same V-Flow/T-Flow pair generates the mesh. It needs no ComfyUI server; BiRefNet mattes the image automatically.

```bash
$P pa.py lato2 lamp /mnt/ssd/ComfyUI/input/lantern_cutout.png --vert-num 2000
```

Upstream targets CUDA 12.4 with spconv; this rig has no ROCm spconv wheel, so setup installs a pinned [HIP port](https://github.com/ZJLi2013/spconv_rocm) into the ComfyUI env and `lato2_compat.py` supplies the torch/ROCm include paths its JIT compiler needs, plus a small `scatter_mean` shim for the CUDA-only `torch_scatter` package. Setup also caches DINOv2 (`dinov2_vitl14_reg`), TRELLIS image-large sparse-structure weights and BiRefNet under `dev/lato2/ckpt`, so inference runs offline. Set `PA_LATO2_ROOT` to relocate source/weights. Verified on gfx1030: the bundled spaceman at 2000 target vertices completes in ~95 s including the first HIP JIT compile (~3.3k-vertex / 6.4k-face GLB); image2mesh on a bundled example takes ~4m20s (~4.5k vertices / 7.6k faces). Expect some holes, as upstream notes.

### Motion2MixamoRig

[Motion2MixamoRig](https://github.com/MaxLiu22/Motion2MixamoRig) transfers the motion of one clearly visible person in a video to a Mixamo character. A still image produces a short held pose. Use video for movement. The command runs without a ComfyUI server.

Setup creates a virtual environment that reuses the ComfyUI PyTorch installation. Supply the following licensed files locally.

- `SMPLX_NEUTRAL.npz` from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/) (free registration)
- a Mixamo character in **FBX Binary, T-pose** format from [mixamo.com](https://www.mixamo.com/) (Adobe account)

```bash
./setup_motion2mixamo.sh
root=dev/motion2mixamo
# Put SMPLX_NEUTRAL.npz in $root/assets/body_models/smplx/ and the FBX in $root/assets/mixamo/.
$P pa.py motion2mixamo dance demo.mp4 "$root/assets/mixamo/X_Bot.fbx"
$P pa.py motion2mixamo pose pose.jpg "$root/assets/mixamo/X_Bot.fbx" --image
```

The first run downloads about 5 GB of weights. Set `PA_M2MR_ROOT` before setup and inference to relocate the installation. If the body model lives elsewhere, `--smplx /path/to/SMPLX_NEUTRAL.npz` links it into the installation and leaves any existing model intact. The upstream `"$root/.venv/bin/m2mr" doctor` checks for sample media under `assets/video/` or `assets/image/`. The command above accepts media from any folder.

Use a fresh name for each run. In `ComfyUI/output/Motion2Mixamo/<name>/`, import `mixamo_character.glb` into Blender using File → Import → glTF 2.0. Set the scene to 30 fps before importing and fit the timeline to the action. The directory also contains `skeleton_motion.npz`, `mixamo_rotations.npz`, `run.json` and, when the quality check succeeds, `diagnostics.json`. Review the reported body intersections before using the clip. Previews are in `videos/` or `images/`. Use `--no-preview` to skip them.

On the RX 6800 use the default `--device cuda` for PyTorch ROCm. The runner disables exhaustive convolution benchmarking after GVHMR initializes. RTMPose uses the CPU when ONNX Runtime lacks a CUDA provider. A 179-frame video with previews took 116 seconds and a still took 38 seconds on this machine. The CLI also accepts `--device cpu` and `--device mps`. Finger tracking is disabled.

The GVHMR weights are for non-commercial research. SMPL-X and Mixamo assets have separate license terms.

### MIKU PBR generation (local, ROCm)

[MIKU](https://github.com/DreamTechAI/MIKU) (SIGGRAPH Asia 2026) turns a reference image + mesh into UV-baked albedo, metallic and roughness maps in a PBR GLB. It is a standalone pipeline (not a ComfyUI node pack): `pa.py miku` runs MIKU's own inference in the rig's ComfyUI Python env, with a ROCm port of its hand-written CUDA visibility kernel. One-time setup (~20 GB of weights) clones MIKU, builds the HIP kernel, and downloads the LoRAs, FLUX.2 Klein 9B backbone and DINOv2:

```bash
$P ./setup_miku.sh                                                          # once: clone + HIP kernel + all weights
$P pa.py miku axe dev/miku/MIKU/assets/axe/mesh.glb dev/miku/MIKU/assets/axe/image.png
$P pa.py miku hero meshes/hero.glb ref.png --seed=7 --pbr-mode=nonpack --texture-size=1024
$P pa.py miku hero meshes/hero.glb ref.png --turbo --albedo-only --mv-only
```

Result: `output/Miku/<name>/` with `textured_mesh.obj`, `textured_mesh.glb`, `<name>_albedo.png`, `<name>_roughness.png`, `<name>_metallic.png`. In glTF, G = roughness and B = metallic; export preserves the source vertex normals (MIKU textures the supplied mesh without subdividing it). Views default to 512px: `setup_miku.sh` applies the tiled VAE decode patch that prevents a MIOpen decoder convolution from resetting gfx1030. `--turbo` uses the 4-step albedo adapter; `--albedo-only` skips the MR adapter; `--mv-only` saves the six predicted views without UV baking. The official FLUX.2 Klein 9B snapshot is gated, so setup uses a faithful ungated Diffusers mirror (`MIKU_BASE_REPO` to override). See `dev/MIKU_ROCM.md`.

### Validation

```bash
python -m unittest discover -s tests -v
blender -b --factory-startup --python-exit-code 1 --python tests/blender_integration.py
```

The Blender tests exercise damaged closed boundaries, loose geometry, preservation of tiny components, sharp normals without topology splitting, Smart UV, PBR transfer, UV preservation failure, and GLB/OBJ/FBX/BLEND exports.
