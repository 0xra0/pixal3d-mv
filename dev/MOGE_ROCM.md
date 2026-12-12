# MoGe on the local ROCm rig

MoGe (Microsoft, CVPR'25) estimates scene geometry from one perspective image. ComfyUI 0.38+
includes the nodes in `comfy_extras/nodes_moge.py`, so this integration needs no custom node
pack — only the repackaged weights from <https://huggingface.co/Comfy-Org/MoGe>.

## One-time setup

```bash
./setup_moge.sh
```

Downloads all four checkpoints into `/mnt/ssd/ComfyUI/models/geometry_estimation/`
(resumable; rerunning reports `have ...`):

| File | Version | Notes |
|------|---------|-------|
| `moge_2_vitl_normal_fp16.safetensors` | MoGe-2 VitL | **Default.** Metric depth + normals in one pass. ~631 MB. |
| `moge_1_vitl_fp16.safetensors` | MoGe-1 VitL | Lighter baseline, no normal head (normals derived from points). ~599 MB. |
| `moge_3_vitl_fp16.safetensors` | MoGe-3 VitL | Adds sparse volumetric refinement; much slower. ~707 MB. |
| `moge_3_vitg_fp16.safetensors` | MoGe-3 ViTG | Largest / highest capacity. ~2.4 GB. |

No ComfyUI restart is needed if it already runs 0.38+ (the nodes are built in).

## CLI

```bash
pa.py moge <name> <image.png> [--mode depth_colored|depth|normal|mask|mesh] [--checkpoint NAME]
           [--resolution 0-9] [--fov DEGREES] [--batch-size N]
           [--decimation N] [--threshold 0..1] [--texture true|false]
```

Output: `output/MoGe/<name>.png` for render modes, `output/MoGe/<name>.glb` for `mesh`.

Flags:
- `--mode` (default `depth_colored`): `depth_colored` (turbo colormap), `depth` (grayscale),
  `normal` (OpenGL convention: green +Y up, Z out of surface), `mask` (valid-geometry mask),
  `mesh` (triangulated point map with the source image as baseColor texture).
- `--checkpoint`: any of the four files above; mismatched names are rejected before submission.
- `--resolution 0..9` (default 9): MoGe's token budget interpolation; 0 fastest, 9 most detail.
- `--fov DEGREES` (default 0 = auto): horizontal FOV used to unproject depth into 3D.
- `--decimation N` / `--threshold` / `--texture`: mesh vertex stride, depth-discontinuity culling
  (0 disables), and whether to carry the source image as a texture.

## Workflow graph

`workflows/moge_geometry.json` (API format), 7 nodes:

```
1 LoadImage ────────────────┐
2 LoadMoGeModel ────────────┤
                            ▼
                    3 MoGeInference ── MOGE_GEOMETRY
                       ├── 4 MoGeRender ── 5 SaveImage   (render branch)
                       └── 6 MoGePointMapToMesh ── 7 SaveGLB  (mesh branch)
```

The handler deletes the inactive branch before submitting: preview modes drop nodes 6/7,
`--mode mesh` drops nodes 4/5. This keeps ComfyUI from running unused expensive work.

## Verified on the rig (gfx1030)

- `pa.py moge depthshot photo.png --mode=depth_colored --resolution=4` on a 507×768 photo:
  success in 45 s (cold model load included) → RGB depth preview, full 0–255 range, 1275 unique
  colors. A larger 1689×2560 photo at resolution 6 took ~70 s of inference; resolution 0–4 is
  the right starting point for a quick look.
- `--mode mesh --decimation=3`: success in 5 s (geometry already cached by the prior run) →
  GLB with 42,596 vertices / 248,994 indices, UVs and one embedded baseColor texture.
- Native nodes register in ComfyUI 0.38 without a restart after a plain setup; no custom pack
  and no ROCm patches were needed.

## Notes / limitations

- Inference runs in fp32 activations for MoGe-1/2 (the model code upcasts internally), so it
  stays stable on gfx1030 with the rig's launch flags. No extra patches were needed.
- `mask` is a **valid-geometry mask**, not a foreground cutout: sky and other ambiguous regions
  are marked invalid. Use `pa.py sam31` or `pa.py cutout` for object segmentation.
- The GLB is a single front-facing perspective reconstruction — no multi-view fusion. For a
  production game mesh, feed the source photo to the full `pa.py front`/`sheet`/`mesh` pipeline.
- `--resolution 9` on a large photo uses the most tokens and can take a while on the 6800;
  start at 6 for a quick preview.
