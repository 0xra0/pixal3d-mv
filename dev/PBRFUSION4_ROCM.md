# PBRFusion4 on the ROCm rig (gfx1030 / RX 6800)

`pa.py pbrfusion4` — one baked-texture image in, five PBR maps out. Apache-2.0 model from
[NightRaven109/PBRFusion4](https://huggingface.co/NightRaven109/PBRFusion4), driven by
[Night1099's ComfyUI nodes](https://github.com/Night1099/COMFYUI-PBRFusion4).

## Setup

```bash
./setup_pbrfusion4.sh          # node pack + ~4.1 GB checkpoint, idempotent
# restart ComfyUI so AIXPOLY_PBRFusion4SimpleDepthAndNormalGenerator registers
python3 pa.py pbrfusion4 brick brick_albedo.png --opengl
```

`setup_pbrfusion4.sh` clones the pack into `custom_nodes/COMFYUI-PBRFusion4` and downloads
`PBRFusion4.safetensors` into `models/pbrfusion4/` with a resumable curl. The node pack would
auto-download the same file on first use with a non-resumable urllib fetch, so doing it in setup
avoids a truncated file on a flaky connection. The model contains UNet + VAE + text encoder
weights and all configs/tokenizer files as safetensors metadata; no separate diffusers folder
is needed.

## CLI

```
pa.py pbrfusion4 <name> <image.png> [--intensity-blend F] [--opengl] [--no-optimize]
                                    [--bilateral-d N] [--sigma-color F] [--sigma-space F] [--scharr F]
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--intensity-blend F` | 0.30 | How much of the input's HSV value is mixed into depth before normal generation. |
| `--opengl` | off | Flip green to OpenGL convention (Y up). Off = DirectX (Y down), the upstream default. |
| `--no-optimize` | off | Process at full resolution. Default `--optimize` caps inference at 1024 px and resizes back. |
| `--bilateral-d N` | 10 | Bilateral filter diameter for depth smoothing. |
| `--sigma-color F` / `--sigma-space F` | 50 / 50 | Bilateral filter sigmas. |
| `--scharr F` | 1.0 | Gradient scale for the Scharr normal map. |

The pass is **deterministic** — there is no seed. Outputs land in `output/PBRFusion4/`:

- `<name>_depth.png` — normalized raw depth
- `<name>_depth_filtered.png` — bilateral-filtered depth
- `<name>_normal.png` — normal from depth (Sobel)
- `<name>_normal_scharr.png` — higher-precision Scharr normal
- `<name>_intensity.png` — extracted HSV value of the input

## Workflow graph (`workflows/pbrfusion4_depth_normal.json`)

```
1 LoadImage ──> 2 AIXPOLY_PBRFusion4SimpleDepthAndNormalGenerator
                        ├─[0]→ 3 SaveImage  (depth)
                        ├─[1]→ 4 SaveImage  (depth_filtered)
                        ├─[2]→ 5 SaveImage  (normal)
                        ├─[3]→ 6 SaveImage  (normal_scharr)
                        └─[4]→ 7 SaveImage  (intensity)
```

The handler rewrites each SaveImage prefix to `PBRFusion4/<name>_<kind>` and matches the
returned file list by that substring, so ComfyUI's `_00001.png` counter suffix is harmless.
One diffusion pass produces all five outputs; the five SaveImage nodes just fork the tensors.

## Notes / limitations

- The node loads the pipeline in fp16 on `mm.get_torch_device()` (not the `cuda` device that
  `get_device()` returns) — that is the code path that runs on ROCm. Model RAM peak is roughly
  the 4.1 GB checkpoint plus latents; the `pbrfusion4` stage floor is (10 GiB RAM, 8 GiB VRAM).
- `optimize=True` (default) is the safe starting point on 16 GB: inference at ≤1024 px, then
  the maps are resized back to the source resolution. Use `--no-optimize` only for large cards.
- Depth is per-image relative (normalized to 0..255), not metric — this is a texture-detail
  tool, unlike MoGe's metric geometry.

## Verified on the rig (gfx1030)

- `pa.py pbrfusion4 bricktest /tmp/pbr_test.png --opengl` on a synthetic 512×512 baked texture:
  success in 50 s (cold model load included), no MIOPEN/HIP faults. All five 512×512 maps were
  written to `output/PBRFusion4/` with real variation: depth 237 unique levels (mean 175.8),
  filtered depth 183, normal / Scharr full 1–255 range, intensity 91.
- No ROCm patches were needed. `torch.autocast(pipe.device.type)` resolves to `'cuda'` under
  HIP and the pipeline has no device hardcodes; the node loads via `mm.get_torch_device()`.
- `pa.py check` and `workflow_drift` for `pbrfusion4_depth_normal.json` are both clean after
  the server restart. Queue idle after the run; no leaked processes.
- The node pack uses `opencv-python-headless`, `diffusers`, `transformers` — all already in the
  ComfyUI env; `setup_pbrfusion4.sh` only installs them if an import check fails.
