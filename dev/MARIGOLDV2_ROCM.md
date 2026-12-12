# Marigold V2 on the local ROCm ComfyUI rig

[Marigold V2](https://github.com/huawei-bayerlab/marigold-v2) (Pavlovic et al., ACM TOG 2026) turns
the frozen Qwen-Image-Edit-2509 diffusion transformer into a single-step dense predictor: **depth**,
**surface normals**, or **albedo** from one image. This integration uses
[visualbruno's native ComfyUI nodes](https://github.com/visualbruno/ComfyUI-Marigold-v2) on the
bring-your-own-weights path, so nothing large is downloaded — the rig already has a Qwen-Image-Edit
GGUF DiT and the Qwen Image VAE.

## One-time setup

```bash
./setup_marigold.sh            # clone nodes, fetch depth LoRA + prompt embeddings; then restart ComfyUI
```

The script is idempotent. It clones `ComfyUI-Marigold-v2`, downloads the default depth checkpoint
(`marigoldv2-depth-Log-stage2.safetensors`, ~1.8 GB) into `models/loras/`, and fetches the frozen
prompt embeddings (~20 MB) into `models/marigold-v2/Marigold-V2/qwen_text_embeddings/`. The normals
and albedo LoRAs were already on this rig as `marigoldv2-normals.safetensors` and
`marigoldv2-albedo.safetensors`. Dependencies (`diffusers`, `peft`, `bitsandbytes`) are already in the
ComfyUI conda env; the script only pip-installs if they go missing.

## Usage

```bash
pa.py marigold depthshot photo.png                                  # depth (Spectral_r colormap)
pa.py marigold normalmap photo.png --modality=normals --max-side=768
pa.py marigold albedo photo.png --modality=albedo --seed=7
pa.py marigold layered photo.png --checkpoint=Log-layered            # see-through depth
```

Result: `output/MarigoldV2/<name>.png`.

- `--modality depth|normals|albedo` (default `depth`).
- `--checkpoint NAME` — any released depth parameterization: `Log-stage2` (default, paper model),
  `Log-stage1`, `Log-layered`, `Uniform-base`, `Uniform-layered`, `Disparity-base`, `Disparity-layered`.
  Ignored for normals/albedo. The CLI maps `Disparity-*` to the node's `disparity` parameterization
  so `near_is_bright` means the same thing for every checkpoint.
- `--max-side N` (default 1024) — downscale the long side before inference; VRAM scales with pixels.
- `--seed N` (default 2025) — seeds the VAE encoder posterior, the only stochastic step.
- `--lora NAME`, `--unet NAME`, `--vae NAME` override the checkpoint/backbone/VAE filenames.

The raw float prediction is also available inside the graph on node 5's `raw` output
(`MARIGOLDV2_RAW`) if you want the `Marigold V2 Save Raw (.npy)` node; the CLI saves the display image.

## Workflow data flow

```
LoadImage ──────────────────────────────────────────────────┐
UnetLoaderGGUF (Qwen-Image-Edit) ─ MODEL ─> MarigoldV2LoRALoader ─> MarigoldV2Predict ─ image ─┐
VAELoader (qwen_image_vae) ────── VAE ─────────────┘  (marigold_model + patched VAE)  raw ─> ColorizeDepth ─> SaveImage
```

ComfyUI's stock Load LoRA cannot apply these checkpoints: every DiT key is prefixed `Diffuser.` (so
all 1446 are skipped) and the 108 `VAE.*` tensors are a fine-tuned decoder, not a LoRA. The
`MarigoldV2LoRALoader` node strips the prefix, drops the training-only `iREPAStudentProjector` head,
and renames the decoder keys into ComfyUI's Qwen VAE naming.

## Notes / limitations

- A depth map is affine-invariant (unknown scale/shift per image). The `image` output is normalized
  per image with `near_is_bright=True` (warm = near, blue = far in `Spectral_r`); use the raw output
  and fit your own scale/shift if you need metric depth.
- The adapter was trained against Qwen-Image-Edit **2509**. This rig uses the **2511** Q3_K_M GGUF;
  the DiT shape is unchanged and the node pack's spot check found r = 0.998 against 2509 on one
  image — not a published benchmark. Override with `--unet` if you add a 2509 GGUF.
- The self-contained `MarigoldV2ModelLoader` path (diffusers + 4-bit NF4 backbone) is available in
  the node pack but needs 17 GB VRAM at 1024² and downloads the 41 GB bf16 backbone. This
  integration deliberately uses the ComfyUI-GGUF path instead.
- Depth, normals and albedo are separate one-step passes. Run the CLI once per modality. The CLI
  drops the `MarigoldV2ColorizeDepth` node for normals/albedo — that node rejects non-depth raw
  predictions, and `MarigoldV2Predict`'s `image` output is already the right visualization.
- Verified on the rig (GPU, gfx1030, 512 px): depth / normals / albedo each complete in ~25–35 s
  after the backbone is loaded; outputs are written to `output/MarigoldV2/<name>.png`.
