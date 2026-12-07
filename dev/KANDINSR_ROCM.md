# Kandinsky ImageSR 2.0 on ROCm gfx1030

One-step diffusion super-resolution (Kandinsky Lab): a single transformer does
native-resolution enhancement (x1) and x2/x4 upscaling, processing images in
1024-px tiles blended with Hanning windows. Installed as the stock
`ComfyUI-Kandinsky-Image-SR-2-0` node pack (visualbruno, **no local patch
needed**), wired as `pa.py upscale <name> [image.png] [x2|x4] [--creativity N]
[--tile N]` → `output/KandinskySR/<name>_sr_<factor>.png`
(workflow `workflows/kandinsky_sr_x4.json`).

Setup: `kandinsky_image_sr_2.0_fp8.safetensors` (4.0 GB, from
`visualbruno/Kandinsky-ImageSR-2.0`) into `models/diffusion_models/` and the
FLUX.1 VAE as `models/vae/flux1_vae.safetensors` (0.34 GB,
`Comfy-Org/Lumina_Image_2.0_Repackaged → split_files/vae/ae.safetensors`;
black-forest-labs repos are gated). bf16 weights (10.3 GB) also exist; the fp8
file dequantizes to bf16 per matmul, which is what this GPU wants anyway.

## Why it works here out of the box

- Weights: fp8 storage + bf16 compute (no fp8 hardware needed).
- Attention: ComfyUI's SDPA — this torch/ROCm build only ships the math backend,
  which is slower but correct.
- No CUDA extensions, no flash-attn requirement (that is an optional extra).
- VRAM: ~5.5 GB peak with 1024 tiles (weights 4 GB + activations); fits the
  16 GB RX 6800 with room for the VAE.

## Measured on this rig

Timing (warm, fp8, 1024 tile): x2 1024²-out ≈ 68 s, x4 1024²-out ≈ 81 s,
1024→4096 x4 ≈ 10 min incl. more tiles. (H100 reference: 2.9 s / 8.0 s — this
is uncompiled RDNA2 with the math SDPA backend, so ~70x off, but usable.)

Fidelity (downscale round-trip, PSNR vs the original; bicubic as baseline):

| test | SR | bicubic |
|---|---:|---:|
| lantern render 256→1024 x4 c0 | 25.75 dB | 25.88 dB (−0.13) |
| lantern render 512→1024 x2 c0 | **29.69 dB** | 29.46 dB (**+0.23**) |
| geralt photo 128→512 x4 c0 | 27.31 dB | 32.3 dB (−5.0) |
| geralt photo 128→512 x4 c4 | 26.29 dB | 31.3 dB (−5.0) |

Reading: at gentle factors with creativity 0 the model is pixel-faithful (x2
even beats bicubic). At deep x4 from tiny inputs it *regenerates* — sharp,
plausible, but not pixel-faithful — the standard generative-SR tradeoff, not a
ROCm defect (verified: no shift, no scale or colour offset; c4 only adds
texture). Deterministic: identical runs give byte-identical PSNR.

## Notes

- creativity levels map to calibrated one-step timesteps (0 = closest to input,
  4 = default); fine text wants 0–2.
- Output node writes to `output/kandsr/`; `pa.py upscale` copies/resizes to
  `output/KandinskySR/`.
- The GGUF / INT8-ConvRot / W4A8 variants are quantized speed releases for
  NVIDIA; on gfx1030 the fp8 safetensors path is the one that works.
- Test scripts: `dev/d3dv3/test_kandsr.py` (lantern round-trip).
