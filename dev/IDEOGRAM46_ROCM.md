# Ideogram 4.6 GGUF text-to-image on ROCm (gfx1030 / RX 6800)

`pa.py ideo` drives a **local** Ideogram 4.6 Dev text-to-image graph in ComfyUI over HTTP, the
same out-of-process pattern as the other pa.py image stages. It uses the Rebel AI GGUF
quantization from [realrebelai/Ideogram-4.6-Dev_GGUFs](https://huggingface.co/realrebelai/Ideogram-4.6-Dev_GGUFs)
and the rig's existing text encoder and VAE. No cloud API key is involved.

## One-time setup

```bash
./setup_ideogram.sh          # downloads the GGUF, patches ComfyUI-GGUF's arch list; then restart ComfyUI
```

The script does three things:

1. Downloads `ideogram-4.6-dev-Q8_0.gguf` (11.7 GB, highest-quality GGUF) into
   `models/diffusion_models/`. Override with `IDEOGRAM_QUANT=ideogram-4.6-dev-Q4_K_S.gguf`
   for lower VRAM use (Q4_K_S ~7.6 GB, Q6_K ~9.6 GB). Downloads are resumable.
2. Adds `"ideogram"` to `IMG_ARCH_LIST` in `ComfyUI-GGUF/loader.py` (backup at
   `.before-ideogram`). **This is load-bearing:** the published GGUFs declare
   `general.architecture = "ideogram"` (verified from the file header), but this version of
   ComfyUI-GGUF only listed `"ideogram4"`, so `UnetLoaderGGUF` rejects the model with
   `Unexpected architecture type in GGUF file: 'ideogram'`. The script is idempotent and
   preserves every existing architecture entry. Restart ComfyUI after it patches.
3. Verifies the text encoder and VAE are present (both are already installed on this rig).

### What is already on the rig

- **Text encoder:** `Qwen3-VL-8B-Instruct-Q8_0.gguf` + `...-mmproj-F16.gguf` in
  `models/text_encoders/` (installed by `setup_models.sh` for the Qwen pipeline). Ideogram 4.6
  uses Qwen3-VL-8B with intermediate hidden-state extraction; `CLIPLoaderGGUF` with
  `type: "ideogram4"` maps to the core `CLIPType.IDEOGRAM4`, which is present in this ComfyUI
  build. The mmproj must share the text encoder's filename prefix for GGUF pairing.
- **VAE:** `flux2-vae.safetensors` in `models/vae/` (already installed; this is the VAE the
  Ideogram 4 workflows use).
- **Core nodes:** this ComfyUI has `Ideogram4Scheduler` (`comfy_extras/nodes_ideogram4.py`),
  the Ideogram 4 ldm/text encoder, and `SamplerCustomAdvanced`/`BasicGuider`/`CFGOverride`.

Note: a GGUF text encoder specifically repacked for Ideogram 4.6
(`qwen3vl_8b_w4a8.safetensors` etc. on the model card) is *not* installed; the generic
Qwen3-VL-8B-Instruct Q8_0 GGUF already on the rig is used instead. If qwen3vl-specific
conditioning behaves differently, swap in the Comfy-Org `qwen3vl_8b_fp8_scaled.safetensors`
via a stock `CLIPLoader` (node 2 in `workflows/ideogram46_t2i.json`).

## Usage

```bash
$P pa.py ideo lantern "a glowing paper lantern on a wooden table, cinematic"     # turbo, 1024²
$P pa.py ideo lantern "a glowing paper lantern" 42 --preset quality --size 1024
$P pa.py ideo poster '{"caption":"...","style":"...", ...}' --preset default --steps 20
```

Result: `output/Ideogram46/<name>.png` (copied to a stable path from ComfyUI's timestamped
`output/Ideogram46/<name>_00001_.png`).

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `seed` (positional) | random | Seed is printed; pass it back to replay a roll |
| `--preset turbo\|default\|quality` | turbo | Sets steps + schedule: turbo 12/μ0.5, default 20/μ0.0, quality 48/μ0.0 |
| `--size N` | 1024 | Width and height in pixels (multiple of 16; 1024 recommended) |
| `--steps N` | preset's | Override step count (μ/std still come from the preset) |
| `--unet FILE` | Q8_0 GGUF | Override the diffusion model filename |

**Prompting:** Ideogram 4.6 was trained for structured JSON captions
(`caption`, `style`, `compositional_deconstruction`, `effects`, `camera`, …). A plain sentence
also works through `CLIPTextEncode`. For layout/typography control pass a JSON object as the
prompt (KJNodes' `Ideogram4PromptBuilderKJ` can generate these interactively in the UI).
Generation is single-pass: `BasicGuider` + `CFGOverride` at CFG 1 (not dual-CFG), `euler`
sampler, and the resolution-aware `Ideogram4Scheduler` (μ/std) from the model's workflow.

## ROCm notes

- The GGUF stores weights in 4-bit and dequantizes at load; the transformer runs in bf16 on
  gfx1030 with the stock math SDPA backend — no CUDA-only op is required.
- `MIOPEN_FIND_MODE=3`, the `--cache-none`/`--disable-smart-memory` launch flags, and the
  fable-attn-off default all come from `launch_comfy_qwen.sh`; keep using that launcher.
  The 9.28B transformer + Qwen3-VL-8B text encoder need ~12 GB RAM / ~10 GB VRAM free before
  the stage starts (`STAGE_NEEDS["ideo"]`).
- The rig's core only knows `ideogram4` (v4) as a CLIP type and scheduler. The 4.6 GGUF is a
  v4-architecture checkpoint (fused QKV, `ideogram` arch id); if a future core introduces a
  distinct 4.6 type, update `type` in node 2 of the workflow.
- `PYTORCH_ALLOC_CONF` is not required here (that was specific to the InvSR fp16 VAE path).
