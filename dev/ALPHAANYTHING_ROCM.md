# AlphaAnything on the local ROCm rig

AlphaAnything (WLuLi et al., arXiv:2610.32413) trains a LoRA plus an alpha-decoding branch on
RGB diffusion models. The branch reads the frozen RGB VAE decoder's intermediate features and
predicts alpha outside the latent, so one text prompt produces one genuinely semi-transparent
RGBA layer. This integration uses [supElement's native ComfyUI port](https://github.com/supElement/ComfyUI_Alpha_Anything)
(no diffusers) with the published [WLuLi/AlphaAnything](https://huggingface.co/WLuLi/AlphaAnything) adapters.

## Setup (once)

```bash
$P ./setup_alphaanything.sh      # clones the node pack into /mnt/ssd/ComfyUI/custom_nodes,
                                 # downloads the ~495 MB t2rgba adapter into models/alphaanything/
```

Restart ComfyUI after the clone so it registers the three `alphaanything` nodes. No loader patches
are needed and the server can stay up during the download. The rig already has every other asset:

| Asset | File in `/mnt/ssd/ComfyUI/models/` |
|---|---|
| FLUX.2 Klein 9B (4-bit) | `diffusion_models/flux-2-klein-base-9b-Q8_0.gguf` |
| Text encoder | `text_encoders/Qwen3-8B-Q8_0.gguf` |
| VAE | `vae/flux2-vae.safetensors` |
| t2rgba adapter | `alphaanything/flux2_klein_base_9b_t2rgba/{adapter_config.json,pytorch_lora_weights.safetensors,alpha_decoder.safetensors}` |

`pa.py check` reports the adapter as `MISSING` until setup completes. `setup_alphaanything.sh`
is idempotent and resumes partial downloads (`curl -C -`).

## Usage

```bash
$P pa.py alpha butterfly "A delicate glass butterfly with translucent wings, isolated on a transparent background."
$P pa.py alpha relic "an ornate bronze astrolabe, isolated on a transparent background" 42 --size 768 --steps 8
```

Result: `output/AlphaAnything/<name>.png` (RGBA). The CLI accepts `[seed]`, `--size=N`,
`--steps=N` and `--adapter=NAME` (default `flux2_klein_base_9b_t2rgba`).

## Workflow graph (`workflows/alphaanything_t2rgba.json`)

```
UnetLoaderGGUF(flux2 Klein Q8_0) ──> AlphaAnythingLoRALoader(t2rgba) ──> KSampler ──> AlphaAnythingVaeDecode ──> SaveImage
CLIPLoaderGGUF(Qwen3-8B, flux2) ──> CLIPTextEncode ─────────────────────^         ^
VAELoader(flux2-vae) ─────────────────────────────────────────────────────────────^
EmptyLatentImage ──> KSampler.latent_image
```

The LoRA loader scales the adapter by `alpha/rank` (128/64 = 2.0) for ComfyUI's PEFT loader and
passes the alpha-branch state as a custom `ALPHA_ANYTHING_ADAPTER` output. The RGBA decoder hooks
the native VAE decoder's features and composites alpha; `with_alpha` is left unconnected, so alpha
is computed for the layer. Sampling defaults follow the upstream t2rgba graph (4 steps, CFG 1.0,
euler/simple); the adapter's own reference config suggests 50 steps / CFG 4.0 for base models —
raise `--steps` if the 4-step roll looks undercooked.

## Other adapters

`setup_alphaanything.sh` downloads only the FLUX.2 Klein t2rgba adapter. The upstream pack also
publishes `flux2_klein_base_9b_i2rgba`, `qwen_image_2512_t2rgba` and
`qwen_image_edit_2511_i2rgba`; point `--adapter` at a directory you download yourself (the
corresponding base model and VAE must be present). Multi-layer image decomposition via VLM
layer plans (`AlphaAnything Element Prompts`) is not wired into `pa.py` yet; use the upstream
workflow in ComfyUI for that.
