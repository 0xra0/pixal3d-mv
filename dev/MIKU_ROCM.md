# MIKU on gfx1030 (ROCm)

[DreamTechAI/MIKU](https://github.com/DreamTechAI/MIKU) ("Material Invariance and Knowledge
Unification for PBR Generation", SIGGRAPH Asia 2026) takes a reference image + a mesh and
produces UV-baked albedo, metallic and roughness textures in a PBR GLB. Unlike the other
integrations in this repo it is **not a ComfyUI node pack**: `pa.py miku` runs MIKU's own
`infer_miku.py` in a subprocess using the rig's ComfyUI conda env.

## Setup (once)

```bash
$P ./setup_miku.sh
```

The script is idempotent and:

1. Clones MIKU to `dev/miku/MIKU`.
2. Patches `miku/surface/raster.py` to pass ROCm include roots to `torch.utils.cpp_extension.load`.
   The upstream visibility kernel is hand-written CUDA with no CPU fallback. It hipifies and
   compiles for gfx1030 when given both torch's own include root (which torch 2.12's
   `include_paths()` omits on this rig) and `/opt/rocm-7.2.0/include` (this rig's `/opt/rocm`
   is 10.2, which has `hipcc` but lacks the `hipblaslt.h` that torch's `HIPContextLight.h`
   requires). The compiled `.so` is cached in `TORCH_EXTENSIONS_DIR`, so the patch only needs
   to build once. The child process additionally gets `ROCM_HOME=/opt/rocm-10.2.0` and
   `PYTORCH_ROCM_ARCH=gfx1030`.
3. Applies `dev/patches/miku_rocm_512.patch`: the 512px ROCm profile plus tiled VAE
   decode (32 latent pixels / 256px output tiles, scoped to decode only). Without it a
   single full-size fp16 decoder convolution resets gfx1030 after sampling. The patch also
   sets `cfgs/miku_gfx1030.yaml` to 512px views / 1024px UV texture.
4. Applies `dev/patches/miku_rocm_mesh_normals_corrected.patch`: the OBJ/GLB export now
   writes explicit per-vertex normals and preserves them in glTF, instead of falling back
   to flat per-face shading. MIKU still textures the supplied geometry — it does not
   subdivide or reconstruct it, so silhouette/geometry detail still depends on the mesh.
5. Downloads the four MIKU LoRAs (albedo base, albedo turbo, PBR adapter, DINO linear head)
   from the project's [Google Drive folder](https://drive.google.com/drive/folders/1SQHBXVere9HeXhrnrn0aG-2BZ7t-kb7B)
   with `gdown`, into an isolated `downloads/` dir before copying into `checkpoints/`.
6. Downloads the FLUX.2 Klein base-9B **Diffusers** snapshot from an ungated faithful mirror
   (`Runware/BFL-FLUX.2-klein-base-9B`, overridable with `MIKU_BASE_REPO`) — the official
   `black-forest-labs/FLUX.2-klein-base-9B` repo is gated and this rig's HF token gets 403.
   `model_index.json` is checked to confirm `Flux2KleinPipeline` / `Flux2Transformer2DModel`
   / `Qwen3ForCausalLM`.
7. Downloads DINOv2 ViT-L/14 with 4 registers (`showstarpro/dinov2_vitl14_reg4_pretrain`).

Total weights ~20 GB. All Python deps are already in the ComfyUI env (the pinned versions in
MIKU's `requirements.txt` differ slightly — notably diffusers 0.38 vs 0.37 — but the APIs
MIKU subclasses, `Flux2KleinPipeline`, the Klein helper functions and `peft_utils`, are present).

## Use

```bash
$P pa.py miku axe dev/miku/MIKU/assets/axe/mesh.glb dev/miku/MIKU/assets/axe/image.png
$P pa.py miku hero meshes/hero.glb ref.png --seed=7 --steps=10 --pbr-steps=20 --pbr-mode=nonpack
$P pa.py miku hero meshes/hero.glb ref.png --texture-size=1024 --albedo-only --mv-only
```

`--turbo` selects the 4-step albedo adapter (`cfgs/miku_turbo.yaml`); `--albedo-only` skips
the MR adapter, `--mv-only` saves the six predicted views without UV baking, `--no-glb` skips
GLB export. Other flags: `--seed`, `--steps`, `--pbr-steps`, `--pbr-mode pack|nonpack`,
`--resolution`, `--render-size`, `--texture-size`, `--guidance`, `--prompt`.
Views default to 512px with tiled VAE decode. `pa.py miku` refuses to run against a
checkout without the setup patch, since 512px decode would reset gfx1030.

Output lives in `output/Miku/<name>/`: `textured_mesh.obj`, `textured_mesh.glb` (plus a
`<name>_pbr.glb` copy so a rerun doesn't destroy the last result), and
`<name>_albedo.png` (the UV atlas `textured_mesh.png`), `<name>_roughness.png`,
`<name>_metallic.png` copied from the debug dir. In glTF, **G = roughness**,
**B = metallic**.

## Notes and limitations

- MIKU's release targets Python 3.10 / CUDA 12.4 / PyTorch 2.6. This rig runs Python 3.12 /
  ROCm torch 2.12. The kernel patch above is required; all other model code runs unchanged.
- `dev/miku/sitecustomize.py` installs a second child-only fix for attention: diffusers'
  bundled FLASH backend cannot import here (`_wrapped_flash_attn_backward` ABI mismatch),
  so it falls back to math-only SDPA, which has no ROCm flash/efficient kernel. MIKU's joint
  context includes 4096 fixed reference tokens plus the latents and control canvas (~11.5K
  tokens), and math SDPA wants >15 GiB just for the score matrix — independent of canvas
  size. The shim wires diffusers' active backend directly to the working `flash_attn_func`
  (0.35 GiB peak at the same shape) and falls back to SDPA for masked/unsupported calls.
  The generated `miku_gfx1030.yaml` keeps a conservative 1024px canvas and sequential
  offload for activation headroom; shrinking the canvas alone does **not** fix the OOM.
- `pa.py miku` sets `MIOPEN_FIND_MODE=3` in the child (as the ComfyUI launch script does).
  Without it, gfx1030 MIOpen picks a bad algorithm for the fp16 VAE-decode convolutions
  and the GPU hangs/resets with `hipErrorLaunchFailure` / `Empty code object path`.
  That flag alone is enough at 256px but **not** at 512px. The child shim runs every
  fp16 convolution with a >=256px spatial input in fp32 and casts the output back;
  filtering by channel count/kernel size was not enough. The actual 512px fix is the
  tiled VAE decode from `dev/patches/miku_rocm_512.patch`: it bounds each decoder call
  to a 256px tile instead of relying on the convolution shim alone.
- The child shim also redirects the PBR stage's `enable_model_cpu_offload()` to
  `enable_sequential_cpu_offload()`. `pbr_offload: model` would move the whole ~16 GB
  Qwen3 text encoder to a 16 GB card in one call and OOM; sequential offload moves one
  submodule at a time (as the albedo stage already does). It additionally makes the
  accelerate hook cleanup tolerant of peft's `ModulesToSaveWrapper` after `model.close()`.
- `setup_miku.sh` verifies each downloaded `.safetensors` file's declared tensor span
  against its size: a resumed gdown transfer previously produced a PBR LoRA with 464 MB
  of stray trailing bytes, which only failed later at deserialisation.
- `miku_dtype` defaults to float16; the rig's gfx1030 handles FLUX.2 Klein fine in fp16 on the
  existing integrations. `--guidance 1.0` (Turbo) skips the geometry-masked unconditional
  branch.
- Output is deterministic for a fixed seed given identical weights; the ungated backbone
  mirror must be the faithful base snapshot, not a finetune, or the LoRAs will diverge.
- `pa.py check` covers the albedo LoRA under `models/miku/`; the other weights live under
  `dev/miku/MIKU/checkpoints/` and are verified by `setup_miku.sh` / `tools/check_weights.py`.

## Verified on the rig (gfx1030)

Two complete runs on the bundled axe, seed 7:

1. **512px (default profile, patched tiled VAE decode)**, 4 albedo + 4 PBR steps:

   ```bash
   $P pa.py miku axe512 dev/miku/MIKU/assets/axe/mesh.glb dev/miku/MIKU/assets/axe/image.png \
       --seed=7 --steps=4 --pbr-steps=4
   ```

   Completed with no GPU fault: albedo, MR, UV baking and GLB export; peak CUDA
   memory **2.70 GiB**, PBR load 69 s, PBR stage 431 s. Output in `output/Miku/axe512/`:
   valid glTF 2.0 `textured_mesh.glb` / `axe512_pbr.glb` (3.7 MB), OBJ/MTL and
   1024x1024 `axe512_albedo.png`, `axe512_roughness.png`, `axe512_metallic.png`.
2. **256px**, 1 albedo + 1 PBR step: also completed cleanly (peak 2.70 GiB, albedo
   190 s, PBR 380 s), with maps in `output/Miku/axe/`.

Before the tiled-decode patch, three 512px runs crashed in VAE decode after sampling.
