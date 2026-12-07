# SAFE-Hair on ROCm gfx1030

SAFE-Hair (NeurIPS 2026, safe-hair.github.io) — single photo → 3D strand hair:
DINOv2 conditioner, one-step latent scalp-field decode, curl synthesis from a
bank, test-time refinement of the strands against the photo's hair mask and
orientation field, per-point hair colours sampled from the photo. Installed as
the stock `ComfyUI-SAFE-Hair` node pack, wired as
`pa.py hair <name> [image.png] [seed] [--strands N]` → `output/3D/<name>_hair.glb`
(workflow `workflows/safe_hair.json`; tubes, 12k strands, ~48 MB).

One-time setup: the head template `usc_template.npz` is built from the
USC-HairSalon head (3.5 GB Dropbox download, deleted after the build; the loader
does it automatically). Weights: `safehair_hair20k.pt` (0.78 GB) +
`curl_bank.npz` from `WANGAndyYucheng/SAFE-Hair` into `models/safe_hair/`.
DINOv2 model code is bundled in the pack (weights inside the checkpoint);
face parsing = `jonathandinu/face-parsing`; landmarks = MediaPipe.

## gfx1030 requirements (all set in `launch_comfy_qwen.sh`)

1. **`MIOPEN_FIND_MODE=3`** — same MIOpen algo-cache family as BEN3.
2. **`MEDIAPIPE_DISABLE_GPU=1`** — MediaPipe's face landmarker otherwise
   initialises an EGL/GLX context.
3. **no `DISPLAY`** — even with the CPU delegate, the GLX access from inside the
   server either kills it or deadlocks the node (X11 BadAccess, request 150/5).
   The launch script unsets DISPLAY; nothing else in this stack needs X11.
4. **mediapipe 0.10.x pinned** (`pip install mediapipe==0.10.21`) — mediapipe
   1.3.0 SIGKILLs its own process during FaceLandmarker creation on this box.

## MIOpen first-call corruption (patched in the pack)

This is the mirror image of the BEN3 failure: with MIOpen's default find mode
**the first call per conv shape lands on a corrupted algo and the cached one is
right** (BEN3: first right, cached wrong). Effects, all measured on the demo
portrait:

- face-parsing mask: first preprocess differs from every later one (1% of pixels)
- flow-model latents: first reconstruct std-0.78 latent off by up to 11.4 (15σ);
  active follicles 7.9k vs the correct ~22.1k
- full run: 5460 / 8232 / 14368 strands on identical inputs

Two warmup patches (saved in `dev/patches/ComfyUI-SAFE-Hair-rocm-gfx1030.patch`):

- `pipeline.py sample()`: one throwaway 1-step `reconstruct` before the first
  real one (warms conditioner + flow UNet + follicle decoder shapes)
- `safe_hair/wild.py FaceParser.__call__`: one black-frame parser pass

After both: **22127 strands on every run** (bit-identical latents run-to-run,
within 1% of active follicles of the CPU reference; refine IoU vs the photo's
hair mask 0.93–0.94).

## ComfyUI API patches (saved in the same patch file)

- `SafeHairExport`: this ComfyUI's `comfy_api.latest` predates
  `UI.Saved3DModels` → fall back to the legacy `{"3d": [...]}` history shape so
  `pa.py run()` sees the GLB (without it the run "succeeds" with no outputs).
- `safe_hair/wild.py Landmarker`: explicit `BaseOptions.Delegate.CPU`.
- `nodes.py` runs the sampler under `torch.inference_mode(False) +
  enable_grad` (stock — the refine stage needs autograd).

## Determinism note

With the warmups, strand geometry is bit-identical run-to-run *within a
process*; across server runs the refined strands still wobble a few mm
(mean 3.4 mm, max ~5 cm at the tips, over a ±0.2 m head) because the test-time
refine optimiser uses atomicAdd-based autograd kernels (nondeterministic by
design) over 500 iterations. Cosmetically irrelevant for hair.

## Timing

~50 s/image through the server (preprocess ~10 s incl. warmups, sampling+refine
~40 s), ~0.5 GB VRAM for the model itself.

## Status

- Working: `pa.py hair`, server nodes, GLB export (tubes/ribbons/lines),
  per-vertex colours from the photo, `.npz/.obj/.ply/.hair/.data` extras.
- Verified on the demo portrait (`SAFE-Hair-Code/assets/view-input.jpg`) and
  through the server API; renders/preview from the node's own 5-panel preview.
- Not verified: anime/stylised portraits (the README warns they come out as a
  realistic interpretation), non-frontal faces, multi-person shots.
