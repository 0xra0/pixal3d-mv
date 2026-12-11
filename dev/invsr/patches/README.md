# InvSR gfx1030 (RX 6800 XT) GPU fixes

Patches for the trimmed `ComfyUI_InvSR` node pack under `dev/invsr/ComfyUI_InvSR/`.
Apply from the repository root with `git apply` or `patch -p1`.

## Root cause

The previous GPU crash had **two independent causes**, plus a broken intermediate state:

1. **`node.py` SDPA / decoder faults** — the ROCm build only ships the math SDPA
   backend, materialising an N² attention matrix (34+ GB), and the diffusers
   SD-turbo VAE decoder faults at 1024² in a fp16 MIOpen conv.
2. **Silent all-NaN output** — `NoisePredictor`'s first DownEncoderBlock2D conv
   `(1,256,256,256)→(1,256,128,128)` emits 100% NaN latents in fp16. The
   downloaded tile=32 VAE patch alone produced a finite-looking run with an
   all-NaN image (no GPU fault). The fp32 noise-predictor wrapper is required.
3. **Full-res color fix** — MIOpen hangs on the wavelet conv at 2560×1696 unless
   it runs on CPU.

## Patches

- `0001-node-gfx1030-fixes.patch` — `node.py`: chunked SDPA, CPU VAE shim,
  comfy VAE GPU shim with latent-space tile=32 decode, and the **fp32 noise
  predictor** wrapper (weights fp32 + input fp32 + autocast disabled — all three
  are load-bearing).
- `0002-util_color_fix-cpu.patch` — force `wavelet_reconstruction` and
  `ycbcr_color_replace` to CPU.

## Apply

```bash
cd <repo root>
git apply dev/invsr/patches/0001-node-gfx1030-fixes.patch
git apply dev/invsr/patches/0002-util_color_fix-cpu.patch
```

`test_gpu_vae.py` runs the safe default CPU-VAE path and refuses `PA_INVSR_VAE=comfy`
by design. `verify_fix.py` in this directory exercises the comfy GPU path from a
standalone process (it inserts `/mnt/ssd/ComfyUI/.runtime-deps` on `sys.path`,
opts in explicitly, and **asserts** finite output):

```bash
python dev/invsr/patches/verify_fix.py --out /tmp/invsr_verify.png
```

For normal use with the stock harness, run the CPU-VAE smoke test:

```bash
PYTORCH_ALLOC_CONF=expandable_segments:False \
  python dev/invsr/test_gpu_vae.py --out /tmp/invsr_out.png --mode-label cpu
```

Assert `torch.isfinite(out).all()` — a NaN result means the fp32 noise-predictor
fix did not take effect. `PA_INVSR_VAE=cpu` is the slow CPU fallback and defaults
to on; `diffusers` is the known-broken GPU VAE path.

## Verification (2026-12-12, gfx1030)

- Isolated tile=32 decode: finite `(1,1024,1024,3)` in ~23s.
- Full pipeline with both fixes: `nan=0/3145728`, finite 0..1, ~20s, no kernel fault.
- Generated image: `dev/invsr/outputs/invsr_comfy_tile32_npfp32.png` (1024×1024).
