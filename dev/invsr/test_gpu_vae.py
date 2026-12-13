#!/usr/bin/env python3
"""End-to-end InvSR smoke test for the PA_INVSR_VAE shim.

Run with the ComfyUI conda python; the safe env is forced at import time so a
stale shell cannot reproduce the gfx1030 crash:
  /mnt/ssd/conda-envs/ComfyUI/bin/python3.12 dev/invsr/test_gpu_vae.py \
      --out ... --mode-label cpu
PA_INVSR_VAE=diffusers is the only other accepted value, and exists solely to
reproduce the known GPU VAE crash (do not use for normal runs).
"""
import argparse
import os
import sys
import time

# gfx1030: these two are load-bearing. Set BEFORE torch is imported, otherwise
# torch reads the allocator config too late and sd_pipe.to(DEVICE) faults with
# hipErrorLaunchFailure (see dev/invsr/logs/cpu_smoke.log, 2026-12-11).
# launch_best_cpu_vae.sh sets the same pair for the server; this guard makes the
# standalone harness match it even when launched from a shell with a stale env.
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:False"
# Never let a stray export boot the harness into the known-crashing GPU VAE path.
# Use PA_INVSR_VAE=diffusers explicitly if you really want to reproduce that crash.
if os.environ.get("PA_INVSR_VAE", "cpu") not in ("cpu", "diffusers"):
    os.environ["PA_INVSR_VAE"] = "cpu"

COMFY = "/mnt/ssd/ComfyUI"
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.join(COMFY, "custom_nodes"))

import numpy as np
import torch
from PIL import Image

from ComfyUI_InvSR.node import LoadInvSRModels, InvSRSampler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=os.path.join(COMFY, "input", "kandsr_lr.png"))
    p.add_argument("--out", required=True)
    p.add_argument("--chopping-size", type=int, default=256)
    p.add_argument("--chopping-batch-size", type=int, default=1)
    p.add_argument("--color-fix", default="none")
    p.add_argument("--mode-label", default=None)
    args = p.parse_args()

    mode = os.environ.get("PA_INVSR_VAE", "cpu")
    print(f"[test] PA_INVSR_VAE={mode} ({args.mode_label or mode})", flush=True)
    print(f"[test] torch={torch.__version__} hip={getattr(torch.version, 'hip', None)} "
          f"cuda={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"[test] gpu={torch.cuda.get_device_name(0)}", flush=True)

    image = torch.from_numpy(
        np.asarray(Image.open(args.image).convert("RGB"))).float().div(255).unsqueeze(0)
    print(f"[test] input {tuple(image.shape)} from {args.image}", flush=True)

    t0 = time.monotonic()
    loader = LoadInvSRModels()
    pipe = loader.loadmodel(
        "stabilityai/sd-turbo", "noise_predictor_sd_turbo_v5.pth", "fp16", True)
    print(f"[test] models loaded in {time.monotonic() - t0:.1f}s", flush=True)

    # loadmodel() returns the ComfyUI node's outer result tuple: ((sampler, model),)
    invsr_pipe = pipe[0]
    base_sampler, _ = invsr_pipe
    sampler = InvSRSampler()
    t1 = time.monotonic()
    with torch.inference_mode():
        (out,) = sampler.process(
            invsr_pipe, image,
            num_steps=1, cfg=1.0, batch_size=1,
            chopping_batch_size=args.chopping_batch_size,
            chopping_size=args.chopping_size,
            color_fix=args.color_fix, seed=123, keep_model_loaded=True,
        )
    dt = time.monotonic() - t1
    vae = base_sampler.sd_pipe.vae
    print(f"[test] vae shim: comfy={getattr(vae, '_comfy_shim', False)} "
          f"cpu_bounce={getattr(vae, '_cpu_bounce', False)}", flush=True)
    print(f"[test] inference {dt:.1f}s, output {tuple(out.shape)} "
          f"min={out.min().item():.4f} max={out.max().item():.4f} "
          f"mean={out.mean().item():.4f} nan={torch.isnan(out).any().item()}", flush=True)
    if torch.cuda.is_available():
        print(f"[test] peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    Image.fromarray((out[0].clamp(0, 1).cpu().numpy() * 255).astype("uint8")).save(args.out)
    print(f"[test] saved {args.out}", flush=True)
    print("[test] done", flush=True)


if __name__ == "__main__":
    main()
