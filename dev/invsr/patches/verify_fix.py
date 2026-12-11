#!/usr/bin/env python3
"""Reproduce the full InvSR pipeline with the comfy VAE shim (tile=32 patch).

This is the exact path the patch is meant to fix: PA_INVSR_VAE=comfy with the
installed node.py (decode_tiled tile_x/y=32). The repo harness refuses comfy,
so this one-off script opts in explicitly to test the patch end to end.
"""
import argparse
import os
import sys
import time

# Set before torch import, matching the harness guard (stale allocator config
# caused a separate cpu crash on 2026-12-11).
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:False"
os.environ["PA_INVSR_VAE"] = "comfy"  # the opt-in path the patch modifies

COMFY = "/mnt/ssd/ComfyUI"
sys.path.insert(0, os.path.join(COMFY, ".runtime-deps"))  # comfy_aimdo + comfy_kitchen vendor wheels
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.join(COMFY, "custom_nodes"))

import numpy as np
import torch
from PIL import Image

from ComfyUI_InvSR.node import LoadInvSRModels, InvSRSampler

# Combined fix experiment: noise predictor in fp32, no autocast, and cast its
# input sample to fp32 (the sampler passes fp16 image tensors).
from ComfyUI_InvSR.comfyui_invsr_trimmed.noise_predictor import NoisePredictor
_orig_np_forward = NoisePredictor.forward
def np_forward_fp32(self, sample, *a, **kw):
    sample = sample.float()
    with torch.amp.autocast('cuda', enabled=False):
        return _orig_np_forward(self, sample, *a, **kw)
NoisePredictor.forward = np_forward_fp32


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=os.path.join(COMFY, "input", "kandsr_lr.png"))
    p.add_argument("--out", default="/tmp/invsr_patch_review/full_comfy_tile32_out.png")
    p.add_argument("--chopping-size", type=int, default=256)
    args = p.parse_args()

    print("[full] PA_INVSR_VAE=comfy (tile32 patch)", flush=True)
    print(f"[full] torch={torch.__version__} hip={getattr(torch.version,'hip',None)}",
          flush=True)
    image = torch.from_numpy(
        np.asarray(Image.open(args.image).convert("RGB"))).float().div(255).unsqueeze(0)
    print(f"[full] input {tuple(image.shape)}", flush=True)

    t0 = time.monotonic()
    loader = LoadInvSRModels()
    pipe = loader.loadmodel(
        "stabilityai/sd-turbo", "noise_predictor_sd_turbo_v5.pth", "fp16", True)
    invsr_pipe = pipe[0]
    print(f"[full] models loaded {time.monotonic()-t0:.1f}s", flush=True)

    np_model = invsr_pipe[0].sd_pipe.start_noise_predictor
    np_model.to(device="cuda", dtype=torch.float32)
    print("[full] noise predictor cast to fp32", flush=True)

    sampler = InvSRSampler()
    t1 = time.monotonic()
    with torch.inference_mode():
        (out,) = sampler.process(
            invsr_pipe, image,
            num_steps=1, cfg=1.0, batch_size=1,
            chopping_batch_size=1, chopping_size=args.chopping_size,
            color_fix="none", seed=123, keep_model_loaded=True,
        )
    print(f"[full] inference {time.monotonic()-t1:.1f}s", flush=True)
    nan = torch.isnan(out).sum().item()
    print(f"[full] out {tuple(out.shape)} min={out.nan_to_num().min().item():.4f} "
          f"max={out.nan_to_num().max().item():.4f} nan={nan}/{out.numel()}", flush=True)
    assert nan == 0, f"output contains {nan} NaNs (fp32 noise-predictor fix did not take effect)"
    assert torch.isfinite(out).all().item(), "output contains Inf"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    Image.fromarray((out[0].clamp(0, 1).cpu().numpy() * 255).astype("uint8")).save(args.out)
    print(f"[full] saved {args.out}", flush=True)
    print("[full] DONE", flush=True)


if __name__ == "__main__":
    main()
