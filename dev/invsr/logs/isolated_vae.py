#!/usr/bin/env python3
"""Isolate the comfy SD-turbo VAE decode on GPU: no noise predictor, no diffusion.

Run with the ComfyUI conda python from /mnt/ssd/ComfyUI:
  PA_ISOLATED_VAE_TILE=512 PA_ISOLATED_VAE_DTYPE=fp32 python .../isolated_vae.py
 Prints are flushed so the last successful line pinpoints the failing step.
"""
import os
import sys
import time

COMFY = "/mnt/ssd/ComfyUI"
sys.path.insert(0, os.path.join(COMFY, ".runtime-deps"))
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.join(COMFY, "custom_nodes"))

import torch
import comfy.sd as csd
import comfy.utils as cut
import comfy.model_management as mm

TILE = int(os.environ.get("PA_ISOLATED_VAE_TILE", "512"))
DTYPE = os.environ.get("PA_ISOLATED_VAE_DTYPE", "fp32")
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[DTYPE]
DEV = mm.get_torch_device()


def log(*a):
    print("[ivae]", *a, flush=True)


log("torch", torch.__version__, "hip", getattr(torch.version, "hip", None), "dev", DEV)
log("tile", TILE, "dtype arg", DTYPE, "serialize",
    os.environ.get("AMD_SERIALIZE_KERNEL", "unset"),
    "findmode", os.environ.get("MIOPEN_FIND_MODE", "unset"))

sd = cut.load_torch_file(os.path.join(COMFY, "models", "vae", "sd_turbo_vae.safetensors"))
vae = csd.VAE(sd=sd, device=DEV, dtype=DT)
log("vae built; vae_dtype", vae.vae_dtype, "working_dtypes", vae.working_dtypes)

# 256 input * sf4 -> 1024 decoded. latents are 1/8 => (1,4,128,128)
lat = torch.randn(1, 4, 128, 128, device=DEV, dtype=torch.float32) * 0.5
log("latent", tuple(lat.shape), lat.dtype, lat.device)

checkpoint = os.environ.get("PA_ISOLATED_VAE_STAGE", "all")

if checkpoint in ("all", "untiled"):
    log("STAGE untiled decode START (1024x1024 latent)")
    t = time.monotonic()
    with torch.inference_mode():
        px = vae.decode(lat)
    torch.cuda.synchronize()
    log("STAGE untiled decode OK", tuple(px.shape), f"{time.monotonic()-t:.1f}s",
        "min", px.min().item(), "max", px.max().item())

if checkpoint in ("all", "tiled"):
    log("STAGE tiled decode START (tile", TILE, ")")
    t = time.monotonic()
    with torch.inference_mode():
        px = vae.decode_tiled(lat, tile_x=TILE, tile_y=TILE, overlap=64)
    torch.cuda.synchronize()
    log("STAGE tiled decode OK", tuple(px.shape), f"{time.monotonic()-t:.1f}s",
        "min", px.min().item(), "max", px.max().item())

log("DONE")
