"""Trace each op in comfy.sd.VAE.decode to find the exact faulting layer."""
import os, sys, time
COMFY = "/mnt/ssd/ComfyUI"
sys.path.insert(0, os.path.join(COMFY, ".runtime-deps"))
sys.path.insert(0, COMFY)
import torch
import comfy.sd as csd
import comfy.utils as cut
import comfy.model_management as mm

DEV = mm.get_torch_device()
sd = cut.load_torch_file(os.path.join(COMFY, "models", "vae", "sd_turbo_vae.safetensors"))
vae = csd.VAE(sd=sd, device=DEV, dtype=torch.float16)
vae.first_stage_model.eval()
print("[trace] vae dtype", vae.vae_dtype, flush=True)

# instrument conv_forward and the model's decoder blocks
orig_conv = torch.nn.functional.conv2d
count = [0]
def traced_conv(x, w, b=None, stride=1, padding=0, dilation=1, groups=1):
    count[0] += 1
    print(f"[trace] conv#{count[0]} x={tuple(x.shape)} {x.dtype} w={tuple(w.shape)} "
          f"pad={padding} stride={stride} groups={groups}", flush=True)
    y = orig_conv(x, w, b, stride, padding, dilation, groups)
    torch.cuda.synchronize()
    print(f"[trace] conv#{count[0]} OK -> {tuple(y.shape)}", flush=True)
    return y
torch.nn.functional.conv2d = traced_conv

lat = torch.randn(1, 4, 128, 128, device=DEV, dtype=torch.float32) * 0.5
print("[trace] decode START", flush=True)
t = time.monotonic()
with torch.inference_mode():
    px = vae.decode(lat)
torch.cuda.synchronize()
print("[trace] decode OK", tuple(px.shape), f"{time.monotonic()-t:.1f}s", flush=True)
