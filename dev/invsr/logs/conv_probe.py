"""Minimal conv probe: find which conv shape/dtype crashes MIOpen on this gfx1030."""
import os, sys, time
COMFY = "/mnt/ssd/ComfyUI"
sys.path.insert(0, os.path.join(COMFY, ".runtime-deps"))
sys.path.insert(0, COMFY)
import torch

dev = "cuda"
torch.cuda.init()
print("[probe] torch", torch.__version__, "hip", torch.version.hip, flush=True)

cases = [
    # (label, N, CI, CO, H, W, k, stride, pad, dtype)
    ("sd_dec_512",  1, 128, 128, 512, 512, 3, 1, 1, torch.float16),
    ("sd_dec_1024", 1, 128, 128, 1024, 1024, 3, 1, 1, torch.float16),
    ("sd_dec_1024f",1, 128, 128, 1024, 1024, 3, 1, 1, torch.float32),
    ("sd_up_1024",  1, 128, 256, 1024, 1024, 3, 1, 1, torch.float16),
    ("sd_mid_1024", 1, 256, 512, 512, 512, 3, 1, 1, torch.float16),
    # trace_vae conv#32: exact shape that crashes (256->256 at 1024x1024 fp16)
    ("sd_conv32_1024", 1, 256, 256, 1024, 1024, 3, 1, 1, torch.float16),
    ("sd_dec_256",  1, 128, 128, 256, 256, 3, 1, 1, torch.float16),
]
label = os.environ.get("PA_CONV_CASE")
for name, N, CI, CO, H, W, k, st, pd, dt in cases:
    if label and label != name:
        continue
    x = torch.randn(N, CI, H, W, device=dev, dtype=dt) / 8
    w = torch.randn(CO, CI, k, k, device=dev, dtype=dt) / 8
    b = torch.randn(CO, device=dev, dtype=dt) / 8
    print(f"[probe] START {name} {tuple(x.shape)} w={tuple(w.shape)} {dt}", flush=True)
    t = time.monotonic()
    with torch.inference_mode():
        y = torch.nn.functional.conv2d(x, w, b, stride=st, padding=pd)
    torch.cuda.synchronize()
    print(f"[probe] OK {name} out={tuple(y.shape)} {time.monotonic()-t:.2f}s", flush=True)
    del x, w, b, y
print("[probe] DONE", flush=True)
