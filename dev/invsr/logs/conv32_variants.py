"""Test conv#32 shape under different dtype / MIOpen settings to find a safe path."""
import os, sys, time
sys.path.insert(0, "/mnt/ssd/ComfyUI/.runtime-deps")
sys.path.insert(0, "/mnt/ssd/ComfyUI")
import torch
print("[v] torch", torch.__version__, "hip", torch.version.hip,
      "findmode", os.environ.get("MIOPEN_FIND_MODE","unset"),
      "dt", os.environ.get("PA_DT","fp16"), flush=True)
dt = {"fp16": torch.float16, "fp32": torch.float32}[os.environ.get("PA_DT","fp16")]
dev = "cuda"
x = torch.randn(1,256,1024,1024, device=dev, dtype=dt)/8
w = torch.randn(256,256,3,3, device=dev, dtype=dt)/8
b = torch.randn(256, device=dev, dtype=dt)/8
print("[v] START conv32", tuple(x.shape), dt, flush=True)
t=time.monotonic()
with torch.inference_mode():
    y = torch.nn.functional.conv2d(x,w,b,stride=1,padding=1)
torch.cuda.synchronize()
print("[v] OK", tuple(y.shape), f"{time.monotonic()-t:.2f}s", flush=True)
