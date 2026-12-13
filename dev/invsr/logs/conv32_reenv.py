"""Repro: standalone conv#32 that reliably faults, with REAL env overrides."""
import os, sys, time
sys.path.insert(0, "/mnt/ssd/ComfyUI/.runtime-deps")
sys.path.insert(0, "/mnt/ssd/ComfyUI")
import torch
DT = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[os.environ.get("PA_DT","fp16")]
DEV="cuda"
print(f"[r] dt={DT} find={os.environ.get('MIOPEN_FIND_MODE','unset')} "
      f"env_override={os.environ.get('PA_ENV','')} torch={torch.__version__} hip={torch.version.hip}", flush=True)
x=torch.randn(1,256,1024,1024,device=DEV,dtype=DT)/8
w=torch.randn(256,256,3,3,device=DEV,dtype=DT)/8
b=torch.randn(256,device=DEV,dtype=DT)/8
t=time.monotonic()
y=torch.nn.functional.conv2d(x,w,b,stride=1,padding=1)
torch.cuda.synchronize()
print(f"[r] OK out={tuple(y.shape)} {time.monotonic()-t:.2f}s sum={float(y.float().abs().sum()):.1f}",flush=True)
