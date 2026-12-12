"""One conv#32 configuration per process; a crash must not kill other configs.

Run with the ComfyUI conda python, e.g.
  MIOPEN_FIND_MODE=3 PA_CFG=fp32 python conv32_configs.py
Env:
  PA_CFG    = fp16 | fp32 | bf16 | fp16_nobias | fp16_split2 | fp16_1x1_2stage | fp16_tiled
  PA_FIND   passed straight through as MIOPEN_FIND_MODE (read by MIOpen)
"""
import os, sys, time
sys.path.insert(0, "/mnt/ssd/ComfyUI/.runtime-deps")
sys.path.insert(0, "/mnt/ssd/ComfyUI")
import torch

cfg = os.environ.get("PA_CFG", "fp16")
DT = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}.get(
    cfg.split("_")[0], torch.float16)
DEV = "cuda"
print(f"[c] cfg={cfg} dt={DT} find={os.environ.get('MIOPEN_FIND_MODE','unset')} "
      f"torch={torch.__version__} hip={torch.version.hip}", flush=True)

def conv(x, w, b):
    return torch.nn.functional.conv2d(x, w, b, stride=1, padding=1)

x = torch.randn(1, 256, 1024, 1024, device=DEV, dtype=DT) / 8
w = torch.randn(256, 256, 3, 3, device=DEV, dtype=DT) / 8
b = torch.randn(256, device=DEV, dtype=DT) / 8
t = time.monotonic()
with torch.inference_mode():
    if cfg == "fp16_nobias":
        y = conv(x, w, None)
    elif cfg == "fp16_split2":
        # two half-output convs with the same input, concatenated
        y1 = conv(x, w[:128], b[:128])
        y2 = conv(x, w[128:], b[128:])
        y = torch.cat((y1, y2), dim=1)
    elif cfg == "fp16_tiled":
        # four spatial tiles with halo, stitch back (no overlap blending needed
        # for a plain 3x3 conv with pad=1 if we pass the right crop)
        H, W = x.shape[2], x.shape[3]
        out = torch.empty((1, 256, H, W), device=DEV, dtype=DT)
        for i, (y0, y1) in enumerate(((0, 512), (512, 1024))):
            for j, (x0, x1) in enumerate(((0, 512), (512, 1024))):
                # extended slice with 1px halo, clamped at borders
                h0, h1 = max(0, y0 - 1), min(H, y1 + 1)
                w0, w1 = max(0, x0 - 1), min(W, x1 + 1)
                tile = conv(x[:, :, h0:h1, w0:w1], w, b)
                ph0, pw0 = y0 - h0, x0 - w0
                out[:, :, y0:y1, x0:x1] = tile[:, :, ph0:ph0+(y1-y0), pw0:pw0+(x1-x0)]
        y = out
    elif cfg == "fp16_1x1_2stage":
        # depthwise 3x3 then 1x1 pointwise - different MIOpen kernels, same math shape
        dw = torch.nn.functional.conv2d(x, w.sum(dim=1).unsqueeze(1), None,
                                        stride=1, padding=1, groups=256)
        y = torch.nn.functional.conv2d(dw, w, b, stride=1, padding=0)
    else:
        y = conv(x, w, b)
torch.cuda.synchronize()
print(f"[c] OK cfg={cfg} out={tuple(y.shape)} {time.monotonic()-t:.2f}s "
      f"sum={float(y.float().abs().sum()):.1f}", flush=True)
