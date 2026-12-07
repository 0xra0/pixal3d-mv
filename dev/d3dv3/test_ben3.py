"""BEN3 on ROCm: mask quality vs the lantern views' alpha channels (ground truth)."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image

sys.path.insert(0, "/mnt/ssd/ComfyUI/custom_nodes/ComfyUI-BEN3")
from ben3.arch import DPTSegmentation

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VIEWS = ["front", "left", "back", "right"]
DIR = "/mnt/ssd/ComfyUI/input/lantern_views"

def load_net(dtype):
    sd = torch.load("/mnt/ssd/ComfyUI/models/BEN3/ben3.pth", map_location="cpu", weights_only=False)
    if "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    net = DPTSegmentation().eval()
    net.load_state_dict(sd, strict=True)
    net.to(dtype=dtype).cuda()
    return net

def run(net, dtype, path, size=1024):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    a = np.asarray(im)
    a = cv2.resize(a, (size, size), interpolation=cv2.INTER_LANCZOS4)
    x = torch.from_numpy(a).permute(2, 0, 1).float().div(255)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    x = ((x - mean) / std).unsqueeze(0).to(device='cuda', dtype=net.encoder.parameters().__next__().dtype if hasattr(net, 'encoder') else dtype)
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        logits, scores = net(x)
    masks = torch.sigmoid(logits.float())[0]  # [3, S, S]
    best = scores.float().argmax(dim=1).item()
    m = masks[best]
    m = F.interpolate(m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    m = m.clamp(0, 1).cpu().numpy()
    return m, best

def iou(mask, alpha):
    a = alpha > 0
    b = mask > 0.5
    return float((a & b).sum()) / max(1, (a | b).sum())

if __name__ == "__main__":
    dtype = torch.float16 if sys.argv[1:] and sys.argv[1] == "fp16" else torch.float32
    net = load_net(dtype)
    for v in VIEWS:
        p = f"{DIR}/{v}.png"
        alpha = np.asarray(Image.open(p))[:, :, 3]
        m, best = run(net, dtype, p)
        # determinism check: run twice
        m2, _ = run(net, dtype, p)
        print(f"{v:6s} [{dtype}] hyp {best}  IoU {iou(m, alpha):.3f}  "
              f"mask-cov {float((m > 0.5).mean()):.3f}  alpha-cov {float((alpha > 0).mean()):.3f}  "
              f"rerun-diff {np.abs(m - m2).max():.5f}", flush=True)
