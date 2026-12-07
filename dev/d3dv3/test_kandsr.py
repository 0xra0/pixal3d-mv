"""Kandinsky ImageSR x4 quality: downscale 1024->256, x4-SR back, PSNR vs bicubic."""
import json, time, urllib.request
import numpy as np
from PIL import Image

BASE = "http://127.0.0.1:8188"
src = Image.open("/mnt/ssd/ComfyUI/input/lantern_views/front.png").convert("RGB")
small = src.resize((256, 256), Image.LANCZOS)
small.save("/mnt/ssd/ComfyUI/input/kandsr_lr.png")
bicubic = small.resize((1024, 1024), Image.BICUBIC)
orig = np.asarray(src).astype(np.float32)
psnr_bicubic = 10 * np.log10(255**2 / np.mean((orig - np.asarray(bicubic).astype(np.float32))**2))

wf = {
    "1": {"class_type": "LoadImage", "inputs": {"image": "kandsr_lr.png"}},
    "2": {"class_type": "KandinskyImageSRModelLoader", "inputs": {"model_name": "kandinsky_image_sr_2.0_fp8.safetensors"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux1_vae.safetensors"}},
    "4": {"class_type": "KandinskyImageSRUpscale", "inputs": {
        "model": ["2", 0], "vae": ["3", 0], "image": ["1", 0],
        "upscale_factor": "x4", "creativity": 4, "tile_size": 1024, "overlap": 0.25, "tile_batch_size": 1}},
    "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": "kandsr/test_c0"}},
}
req = urllib.request.Request(BASE + "/prompt", json.dumps({"prompt": wf}).encode(), {"Content-Type": "application/json"})
pid = json.loads(urllib.request.urlopen(req, timeout=30).read())["prompt_id"]
t0 = time.time()
while time.time() - t0 < 1200:
    try:
        h = json.loads(urllib.request.urlopen(f"{BASE}/history/{pid}", timeout=30).read())
    except Exception:
        h = {}
    if pid in h: break
    time.sleep(5)
h = h[pid]
assert h["status"]["status_str"] == "success", h["status"]["messages"]
info = h["outputs"]["5"]["images"][0]
import urllib.parse
params = urllib.parse.urlencode({"filename": info["filename"], "subfolder": info["subfolder"], "type": info["type"]})
out = np.asarray(Image.open(urllib.request.urlopen(f"{BASE}/view?{params}")).convert("RGB")).astype(np.float32)
psnr_sr = 10 * np.log10(255**2 / np.mean((orig - out)**2))
print(f"x4 creativity 0: PSNR vs original: SR {psnr_sr:.2f} dB, bicubic {psnr_bicubic:.2f} dB "
      f"(+{psnr_sr - psnr_bicubic:.2f}), {time.time()-t0:.0f}s")
