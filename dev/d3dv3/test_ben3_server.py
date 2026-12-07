"""BEN3 through the ComfyUI server API: cut out the lantern composited on a busy
background, compare the mask against the known alpha (objective IoU)."""
import json
import urllib.request
import numpy as np
from PIL import Image

BASE = "http://127.0.0.1:8188"

def post(workflow):
    data = json.dumps({"prompt": workflow}).encode()
    r = urllib.request.Request(BASE + "/prompt", data=data, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r).read())

def wait(prompt_id):
    import time
    for _ in range(600):
        h = json.loads(urllib.request.urlopen(f"{BASE}/history/{prompt_id}").read())
        if h:
            return h[prompt_id]
        time.sleep(1)
    raise TimeoutError

# build the test image: lantern RGBA over a colorful noise background
src = Image.open("/mnt/ssd/ComfyUI/input/lantern_views/front.png").convert("RGBA")
rng = np.random.RandomState(0)
bg = rng.randint(60, 220, size=(1024, 1024, 3), dtype=np.uint8)
bg_img = Image.fromarray(bg)
bg_img.paste(src, (0, 0), src)
bg_img.save("/mnt/ssd/ComfyUI/input/ben3_test.png")
alpha_gt = np.asarray(src)[:, :, 3] > 0

wf = {
    "1": {"class_type": "BEN3ModelLoader", "inputs": {"checkpoint": "ben3.pth", "precision": "fp32", "image_size": 1024}},
    "2": {"class_type": "LoadImage", "inputs": {"image": "ben3_test.png"}},
    "3": {"class_type": "BEN3RemoveBackground",
          "inputs": {"ben3_model": ["1", 0], "image": ["2", 0], "background": "color",
                     "background_color": "#000000", "hypothesis": "auto (classifier)",
                     "batch_size": 4, "mask_threshold": 0.5, "mask_offset": 0, "mask_blur": 0,
                     "invert_mask": False}},
    "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 2], "filename_prefix": "ben3_test_mask"}},
}
r = post(wf)
pid = r["prompt_id"]
h = wait(pid)
outs = h["outputs"].get("4", {})
info = [v for k, v in h["outputs"].items() if "images" in v][0]["images"][0]
print("saved:", info)
import urllib.parse
params = urllib.parse.urlencode({"filename": info["filename"], "subfolder": info["subfolder"], "type": info["type"]})
mask_png = Image.open(urllib.request.urlopen(f"{BASE}/view?{params}"))
mask = np.asarray(mask_png.convert("L")).astype(np.float32) / 255.0
m = mask > 0.5
iou = float((m & alpha_gt).sum()) / max(1, (m | alpha_gt).sum())
print(f"server-API BEN3 mask IoU vs ground-truth alpha: {iou:.3f}")
