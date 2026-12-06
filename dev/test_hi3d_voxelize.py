"""Debug: run hi3d adaptive_voxelize on the CPU-remeshed lantern mesh (GPU)."""
import sys, time, types
sys.path.insert(0, "/mnt/ssd/ComfyUI")
sys.path.insert(0, "/mnt/ssd/ComfyUI/.runtime-deps")

_fake_utils = types.ModuleType("comfy.utils")
class _PB:
    def __init__(self, total): pass
    def update(self, n=1): pass
_fake_utils.ProgressBar = _PB
_fake = types.ModuleType("comfy")
_fake.utils = _fake_utils
sys.modules["comfy"] = _fake
sys.modules["comfy.utils"] = _fake_utils
_fake_mm = types.ModuleType("comfy.model_management")
_fake_mm.throw_exception_if_processing_interrupted = lambda: None
sys.modules["comfy.model_management"] = _fake_mm

import torch
import trimesh
from comfy_extras.mesh3d.postprocess.remesh import remesh_narrow_band_dc

sys.path.insert(0, "/mnt/ssd/ComfyUI/custom_nodes/ComfyUI-Hi3D")
from hi3d.voxelize import adaptive_voxelize

glb = "/mnt/ssd/ComfyUI/input/3d/pa_lantern_coarse.glb"
m = trimesh.load(glb, force="mesh", process=False)
vertices = torch.tensor(m.vertices, dtype=torch.float32)
faces = torch.tensor(m.faces, dtype=torch.int32)
print("coarse:", vertices.shape, faces.shape, flush=True)

# CPU remesh exactly as the node now does it
rs_scale = (512 + 3.0 * 1.0) / 512
rs_center = torch.zeros(3)
t0 = time.time()
rv, rf, _ = remesh_narrow_band_dc(
    vertices, faces, resolution=512, band=1.0, project_back=0.0,
    qef=False, sign_mode="udf", smooth_iters=2,
    drop_small_components=0.01, drop_inverted_components=True,
    drop_enclosed_components=True, scale=rs_scale, center=rs_center)
print(f"remesh cpu {time.time()-t0:.1f}s:", rv.shape, rf.shape, flush=True)
print("  vert range:", rv.min(0).values.tolist(), rv.max(0).values.tolist(), flush=True)

dev = "cuda"
v = rv.to(dev, torch.float32)
f = rf.to(dev)
for structure, budget in [(64, 80_000)]:
    for _ in range(2):  # twice to check determinism
        t0 = time.time()
        c = adaptive_voxelize(v, f, structure, budget)
        print(f"adaptive_voxelize(struct={structure},budget={budget}) -> {c.shape[0]} coords "
              f"in {time.time()-t0:.2f}s dtype={c.dtype}", flush=True)
        if c.shape[0]:
            print("  coord range:", c.min(0).values.tolist(), c.max(0).values.tolist(), flush=True)
