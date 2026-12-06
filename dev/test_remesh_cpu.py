"""Standalone CPU test of remesh_narrow_band_dc on the coarse lantern mesh.

Reproduces the exact settings the hi3d workflows use, entirely on CPU,
to verify the pipeline completes and measure wall time.
"""
import sys, time, types
sys.path.insert(0, "/mnt/ssd/ComfyUI")
sys.path.insert(0, "/mnt/ssd/ComfyUI/.runtime-deps")

# Stub the comfy bits remesh.py touches (avoids comfy_aimdo import chain)
_fake_utils = types.ModuleType("comfy.utils")
class _PB:
    def __init__(self, total): pass
    def update(self, n=1): pass
_fake_utils.ProgressBar = _PB
_fake = types.ModuleType("comfy")
_fake.utils = _fake_utils
_fake_mm = types.ModuleType("comfy.model_management")
_fake_mm.throw_exception_if_processing_interrupted = lambda: None
sys.modules["comfy"] = _fake
sys.modules["comfy.utils"] = _fake_utils
sys.modules["comfy.model_management"] = _fake_mm

import torch
import trimesh
from comfy_extras.mesh3d.postprocess.remesh import remesh_narrow_band_dc

glb = "/mnt/ssd/ComfyUI/input/3d/pa_lantern_coarse.glb"
res = int(sys.argv[1]) if len(sys.argv) > 1 else 512

m = trimesh.load(glb, force="mesh", process=False)
vertices = torch.tensor(m.vertices, dtype=torch.float32)
faces = torch.tensor(m.faces, dtype=torch.int32)
print(f"mesh: {vertices.shape[0]} verts, {faces.shape[0]} faces, res {res}, CPU", flush=True)

t0 = time.time()
nv, nf, _ = remesh_narrow_band_dc(
    vertices, faces, resolution=res, band=1.0, project_back=0.0,
    qef=False, sign_mode="udf",
    drop_small_components=0.01, drop_inverted_components=True,
    drop_enclosed_components=True, fix_poles=False, smooth_iters=2)
t1 = time.time()
print(f"DONE in {t1-t0:.1f}s -> {nv.shape[0]} verts, {nf.shape[0]} faces")
