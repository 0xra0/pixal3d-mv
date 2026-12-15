"""Drop-in replacement for R-DMesh's bpy rendering/export functions.

The animated mesh is written through rdmesh_blender.py as a GLB with one shape
key per frame. The upstream Cycles preview render is
intentionally skipped: this rig has no GPU Blender renderer, and the animation
is what the 3D pipeline consumes.
"""
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

BLENDER = os.environ.get("BLENDER_BIN", "blender")
HELPER = Path(os.environ.get("PA_RDMESH_HELPER", Path(__file__).resolve().parents[4] / "rdmesh_blender.py"))


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def drive_mesh_and_render_with_pkl(mesh_objects, trajs, save_path, export_format=None, just_export=False):
    if not export_format and not just_export:
        return []
    out = Path(str(save_path) + ".glb")
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"source": str(mesh_objects[0].source)}
    for i, (obj, traj) in enumerate(zip(mesh_objects, trajs, strict=True)):
        positions = _array(traj).astype(np.float32)
        if positions.shape != (64, len(obj.vertices), 3) or not np.isfinite(positions).all():
            raise ValueError(f"Invalid R-DMesh trajectories for object {i}: {positions.shape}")
        arrays[f"t_{i}"] = positions
    with tempfile.TemporaryDirectory() as work:
        npz = Path(work) / "traj.npz"
        np.savez(npz, **arrays)
        cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(HELPER), "--",
               "export", str(npz), str(out)]
        result = subprocess.run(cmd, text=True, capture_output=True)
    if result.returncode or not out.is_file():
        raise RuntimeError(f"Blender mesh export failed: {result.stdout[-2000:]}{result.stderr[-2000:]}")
    print(f"Animated mesh: {out}")
    return [str(out)]


def drive_mesh_and_render_with_pkl_frames(*args, **kwargs):
    """Preview frames are skipped; the animated GLB is the deliverable."""
    return []
