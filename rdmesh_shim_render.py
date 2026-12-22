"""Drop-in replacement for R-DMesh's utils/render.py without in-process bpy.

Mesh import runs in a Blender subprocess (rdmesh_blender.py); only the vertex
and face arrays are needed by the torch inference.
"""
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

BLENDER = os.environ.get("BLENDER_BIN", "blender")
HELPER = Path(os.environ.get("PA_RDMESH_HELPER", Path(__file__).resolve().parents[4] / "rdmesh_blender.py"))


class Mesh:
    """The small subset of a Blender mesh object that test_drive.py reads."""

    def __init__(self, vertices, faces, source):
        self.source = source
        self.vertices = np.asarray(vertices, dtype=np.float32)
        self.faces = np.asarray(faces, dtype=np.int64)


def get_all_vertices(mesh_objects):
    return [torch.from_numpy(obj.vertices.copy()) for obj in mesh_objects]


def get_all_faces(mesh_objects):
    # Upstream concatenates the vertex arrays before merging coincident vertices.
    faces = []
    offset = 0
    for obj in mesh_objects:
        faces.append(torch.from_numpy(obj.faces + offset))
        offset += len(obj.vertices)
    return faces


def full_blender_cleanup():
    """Each Blender call starts from factory settings, so there is nothing to clean."""


def import_model(filepath, frame_idx=None):
    if not HELPER.is_file():
        raise FileNotFoundError(f"missing R-DMesh Blender helper: {HELPER}")
    with tempfile.TemporaryDirectory() as work:
        npz = Path(work) / "mesh.npz"
        cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(HELPER), "--",
               "import", str(filepath), str(npz)]
        result = subprocess.run(cmd, text=True, capture_output=True)
        if result.returncode or not npz.is_file():
            raise RuntimeError(f"Blender mesh import failed: {result.stdout[-2000:]}{result.stderr[-2000:]}")
        with np.load(npz) as data:
            count = int(data["count"])
            objects = [Mesh(data[f"v_{i}"], data[f"f_{i}"], filepath) for i in range(count)]
    print(f"Imported {len(objects)} mesh object(s) from {filepath} (frame {frame_idx})")
    return objects
