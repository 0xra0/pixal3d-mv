"""Convert raw Z-up trimesh/Pixal3D GLB coordinates to standard glTF Y-up.

Pixal3D-MV postprocess/export writes Z-up coordinates into a GLB container with
no axis transform.  Standard glTF viewers/Blender assume Y-up and apply
(x, y, z)_gltf -> (x, -z, y)_blender, which lays the mesh down.

Writing g=(x, z, -y) into the GLB makes the standard glTF Y-up importer recover
the intended Z-up canonical coordinates q=(x, y, z).  Optional yaw is applied in
the canonical Z-up frame before conversion.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import trimesh


def transform_glb(src: str, dst: str, source_up: str = "z", yaw_deg: float = 0.0,
                  keep_colors: bool = True, flip_axis: str = None):
    """flip_axis: optional 180-degree rotation around 'x', 'y' or 'z' in the
    source/canonical frame; used to correct Pixal3D-MV export frame inversion."""
    scene = trimesh.load(src, force="scene")
    geoms = []
    for name, g in scene.geometry.items():
        try:
            T = scene.graph.get(scene.graph.geometry_nodes[name][0])[0]
        except Exception:
            T = np.eye(4)
        gg = g.copy(); gg.apply_transform(T); geoms.append(gg)
    mesh = trimesh.util.concatenate(geoms) if geoms else scene.to_geometry()
    V = np.asarray(mesh.vertices, np.float64)
    F = np.asarray(mesh.faces, np.int32)
    # First map source raw frame to canonical Z-up frame.
    if source_up == "y":
        # glTF Y-up -> canonical Z-up: q = (x, -z, y)
        q = np.stack([V[:, 0], -V[:, 2], V[:, 1]], axis=1)
    else:
        q = V.copy()
    if flip_axis:
        if flip_axis == 'x':   q[:, 1] *= -1; q[:, 2] *= -1
        elif flip_axis == 'y': q[:, 0] *= -1; q[:, 2] *= -1
        elif flip_axis == 'z': q[:, 0] *= -1; q[:, 1] *= -1
        else: raise ValueError("flip_axis must be x/y/z")
    if yaw_deg:
        a = np.radians(yaw_deg); c, s = np.cos(a), np.sin(a)
        q = q @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64).T
    # Center bbox and normalize max extent to 1 (canonical asset scale).
    mn, mx = q.min(0), q.max(0)
    c = (mn + mx) / 2
    s = max(float((mx - mn).max()), 1e-9)
    q = (q - c) / s
    # Canonical Z-up -> glTF Y-up raw: g = (qx, qz, -qy)
    g = np.stack([q[:, 0], q[:, 2], -q[:, 1]], axis=1).astype(np.float32)
    out = trimesh.Trimesh(vertices=g, faces=F, process=False)
    if keep_colors and hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        out.visual = trimesh.visual.ColorVisuals(mesh=out, vertex_colors=np.asarray(mesh.visual.vertex_colors))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    out.export(dst, file_type="glb")
    meta = {
        "source": str(src), "destination": str(dst), "source_up": source_up,
        "yaw_deg": yaw_deg, "conversion": "canonical Z-up q=(x,y,z); glTF Y-up g=(qx,qz,-qy)",
        "bbox_canonical": [float(x) for x in (q.max(0) - q.min(0))],
        "n_vertices": int(len(g)), "n_faces": int(len(F)),
    }
    Path(str(dst) + ".json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--source-up", choices=["y", "z"], default="z")
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--flip-axis", choices=["x", "y", "z"], default=None)
    a = ap.parse_args()
    print(json.dumps(transform_glb(a.src, a.dst, a.source_up, a.yaw, flip_axis=a.flip_axis), indent=2))
