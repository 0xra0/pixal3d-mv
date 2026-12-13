"""Retopologize a GLB with CurioMesh's standalone TRIAD-Q quad engine.

Runs in one process (no Blender, no server) using the rig's ComfyUI Python:
decimates the source to the target scale with a QEM proxy (as the Blender
add-on does), pairs the triangles into quads with TRIAD-Q, transfers vertex
colors or UVs, and writes a GLB plus a JSON report.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np


def load_glb(path):
    import trimesh

    scene = trimesh.load(path, force="scene")
    parts = [g for g in scene.geometry.values() if len(getattr(g, "faces", []))]
    if not parts:
        raise ValueError("GLB has no mesh geometry")
    if len(parts) > 1:
        print(f"CurioMesh: input has {len(parts)} parts; using the largest", flush=True)
    return max(parts, key=lambda g: len(g.faces))


def decimate_proxy(mesh, target):
    """QEM proxy to ~target/2.2 faces, mirroring CurioMesh's Blender pipeline.

    TRIAD-Q pairs triangles into quads but does not itself shrink face counts
    much, so the add-on first runs a collapse decimator at roughly half the
    final face target. Returns a plain (vertices, faces) tuple; visuals are
    transferred separately from the original surface.
    """
    proxy_faces = max(4, int(round(target / 2.2)))
    if len(mesh.faces) <= proxy_faces:
        return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    decimated = mesh.copy().simplify_quadric_decimation(face_count=proxy_faces)
    # fast_simplification can leave repeated-index faces on meshes with coincident
    # vertices; TRIAD-Q cannot pair those, so drop them before the remesh.
    faces = np.asarray(decimated.faces, dtype=np.int64)
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    if not valid.all():
        faces = faces[valid]
        print(f"CurioMesh: dropped {int((~valid).sum())} degenerate proxy faces", flush=True)
    print(f"CurioMesh: QEM proxy {len(mesh.faces):,} -> {len(faces):,} faces", flush=True)
    return np.asarray(decimated.vertices, dtype=np.float64), faces


def to_triadq(vertices, faces):
    from triadq.types import MeshData

    return MeshData(vertices=vertices, faces=[tuple(int(i) for i in f) for f in faces], name="curio")


def transfer_colors(mesh, vertices, source_colors):
    """Nearest-neighbor vertex colors from the original surface to the remesh."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(mesh.vertices, dtype=np.float64))
    _, nearest = tree.query(np.asarray(vertices, dtype=np.float64), k=1, workers=-1)
    return np.asarray(source_colors)[nearest]


def transfer_uvs(mesh, vertices):
    """Barycentric UV interpolation from the nearest source triangle."""
    from scipy.spatial import cKDTree

    src_v = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    tree = cKDTree(src_v[faces].mean(axis=1))
    _, nearest_face = tree.query(np.asarray(vertices, dtype=np.float64), k=1, workers=-1)
    uv = np.asarray(mesh.visual.uv, dtype=np.float64)
    f = faces[nearest_face]
    a, b, c = src_v[f[:, 0]], src_v[f[:, 1]], src_v[f[:, 2]]
    v0, v1 = b - a, c - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    p = np.asarray(vertices, dtype=np.float64) - a
    d20 = np.einsum("ij,ij->i", p, v0)
    d21 = np.einsum("ij,ij->i", p, v1)
    denom = np.maximum(d00 * d11 - d01 * d01, 1e-20)
    w1 = np.clip((d11 * d20 - d01 * d21) / denom, 0, 1)
    w2 = np.clip((d00 * d21 - d01 * d20) / denom, 0, 1)
    w0 = 1 - w1 - w2
    return w0[:, None] * uv[f[:, 0]] + w1[:, None] * uv[f[:, 1]] + w2[:, None] * uv[f[:, 2]]


def triangulate(faces):
    """TRIAD-Q emits mixed quads/triangles; GLB needs triangles."""
    tris = []
    for face in faces:
        for i in range(1, len(face) - 1):
            tris.append((face[0], face[i], face[i + 1]))
    return np.asarray(tris, dtype=np.int64)


def export_glb(vertices, faces, source, out, colors=None, uv=None):
    import trimesh
    from trimesh.visual.texture import TextureVisuals

    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("CurioMesh produced empty or non-finite geometry")
    kwargs = {}
    if uv is not None:
        kwargs["visual"] = TextureVisuals(
            uv=np.asarray(uv, dtype=np.float64),
            image=getattr(source.visual, "image", None),
            material=source.visual.material,
        )
    elif colors is not None:
        kwargs["vertex_colors"] = np.asarray(colors, dtype=np.uint8)
    out_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False, **kwargs)
    scene = trimesh.Scene()
    scene.add_geometry(out_mesh, node_name=Path(out).stem)
    scene.export(out)
    print(f"CurioMesh: {len(vertices):,} vertices, {len(faces):,} triangles -> {out}", flush=True)


def main():
    if len(sys.argv) not in (5, 6):
        sys.exit("usage: curiomesh_runner.py <source.glb> <out.glb> <target_faces> <mode> [pure-quads]")
    source_path, out, target, mode = sys.argv[1:5]
    pure_quads = len(sys.argv) == 6 and sys.argv[5] == "pure-quads"
    target = int(target)
    root = os.environ["PA_CURIOMESH_ROOT"]
    sys.path.insert(0, root)
    from triadq import topology
    from triadq.engine import RemeshOptions, remesh_mesh

    source = load_glb(source_path)
    colored = getattr(source.visual, "vertex_colors", None) is not None
    textured = source.visual.kind == "texture" and getattr(source.visual, "uv", None) is not None
    print(f"CurioMesh: {len(source.faces):,} input faces, {mode}, target {target}"
          f" ({'vertex colors' if colored else 'UV texture' if textured else 'geometry only'})", flush=True)
    vertices, faces = decimate_proxy(source, target)
    result, report = remesh_mesh(to_triadq(vertices, faces), RemeshOptions(
        target_faces=target, mode=mode.upper(), force_quads=pure_quads))
    if not report.success or not len(result.faces):
        sys.exit(f"CurioMesh remesh failed: {report.message}")

    vertices = np.asarray(result.vertices, dtype=np.float64)
    faces = triangulate(result.faces)
    colors = transfer_colors(source, vertices, source.visual.vertex_colors) if colored else None
    uv = transfer_uvs(source, vertices) if textured else None
    export_glb(vertices, faces, source, out, colors=colors, uv=uv)

    summary = topology.topology_summary(to_triadq(vertices, faces)).to_dict()
    payload = {"report": report.to_dict(), "topology": summary,
               "source": str(source_path), "output": str(out)}
    Path(os.environ.get("PA_CURIOMESH_REPORT", os.path.splitext(out)[0] + ".report.json")).write_text(
        json.dumps(payload, indent=2))
    print(f"CurioMesh: {report.quads} quads, {report.tris} tris, "
          f"{summary['boundary_edges']} boundary edges", flush=True)


if __name__ == "__main__":
    main()
