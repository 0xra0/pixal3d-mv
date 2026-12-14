"""Prepare a MeshAxiom GLB in MIKU's front view using the Comfy Python environment."""

import sys

import numpy as np
import trimesh


def prepare_mesh(source, destination, front_axis):
    mesh = trimesh.load(source, force="mesh")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("MeshAxiom returned non-finite coordinates")
    # A collapsed triangle can produce a zero-length normal after UV unwrapping,
    # which MIKU rejects at export. Keep the original MeshAxiom artifact intact.
    before = len(mesh.faces)
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    if not len(mesh.faces):
        raise ValueError("No usable triangles for MIKU")
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals(multibody=True)
    # MIKU's first camera (azimuth 270) looks at the +Z side of a Y-up GLB.
    yaw = {"+x": -90, "-x": 90, "+z": 0, "-z": 180}[front_axis]
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(yaw), [0, 1, 0]))
    # Folded faces can cancel the angle-weighted normal at a shared vertex.
    # Split only these corners so each side keeps its own shading normal.
    bad = np.linalg.norm(mesh.vertex_normals, axis=1) < 1e-8
    if bad.any():
        faces = mesh.faces.copy()
        split = bad[faces]
        vertices = np.vstack((mesh.vertices, mesh.vertices[faces[split]]))
        faces[split] = np.arange(len(mesh.vertices), len(vertices))
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        mesh.remove_unreferenced_vertices()
    mesh.export(destination, include_normals=True)
    print(f"  MIKU input: {len(mesh.faces)} triangles ({before - len(mesh.faces)} removed), front {front_axis} -> +z")


if __name__ == "__main__":
    prepare_mesh(*sys.argv[1:])
