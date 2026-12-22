"""Close small surface gaps without merging WorldSculpt objects or changing scene units."""
import sys

import trimesh

from sprint3d_mesh import rebuild_surface


def repair_scene(source, output, budget):
    scene = trimesh.load_scene(source, process=False)
    for name, mesh in list(scene.geometry.items()):
        # The shared surface reconstruction expects a unit cube centred at zero.
        center = mesh.bounds.mean(axis=0)
        scale = mesh.extents.max() * 1.02
        points = ((mesh.vertices - center) / scale).astype("float32")
        verts, faces = rebuild_surface(points, mesh.faces.astype("int32"), 384, budget=budget)
        closed = trimesh.Trimesh(verts * scale + center, faces, process=False)
        if not closed.is_volume:
            raise ValueError(f"{name} did not produce a closed, consistently oriented mesh")
        scene.geometry[name] = closed
    scene.export(output)


if __name__ == "__main__":
    repair_scene(sys.argv[1], sys.argv[2], int(sys.argv[3]))
