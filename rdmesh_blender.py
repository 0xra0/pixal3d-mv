"""Import and animate evaluated meshes in a background Blender process."""
import sys

import bpy
import numpy as np


def static_meshes(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if path.lower().endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    bpy.context.scene.frame_set(0)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    meshes = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not obj.visible_get() or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = bpy.data.meshes.new_from_object(
            evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
        if mesh.polygons:
            mesh.transform(evaluated.matrix_world)
            meshes.append(mesh)
    if not meshes:
        raise ValueError(f"No mesh faces in {path}")
    return meshes


def import_mesh(path, out):
    meshes = static_meshes(path)
    arrays = {"count": len(meshes)}
    for i, mesh in enumerate(meshes):
        mesh.calc_loop_triangles()
        vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        faces = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.vertices.foreach_get("co", vertices.ravel())
        mesh.loop_triangles.foreach_get("vertices", faces.ravel())
        arrays[f"v_{i}"] = vertices
        arrays[f"f_{i}"] = faces
    np.savez(out, **arrays)


def export_mesh(npz, out):
    # Reevaluate the source exactly as at import to retain UVs, colors and materials.
    with np.load(npz) as data:
        meshes = static_meshes(str(data["source"]))
        for obj in list(bpy.context.scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        for i, mesh in enumerate(meshes):
            obj = bpy.data.objects.new(f"RDMesh_{i}", mesh)
            bpy.context.collection.objects.link(obj)
            obj.shape_key_add(name="Basis")
            for frame, positions in enumerate(data[f"t_{i}"], start=1):
                key = obj.shape_key_add(name=f"Frame_{frame}", from_mix=False)
                key.data.foreach_set("co", positions.ravel())
                for at in range(max(1, frame - 1), min(64, frame + 1) + 1):
                    key.value = float(at == frame)
                    key.keyframe_insert(data_path="value", frame=at)

    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 64
    scene.render.fps, scene.render.fps_base = 24, 1.0
    scene.frame_set(1)
    bpy.ops.export_scene.gltf(
        filepath=out, export_format="GLB", export_animation_mode="ACTIVE_ACTIONS",
        export_frame_range=True, export_morph_animation=True, export_vertex_color="ACTIVE",
        export_normals=any(m.has_custom_normals or any(p.use_smooth for p in m.polygons) for m in meshes))


if __name__ == "__main__":
    mode, source, destination = sys.argv[sys.argv.index("--") + 1:]
    {"import": import_mesh, "export": export_mesh}[mode](source, destination)
