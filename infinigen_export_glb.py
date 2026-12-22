"""Convert an Infinigen baked OBJ (+ MTL/textures) to a PBR GLB with Blender.

Run with the Infinigen venv's Python (which ships bpy). trimesh's OBJ loader
drops the baked material maps, so Blender's own importer/exporter is used.
"""
import os
import sys

import bpy


def main():
    if len(sys.argv) != 4 or sys.argv[1] != "--":
        raise SystemExit("usage: infinigen_export_glb.py -- <scene.obj> <out.glb>")
    source, target = sys.argv[2], sys.argv[3]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=source)
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices)]
    if not meshes:
        raise RuntimeError("no mesh objects in OBJ")
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    os.makedirs(os.path.dirname(target), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=target, export_format="GLB", use_selection=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"infinigen export: {exc}") from exc
    # bpy's module teardown segfaults under a plain Python interpreter.
    os._exit(0)
