"""Textured, side-lit renders of a built asset for the texture judge (mesh_judge.py texture).

blender -b --factory-startup --python render_lit.py -- asset.glb out_dir [size]
  -> out_dir/lit_{front,left,back,right}.png

CPU Cycles only (Strata or ComfyUI may hold the GPU). Cameras follow UltraTex's canonical views in the
glTF frame (front +Z, left -X, back -Z, right +X; Blender -Y, -X, +Y, +X), the frame the build exports
and UltraTex paints in. A low sun rakes across each view from its left, so normal-map blotches and
paint seams show as they would under a game's side light; a dim world keeps the shadow side readable.
"""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

VIEWS = {"front": Vector((0, -1, 0)), "left": Vector((-1, 0, 0)), "back": Vector((0, 1, 0)), "right": Vector((1, 0, 0))}


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    glb, out = Path(args[0]), Path(args[1])
    size = int(args[2]) if len(args) > 2 else 512
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit(f"no mesh in {glb}")
    points = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    lo = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    hi = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    center, extent = (lo + hi) / 2, (hi - lo).length
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.film_transparent = False
    scene.world = bpy.data.worlds.new("JudgeWorld")
    scene.world.use_nodes = True
    background = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs[0].default_value = (.32, .32, .32, 1)
    background.inputs[1].default_value = 1.0
    camera = bpy.data.objects.new("JudgeCamera", bpy.data.cameras.new("JudgeCamera"))
    scene.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = max(hi - lo) * 1.1
    scene.camera = camera
    sun = bpy.data.objects.new("JudgeSun", bpy.data.lights.new("JudgeSun", "SUN"))
    scene.collection.objects.link(sun)
    sun.data.energy = 8.0
    sun.data.angle = math.radians(2)
    up = Vector((0, 0, 1))
    for name, toward in VIEWS.items():                    # toward: object -> camera
        camera.location = center + toward * extent * 2
        camera.rotation_euler = (-toward).to_track_quat("-Z", "Y").to_euler()
        camera_left = toward.cross(up).normalized()       # the camera's left, in world space
        # Light from the camera's left, 65 degrees off the view axis and 25 degrees up: raking, not frontal.
        light_from = (toward * math.cos(math.radians(65)) + camera_left * math.sin(math.radians(65))
                      + up * math.tan(math.radians(25))).normalized()
        sun.rotation_euler = (-light_from).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out / f"lit_{name}.png")
        bpy.ops.render.render(write_still=True)
        print("LIT", scene.render.filepath, flush=True)


if __name__ == "__main__":
    main()
