"""Render 4 fixed views of a GLB with Blender headless (EEVEE-free, Workbench) for mesh QA.

Usage: blender -b -P render_glb_views.py -- <glb> <outdir> <tag>
Renders front/left/back/right orthographic-ish views, same camera framing for every mesh.
"""
import bpy, sys, os, math
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
glb, outdir, tag = argv[0], argv[1], argv[2]
os.makedirs(outdir, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)

# normalize: center + fit
mins = Vector((1e9, 1e9, 1e9)); maxs = Vector((-1e9, -1e9, -1e9))
for o in bpy.data.objects:
    if o.type == 'MESH':
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            mins = Vector((min(mins.x, w.x), min(mins.y, w.y), min(mins.z, w.z)))
            maxs = Vector((max(maxs.x, w.x), max(maxs.y, w.y), max(maxs.z, w.z)))
center = (mins + maxs) / 2
size = max((maxs - mins).length, 1e-6)

scene = bpy.context.scene
scene.render.engine = 'BLENDER_WORKBENCH'
import os as _os
if _os.environ.get("SILHOUETTE"):
    scene.display.shading.light = 'FLAT'
    scene.display.shading.color_type = 'SINGLE'
    scene.display.shading.single_color = (1.0, 0.0, 0.0)
else:
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.color_type = 'MATERIAL'
scene.display.shading.show_object_outline = True
scene.render.resolution_x = 640
scene.render.resolution_y = 640
scene.render.film_transparent = False
scene.world = bpy.data.worlds.new("w")
scene.world.color = (0.85, 0.85, 0.85)

cam_data = bpy.data.cameras.new("cam")
cam_data.type = 'ORTHO'
cam_data.ortho_scale = size * 1.15
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

angles = {"front": 0, "left": 90, "back": 180, "right": 270}
for name, deg in angles.items():
    a = math.radians(deg)
    # orbit in XZ plane around Y axis, elevated slightly (matches the views' convention: z-up front)
    d = size * 1.5
    cam.location = center + Vector((math.sin(a) * d, 0.15 * size, math.cos(a) * d))
    # look at center
    direction = center - cam.location
    cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(outdir, f"{tag}_{name}.png")
    bpy.ops.render.render(write_still=True)
print("RENDER_DONE", tag)
