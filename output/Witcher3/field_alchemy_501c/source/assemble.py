"""Combine matching LODs for W3ModWorkbench and render the baked assets."""
import math
import sys
from pathlib import Path
import bpy
from mathutils import Vector

root = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
names = ("field_chest", "copper_alembic", "remedy_jar")


def load(name, lod):
    scene = bpy.context.scene
    previous = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(root / name / "meshes" / f"{name}_LOD{lod}.glb"))
    objs = [obj for obj in scene.objects if obj not in previous and obj.type == "MESH"]
    if len(objs) != 1:
        raise ValueError(f"Expected one LOD mesh for {name}, got {len(objs)}")
    obj = objs[0]
    obj.name = obj.data.name = f"{name}_LOD{lod}"
    obj["lod"] = lod
    return obj


for name in names:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    levels = [load(name, lod) for lod in (0, 1)]
    bpy.ops.object.select_all(action="DESELECT")
    for obj in levels:
        obj.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(root / "workbench" / f"{name}.glb"), export_format="GLB",
                              use_selection=True, export_extras=True, export_tangents=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
for name, x, y, angle in zip(names, (-.70,.06,.73), (0,.05,-.14), (-13,8,-12)):
    obj = load(name, 0)
    obj.location += Vector((x,y,0))
    obj.rotation_euler.z += math.radians(angle)
bpy.ops.mesh.primitive_plane_add(size=200)
mat = bpy.data.materials.new("Slate grey studio ground")
mat.use_nodes = True
shader = mat.node_tree.nodes.get("Principled BSDF")
shader.inputs["Base Color"].default_value = (.052,.061,.068,1)
shader.inputs["Roughness"].default_value = .72
bpy.context.object.data.materials.append(mat)
scene.world = bpy.data.worlds.new("Soft studio ambience")
scene.world.use_nodes = True
world = scene.world.node_tree.nodes.get("Background")
world.inputs["Color"].default_value = (.30,.36,.43,1)
world.inputs["Strength"].default_value = .31


def aim(obj, point):
    obj.rotation_euler = (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()


def light(name, loc, power, size, color, point):
    data = bpy.data.lights.new(name, "AREA")
    data.energy, data.shape, data.size, data.color = power, "DISK", size, color
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = loc
    aim(obj, point)


light("Warm upper softbox", (-2,-2.5,3), 270, 2.5, (1,.86,.72), (0,0,.3))
light("Cool side fill", (2,-1.3,1.85), 140, 2.0, (.75,.86,1), (0,0,.28))
light("Copper rim", (.15,1.6,2.2), 240, 1.55, (1,.8,.59), (0,0,.27))
cam = bpy.data.cameras.new("Prop lineup")
cam.type, cam.ortho_scale = "ORTHO", 2.48
obj = bpy.data.objects.new("Prop lineup", cam)
scene.collection.objects.link(obj)
obj.location = (1.12,-4.20,1.65)
aim(obj, (-.03,0,.245))
scene.camera = obj
scene.render.engine = "CYCLES"
scene.cycles.samples = 32
scene.cycles.use_denoising = True
scene.render.resolution_x, scene.render.resolution_y = 1600, 920
scene.render.resolution_percentage = 100
scene.render.filepath = str(root / "preview.png")
bpy.ops.render.render(write_still=True)
