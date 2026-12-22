"""Render actual geometry and embedded materials from several angles."""
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

source = Path(sys.argv[sys.argv.index("--")+1])
output = Path(sys.argv[sys.argv.index("--")+2])
output.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(source))
scene=bpy.context.scene
bpy.context.view_layer.update()
verts = [item.matrix_world @ Vector(corner) for item in scene.objects
         if item.type=="MESH" for corner in item.bound_box]
if not verts:
    raise RuntimeError("No render mesh in GLB")
minimum = Vector(tuple(map(min, zip(*verts))))
maximum = Vector(tuple(map(max, zip(*verts))))
target = (minimum+maximum)*.5
extent = (maximum-minimum).length
height = maximum.z-minimum.z

def aim(obj, point):
    obj.rotation_euler=(point-obj.location).to_track_quat("-Z","Y").to_euler()

world=bpy.data.worlds.new("Neutral fill")
world.use_nodes = True
background=world.node_tree.nodes.get("Background")
background.inputs["Color"].default_value=(.45,.47,.53,1)
background.inputs["Strength"].default_value=.43
scene.world = world

def light(name, position, energy, size, color):
    data=bpy.data.lights.new(name,"AREA")
    data.energy=energy*extent**2
    data.size=size*extent
    data.color=color
    obj=bpy.data.objects.new(name,data)
    scene.collection.objects.link(obj)
    obj.location=target+extent*Vector(position)
    aim(obj,target)
    return obj

cam_data=bpy.data.cameras.new("Review camera")
cam_data.type="ORTHO"
cam_data.ortho_scale=1.14*max(height,maximum.x-minimum.x,maximum.y-minimum.y)
camera=bpy.data.objects.new("Review camera",cam_data)
scene.collection.objects.link(camera)
scene.camera = camera
key=light("Soft key",(-1.5,-2,2),185,1.35,(1,.92,.81))
fill=light("Soft fill",(1.15,-1.65,.9),90,1.7,(.77,.85,1))
rim=light("Upper rim",(.35,1.4,1.6),125,1.12,(1,.86,.74))
light_setup=[(key,Vector((-1.5,-2,2))), (fill,Vector((1.15,-1.65,.9))), (rim,Vector((.35,1.4,1.6)))]
scene.render.engine="CYCLES"
scene.cycles.device="CPU"
scene.cycles.samples=20
scene.cycles.use_denoising=True
scene.render.resolution_x=680
scene.render.resolution_y=680
scene.render.resolution_percentage=100
scene.render.film_transparent=True
for degrees in (0,75,150,225,300):
    angle=math.radians(degrees)
    c,s=math.cos(angle),math.sin(angle)
    def orbit(v):
        return Vector((c*v.x-s*v.y,s*v.x+c*v.y,v.z))
    camera.location=target+extent*orbit(Vector((0,-3,.31)))
    aim(camera,target)
    for obj,vector in light_setup:
        obj.location=target+extent*orbit(vector)
        aim(obj,target)
    scene.render.filepath=str(output/f"view-{degrees:03}.png")
    bpy.ops.render.render(write_still=True)
