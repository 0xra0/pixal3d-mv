"""Blender headless: canonicalize a GLB and render deterministic orthographic RGBA views.

Usage:
  blender -b --factory-startup --python blender_render_anchor.py -- \
      --mesh <input.glb> --out <out_dir> --cameras <cameras.json> \
      [--samples 32] [--export-canonical-glb] [--world-space]

Writes:
  <out>/canonical_mesh.npz  (vertices float32 Nx3, faces int32 Mx3, canonical Z-up coords)
  <out>/rgb/view_<label>.png (RGBA, transparent background, Cycles CPU fixed world lights)
  <out>/canonicalization.json
"""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default

mesh_path = arg("--mesh")
out_dir = arg("--out")
cam_path = arg("--cameras")
samples = int(arg("--samples", "32"))
export_glb = "--export-canonical-glb" in argv
world_space = "--world-space" in argv
os.makedirs(out_dir, exist_ok=True)
os.makedirs(os.path.join(out_dir, "rgb"), exist_ok=True)

with open(cam_path) as f:
    cams = json.load(f)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=mesh_path)
scene = bpy.context.scene

# Clear parents keeping world transforms so normalization can pre-multiply every object.
meshes = [o for o in scene.objects if o.type == 'MESH']
if not meshes:
    raise RuntimeError("no mesh objects in GLB")
bpy.ops.object.select_all(action='DESELECT')
for o in scene.objects:
    o.select_set(True)
bpy.context.view_layer.objects.active = scene.objects[0]
bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')


def world_vertices(obj):
    deps = bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(deps)
    me = eo.to_mesh()
    if len(me.vertices) == 0:
        eo.to_mesh_clear()
        return np.zeros((0, 3), dtype=np.float64)
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(eo.matrix_world, dtype=np.float64)
    co = co @ M[:3, :3].T + M[:3, 3]
    eo.to_mesh_clear()
    return co


all_v = np.concatenate([world_vertices(o) for o in meshes], axis=0)
vmin = all_v.min(axis=0)
vmax = all_v.max(axis=0)
center = (vmin + vmax) * 0.5
extent = vmax - vmin
scale = float(max(extent))
if scale <= 1e-9:
    raise RuntimeError("degenerate mesh bbox")
if not world_space:
    M_norm = Matrix.Scale(1.0 / scale, 4) @ Matrix.Translation(Vector(-center))
    for o in scene.objects:
        o.matrix_world = M_norm @ o.matrix_world
    bpy.context.view_layer.update()

# Collect canonical evaluated triangles for the Open3D geometry pass.
verts_all, faces_all, offset = [], [], 0
for o in meshes:
    deps = bpy.context.evaluated_depsgraph_get()
    eo = o.evaluated_get(deps)
    me = eo.to_mesh()
    me.calc_loop_triangles()
    nv = len(me.vertices)
    co = np.empty(nv * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(eo.matrix_world, dtype=np.float64)
    co = (co @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
    nt = len(me.loop_triangles)
    tri = np.empty(nt * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3) + offset
    if nv:
        verts_all.append(co)
        faces_all.append(tri)
        offset += nv
    eo.to_mesh_clear()
V = np.concatenate(verts_all, axis=0).astype(np.float32)
F = np.concatenate(faces_all, axis=0).astype(np.int32)
np.savez(os.path.join(out_dir, "canonical_mesh.npz"), vertices=V, faces=F)

canon = {
    "source_mesh": os.path.abspath(mesh_path),
    "original_bbox_min": vmin.tolist(),
    "original_bbox_max": vmax.tolist(),
    "original_center": center.tolist(),
    "original_extent": extent.tolist(),
    "max_extent": scale,
    "canonical_transform": (
        "glTF world coordinates imported into Blender Z up"
        if world_space else "p' = (p - center) / max_extent, Z up"
    ),
    "canonical_bbox_min": (vmin if world_space else (vmin - center) / scale).tolist(),
    "canonical_bbox_max": (vmax if world_space else (vmax - center) / scale).tolist(),
    "n_vertices": int(len(V)),
    "n_faces": int(len(F)),
}
with open(os.path.join(out_dir, "canonicalization.json"), "w") as f:
    json.dump(canon, f, indent=2)

if export_glb:
    bpy.ops.export_scene.gltf(
        filepath=os.path.join(out_dir, "canonical.glb"),
        export_format='GLB', use_selection=False, export_apply=True,
    )

# Render settings: deterministic Cycles CPU, fixed world lights, transparent background.
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = samples
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.02
scene.cycles.use_denoising = True
try:
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception:
    pass
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 2
scene.cycles.transmission_bounces = 2
scene.cycles.transparent_max_bounces = 4
scene.cycles.seed = 2026
scene.render.film_transparent = True
scene.render.resolution_x = int(cams["resolution"][0])
scene.render.resolution_y = int(cams["resolution"][1])
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.image_settings.color_depth = '8'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0

world = bpy.data.worlds.new("anchor_world")
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.35, 0.35, 0.35, 1.0)
    bg.inputs[1].default_value = 0.55
scene.world = world


def add_sun(name, direction, energy, angle=0.25):
    data = bpy.data.lights.new(name, type='SUN')
    data.energy = energy
    data.angle = angle
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    # Sun points along its local -Z; orient -Z to direction (world direction of light travel)
    d = Vector(direction).normalized()
    obj.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return obj

# Fixed world lighting independent of camera azimuth.
add_sun("key", (-0.5, 0.8, -1.0), 3.2)
add_sun("fill", (0.8, 0.3, -0.45), 1.2)
add_sun("rim", (0.1, -1.0, -0.35), 2.0)

cam_data = bpy.data.cameras.new("anchor_camera")
cam_mode = cams.get("camera_type", "orthographic")
if cam_mode == "perspective":
    cam_data.type = 'PERSP'
    cam_data.sensor_fit = 'HORIZONTAL'
    cam_data.angle = math.radians(float(cams.get("fov_deg", 20.0)))
    cam_data.lens_unit = 'FOV'
else:
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = float(cams["ortho_scale"])
cam_data.clip_start = 0.01
cam_data.clip_end = 100.0
cam_obj = bpy.data.objects.new("anchor_camera", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

for cam in cams["cameras"]:
    label = cam["label"]
    C = Matrix(cam["c2w"])
    cam_obj.matrix_world = C
    scene.render.filepath = os.path.join(out_dir, "rgb", f"view_{label}.png")
    bpy.ops.render.render(write_still=True)
    print(f"[anchor-render] {label} -> {scene.render.filepath}", flush=True)

print("ANCHOR_RENDER_DONE", json.dumps(canon), flush=True)
