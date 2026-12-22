"""Author the original Ashwatch equipment in Blender and export its two LODs."""

import json
import math
from pathlib import Path
import struct
import sys

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

ROOT = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
RIG_FILE = Path(sys.argv[sys.argv.index("--") + 2])
ROOT.joinpath("build-logs").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).parent))
sys.modules["create_arsenal"] = sys.modules[__name__]
TAU = math.tau
SURFACES = {
    "blackened steel": ((.195, .209, .221), .49, .85),
    "oil-tanned leather": ((.244, .075, .055), .67, .00),
    "burnished bronze": ((.61, .402, .211), .36, .85),
    "woven indigo": ((.165, .207, .187), .82, .00),
    "ground steel": ((.45, .51, .54), .35, .94),
    "steel recess": ((.102, .15, .17), .55, .76),
}
materials = {}
report = {}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.scene.unit_settings.system = "METRIC"
    materials.clear()
    for name, (color, roughness, metallic) in SURFACES.items():
        material = bpy.data.materials.new(name)
        material.diffuse_color = (*color, 1)
        material.roughness = roughness
        material.metallic = metallic
        materials[name] = material


def mesh(name, vertices, faces, surface, region="", smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    bm = bmesh.new()
    bm.from_mesh(data)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(data)
    bm.free()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(materials[surface])
    obj["region"] = region
    for poly in data.polygons:
        poly.use_smooth = smooth
    return obj


def solid_shell(name, grid, surface, thickness, region=""):
    rows, columns = len(grid), len(grid[0])
    front = [Vector(point) for row in grid for point in row]
    last_row, last_col = rows - 1, columns - 1
    vertices = [*front]
    for i, point in enumerate(front):
        r, c = divmod(i, columns)
        tangent = front[r*columns + min(c+1, last_col)] - front[r*columns + max(c-1, 0)]
        vertical = front[min(r+1, last_row)*columns+c] - front[max(r-1, 0)*columns+c]
        normal = tangent.cross(vertical).normalized()
        vertices.append(point - normal * thickness)
    faces = [(r*columns+c, r*columns+c+1, (r+1)*columns+c+1, (r+1)*columns+c)
             for r in range(last_row) for c in range(last_col)]
    rear = [(d+len(front), c+len(front), b+len(front), a+len(front)) for a,b,c,d in faces]
    border = (list(range(columns))
              + [r*columns+last_col for r in range(1, rows)]
              + [last_row*columns+c for c in range(last_col-1, -1, -1)]
              + [r*columns for r in range(last_row-1, 0, -1)])
    wall = [(b, a, a+len(front), b+len(front)) for a,b in zip(border, border[1:]+border[:1])]
    return mesh(name, vertices, faces + rear + wall, surface, region, smooth=True)


def loft(name, rows, surface, close_ends=True, region="", smooth=True):
    vertices = [point for row in rows for point in row]
    columns = len(rows[0])
    faces = []
    for i in range(len(rows)-1):
        for j in range(columns):
            a = i*columns+j
            b = i*columns+(j+1)%columns
            faces.append((a, b, b+columns, a+columns))
    if close_ends:
        faces += [tuple(reversed(range(columns))),
                  tuple(range(len(vertices)-columns,len(vertices)))]
    else:
        for j in range(columns):
            a = (len(rows)-1)*columns+j
            b = (len(rows)-1)*columns+(j+1)%columns
            faces.append((a,b,(j+1)%columns,j))
    return mesh(name, vertices, faces, surface, region, smooth=smooth)


def tube(name, path, radius, surface, region="", sides=6):
    path = [Vector(p) for p in path]
    rows = []
    for i, center in enumerate(path):
        tangent = (path[min(i+1, len(path)-1)] - path[max(i-1,0)]).normalized()
        up = Vector((0,1,0))
        if abs(tangent.dot(up)) > .95:
            up = Vector((0,0,1))
        x = tangent.cross(up).normalized()
        y = tangent.cross(x)
        rows.append([center + radius * (math.cos(TAU*s/sides)*x + math.sin(TAU*s/sides)*y)
                     for s in range(sides)])
    return loft(name, rows, surface, region=region)


def ellipsoid(name, center, radii, surface, region="", segments=10):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=max(4,segments//2), location=center)
    obj = bpy.context.object
    obj.name = name
    obj.scale = radii
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(materials[surface])
    obj["region"] = region
    for face in obj.data.polygons:
        face.use_smooth = True
    return obj


def ellipse(z, width, depth, n, inset=0.0, center_y=0.0, side_drop=0.0):
    return [((width-inset)*math.sin(TAU*i/n), center_y-(depth-inset)*math.cos(TAU*i/n),
             z-side_drop*abs(math.sin(TAU*i/n))**2) for i in range(n)]


def crest(center, scale, sides, surface, region=""):
    x, y, z = center
    tube("Bronze ash sprig stem", [(x,y,z-.085*scale),(x,y,z+.092*scale)],
         .0024*scale, surface, region, sides=sides)
    for pair, height in enumerate((-.040, -.002, .034)):
        for side in (-1, 1):
            ze = z+height*scale
            w = scale * (0.050-pair*.008)
            p = [(x+side*a*w, y, ze+b*scale)
                 for a,b in [(0,0),(.47,.004),(1,.030),(.55,.032),(.17,.016)]]
            loft("Embossed bronze leaf", [p, [(px,py+.003*scale,pz) for px,py,pz in p]],
                 surface, region=region, smooth=False)


def sword(lod):
    blade = [(.105,.035,.010),(.150,.038,.0095),(.203,.036,.0088),(.46,.030,.0075),
             (.72,.024,.0062),(.883,.016,.0047),(.961,.0055,.002),(.982,.0006,.00065)]
    if lod:
        blade = blade[:2]+blade[3:5]+blade[-3:]
    rows = []
    for z,w,t in blade:
        rows.append([(x*w,y*t,z) for x,y in [(-1,0),(-.66,-.78),(-.25,-1),
                                            (.25,-1),(.66,-.78),(1,0),
                                            (.66,.78),(.25,1),(-.25,1),(-.66,.78)]])
    steel = loft("Ashwatch blade with grinds",rows,"ground steel",smooth=False)
    steel.data.materials.append(materials["blackened steel"])
    for face in steel.data.polygons:
        if face.index % 10 in (1,2,3,6,7,8) and len(face.vertices)==4:
            face.material_index = 1
    for sign in (-1,1):
        recess = [
            [(-.005,sign*.0088,.205),(0,sign*.0088,.195),(.005,sign*.0088,.205)],
            [(-.007,sign*.0083,.310),(0,sign*.0083,.310),(.007,sign*.0083,.310)],
            [(-.003,sign*.0068,.610),(0,sign*.0068,.610),(.003,sign*.0068,.610)],
            [(-.0004,sign*.0059,.752),(0,sign*.0059,.757),(.0004,sign*.0059,.752)],
        ]
        if sign > 0:
            recess = [list(reversed(row)) for row in recess]
        solid_shell("Tapered dark blade fuller",recess,"steel recess",.001, "")
    crest((0,-.0099,.180),.25,6,"burnished bronze")
    hilt_rows = [(z, w, d) for z,w,d in [(-.113,.017,.015),(-.101,.018,.015),
                                          (-.052,.019,.016),(.054,.018,.015),
                                          (.076,.020,.017),(.089,.023,.018)]]
    loft("Dark leather grip",[ellipse(*row,16 if lod==0 else 10) for row in hilt_rows],
         "oil-tanned leather")
    wraps = 130 if lod==0 else 65
    path = [(.019*math.cos(8*TAU*i/wraps),.016*math.sin(8*TAU*i/wraps),-.098+.172*i/wraps)
            for i in range(wraps+1)]
    tube("Raised spiral grip seam",path,.00165,"steel recess",sides=6 if lod==0 else 4)
    for z in (-.112,.078):
        loft("Bronze grip collar",[ellipse(z+dz,w,w*.83,16) for dz,w in
                                   [(-.008,.018),(-.005,.022),(.007,.022),(.010,.018)]],
             "burnished bronze")
    loft("Bronze rain guard saddle", [ellipse(z,w,d,16) for z,w,d in
                                      [(.080,.030,.024),(.088,.041,.022),(.111,.040,.018),(.126,.033,.017)]],
         "burnished bronze")
    for side in (-1,1):
        guard = [(x*side,z,w,h) for x,z,w,h in
                 [(0,.106,.028,.017),(.039,.101,.022,.014),(.074,.109,.016,.013),
                  (.100,.132,.011,.012),(.119,.146,.010,.013),(.127,.143,.007,.009)]]
        rows = [[(x,w*math.cos(TAU*i/8),z+h*math.sin(TAU*i/8)) for i in range(8)] for x,z,w,h in guard]
        loft("Upswept bronze quillon",rows,"burnished bronze")
        ellipsoid("Black steel guard cap",(side*.124,0,.143),(.010,.012,.012),"blackened steel","",10)
    loft("Bronze wheel pommel",[ellipse(z,w,d,14) for z,w,d in
                                 [(-.185,.010,.009),(-.178,.022,.016),(-.155,.026,.018),
                                  (-.128,.021,.017),(-.116,.016,.014)]],"burnished bronze")
    for sign in (-1,1):
        ellipsoid("Steel pommel inset",(0,sign*.016,-.155),(.015,.005,.016),"steel recess","",12)
        ellipsoid("Bronze pommel pin",(0,sign*.021,-.155),(.005,.002,.005),"burnished bronze","",8)


def reference_bones():
    rows = []
    for line in RIG_FILE.read_text().splitlines():
        name, parent, *data = line.split("\t")
        v = list(map(float,data))
        matrix = Matrix.LocRotScale(Vector(v[:3]),Quaternion(v[3:7]),Vector(v[7:]))
        parent = int(parent)
        rows.append((name,parent,matrix if parent<0 else rows[parent][2] @ matrix))
    return rows


def rig(rows):
    by_name = {name:i for i,(name,parent,matrix) in enumerate(rows)}
    deform = ["pelvis", "torso", "torso2", "torso3", "l_shoulder", "r_shoulder", "l_bicep", "r_bicep"]
    chosen = set()
    for name in deform:
        index = by_name[name]
        while index >= 0:
            chosen.add(index)
            index = rows[index][1]
    data = bpy.data.armatures.new("Ashwatch body bind rig")
    armature = bpy.data.objects.new("Ashwatch body bind rig", data)
    bpy.context.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    for i in sorted(chosen):
        name,parent,matrix = rows[i]
        bone = data.edit_bones.new(name)
        bone.head = (0,0,0)
        bone.tail = (0,.075,0)
        bone.matrix = matrix
        bone.use_deform = name in deform
        if parent in chosen:
            bone.parent = data.edit_bones[rows[parent][0]]
    bpy.ops.object.mode_set(mode="OBJECT")
    armature.show_in_front = True
    return armature


def bind(obj):
    region = obj["region"]
    for index, vertex in enumerate(obj.data.vertices):
        x,y,z = obj.matrix_world @ vertex.co
        if region in ("left","right"):
            side = "l" if region=="left" else "r"
            arm = min(.86,max(.18,(abs(x)-.164)/.15))
            weights = {side+"_bicep":arm,side+"_shoulder":1-arm}
        elif region == "pelvis":
            weights = {"pelvis": 1.0}
        elif z < 1.20:
            top = min(1,max(0,(z-1.09)/.11))
            weights = {"torso":1-top,"torso2":top}
        else:
            top = min(1,max(0,(z-1.20)/.13))
            weights = {"torso2":1-top,"torso3":top}
        for name, weight in weights.items():
            if weight > 1e-6:
                group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
                group.add([index], weight, "REPLACE")


def join_geometry(objects, name):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    obj.name = obj.data.name = name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris(quad_method="BEAUTY",ngon_method="BEAUTY")
    bpy.ops.uv.smart_project(island_margin=.009)
    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def tile_atlas(directory):
    from surface_maps import surface_maps

    images, palette = surface_maps(directory, ROOT / "materials" / "ashwatch-surface.sbs", SURFACES)
    maps = {}
    for key, path in images.items():
        image = bpy.data.images.load(str(path), check_existing=False)
        if key != "basecolor":
            image.colorspace_settings.name = "Non-Color"
        image.pack()
        maps[key] = image
    material = bpy.data.materials.new("Ashwatch forged finish")
    material.use_nodes = True
    nodes,links = material.node_tree.nodes,material.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    def texture(key, location):
        image = nodes.new("ShaderNodeTexImage")
        image.image = maps[key]
        image.location = location
        return image
    base = texture("basecolor",(-590,240))
    orm = texture("metalrough",(-590,-40))
    nm = texture("normal",(-590,-330))
    separate = nodes.new("ShaderNodeSeparateColor")
    separate.location = (-290,-10)
    normal = nodes.new("ShaderNodeNormalMap")
    normal.location = (-260,-240)
    links.new(base.outputs["Color"],bsdf.inputs["Base Color"])
    links.new(orm.outputs["Color"],separate.inputs["Color"])
    links.new(separate.outputs["Green"],bsdf.inputs["Roughness"])
    links.new(separate.outputs["Blue"],bsdf.inputs["Metallic"])
    links.new(nm.outputs["Color"],normal.inputs["Color"])
    links.new(normal.outputs["Normal"],bsdf.inputs["Normal"])
    return material,palette


def apply_atlas(obj, material, palette):
    uv_data = obj.data.uv_layers.active.data
    isolated = {}
    charts = {}
    for polygon in obj.data.polygons:
        a,b,c = [uv_data[i].uv.copy() for i in polygon.loop_indices]
        if abs((b-a).cross(c-a)) < 2e-10:
            material_index = polygon.material_index
            group = isolated.setdefault(material_index, [])
            charts[polygon.index] = len(group)
            group.append(polygon.index)
    for polygon in obj.data.polygons:
        material_index = polygon.material_index
        row,col = palette[obj.data.materials[material_index].name]
        loops = [uv_data[i] for i in polygon.loop_indices]
        if polygon.index in charts:
            # Reserve independent charts in the material tile's upper strip.
            # An edge-on Smart UV projection cannot define a valid tangent.
            width = math.ceil(math.sqrt(len(isolated[material_index])/.09))
            rows = math.ceil(len(isolated[material_index])/width)
            v,u = divmod(charts[polygon.index],width)
            coords = [(.025+.95*(u+dx)/width,.899+.086*(v+dy)/rows)
                      for dx,dy in ((.1,.1),(.8,.1),(.1,.8))]
        else:
            coords = [(.025+.95*loop.uv.x,.025+.86*loop.uv.y) for loop in loops]
        for loop,(u,v) in zip(loops,coords,strict=True):
            loop.uv = ((col+u)/3,(row+v)/2)
        polygon.material_index = 0
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return len(charts)


def validate(obj, skinned):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    assert all(edge.is_manifold for edge in bm.edges), obj.name
    assert all(face.calc_area() > 1e-11 for face in bm.faces), obj.name
    bm.free()
    obj.data.calc_loop_triangles()
    if skinned:
        for vertex in obj.data.vertices:
            assert 1 <= len(vertex.groups) <= 4
            assert abs(sum(group.weight for group in vertex.groups)-1) < 2e-6
    dims = [round(max(v.co[i] for v in obj.data.vertices)-min(v.co[i] for v in obj.data.vertices),4) for i in range(3)]
    return {"triangles":len(obj.data.loop_triangles),"vertices":len(obj.data.vertices),"bounds_m":dims}


def set_bevel_normals(mesh):
    uv_name = mesh.uv_layers.active.name
    mesh.calc_tangents(uvmap=uv_name)
    faces = [face for face in mesh.polygons
             if any(mesh.loops[i].tangent.length_squared < .25 for i in face.loop_indices)]
    if faces:
        # On a few steep bevels the smoothed corner normal is parallel to
        # the UV tangent. Use the actual face normal on those polygons.
        for face in faces:
            face.use_smooth = False
        mesh.free_tangents()
        mesh.update()
        mesh.calc_tangents(uvmap=uv_name)
        assert all(loop.tangent.length_squared > .25 for loop in mesh.loops)
    mesh.free_tangents()
    return len(faces)


def selected(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.hide_set(False)
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def export_game_bind(path, rows):
    """Keep GLB joint transforms and inverse binds in Workbench's axis convention."""
    payload = path.read_bytes()
    json_bytes, json_tag = struct.unpack_from("<I4s", payload, 12)
    binary_bytes, binary_tag = struct.unpack_from("<I4s", payload, 20+json_bytes)
    assert json_tag == b"JSON" and binary_tag == b"BIN\0"
    data = json.loads(payload[20:20+json_bytes])
    binary = bytearray(payload[28+json_bytes:28+json_bytes+binary_bytes])
    scene_roots = data["scenes"][data["scene"]]["nodes"]
    for node in data["nodes"]:
        for child in list(node.get("children", [])):
            if "skin" in data["nodes"][child]:
                assert {"matrix", "rotation", "scale", "translation"}.isdisjoint(node)
                node["children"].remove(child)
                scene_roots.append(child)
    z_to_y = Matrix.Rotation(-math.pi/2, 4, "X")
    worlds = {name: z_to_y @ world @ z_to_y.transposed() for name,_,world in rows}
    parents = {name: rows[i][0] for name,i,_ in rows if i >= 0}
    for skin in data["skins"]:
        access = data["accessors"][skin["inverseBindMatrices"]]
        view = data["bufferViews"][access["bufferView"]]
        assert access["count"] == len(skin["joints"]) and "byteStride" not in view
        offset = view.get("byteOffset", 0) + access.get("byteOffset", 0)
        for i,joint in enumerate(skin["joints"]):
            node = data["nodes"][joint]
            name = node["name"]
            parent_world = worlds.get(parents.get(name), Matrix.Identity(4))
            local = parent_world.inverted() @ worlds[name]
            translation, rotation, scale = local.decompose()
            node.update(translation=list(translation),
                        rotation=[rotation.x, rotation.y, rotation.z, rotation.w], scale=list(scale))
            struct.pack_into("<16f", binary, offset+i*64, *(v for col in worlds[name].inverted().col for v in col))
    document = json.dumps(data, separators=(",", ":")).encode()
    document += b" " * (-len(document) % 4)
    with path.open("wb") as output:
        output.write(struct.pack("<4sII", b"glTF", 2, 28+len(document)+len(binary)))
        output.write(struct.pack("<I4s", len(document), json_tag))
        output.write(document)
        output.write(struct.pack("<I4s", len(binary), binary_tag))
        output.write(binary)


def export_asset(name, create, rows=None):
    reset()
    directory = ROOT / name
    directory.mkdir(exist_ok=True)
    textures = directory / "textures"
    textures.mkdir(exist_ok=True)
    atlas,palette = tile_atlas(textures)
    armature = rig(rows) if rows else None
    meshes = []
    for lod in (0,1):
        before = set(bpy.context.scene.objects)
        create(lod)
        geometry = [obj for obj in bpy.context.scene.objects if obj not in before and obj.type=="MESH"]
        if armature:
            for obj in geometry:
                bind(obj)
        obj = join_geometry(geometry,f"{name}_LOD{lod}")
        obj["lod"] = lod
        if armature:
            mod = obj.modifiers.new("Body bind", "ARMATURE")
            mod.object = armature
            obj.parent = armature
        isolated_uvs = apply_atlas(obj,atlas,palette)
        flat_bevels = set_bevel_normals(obj.data)
        report[obj.name] = validate(obj,bool(armature))
        report[obj.name]["reprojected_uv_triangles"] = isolated_uvs
        report[obj.name]["sharp_bevel_faces"] = flat_bevels
        meshes.append(obj)

    selected(meshes+([armature] if armature else []))
    glb = directory/f"{name}.glb"
    bpy.ops.export_scene.gltf(filepath=str(glb),export_format="GLB",
                              use_selection=True,export_extras=True,export_tangents=True,
                              export_animations=False)
    if armature:
        export_game_bind(glb, rows)
    for obj in meshes:
        selected([obj]+([armature] if armature else []))
        bpy.ops.export_scene.fbx(filepath=str(directory/f"{obj.name}.fbx"), use_selection=True,
                                 axis_forward="-Y",axis_up="Z",add_leaf_bones=False,bake_anim=False,
                                 path_mode="COPY",embed_textures=True)
    meshes[1].hide_set(True)
    meshes[1].hide_render = True
    selected([meshes[0]]+([armature] if armature else []))
    bpy.ops.wm.save_as_mainfile(filepath=str(directory/f"{name}.blend"))
    print("Verified",name,flush=True)


def preview():
    reset()
    scene=bpy.context.scene
    armor_roots = []
    for name, x, z, angle in (("ashwatch_cuirass",-.23,-.64,-.20),("ashwatch_sword",.425,.23,.12)):
        previous = set(scene.objects)
        bpy.ops.import_scene.gltf(filepath=str(ROOT/name/f"{name}.glb"))
        imported = [obj for obj in scene.objects if obj not in previous]
        for obj in imported:
            if obj.type=="MESH" and "LOD1" in obj.name:
                obj.hide_render=True
                obj.hide_set(True)
            if obj.parent is None:
                obj.location += Vector((x,0,z))
                rotation = obj.matrix_basis.to_euler("XYZ")
                obj.rotation_mode = "XYZ"
                obj.rotation_euler = rotation
                obj.rotation_euler.z += angle
                if name.endswith("sword"):
                    obj.rotation_euler.y = -.12
                else:
                    armor_roots.append(obj)
    scene.world=bpy.data.worlds.new("Neutral charcoal")
    scene.world.color=(.18,.18,.18)

    def aim(obj, point):
        obj.rotation_euler=(Vector(point)-obj.location).to_track_quat("-Z","Y").to_euler()

    for name,pos,power,size,color in [
        ("Warm key",(-2,-3,3),460,2.1,(1,.89,.73)),
        ("Cool fill",(2,-2,1.3),210,1.6,(.71,.83,1)),
        ("Rim",(.15,1.9,2.2),600,1.8,(.99,.73,.52)),
    ]:
        data=bpy.data.lights.new(name,"AREA")
        data.energy=power
        data.shape="DISK"
        data.size=size
        data.color=color
        obj=bpy.data.objects.new(name,data)
        scene.collection.objects.link(obj)
        obj.location=pos
        aim(obj,(0,0,.58))
    cam=bpy.data.cameras.new("Armory preview")
    cam.type="ORTHO"
    cam.ortho_scale=1.59
    obj=bpy.data.objects.new("Armory preview",cam)
    scene.collection.objects.link(obj)
    obj.location=(.15,-4,1.53)
    aim(obj,(.016,0,.625))
    scene.camera=obj
    scene.render.film_transparent=True
    scene.render.engine="CYCLES"
    scene.cycles.samples=48
    scene.cycles.use_denoising=True
    scene.render.resolution_x=1680
    scene.render.resolution_y=1500
    scene.render.filepath=str(ROOT/"preview.png")
    bpy.ops.render.render(write_still=True)
    for obj in armor_roots:
        obj.rotation_euler.z += math.pi + .38
    scene.render.filepath=str(ROOT/"preview-back.png")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__" and "--preview-only" not in sys.argv:
    from hero_shapes import cuirass, sword_detail

    def hero_sword(lod):
        sword(lod)
        sword_detail(lod)

    export_asset("ashwatch_cuirass", lambda lod: cuirass(lod, ROOT), reference_bones())
    export_asset("ashwatch_sword", hero_sword)
    (ROOT/"build-logs"/"geometry.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__ == "__main__":
    preview()
