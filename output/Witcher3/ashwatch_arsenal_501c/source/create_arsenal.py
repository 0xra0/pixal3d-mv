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
TAU = math.tau
SURFACES = {
    "blackened steel": ((.22, .28, .30), .48, .82),
    "oil-tanned leather": ((.19, .093, .055), .73, .00),
    "burnished bronze": ((.66, .43, .235), .42, .79),
    "woven indigo": ((.105, .19, .23), .88, .00),
    "ground steel": ((.53, .60, .64), .30, .94),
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


def trim_box(name, location, dimensions, surface, region="", bevel=.002):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        mod = obj.modifiers.new("Edge bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
        bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.data.materials.append(materials[surface])
    obj["region"] = region
    return obj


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


def cuirass(lod):
    sections = 40 if lod == 0 else 24
    rows = [(1.025,.174,.114,0), (1.107,.157,.111,0), (1.175,.163,.119,0),
            (1.264,.184,.140,0), (1.381,.208,.151,.028), (1.463,.205,.133,.091),
            (1.525,.096,.086,.012), (1.542,.083,.080,0)]
    outside = [ellipse(z,w,d,sections,center_y=.006,side_drop=drop) for z,w,d,drop in rows]
    inside = [ellipse(z,w,d,sections,.009,center_y=.006,side_drop=drop) for z,w,d,drop in reversed(rows)]
    loft("Quilted indigo arming vest", outside+inside, "woven indigo", False, "torso")
    collar = [(1.513,.096,.090), (1.524,.095,.089), (1.559,.092,.084), (1.561,.089,.082)]
    outside = [ellipse(*row,sections,center_y=.006) for row in collar]
    inside = [ellipse(*row,sections,inset=.008,center_y=.006) for row in reversed(collar)]
    loft("Bound leather collar", outside+inside, "oil-tanned leather", False, "torso")

    plate_cols = 19 if lod == 0 else 11
    angles = [-1.10 + 2.20*k/(plate_cols-1) for k in range(plate_cols)]
    chest_rows = [
        (1.268,.178,.149,0), (1.292,.194,.166,0),
        (1.362,.213,.172,0), (1.427,.221,.163,.021),
        (1.482,.204,.143,.037), (1.504,.185,.128,.041),
    ]
    for rear in (False,True):
        def plate_row(z, width, depth, drop):
            return [(width*math.sin(a), .006-depth*math.cos(a), z-drop*abs(math.sin(a))**2)
                    for a in angles]
        def reflect(row):
            return [(x,-y+.012,z) for x,y,z in reversed(row)] if rear else row
        grid = [reflect(plate_row(*row)) for row in chest_rows]
        solid_shell("Rounded breastplate" if not rear else "Backplate", grid, "blackened steel", .007, "torso")
        for row in (grid[0], grid[-1]):
            raised = [(x,y+(.003 if rear else -.003),z) for x,y,z in row]
            tube("Raised bronze edge", raised, .0034, "burnished bronze", "torso")
        for j in range(3):
            z = 1.130+j*.043
            band = [reflect(plate_row(z+.008,.168+j*.006,.126+j*.007,0)),
                    reflect(plate_row(z+.046,.179+j*.006,.134+j*.007,0))]
            solid_shell("Overlapping waist lame", band, "blackened steel", .006, "torso")
            tube("Rolled steel waist edge",band[0],.0027,"steel recess","torso")
        for side in (-1,1):
            for i in range(3 if lod==0 else 2):
                ellipsoid("Hammered bronze rivet", (side*(.157+.008*i),.006+(-1 if not rear else 1)*(.092-.005*i),1.325+.055*i),
                          (.009,.007,.009),"burnished bronze","torso",8)
    crest((0,-.167,1.375), .82, 6, "burnished bronze", "torso")

    belt_rows = [(1.066,.183,.123), (1.074,.186,.126), (1.108,.183,.126), (1.116,.180,.123)]
    loft("Stitched harness belt", [ellipse(*r,sections,center_y=.006) for r in belt_rows]
         + [ellipse(*r,sections,.008,center_y=.006) for r in reversed(belt_rows)],
         "oil-tanned leather", False, "torso")
    for dx in (-.028,.028):
        trim_box("Buckle side", (dx,-.125,1.089),(.006,.010,.044),"burnished bronze","torso")
    for dz in (-.019,.019):
        trim_box("Buckle crossbar", (0,-.125,1.089+dz),(.061,.010,.007),"burnished bronze","torso")
    trim_box("Buckle tongue", (-.004,-.134,1.089),(.047,.004,.003),"burnished bronze","torso",.001)

    for side in (-1,1):
        region = "left" if side < 0 else "right"
        for offset in (-1,1):
            path = [(side*x, offset*y+.006,z) for x,y,z in
                    [(.097,.114,1.440),(.131,.099,1.492),(.178,.063,1.533),(.204,0,1.544)]]
            tube("Broad shoulder harness",path,.014,"oil-tanned leather","torso",sides=8)
        rows = 5 if lod==0 else 4
        cols = 13 if lod==0 else 9
        for plate in range(3):
            grid = []
            for row in range(rows):
                u = row/(rows-1)
                x = .166 + .035*plate + .077*u
                z = 1.570 - .027*plate - .048*u**1.55
                dep = (.093-.010*plate)*(.73+.27*math.sin(math.pi*u))
                grid.append([(side*x, .006+dep*v,z-.031*v*v)
                             for v in [(-1+2*i/(cols-1))*side for i in range(cols)]])
            solid_shell("Articulated shoulder lame",grid,"blackened steel",.006,region)
            tube("Shoulder bronze bead",grid[-1],.0028,"burnished bronze",region)
            for s in (-1,1):
                x,y,z = grid[-2][2 if s<0 else -3]
                ellipsoid("Shoulder brass fastening",(x,y,z+.002),(.007,.007,.005),
                          "burnished bronze",region,8)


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
    deform = ["torso", "torso2", "torso3", "l_shoulder", "r_shoulder", "l_bicep", "r_bicep"]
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
    maps = {}
    size = 1024
    palette = {name:divmod(i,3) for i,name in enumerate(SURFACES)}
    rng = np.random.default_rng(81742)
    xx,yy = np.meshgrid(np.arange(size), np.arange(size))
    grain = rng.normal(size=(size,size)).astype(np.float32)
    mottled = sum(np.sin(xx*f + yy*g) for f,g in ((.045,.052),(.020,-.034),(.012,.018))) / 3
    outputs = {key:np.ones((size,size,4),dtype=np.float32)
               for key in ("basecolor","metalrough","normal")}
    for name,(color, rough,metal) in SURFACES.items():
        row,col = palette[name]
        x0,x1,y0,y1 = col*size//3,(col+1)*size//3,row*size//2,(row+1)*size//2
        sl = np.s_[y0:y1,x0:x1]
        surface = .93 + .14*mottled[sl] + .031*grain[sl]
        if name == "woven indigo":
            surface += .044*(np.sin(xx[sl]*1.8)+np.sin(yy[sl]*1.6))
        elif "steel" in name or "bronze" in name:
            surface += .027*np.sin(xx[sl]*1.27+yy[sl]*.09)
        outputs["basecolor"][sl][:,:,:3] = np.clip(surface[:,:,None]*np.array(color)[None,None,:],0,1)
        outputs["metalrough"][sl][:,:,0] = 1
        outputs["metalrough"][sl][:,:,1] = np.clip(rough+.030*mottled[sl]+.013*grain[sl],0,1)
        outputs["metalrough"][sl][:,:,2] = metal
        outputs["normal"][sl][:,:,0] = .5 + .008*grain[sl]
        outputs["normal"][sl][:,:,1] = .5 + .012*np.roll(grain[sl],1,axis=0)
    for key,pixels in outputs.items():
        path = directory / f"ashwatch_{key}.png"
        image = bpy.data.images.new(key,width=size,height=size,alpha=False)
        if key != "basecolor":
            image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(pixels.ravel())
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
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
    for polygon in obj.data.polygons:
        row,col = palette[obj.data.materials[polygon.material_index].name]
        for i in polygon.loop_indices:
            uv = obj.data.uv_layers.active.data[i].uv
            uv.x = (col + .025 + uv.x*.95)/3
            uv.y = (row + .025 + uv.y*.95)/2
        polygon.material_index = 0
    obj.data.materials.clear()
    obj.data.materials.append(material)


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
        apply_atlas(obj,atlas,palette)
        report[obj.name] = validate(obj,bool(armature))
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
    for name, x, z, angle in (("ashwatch_cuirass",-.18,-.69,-.17),("ashwatch_sword",.385,.23,.12)):
        previous = set(scene.objects)
        bpy.ops.import_scene.gltf(filepath=str(ROOT/name/f"{name}.glb"))
        imported = [obj for obj in scene.objects if obj not in previous]
        for obj in imported:
            if obj.type=="MESH" and "LOD1" in obj.name:
                obj.hide_render=True
                obj.hide_set(True)
            if obj.parent is None:
                obj.location += Vector((x,0,z))
                obj.rotation_euler.z += angle
                if name.endswith("sword"):
                    obj.rotation_euler.y = -.12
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
    cam.ortho_scale=1.53
    obj=bpy.data.objects.new("Armory preview",cam)
    scene.collection.objects.link(obj)
    obj.location=(.15,-4,1.53)
    aim(obj,(.016,0,.625))
    scene.camera=obj
    scene.render.film_transparent=True
    scene.render.engine="CYCLES"
    scene.cycles.samples=24
    scene.cycles.use_denoising=True
    scene.render.resolution_x=1440
    scene.render.resolution_y=1320
    scene.render.filepath=str(ROOT/"preview.png")
    bpy.ops.render.render(write_still=True)


export_asset("ashwatch_cuirass",cuirass,reference_bones())
export_asset("ashwatch_sword",sword)
(ROOT/"build-logs"/"geometry.json").write_text(json.dumps(report,indent=2)+"\n")
preview()
