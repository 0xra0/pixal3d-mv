"""Original late-medieval alchemy props. Dimensions are in metres."""
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
TAU = math.tau


def rgb(code):
    channels = [int(code[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in channels) + (1,)


def material(name, palette, scale, stretch, metal, rough, relief):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = rgb(palette[len(palette) // 2])
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes.get("Principled BSDF")
    geometry = nodes.new("ShaderNodeNewGeometry")
    stretch_map = nodes.new("ShaderNodeVectorMath")
    stretch_map.operation = "MULTIPLY"
    stretch_map.inputs[1].default_value = stretch
    links.new(geometry.outputs["Position"], stretch_map.inputs[0])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = .72
    links.new(stretch_map.outputs[0], noise.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    for i, (t, c) in enumerate(zip((.23, .52, .73), palette)):
        point = ramp.color_ramp.elements[i] if i < 2 else ramp.color_ramp.elements.new(t)
        point.position, point.color = t, rgb(c)
    links.new(noise.outputs["Fac"], ramp.inputs[0])
    links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
    shader.inputs["Metallic"].default_value = metal
    roughness = nodes.new("ShaderNodeMapRange")
    roughness.inputs["To Min"].default_value = rough[0]
    roughness.inputs["To Max"].default_value = rough[1]
    links.new(noise.outputs["Fac"], roughness.inputs["Value"])
    links.new(roughness.outputs["Result"], shader.inputs["Roughness"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = relief
    bump.inputs["Strength"].default_value = .36
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return mat


def materials():
    return {
        "oak": material("Quarter-sawn smoked oak", ("381D11", "80522F", "B88751"), 14, (.27, 6, 15), 0, (.45, .8), .0017),
        "darkwood": material("Darkened end grain", ("29170E", "69462D", "905A33"), 28, (6, .2, 8), 0, (.50, .86), .0011),
        "iron": material("Hammered black iron", ("171B21", "343B40", "737B7C"), 85, (1, 1, 1), .77, (.33, .76), .00042),
        "brass": material("Aged brass edges", ("513820", "957042", "D9B97C"), 70, (1, 1, 1), .72, (.28, .59), .00035),
        "copper": material("Hand-hammered copper with patina", ("286255", "A66349", "DC9A57"), 35, (1, 1.2, .8), .66, (.30, .67), .0008),
        "verdigris": material("Verdigris seam deposits", ("153B35", "487D67", "91A081"), 84, (1, 1, 1), .25, (.40, .81), .00035),
        "glaze": material("Mottled sea-green glaze", ("12332E", "397366", "86A894"), 28, (1, 1, .65), .06, (.18, .38), .0004),
        "clay": material("Burnished red stoneware", ("46251C", "8B5138", "BD8A5C"), 105, (1, 1, 1), 0, (.48, .86), .00062),
        "cork": material("Cork and sealant", ("4B3220", "936A46", "BC945C"), 110, (1, 1, 1), 0, (.64, .94), .00035),
        "cord": material("Waxed hemp", ("584331", "A68A5C", "D1B887"), 112, (1, 1, 2), 0, (.63, .91), .00036),
        "wax": material("Dark red wax", ("38181B", "782923", "AE5947"), 70, (1, 1, 1), .02, (.37, .66), .00026),
    }


def active(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def bevel(obj, width, segments=1):
    if width:
        active(obj)
        mod = obj.modifiers.new("Softened edges", "BEVEL")
        mod.width, mod.segments = width, segments
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return obj


def box(name, loc, size, mat, edge=.005, rotation=0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    obj = bpy.context.object
    obj.name = name
    obj.scale = size
    obj.rotation_euler.y = rotation
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    return bevel(obj, edge, 2 if edge > .006 else 1)


def mesh(name, verts, faces, mats, slots=None, smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    for mat in mats:
        data.materials.append(mat)
    for index, poly in enumerate(data.polygons):
        poly.use_smooth = smooth and len(poly.vertices) == 4
        if slots:
            poly.material_index = slots[index]
    return obj


def lathe(name, center, profile, mats, sides=24, bands=None):
    cx, cy, cz = center
    verts = [(cx + r * math.cos(TAU * i / sides), cy + r * math.sin(TAU * i / sides), cz + z)
             for z, r in profile for i in range(sides)]
    faces, indices = [], []
    for j in range(len(profile) - 1):
        for i in range(sides):
            k = (i + 1) % sides
            faces.append((j*sides+i, j*sides+k, (j+1)*sides+k, (j+1)*sides+i))
            indices.append(bands[j] if bands else 0)
    faces.append(tuple(range(sides - 1, -1, -1)))
    faces.append(tuple(range(len(verts)-sides, len(verts))))
    indices.extend([0, 0])
    return mesh(name, verts, faces, mats, indices, smooth=True)


def tube(name, points, radius, mat, sides=8, closed=False):
    points = [Vector(p) for p in points]
    count = len(points)
    verts = []
    for i, p in enumerate(points):
        prev = points[(i - 1) % count] if closed or i else p
        nxt = points[(i + 1) % count] if closed or i < count - 1 else p
        tangent = (nxt - prev).normalized()
        up = Vector((0, 0, 1))
        if abs(tangent.dot(up)) > .95:
            up = Vector((1, 0, 0))
        normal = tangent.cross(up).normalized()
        binormal = tangent.cross(normal)
        verts.extend(tuple(p + radius * (normal*math.cos(TAU*j/sides) + binormal*math.sin(TAU*j/sides)))
                     for j in range(sides))
    faces = []
    for i in range(count if closed else count-1):
        nxt = (i + 1) % count
        for j in range(sides):
            k = (j + 1) % sides
            faces.append((i*sides+j, i*sides+k, nxt*sides+k, nxt*sides+j))
    if not closed:
        faces += [tuple(range(sides-1, -1, -1)), tuple(range(len(verts)-sides, len(verts)))]
    return mesh(name, verts, faces, [mat], smooth=True)


def bend(points, segments=5):
    points = list(map(Vector, points))
    result = []
    for i, (b, c) in enumerate(zip(points, points[1:])):
        a, d = points[max(0, i-1)], points[min(len(points)-1, i+2)]
        for j in range(segments):
            t = j / segments
            result.append(.5 * ((2*b) + (-a+c)*t + (2*a-5*b+4*c-d)*t*t + (-a+3*b-3*c+d)*t*t*t))
    return [*result, points[-1]]


def rivet(name, pos, radius, mat):
    obj = lathe(name, (0, 0, 0), [(0, radius), (.002, radius), (.0042, radius * .62)], [mat], 8)
    obj.rotation_euler.x = math.pi / 2
    obj.location = pos
    return obj


def arch_band(name, x1, x2, a1, a2, rise, mat, steps=8, thickness=.013):
    verts = []
    for i in range(steps+1):
        a = a1 + (a2-a1)*i/steps
        for xx, depth in [(x1, 0), (x2, 0), (x2, thickness), (x1, thickness)]:
            verts.append((xx, (.204+rise+depth)*math.cos(a), .326+(.127+rise+depth)*math.sin(a)))
    faces = [tuple(range(3,-1,-1))]
    for i in range(steps):
        for j in range(4):
            k = (j+1)%4
            faces.append((4*i+j,4*i+k,4*i+4+k,4*i+4+j))
    faces.append(tuple(range(4*steps,4*steps+4)))
    obj = mesh(name, verts, faces, [mat])
    active(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def lid_end(x, mat):
    # The lid shell needs a solid end board under each curved lip.
    arc = [(x, .197 * math.cos(math.pi*i/18), .318 + .125 * math.sin(math.pi*i/18))
           for i in range(19)]
    face = list(range(len(arc)))
    if x < 0:
        face.reverse()
    obj = mesh("Oak barrel lid end", arc, [face], [mat])
    active(obj)
    solid = obj.modifiers.new("End board thickness", "SOLIDIFY")
    solid.thickness = .025
    bpy.ops.object.modifier_apply(modifier=solid.name)
    return bevel(obj, .003)


def chest(m):
    for x in (-.286, .286):
        box("Oak runner", (x, 0, .022), (.116, .421, .044), m["darkwood"], .009)
    for i in range(4):
        z = .079 + i*.067
        for y in (-.186, .186):
            box("Long oak plank", (0, y, z), (.736, .042, .064), m["oak"], .004)
        for x in (-.351, .351):
            box("End oak plank", (x, 0, z), (.038, .33, .064), m["darkwood"], .004)
    box("Closed chest core", (0, 0, .173), (.689, .335, .286), m["darkwood"], .01)
    arch_band("Barrel lid core", -.369, .369, 0, math.pi, -.012, m["darkwood"], 24, .015)
    for x in (-.366, .366):
        lid_end(x, m["darkwood"])
    for i in range(9):
        a = i * math.pi / 9
        arch_band("Formed oak lid slat", -.375, .375, a+.012, a+math.pi/9-.012, 0, m["oak"], 3)
    for x in (-.288, .288):
        arch_band("Sweeping iron lid strap", x-.031, x+.031, 0, math.pi, .0136, m["iron"], 28, .008)
        for front in (-1, 1):
            box("Vertical iron band", (x, .211*front, .179), (.063, .019, .273), m["iron"], .004)
        for z in (.068,.142,.218,.295):
            rivet("Stud on front strap", (x,-.222,z), .012, m["brass"])
    for z in (.055,.306):
        box("Iron front rim", (0,-.217,z), (.74,.014,.026), m["iron"], .004)
    box("Latch plate", (0,-.228,.277), (.122,.014,.105), m["iron"], .008)
    box("Latch tongue", (0,-.247,.321), (.045,.025,.103), m["brass"], .005)
    for x in (-.043,.043):
        rivet("Latch rivet", (x,-.238,.282), .011, m["brass"])
    box("Keyhole boss", (0,-.255,.237), (.050,.010,.035), m["brass"], .006)
    rivet("Recessed keyhole", (0,-.262,.238), .009, m["iron"])
    for x in (-.377,.377):
        loop = [(x*1.06,.071*math.cos(TAU*i/22),.217+.036*math.sin(TAU*i/22)) for i in range(22)]
        tube("Forged carry ring", loop, .009, m["iron"], 8, True)
        box("Side ring escutcheon", (x,0,.253), (.010,.093,.039), m["brass"], .004)


def alembic(m):
    main = (-.115, .015, 0)
    for i in range(3):
        a = TAU*i/3 + .25
        x, y = math.cos(a), math.sin(a)
        tube("Forged tripod leg",
             bend([(main[0]+x*.19,main[1]+y*.19,.013),
                   (main[0]+x*.144,main[1]+y*.144,.063),
                   (main[0]+x*.124,main[1]+y*.124,.145)], 3), .013, m["iron"], 8)
    lathe("Tripod collar", main, [(.112,.129),(.116,.143),(.146,.143),(.154,.129)], [m["iron"]], 32)
    lathe("Copper boiling vessel", main,
          [(.138,.085),(.151,.116),(.178,.150),(.222,.164),(.268,.160),(.311,.143),(.352,.104),
           (.381,.076),(.411,.073),(.426,.085),(.441,.085)], [m["copper"]], 36)
    lathe("Vessel solder band", main, [(.239,.162),(.243,.167),(.251,.166),(.256,.162)], [m["verdigris"]], 36)
    lathe("Reinforced shoulder", main, [(.405,.079),(.409,.088),(.419,.089),(.424,.082)], [m["brass"]], 28)
    lathe("Still head", main,
          [(.431,.079),(.435,.091),(.457,.092),(.475,.081),(.497,.060),(.529,.038),(.548,.030),(.565,.029)],
          [m["copper"]], 32)
    lathe("Still head union", main, [(.547,.032),(.551,.040),(.566,.04),(.57,.033)], [m["brass"]], 20)
    pot = (.225, -.014, 0)
    lathe("Stoneware receiver", pot,
          [(0,.077),(.014,.093),(.048,.109),(.116,.110),(.173,.094),(.206,.068),
           (.227,.052),(.251,.053),(.258,.063),(.272,.064),(.276,.056)],
          [m["glaze"],m["clay"]], 28, [1,1,0,0,0,0,0,0,0,0])
    lathe("Receiver lid", pot, [(.269,.054),(.273,.062),(.288,.060),(.299,.046),(.314,.039)],
          [m["brass"]], 22)
    points = [(main[0],main[1],.558), (-.115,.015,.598), (-.061,.015,.622),
              (.022,.015,.598),(.087,.009,.532),(.155,-.003,.471),(.211,-.014,.424),
              (.225,-.014,.364),(.225,-.014,.304)]
    tube("Swan-neck copper conduit", bend(points), .016, m["copper"], 12)
    lathe("Receiver pipe union", pot, [(.308,.025),(.314,.032),(.334,.031),(.338,.024)], [m["verdigris"]], 16)
    for x in (-.242,.013):
        loop = [(x,.015+.045*math.cos(TAU*i/24),.28+.03*math.sin(TAU*i/24)) for i in range(24)]
        tube("Vessel grip ring", loop, .007, m["brass"], 8, True)


def jar(m):
    lathe("Thrown stoneware body", (0,0,0), [(0,.096),(.013,.109),(.032,.115),(.075,.123),(.132,.122),
          (.183,.116),(.229,.092),(.251,.070),(.281,.061),(.317,.061),(.326,.072),
          (.343,.072),(.351,.061)], [m["glaze"],m["clay"]], 36, [1,1,1,0,0,0,0,0,0,0,0,0])
    lathe("Carved cork", (0,0,0), [(.327,.054),(.348,.056),(.354,.066),(.373,.065),(.380,.053)],
          [m["cork"]], 24)
    for z, r, s in [(.068,.122,.003),(.083,.123,.0022),(.2,.11,.0024)]:
        lathe("Incised ceramic ring", (0,0,0), [(z-s,r-s),(z,r),(z+s,r-s)], [m["clay"]], 36)
    for phase in (0, math.pi):
        points = [(.0655*math.cos(t),.0655*math.sin(t),.29+.0035*math.sin(13*t+phase))
                  for t in (TAU*i/65 for i in range(65))]
        tube("Twisted hemp neck tie", points, .004, m["cord"], 6, True)
    tube("Loose hanging tie", bend([(.028,-.058,.29),(.049,-.073,.266),(.053,-.092,.24),
                                    (.043,-.112,.218),(.026,-.123,.204)]), .004, m["cord"], 7)
    seal = lathe("Wax maker's seal", (0,0,0), [(0,.030),(.003,.034),(.009,.032),(.014,.027)], [m["wax"]], 18)
    seal.rotation_euler.x = math.pi / 2
    seal.location = (.026,-.119,.199)
    for dx, z, angle in [(-.010,.196,.52),(.009,.194,-.52),(0,.21,0)]:
        box("Original sprig seal mark", (.026+dx,-.135,z), (.003,.003,.017), m["clay"], .001, angle)
    for x in (-.039,0,.039):
        height = .128 + (.015 if not x else 0)
        box("Glazed diamond stamp", (x,-.118+abs(x)*.18,height), (.021,.010,.021), m["clay"], .003, math.pi/4)


def save_asset(name, build):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    random.seed(501)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1
    build(materials())
    for obj in scene.objects:
        if obj.type == "MESH":
            obj.data.validate()
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / f"{name}.blend"), compress=True)


for name, build in (("field_chest", chest), ("copper_alembic", alembic), ("remedy_jar", jar)):
    selected = sys.argv[sys.argv.index("--") + 2:]
    if not selected or name in selected:
        save_asset(name, build)
