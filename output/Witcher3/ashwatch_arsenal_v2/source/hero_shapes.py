"""Silhouette and projection-friendly panel geometry for Ashwatch Arsenal II."""

import math

import bpy

# The create_arsenal.py Blender entry point supplies the common mesh builders.
from create_arsenal import ellipse, ellipsoid, loft, solid_shell, tube


def panel(name, ribs, radius=.0025, region="torso", finish="blackened steel"):
    """Raised rolled edging follows a closed panel's face boundaries."""
    solid_shell(name, ribs, finish, .0045, region)
    border = ribs[0] + [row[-1] for row in ribs[1:]] + ribs[-1][-2::-1] + [
        row[0] for row in reversed(ribs[:-1])]
    tube(name + " rolled border", border, radius, "ground steel", region, sides=5)


CHEST_PROFILE = [
    (1.247,.183,.155,.019), (1.282,.196,.167,.024), (1.352,.219,.177,.032),
    (1.420,.228,.172,.038), (1.475,.213,.155,.044), (1.509,.181,.128,.027),
    (1.522,.147,.109,.004),
]


def chest_front(x, z, lift=0.0):
    for lower,upper in zip(CHEST_PROFILE,CHEST_PROFILE[1:]):
        if lower[0] <= z <= upper[0]:
            t=(z-lower[0])/(upper[0]-lower[0])
            breadth=lower[1]+(upper[1]-lower[1])*t
            depth=lower[2]+(upper[2]-lower[2])*t
            angle=math.asin(x/breadth)
            ridge=max(0,1-abs(angle)/1.10)**3
            return (x,.002-depth*math.cos(angle)-.012*ridge-lift,z)
    raise ValueError(f"Chest detail outside the breastplate height: {z}")


def breastplate(lod):
    n = 25 if lod == 0 else 15

    def surface(row, angle, rear):
        z,width,depth,drop = row
        center = max(0,1-abs(angle)/1.10)
        y = .002 + (-1 if not rear else 1) * (depth*math.cos(angle) + .012*center**3)
        z = z-drop*math.sin(angle)**2
        z += (.024 if rear else -.027)*center**2 * (max(0,1-abs(z-1.28)*7))
        return (width*math.sin(angle),y,z)

    for rear in (False, True):
        sign = 1 if rear else -1
        angles = [(-1.21+2.42*j/(n-1))*(-1 if rear else 1) for j in range(n)]
        rows = [[surface(row, angle, rear) for angle in angles] for row in CHEST_PROFILE]
        panel("Sculpted dorsal plate" if rear else "Ridged chest plate",rows,radius=.003)
        brow = [(x,y+sign*.006,z-.014) for x,y,z in rows[-1]]
        tube("Antique bronze chest inlay",brow,.0042,"burnished bronze","torso")
        for side in (-1,1):
            for offset in (.02,.057):
                seam = [surface(row,side*(1.13-offset),rear) for row in CHEST_PROFILE]
                tube("Double wire chest inlay",[(x,y+sign*.004,z) for x,y,z in seam],
                     .0017 if offset>.03 else .0021,"burnished bronze","torso",sides=5)
            for row in CHEST_PROFILE[1:-1]:
                x,y,z = surface(row,side*.97,rear)
                ellipsoid("Bronze liner rivet",(x,y+sign*.006,z),(.006,.005,.006),
                          "burnished bronze","torso",segments=8)
        if rear:
            tube("Dorsal spine reinforcement",[(x,y+.006,z) for x,y,z in [r[n//2] for r in rows]],
                 .0075,"steel recess","torso",sides=8)
        for i in range(4):
            low = 1.084+i*.042
            halfwidth = .164+i*.010
            depth = .129+i*.009
            bottom = (low,halfwidth,depth,.006)
            top = (low+.054,halfwidth+.008,depth+.007,.007)
            band = [[surface(profile,angle,rear) for angle in angles] for profile in (bottom,top)]
            for row in band:
                for j,(x,y,z) in enumerate(row):
                    row[j] = (x,y,z-.021*(1-abs(angles[j])/1.21)**3)
            panel("Articulated pointed waist lame",band,radius=.0022)
            x,y,z = band[1][n//2]
            ellipsoid("Waist pivot rivet",(x,y+sign*.003,z-.015),(.006,.004,.006),
                      "burnished bronze","torso",segments=8)

    # Raised interrupted linework follows the steel substrate, like the
    # engraved flanks and contrasting keel in the Ideogram concept.
    stem = [( .171,1.416),(.150,1.450),(.128,1.477),(.108,1.484),(.089,1.482)]
    for side in (-1,1):
        tube("Ash vine engraving",[chest_front(side*x,z,.003) for x,z in stem],
             .0017,"burnished bronze","torso",sides=6)
        for x,z in stem[1:4]:
            points=[(x,z),(x-.018,z-.008),(x-.028,z-.025),(x-.012,z-.019),(x,z)]
            tube("Stamped ash-leaf outline",[chest_front(side*a,b,.004) for a,b in points],
                 .00125,"burnished bronze","torso",sides=5)
        for z in (1.303,1.342):
            buckle=[(side*.186,-.093,z-.008),(side*.206,-.064,z-.008),
                    (side*.206,-.064,z+.009),(side*.186,-.093,z+.009),
                    (side*.186,-.093,z-.008)]
            tube("Bronze flank-clasp loop",buckle,.0039,"burnished bronze","torso",sides=6)


def vest(lod):
    n = 44 if lod==0 else 28
    rows = [
        (1.003,.178,.113,0), (1.084,.163,.119,0), (1.185,.154,.125,0),
        (1.272,.185,.141,0), (1.396,.211,.154,.023), (1.479,.202,.133,.082),
        (1.527,.095,.078,.016), (1.548,.079,.075,0),
    ]
    outside = [ellipse(z,w,d,n,center_y=.002,side_drop=drop) for z,w,d,drop in rows]
    inside = [ellipse(z,w,d,n,.011,center_y=.002,side_drop=drop) for z,w,d,drop in reversed(rows)]
    loft("Heavy oxblood arming jack",outside+inside,"woven indigo",False,"torso")
    # The exposed flank quilting follows the exterior ellipse on both sides.
    for side in (-1,1):
        for row,(z,w,d,_) in enumerate(rows[1:5]):
            for col in range(5 if lod==0 else 3):
                angle=1.11+(math.pi-2.22)*col/(4 if lod==0 else 2)
                x=side*(w*math.sin(angle)+.002)
                y=.002-d*math.cos(angle)
                ellipsoid("Stitched quilted lining roll",(x,y,z),(.015,.020,.035),
                          "oil-tanned leather","torso",segments=8)
    collar_rows=[(1.504,.125,.110),(1.529,.105,.092),(1.546,.094,.089),(1.569,.091,.087)]
    def collar_ring(row, inset):
        ring=ellipse(*row,n,inset,center_y=.002)
        return [(x,y,z-.024*max(0,math.cos(i*math.tau/n))**14) for i,(x,y,z) in enumerate(ring)]
    source=[collar_ring(row,0) for row in collar_rows]
    inside=[collar_ring(row,.010) for row in reversed(collar_rows)]
    loft("Turned gorget",source+inside,"blackened steel",False,"torso")
    circle=source[-1]+[source[-1][0]]
    tube("Bronze gorget cord",circle,.003,"burnished bronze","torso",sides=6)


def pauldrons(lod):
    for side in (-1,1):
        region="left" if side<0 else "right"
        cols=17 if lod==0 else 11
        plates=4 if side<0 else 3
        for index in range(plates):
            grid=[]
            for row in range(6 if lod==0 else 4):
                t=row/(5 if lod==0 else 3)
                x=.149+.039*index+(.094 if index==0 else .081)*t
                z=1.609-.033*index-.047*t**1.55
                span=(.122-.011*index)*(.62+.38*math.sin(math.pi*t))
                grid.append([(side*(x-.049*v*v),.001+span*v,z-.040*v*v+.012*v)
                             for v in [(-1+2*i/(cols-1))*side for i in range(cols)]])
            panel("Forged fan pauldron",grid,.0028,region)
            inset=[(x,y,z+.004) for x,y,z in grid[-1]]
            tube("Bronze pauldron wire",inset,.0033,"burnished bronze",region)
            for j in range(2,cols-2,3):
                x,y,z=grid[-2][j]
                ellipsoid("Shoulder articulation rivet",(x,y,z+.004),(.005,.005,.0045),
                          "burnished bronze",region,segments=8)
        # Flattened straps join the upper plate to the chest and rear harness.
        for rear in (-1,1):
            strap=[]
            for x,y,z in [(.104,.110,1.465),(.138,.109,1.506),(.178,.072,1.543),(.206,.035,1.570)]:
                strap.append([(side*x-.013,rear*y,z),(side*x+.013,rear*y,z)])
            solid_shell("Shoulder suspension harness",strap,"oil-tanned leather",.005,"torso")
            for k in range(2):
                x,y,z=strap[k][0]
                ellipsoid("Fastened strap stud",(x+.013,y+rear*.006,z),(.007,.004,.007),
                          "burnished bronze","torso",segments=8)


def tassets(lod):
    for side in (-1,1):
        # Leather war-skirt panels back the separate hip plates and anchor
        # their hinges to the carrier belt. The center remains split.
        backing = []
        for row in range(5):
            u = row / 4
            z = .923 + .199*u
            width = .085 + .010*u
            backing.append([(side*(.125 + .028*(1-u)) + width*v,
                             -.134 + side*.033*v + .015*v*v,
                             z + .018*v*v)
                            for v in (-1,-.67,-.33,0,.33,.67,1)])
        solid_shell("Split oilcloth fauld backing",backing,"oil-tanned leather",.007,"pelvis")
        for x in (.072,.168):
            tube("Tasset hinge pin",[(side*x,-.149,1.105),(side*x,-.158,1.065),
                                    (side*x,-.150,1.046)],.006,"burnished bronze","pelvis",sides=7)
        for index in range(3):
            height=1.074-index*.049
            width=.091-index*.01
            center=side*(.120+index*.011)
            grid=[]
            for r in range(3):
                p=r/2
                row=[]
                for c in range(9 if lod==0 else 7):
                    t=-1+2*c/(8 if lod==0 else 6)
                    x=center+(width+.005*p)*t
                    y=-.151+side*.041*t+.022*t*t
                    z=height+(p-.5)*.074+.015*abs(t)-(.020 if index==2 else 0)*(1-abs(t))*(1-p)
                    row.append((x,y,z))
                grid.append(row)
            panel("Hinged fauld tasset",grid,radius=.0025,region="pelvis")
            for x,y,z in grid[1][1:-1:3]:
                ellipsoid("Tasset rivet",(x,y-.005,z),(.006,.004,.006),"burnished bronze","pelvis",segments=8)

    n=40 if lod==0 else 24
    for z, width in [(1.090,.036),(1.125,.026)]:
        belt=[(z-width/2,.177,.132),(z,.184,.137),(z+width/2,.177,.132)]
        outside=[ellipse(*row,n) for row in belt]
        inside=[ellipse(*row,n,.007) for row in reversed(belt)]
        loft("Oxblood carrier harness",outside+inside,"oil-tanned leather",False,"pelvis")
        for row in (outside[0],outside[-1]):
            tube("Cording along belt seam",row+[row[0]],.00115,"burnished bronze","pelvis",sides=4)
    buckle=[(-.024,-.143,1.070),(.024,-.143,1.070),(.033,-.143,1.089),(.024,-.143,1.108),
            (-.024,-.143,1.108),(-.033,-.143,1.089),(-.024,-.143,1.070)]
    tube("Six-sided cast bronze buckle",buckle,.0048,"burnished bronze","pelvis")
    tube("Worn steel buckle pin",[(0,-.148,1.073),(.003,-.151,1.108)],
         .0027,"ground steel","pelvis")


def medallion(root, lod):
    """Place the SculptForge relief into the curved breastplate."""
    before=set(bpy.context.scene.objects)
    bpy.ops.wm.obj_import(filepath=str(root/"source/ash-sigil-relief.obj"),forward_axis="NEGATIVE_Y",up_axis="Z")
    obj, = [item for item in bpy.context.scene.objects if item not in before and item.type=="MESH"]
    # Identify the shallow relief direction from the imported bounds.
    pts=[obj.matrix_world @ v.co for v in obj.data.vertices]
    mins=[min(v[i] for v in pts) for i in range(3)]
    spans=[max(v[i] for v in pts)-mins[i] for i in range(3)]
    thin=min(range(3),key=spans.__getitem__)
    plane=[i for i in range(3) if i!=thin]
    normalized=[[(v[i]-mins[i])/spans[i] for i in (*plane,thin)] for v in pts]
    # Flat field fits into a sculpted rectangular bezel. Keep the raised motifs
    # and field on both LODs, with the same reference dimensions.
    from create_arsenal import materials
    obj.data.materials.clear()
    obj.data.materials.append(materials["steel recess"])
    obj.data.materials.append(materials["burnished bronze"])
    for polygon in obj.data.polygons:
        h=sum(normalized[i][2] for i in polygon.vertices)/len(polygon.vertices)
        polygon.material_index=int(h>.28)
    width=.162
    height=.192
    zcenter=1.382
    zdepth=.030
    if lod:
        zdepth *= .90
    obj.matrix_world.identity()
    for vertex,(u,v,h) in zip(obj.data.vertices,normalized,strict=True):
        x=(u-.5)*width
        z=(.5-v)*height+zcenter
        # Recess the rectangular field into the armor. Only the raised
        # linework reaches the visible face of the breastplate.
        vertex.co=chest_front(x,z,zdepth*h-.009)
    obj.name="Ash and sun relief"
    obj["region"]="torso"
    bpy.context.view_layer.objects.active=obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    simplify=obj.modifiers.new("Bake SculptForge relief for runtime","DECIMATE")
    simplify.ratio=.022 if lod==0 else .010
    bpy.ops.object.modifier_apply(modifier=simplify.name)
    backing=obj.modifiers.new("Closed medallion backing","SOLIDIFY")
    backing.thickness=.0007
    bpy.ops.object.modifier_apply(modifier=backing.name)


def cuirass(lod, root):
    vest(lod)
    breastplate(lod)
    pauldrons(lod)
    tassets(lod)
    medallion(root,lod)


def sword_detail(lod):
    # Cut-out bronze leaf brackets around the long central forged blade.
    for side in (-1,1):
        for y in (-.013,.013):
            path=[(side*x,y,z) for x,z in [
                (.018,.105),(.035,.134),(.067,.158),(.098,.171),(.119,.146),
                (.099,.146),(.068,.113),(.039,.100),(.018,.105),
            ]]
            tube("Leaf guard pierced framework",path,.0036,"burnished bronze",sides=7)
            tube("Inset dark steel vine",[(side*x,y*1.23,z) for x,z in [
                (.025,.111),(.046,.125),(.064,.131),(.083,.143),(.102,.156),
            ]],.002,"ground steel",sides=5)
        for z,n in [(.146,3),(.186,2)]:
            for i in range(n):
                ellipsoid("Guard punched rivet",(side*(.019+.012*i),-.026,z-.004*i),
                          (.0025,.0018,.0025),"burnished bronze","",segments=8)
    # Woven cord crosses above the leather at every stitch. Its silhouette
    # reads under a close-up and is pared back by removing intermediate knots at LOD1.
    knots=16 if lod==0 else 8
    for k in range(knots):
        z=-.101+.169*k/knots
        for side in (-1,1):
            tube("Harness cross stitch",[(side*.010,-.012,z-.004),(0,-.018,z+.002),
                 (-side*.009,-.015,z+.008)],.00105,"woven indigo",sides=5)
    for y in (-.021,.021):
        ring=[(.016*math.cos(i*math.tau/18),y,-.155+.016*math.sin(i*math.tau/18)) for i in range(19)]
        tube("Stamped pommel bezel",ring,.0014,"burnished bronze",sides=5)
        ellipsoid("Cabochon crest stud",(0,y,-.155),(.006,.004,.006),"oil-tanned leather",segments=10)
