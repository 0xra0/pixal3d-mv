"""Investigate raw GLB coordinate conventions and find transform aligning B/D to anchor A."""
import json, sys, os, tempfile, shutil
from pathlib import Path
import numpy as np, cv2, trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry_render import render_geometry

ROOT = Path('/mnt/sata/projects/pixal3d-mv')
OUT = ROOT / 'output/Multiview/helmet'
anchor_cams = json.load(open(OUT/'anchor/cameras.json'))
labels = [str(c['label']) for c in anchor_cams['cameras']]
print('LABELS', len(labels), labels)

def load_raw(path):
    scene = trimesh.load(str(path), force='scene')
    geoms=[]
    for name,g in scene.geometry.items():
        try: T=scene.graph.get(scene.graph.geometry_nodes[name][0])[0]
        except Exception: T=np.eye(4)
        gg=g.copy(); gg.apply_transform(T); geoms.append(gg)
    m=trimesh.util.concatenate(geoms) if geoms else scene.to_geometry()
    return np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32)

def canon(V,F,R=None,scale_to=1.0):
    v=V.copy().astype(np.float64)
    if R is not None: v=v@R.T
    mn=v.min(0); mx=v.max(0); c=(mn+mx)/2; s=max(float((mx-mn).max()),1e-9)
    v=((v-c)*(scale_to/s)).astype(np.float32)
    return v,F

def eval_candidate(V,F,R,anchor_masks,res=512):
    v,f=canon(V,F,R)
    with tempfile.TemporaryDirectory() as td:
        td=Path(td)
        np.savez(td/'m.npz',vertices=v,faces=f)
        cams=dict(anchor_cams); cams['resolution']=[res,res]
        # scale intrinsics entries too
        cams['intrinsics']['W']=res; cams['intrinsics']['H']=res
        # cameras c2w unchanged, ortho scale same; pixel size recalculated in renderer
        (td/'cams.json').write_text(json.dumps(cams))
        rep=render_geometry(str(td/'m.npz'),str(td/'cams.json'),str(td),make_preview=False)
        ious=[]
        for l in labels:
            ma=anchor_masks[l]
            mb=np.load(td/'mask'/f'view_{l}.npy').astype(bool)
            ma_r=cv2.resize(ma.astype(np.uint8),(res,res),interpolation=cv2.INTER_NEAREST)>0
            inter=(ma_r&mb).sum(); union=(ma_r|mb).sum()
            ious.append(float(inter/max(1,union)))
        return float(np.mean(ious)), ious

# anchor masks
anchor_masks={l:np.load(OUT/'anchor/mask'/f'view_{l}.npy').astype(bool) for l in labels}

def yaw(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]],float)
# mapping glTF Y-up raw to Blender Z-up q=(x,-z,y)
RY2Z=np.array([[1,0,0],[0,0,-1],[0,1,0]],float)
RZ2Y=np.array([[1,0,0],[0,0,1],[0,-1,0]],float) # inverse? maps q->raw (x,z,-y)

for tag,path in [('A',OUT/'anchor/selected_anchor.glb'),('B',OUT/'recon/B_prev8_4v.glb'),('D',OUT/'recon/D_refined4.glb')]:
    V,F=load_raw(path)
    print('\n==',tag,path)
    # check raw bbox extents
    print('raw bbox extents', (V.max(0)-V.min(0)).round(3).tolist())
    cands=[('raw_as_Zup_yaw0',None)]
    for deg in [0,90,180,270]:
        cands.append((f'raw_as_Zup_yaw{deg}', yaw(deg)))
    # Y-up standard (as Blender import does): q=(x,-z,y)
    for deg in [0,90,180,270]:
        cands.append((f'Yup_import_yaw{deg}', yaw(deg)@RY2Z))
    best=(-1,None,None)
    for name,R in cands:
        score,ious=eval_candidate(V,F,R,anchor_masks,res=384)
        print(f'  {name:22s} meanIoU={score:.4f} per-view={[round(x,2) for x in ious]}')
        if score>best[0]: best=(score,name,ious)
    print('BEST',tag,best[1],best[0])
