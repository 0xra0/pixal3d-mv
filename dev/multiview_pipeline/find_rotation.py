"""Search all 24 proper cube rotations aligning raw B/D GLB to anchor A canonical frame."""
import json, sys, os, tempfile, io
from pathlib import Path
from contextlib import redirect_stdout
import numpy as np, cv2, trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry_render import render_geometry

ROOT=Path('/mnt/sata/projects/pixal3d-mv')
OUT=ROOT/'output/Multiview/helmet'
cams=json.load(open(OUT/'anchor/cameras.json'))
labels=[c['label'] for c in cams['cameras']]
anchor_masks={l:np.load(OUT/'anchor/mask'/f'view_{l}.npy').astype(bool) for l in labels}

def load_raw(path):
    scene=trimesh.load(str(path),force='scene')
    geoms=[]
    for name,g in scene.geometry.items():
        try: T=scene.graph.get(scene.graph.geometry_nodes[name][0])[0]
        except Exception: T=np.eye(4)
        gg=g.copy(); gg.apply_transform(T); geoms.append(gg)
    m=trimesh.util.concatenate(geoms) if geoms else scene.to_geometry()
    return np.asarray(m.vertices,np.float32), np.asarray(m.faces,np.int32)

def all_rotations():
    import itertools
    rots=[]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1,-1], repeat=3):
            R=np.zeros((3,3))
            for i,p in enumerate(perm): R[i,p]=signs[i]
            if abs(np.linalg.det(R)-1)<1e-6:
                rots.append((perm,signs,R))
    return rots

def eval_R(V,F,R,res=384):
    v=V.astype(np.float64)@R.T
    mn=v.min(0); mx=v.max(0); c=(mn+mx)/2; s=max(float((mx-mn).max()),1e-9)
    v=((v-c)*(1.0/s)).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        td=Path(td)
        np.savez(td/'m.npz',vertices=v,faces=F)
        cc=json.loads(json.dumps(cams)); cc['resolution']=[res,res]
        cc['intrinsics']['W']=res; cc['intrinsics']['H']=res
        (td/'cams.json').write_text(json.dumps(cc))
        with redirect_stdout(io.StringIO()):
            render_geometry(str(td/'m.npz'),str(td/'cams.json'),str(td),make_preview=False)
        ious=[]
        for l in labels:
            ma=cv2.resize(anchor_masks[l].astype(np.uint8),(res,res),interpolation=cv2.INTER_NEAREST)>0
            mb=np.load(td/'mask'/f'view_{l}.npy').astype(bool)
            ious.append(float((ma&mb).sum()/max(1,(ma|mb).sum())))
        return float(np.mean(ious)), ious

rots=all_rotations()
for tag,path in [('A',OUT/'anchor/selected_anchor.glb'),('B',OUT/'recon/B_prev8_4v.glb'),('D',OUT/'recon/D_refined4.glb')]:
    V,F=load_raw(path)
    results=[]
    for perm,signs,R in rots:
        sc,ious=eval_R(V,F,R,res=384)
        results.append((sc,perm,signs,ious,R))
    results.sort(key=lambda x:-x[0])
    print(f"\n=== {tag} top 5 of {len(rots)} rotations ===")
    for sc,perm,signs,ious,R in results[:5]:
        print(f"  IoU={sc:.4f} perm={perm} signs={signs} per={[round(x,2) for x in ious]}")
    sc,perm,signs,ious,R=results[0]
    outmeta={'tag':tag,'source':str(path),'mean_iou_384':sc,'per_view_iou':dict(zip(labels,ious)),
             'perm':list(perm),'signs':list(signs),'R':R.tolist()}
    (OUT/'reports'/f'orientation_{tag}.json').write_text(json.dumps(outmeta,indent=2))
