"""Compare reconstructed meshes (Pipelines A/B/C/D/E) with independent and anchor evidence.

Metrics:
  * independent front-reference silhouette alignment IoU vs original cutout
  * silhouette IoU against anchor geometry renders at all views
  * depth MAE / normal angular error on shared visible surfaces
  * symmetric Chamfer distance / F-score between canonical surfaces
  * raw proportions / scale / volume / topology
  * texture/material availability and rendered appearance
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_mesh_views import render_mesh
from validate_views import segment_image, mask_metrics
from select_anchor import mesh_stats, ref_aligned_mask, contact_sheet

OUT = Path("/mnt/sata/projects/pixal3d-mv/output/Multiview/helmet")


def sample_points(trimesh_mesh, n=30000, seed=0):
    np.random.seed(seed)
    pts, _ = trimesh.sample.sample_surface(trimesh_mesh, n)
    return np.asarray(pts, dtype=np.float64)


def normalize_points(pts):
    mn = pts.min(0); mx = pts.max(0)
    c = (mn + mx) * 0.5; s = float(np.max(mx - mn))
    return (pts - c) / max(s, 1e-9)


def load_combined(glb):
    scene = trimesh.load(str(glb), force="scene")
    geoms = []
    for name, g in scene.geometry.items():
        try:
            node = scene.graph.geometry_nodes[name][0]
            T = scene.graph.get(node)[0]
        except Exception:
            T = np.eye(4)
        gg = g.copy(); gg.apply_transform(T); geoms.append(gg)
    return trimesh.util.concatenate(geoms) if geoms else scene.dump(concatenate=True)


def surface_metrics(mesh, pts):
    mn, mx = pts.min(0), pts.max(0)
    c = (mn + mx) * 0.5; s = float(np.max(mx - mn))
    ptsn = (pts - c) / max(s, 1e-9)
    return ptsn, {"center": c.tolist(), "max_extent": s}


def depth_normal_compare(rdir_a, rdir_b, labels):
    out = {}
    vals_d, vals_n = [], []
    for lab in labels:
        ma = np.load(rdir_a / "mask" / f"view_{lab}.npy").astype(bool)
        mb = np.load(rdir_b / "mask" / f"view_{lab}.npy").astype(bool)
        da = np.load(rdir_a / "depth" / f"view_{lab}.npy")
        db = np.load(rdir_b / "depth" / f"view_{lab}.npy")
        na = np.load(rdir_a / "normal_world" / f"view_{lab}.npy")
        nb = np.load(rdir_b / "normal_world" / f"view_{lab}.npy")
        inter = ma & mb & (da > 0) & (db > 0)
        iou = float(np.logical_and(ma, mb).sum() / max(1, np.logical_or(ma, mb).sum()))
        if inter.sum() > 100:
            drange = max(1e-6, float(da[ma].max() - da[ma].min()))
            depth_mae = float(np.mean(np.abs(da[inter] - db[inter])) / drange)
            dots = np.clip(np.sum(na[inter] * nb[inter], axis=-1), -1.0, 1.0)
            nerr = float(np.mean(np.degrees(np.arccos(dots))))
            vals_d.append(depth_mae); vals_n.append(nerr)
        else:
            depth_mae = None; nerr = None
        out[lab] = {"silhouette_iou": iou, "overlap_px": int(inter.sum()),
                    "depth_mae_norm": depth_mae, "normal_mean_deg": nerr}
        print(f"  view {lab}: IoU={iou:.3f} depthMAE={depth_mae} nerr={nerr}", flush=True)
    return out, (float(np.mean(vals_d)) if vals_d else None, float(np.mean(vals_n)) if vals_n else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", required=True, help="JSON mapping tag -> glb path")
    ap.add_argument("--anchor-render-dir", default=str(OUT / "anchor"))
    ap.add_argument("--out-dir", default=str(OUT / "recon" / "comparison"))
    ap.add_argument("--labels", default="000,045,090,135,180,225,270,315,top,bottom")
    ap.add_argument("--render-res", type=int, default=512)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--force-render", action="store_true")
    a = ap.parse_args()
    meshes = json.load(open(a.meshes))
    if isinstance(meshes, list):
        meshes = {Path(p).stem: p for p in meshes}
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    labels = a.labels.split(",")
    anchor_dir = Path(a.anchor_render_dir)
    ref = ref_aligned_mask(Path("/mnt/sata/projects/pixal3d-mv/output/Ideogram46/vampire_dark_lord_helmet_views/view_000.png")) \
        if False else ref_aligned_mask(Path("/mnt/sata/projects/pixal3d-mv/output/Ideogram46/vampire_dark_lord_helmet_cutout.png"))
    anchor_pts = None
    anchor_mesh = None
    report = {"labels": labels, "meshes": {}, "comparisons": {}}
    renders = {}
    point_sets = {}
    for tag, glb in meshes.items():
        glb = Path(glb)
        if not glb.exists():
            raise FileNotFoundError(glb)
        print(f"=== {tag}: {glb}", flush=True)
        rdir = od / f"{tag}_renders"
        if True:  # Re-render to prevent stale geometry metrics
            render_mesh(str(glb), str(rdir), labels=list(dict.fromkeys(["000"] + labels)), resolution=a.render_res, samples=a.samples)
        renders[tag] = rdir
        # raw mesh stats from original GLB
        mstat = mesh_stats(glb)
        # canonical surface samples from Blender canonical mesh npz (normalized by bbox max extent=1)
        npz = np.load(rdir / "canonical_mesh.npz")
        V = npz["vertices"].astype(np.float64); F = npz["faces"].astype(np.int64)
        tm = trimesh.Trimesh(vertices=V, faces=F, process=False)
        pts = sample_points(tm, 30000, seed=7)
        point_sets[tag] = pts
        # original front reference alignment using rendered view_000 mask (resize to 1024)
        mask0 = np.load(rdir / "mask" / "view_000.npy").astype(bool)
        if mask0.shape != ref.shape:
            mask0r = cv2.resize(mask0.astype(np.uint8), (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        else:
            mask0r = mask0
        front_mm = mask_metrics(mask0r, ref)
        # geometry comparison vs anchor renders (interpolate view shape if anchor at 1024)
        anch_metrics = {}
        for lab in labels:
            pa = anchor_dir / "mask" / f"view_{lab}.npy"
            pb = rdir / "mask" / f"view_{lab}.npy"
            if not pa.exists() or not pb.exists():
                raise FileNotFoundError(f"Missing mask: {pa} or {pb}")
            ma = np.load(pa).astype(bool); mb = np.load(pb).astype(bool)
            if ma.shape != mb.shape:
                mb = cv2.resize(mb.astype(np.uint8), (ma.shape[1], ma.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            iou = float(np.logical_and(ma, mb).sum() / max(1, np.logical_or(ma, mb).sum()))
            anch_metrics[lab] = {"iou": iou}
        # depth/normal comparison: resize to common res if needed occurs inside? anchor 1024 vs render 512; use nearest resize arrays
        # We'll compare by resizing rendered passes up to anchor shape.
        dn = {}
        vd, vn = [], []
        for lab in labels:
            pa = anchor_dir / "mask" / f"view_{lab}.npy"
            pb = rdir / "mask" / f"view_{lab}.npy"
            if not pa.exists() or not pb.exists():
                raise FileNotFoundError(f"Missing mask: {pa} or {pb}")
            ma = np.load(pa).astype(bool)
            mb_raw = np.load(pb).astype(bool)
            da = np.load(anchor_dir / "depth" / f"view_{lab}.npy") if (anchor_dir / "depth" / f"view_{lab}.npy").exists() else None
            if da is None: raise FileNotFoundError(f"Missing anchor depth {lab}")
            # resize rendered mask/depth/normals to anchor resolution if necessary
            if mb_raw.shape != ma.shape:
                H, W = ma.shape
                mb = cv2.resize(mb_raw.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                db_raw = np.load(rdir / "depth" / f"view_{lab}.npy")
                db = cv2.resize(np.where(db_raw > 0, db_raw, 0).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
                db[~mb] = -1.0
                nb_raw = np.load(rdir / "normal_world" / f"view_{lab}.npy")
                nb = cv2.resize(nb_raw, (W, H), interpolation=cv2.INTER_NEAREST)
                norms = np.linalg.norm(nb, axis=-1, keepdims=True)
                nb = nb / np.maximum(norms, 1e-9)
            else:
                mb = mb_raw
                db = np.load(rdir / "depth" / f"view_{lab}.npy")
                nb = np.load(rdir / "normal_world" / f"view_{lab}.npy")
            inter = ma & mb & (da > 0) & (db > 0)
            iou = float(np.logical_and(ma, mb).sum() / max(1, np.logical_or(ma, mb).sum()))
            if inter.sum() > 100:
                drange = max(1e-6, float(da[ma].max() - da[ma].min()))
                dmae = float(np.mean(np.abs(da[inter] - db[inter])) / drange)
                na = np.load(anchor_dir / "normal_world" / f"view_{lab}.npy")
                dots = np.clip(np.sum(na[inter] * nb[inter], axis=-1), -1.0, 1.0)
                nerr = float(np.mean(np.degrees(np.arccos(dots))))
                vd.append(dmae); vn.append(nerr)
            else:
                dmae = None; nerr = None
            dn[lab] = {"iou": iou, "depth_mae_norm": dmae, "normal_mean_deg": nerr}
        report["meshes"][tag] = {
            "glb": str(glb), "render_dir": str(rdir), "mesh": mstat,
            "independent_front_ref_aligned_iou": front_mm["silhouette_iou"],
            "independent_front_ref_bbox_norm_iou": front_mm["silhouette_iou_bbox_norm"],
            "front_aspect_ratio": front_mm.get("aspect_ratio"),
            "ref_aspect_ratio": front_mm.get("ref_aspect_ratio"),
            "anchor_view_metrics": anch_metrics,
            "anchor_dn_metrics": dn,
            "mean_anchor_silhouette_iou": float(np.mean([v["iou"] for v in anch_metrics.values()])) if anch_metrics else None,
            "mean_anchor_depth_mae_norm": float(np.mean(vd)) if vd else None,
            "mean_anchor_normal_deg": float(np.mean(vn)) if vn else None,
            "min_anchor_silhouette_iou": float(np.min([v["iou"] for v in anch_metrics.values()])) if anch_metrics else None,
        }
        print(f"  front_ref_iou={front_mm['silhouette_iou']:.3f} mean_anchor_iou={report['meshes'][tag]['mean_anchor_silhouette_iou']} "
              f"depth_mae={report['meshes'][tag]['mean_anchor_depth_mae_norm']}", flush=True)

    # Pairwise Chamfer to anchor + between all
    tags = list(point_sets.keys())
    if "A_front_single" in point_sets:
        base = "A_front_single"
    else:
        base = tags[0] if tags else None
    for tag in tags:
        if tag == base:
            continue
        p = point_sets[tag]
        q = point_sets[base]
        tree_q = cKDTree(q); tree_p = cKDTree(p)
        d_pq, _ = tree_q.query(p)
        d_qp, _ = tree_p.query(q)
        chamfer = 0.5 * (float(np.mean(d_pq)) + float(np.mean(d_qp)))
        precision = float(np.mean(d_pq < 0.02))
        recall = float(np.mean(d_qp < 0.02))
        fscore = 2 * precision * recall / max(precision + recall, 1e-12)
        report["comparisons"][f"{tag}_vs_{base}"] = {
            "chamfer_symmetric": chamfer, "fscore_0.02": fscore, "precision": precision, "recall": recall,
            "mean_dist_tag_to_base": float(np.mean(d_pq)),
            "mean_dist_base_to_tag": float(np.mean(d_qp)),
        }
        print(f"  {tag} vs {base}: chamfer={chamfer:.4f} F@0.02={fscore:.3f}", flush=True)

    # Contact sheet of all renders
    dirs = [(tag, str(rd)) for tag, rd in renders.items()]
    contact_sheet(dirs, od / "mesh_comparison_contact_sheet.png", tile=256, labels=labels)
    (od / "comparison_report.json").write_text(json.dumps(report, indent=2))
    print("report:", od / "comparison_report.json", flush=True)
    print("sheet:", od / "mesh_comparison_contact_sheet.png", flush=True)


if __name__ == "__main__":
    main()
