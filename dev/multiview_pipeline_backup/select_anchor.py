"""Select the geometry anchor from front-image reconstruction candidates.

If render directories do not exist, renders each candidate with the deterministic
orthographic rig first.  Produces measurable comparison + contact sheet.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw
import trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_mesh_views import render_mesh
from validate_views import segment_image, mask_metrics

ROOT = Path("/mnt/sata/projects/pixal3d-mv")
OUT = ROOT / "output/Multiview/helmet"


def mesh_stats(glb: Path):
    try:
        scene = trimesh.load(str(glb), force="scene")
        geoms = []
        for name, g in scene.geometry.items():
            T = scene.graph.get(scene.graph.geometry_nodes[name][0])[0] if name in scene.graph.geometry_nodes else np.eye(4)
            gg = g.copy(); gg.apply_transform(T); geoms.append(gg)
        mesh = trimesh.util.concatenate(geoms) if geoms else scene.dump(concatenate=True)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.faces)
    bmin, bmax = v.min(0), v.max(0)
    dims = bmax - bmin
    stats = {
        "faces": int(len(f)), "vertices": int(len(v)),
        "components": int(len(mesh.split(only_watertight=False))),
        "watertight": bool(mesh.is_watertight),
        "volume": float(abs(mesh.volume)) if mesh.is_watertight else None,
        "area": float(mesh.area),
        "bbox_dims": dims.tolist(),
        "bbox_aspect_hw": float(dims[2] / max(1e-9, max(dims[0], dims[1]))),
        "front_aspect_w_over_h": float(dims[0] / max(1e-9, dims[2])),
    }
    # texture/material info
    try:
        mats = []
        for g in scene.geometry.values():
            vis = getattr(g, "visual", None)
            mat = getattr(vis, "material", None)
            if mat is not None:
                img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
                mats.append({"material": type(mat).__name__,
                             "texture_size": (list(img.size) if hasattr(img, "size") else None)})
        stats["materials"] = mats
    except Exception:
        stats["materials"] = []
    return stats


def ref_aligned_mask(path: Path, res=1024, ortho=1.15):
    m = segment_image(path)
    ys, xs = np.where(m)
    crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    target = res / ortho
    s = target / max(h, w)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    r = cv2.resize(crop.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    canvas = np.zeros((res, res), bool)
    y0 = (res - nh) // 2; x0 = (res - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = r
    return canvas


def contact_sheet(candidate_dirs, out_path, tile=320, labels=("000", "045", "090", "135", "180", "225", "270", "315", "top", "bottom")):
    rows = len(candidate_dirs)
    cols = len(labels)
    pad = 10
    sheet = Image.new("RGB", (cols * (tile + pad) + pad, rows * (tile + pad + 28) + pad), (240, 240, 240))
    draw = ImageDraw.Draw(sheet)
    for r, (name, d) in enumerate(candidate_dirs):
        for c, lab in enumerate(labels):
            p = Path(d) / "preview" / f"view_{lab}.png"
            if not p.exists():
                p = Path(d) / "rgb" / f"view_{lab}.png"
            if not p.exists():
                continue
            im = Image.open(p).convert("RGB")
            im.thumbnail((tile, tile))
            x = pad + c * (tile + pad); y = pad + r * (tile + pad + 28)
            sheet.paste(im, (x, y))
            draw.text((x + 3, y + tile + 4), f"{name} {lab}", fill=(20, 20, 20))
    sheet.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="pixal3d_s1234,trellis2_s1234")
    ap.add_argument("--render-res", type=int, default=768)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--force-render", action="store_true")
    ap.add_argument("--override", default=None, help="force selected candidate name")
    a = ap.parse_args()
    ref = ref_aligned_mask(ROOT / "output/Ideogram46/vampire_dark_lord_helmet_cutout.png")
    # bbox-normalized reference mask for second independent measure
    results = {}
    dirs = []
    for name in a.candidates.split(","):
        glb = OUT / "candidates" / f"{name}.glb"
        if not glb.exists():
            print("skip missing", glb); continue
        rdir = OUT / "candidates" / name
        if a.force_render or not (rdir / "geometry_report.json").exists():
            print("[select] rendering candidate", name, flush=True)
            render_mesh(str(glb), str(rdir), resolution=a.render_res, samples=a.samples,
                        export_canonical_glb=False)
        mstat = mesh_stats(glb)
        mask = np.load(rdir / "mask" / "view_000.npy").astype(bool)
        # resize mask to 1024 space if rendered lower for consistent compare with ref 1024
        if mask.shape != ref.shape:
            mask = cv2.resize(mask.astype(np.uint8), (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        mm = mask_metrics(mask, ref)
        # left/right symmetry of front silhouette
        sym = float(np.logical_and(mask, mask[:, ::-1]).sum() / max(1, np.logical_or(mask, mask[:, ::-1]).sum()))
        # side profile mask bbox and top/bottom coverage sanity
        side_labels = ["000", "045", "090", "135", "180", "225", "270", "315"]
        areas = [float(np.load(rdir / "mask" / f"view_{l}.npy").mean()) for l in side_labels if (rdir / "mask" / f"view_{l}.npy").exists()]
        results[name] = {
            "glb": str(glb),
            "render_dir": str(rdir),
            "mesh": mstat,
            "front_ref_aligned_iou": mm["silhouette_iou"],
            "front_ref_bbox_norm_iou": mm["silhouette_iou_bbox_norm"],
            "front_aspect_ratio": mm.get("aspect_ratio"),
            "ref_aspect_ratio": mm.get("ref_aspect_ratio"),
            "front_width_ratio": mm.get("width_ratio"),
            "front_height_ratio": mm.get("height_ratio"),
            "front_symmetry_iou": sym,
            "side_view_areas": areas,
        }
        # composite score (ranking only; visual review also recorded)
        score = (
            0.45 * mm["silhouette_iou"] +
            0.25 * mm["silhouette_iou_bbox_norm"] +
            0.15 * max(0.0, 1.0 - abs((mm.get("aspect_ratio") or 1) - (mm.get("ref_aspect_ratio") or 1))) +
            0.15 * sym
        )
        results[name]["score"] = float(score)
        dirs.append((name, str(rdir)))
        print(f"[select] {name}: score={score:.4f} front_iou={mm['silhouette_iou']:.3f} "
              f"bbox_norm={mm['silhouette_iou_bbox_norm']:.3f} sym={sym:.3f}", flush=True)
    if not results:
        raise SystemExit("no candidate renders found")
    contact_sheet(dirs, OUT / "candidates" / "candidate_contact_sheet.png")
    best = a.override or max(results, key=lambda k: results[k]["score"])
    report = {"criterion": "weighted front reference silhouette + symmetry; visual inspection required",
              "candidates": results, "selected": best,
              "selection_rule": "highest score unless visual inspection identified geometry defects"}
    selected = results[best]
    checks = json.loads(Path(OUT / "candidates" / best / "geometry_report.json").read_text()) if (OUT / "candidates" / best / "geometry_report.json").exists() else {}
    report["selected_geometry_alignment"] = {k: v.get("blender_alpha_vs_raycast_iou") for k, v in checks.get("views", {}).items()}
    (OUT / "reports" / "anchor_selection.json").write_text(json.dumps(report, indent=2))
    print("SELECTED:", best, flush=True)
    print(json.dumps(report, indent=2)[:3000], flush=True)


if __name__ == "__main__":
    main()
