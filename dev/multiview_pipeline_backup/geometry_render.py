"""Deterministic orthographic geometry passes via Open3D raycasting.

Outputs per camera view (labels from camera bundle):
  depth/view_<label>.npy          float32 HxW   view-space depth (t along view_dir; -1 = background)
  normal_world/view_<label>.npy   float32 HxWx3 world-space camera-facing surface normal
  normal_cam/view_<label>.npy     float32 HxWx3 camera-space normal (x=right,y=up,z=back)
  position/view_<label>.npy       float32 HxWx3 canonical object-space hit coordinates
  mask/view_<label>.png           uint8 silhouette (0/255)
  mask/view_<label>.npy           bool silhouette
  preview/view_<label>.png        RGB composite of anchor RGB over transparent
"""
from __future__ import annotations
import json, argparse, os, time
from pathlib import Path
import numpy as np
from PIL import Image
import open3d as o3d


def render_geometry(mesh_npz: str, cameras_json: str, out_dir: str, make_preview: bool = True):
    out = Path(out_dir)
    for sub in ("depth", "normal_world", "normal_cam", "position", "mask", "preview"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    mesh = np.load(mesh_npz)
    V = np.asarray(mesh["vertices"], dtype=np.float32)
    F = np.asarray(mesh["faces"], dtype=np.int32)
    cams = json.load(open(cameras_json))
    W, H = cams["resolution"]
    ortho = float(cams["ortho_scale"])
    px = ortho / W
    py = cams["ortho_height"] / H

    # Smooth vertex normals (area-weighted) for interpolated shading/normal passes.
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.maximum(ln, 1e-12)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V, dtype=o3d.core.Dtype.Float32), o3d.core.Tensor(F.astype(np.uint32), dtype=o3d.core.Dtype.UInt32))

    # pixel centers
    xs = np.arange(W, dtype=np.float32) + 0.5
    ys = np.arange(H, dtype=np.float32) + 0.5
    uu, vv = np.meshgrid(xs, ys)  # HxW

    report = {"views": {}, "method": "Open3D RaycastingScene orthographic, shared c2w matrix"}
    t_all = time.time()
    for cam in cams["cameras"]:
        label = cam["label"]
        eye = np.asarray(cam["eye"], dtype=np.float32)
        right = np.asarray(cam["right"], dtype=np.float32)
        up = np.asarray(cam["up"], dtype=np.float32)
        back = np.asarray(cam["back"], dtype=np.float32)
        view_dir = np.asarray(cam["view_dir"], dtype=np.float32)
        # Ray origin for pixel: eye + (u-cx)*px*right - (v-cy)*py*up; direction = view_dir
        su = (uu - 0.5 * W) * px
        sv = (0.5 * H - vv) * py
        origins = eye[None, None, :] + su[..., None] * right + sv[..., None] * up
        dirs = np.broadcast_to(view_dir, origins.shape)
        rays = np.concatenate([origins, dirs], axis=-1).reshape(-1, 6).astype(np.float32)
        res = scene.cast_rays(o3d.core.Tensor(rays))
        t_hit = res["t_hit"].numpy().reshape(H, W).astype(np.float32)
        prim = res["primitive_ids"].numpy().reshape(H, W)
        uvs = res["primitive_uvs"].numpy().reshape(H, W, 2).astype(np.float32)
        valid = np.isfinite(t_hit)
        # invalid primitive id / t_hit inf
        valid &= (prim != np.iinfo(np.uint32).max) & (t_hit < 1e20)
        mask = valid
        depth = np.where(mask, t_hit, -1.0).astype(np.float32)

        # hit positions: intersect ray with t
        safe_t = np.where(mask, t_hit, 0.0)
        hit = origins + safe_t[..., None] * view_dir[None, None, :]
        pos = np.where(mask[..., None], hit, 0.0).astype(np.float32)

        # interpolated smooth vertex normal using barycentric uvs (u,v) on tri (v0,v1,v2)
        safe_prim = np.where(mask, prim, 0).astype(np.int64)
        tri = F[safe_prim]  # HxWx3
        bu = uvs[..., 0]
        bv = uvs[..., 1]
        bw = 1.0 - bu - bv
        # Vertex order convention: open3d uses barycentric coords for (v0,v1,v2).
        n = (bw[..., None] * vn[tri[..., 0]] +
             bu[..., None] * vn[tri[..., 1]] +
             bv[..., None] * vn[tri[..., 2]])
        ln = np.linalg.norm(n, axis=-1, keepdims=True)
        n = n / np.maximum(ln, 1e-12)
        # Camera-facing orientation: visible outward normal points against the view ray.
        facing = np.sum(n * view_dir[None, None, :], axis=-1) < 0.0
        n = np.where(facing[..., None], n, -n).astype(np.float32)
        n = np.where(mask[..., None], n, 0.0).astype(np.float32)
        # camera-space normal = R^T n_world
        R = np.stack([right, up, back], axis=1)  # columns right up back
        n_cam = (n @ R).astype(np.float32)
        n_cam = np.where(mask[..., None], n_cam, 0.0)

        np.save(out / "depth" / f"view_{label}.npy", depth)
        np.save(out / "normal_world" / f"view_{label}.npy", n)
        np.save(out / "normal_cam" / f"view_{label}.npy", n_cam)
        np.save(out / "position" / f"view_{label}.npy", pos)
        np.save(out / "mask" / f"view_{label}.npy", mask)
        Image.fromarray((mask.astype(np.uint8) * 255)).save(out / "mask" / f"view_{label}.png")

        rgb_path = out / "rgb" / f"view_{label}.png"
        align_iou = None
        if rgb_path.exists():
            rgba = np.asarray(Image.open(rgb_path).convert("RGBA"))
            alpha = rgba[..., 3] > 127
            inter = np.logical_and(alpha, mask).sum()
            union = np.logical_or(alpha, mask).sum()
            align_iou = float(inter / union) if union else 0.0
            if make_preview:
                a = rgba[..., 3:4].astype(np.float32) / 255.0
                bg = np.full(rgba[..., :3].shape, 128.0, dtype=np.float32)
                comp = rgba[..., :3].astype(np.float32) * a + bg * (1.0 - a)
                Image.fromarray(comp.astype(np.uint8)).save(out / "preview" / f"view_{label}.png")
        report["views"][label] = {
            "coverage": float(mask.mean()),
            "depth_min": float(depth[mask].min()) if mask.any() else None,
            "depth_max": float(depth[mask].max()) if mask.any() else None,
            "bbox_xywh": ([int(np.where(mask)[1].min()), int(np.where(mask)[0].min()),
                           int(np.where(mask)[1].max() - np.where(mask)[1].min() + 1),
                           int(np.where(mask)[0].max() - np.where(mask)[0].min() + 1)] if mask.any() else None),
            "blender_alpha_vs_raycast_iou": align_iou,
        }
        print(f"[geometry] {label}: coverage={mask.mean():.4f} align_iou={align_iou}", flush=True)
    report["wall_s"] = time.time() - t_all
    (out / "geometry_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh-npz", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-preview", action="store_true")
    a = ap.parse_args()
    r = render_geometry(a.mesh_npz, a.cameras, a.out, make_preview=not a.no_preview)
    print(json.dumps(r["views"], indent=2))
