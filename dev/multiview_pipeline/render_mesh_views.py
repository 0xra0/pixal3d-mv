"""Render a mesh at deterministic orthographic views (RGB Cycles + geometry passes)."""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera import save_camera_bundle
from geometry_render import render_geometry

HERE = Path(__file__).resolve().parent


def render_mesh(mesh_path, out_dir, labels=None, resolution=1024, samples=24,
                export_canonical_glb=False, skip_rgb=False, skip_geometry=False):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cam_path = out / "cameras.json"
    if labels:
        # support multi-res label file: store separately if non-default labels
        save_camera_bundle(cam_path, labels=labels, resolution=resolution)
    else:
        save_camera_bundle(cam_path, labels=None, resolution=resolution)
    t0 = time.time()
    if not skip_rgb:
        cmd = [
            "blender", "-b", "--factory-startup", "--python", str(HERE / "blender_render_anchor.py"),
            "--", "--mesh", str(mesh_path), "--out", str(out),
            "--cameras", str(cam_path), "--samples", str(samples),
        ]
        if export_canonical_glb:
            cmd.append("--export-canonical-glb")
        log = out / "blender_render.log"
        with open(log, "w") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise RuntimeError(f"blender render failed rc={r.returncode}; see {log}")
        print(f"[render] blender RGB done in {time.time()-t0:.1f}s", flush=True)
    mesh_npz = out / "canonical_mesh.npz"
    if not mesh_npz.exists():
        raise RuntimeError("canonical_mesh.npz missing (render RGB first)")
    t1 = time.time()
    geom_report = None
    if not skip_geometry:
        geom_report = render_geometry(str(mesh_npz), str(cam_path), str(out))
        print(f"[render] geometry passes done in {time.time()-t1:.1f}s", flush=True)
    return {"out": str(out), "cameras": str(cam_path), "geometry_report": geom_report,
            "rgb_wall_s": t1 - t0, "geometry_wall_s": time.time() - t1}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=None, help="comma-separated labels (default 8 az + top/bottom)")
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--canonical-glb", action="store_true")
    ap.add_argument("--skip-rgb", action="store_true")
    ap.add_argument("--skip-geometry", action="store_true")
    a = ap.parse_args()
    labels = a.labels.split(",") if a.labels else None
    r = render_mesh(a.mesh, a.out, labels=labels, resolution=a.resolution,
                    samples=a.samples, export_canonical_glb=a.canonical_glb,
                    skip_rgb=a.skip_rgb, skip_geometry=a.skip_geometry)
    print(json.dumps({k: v for k, v in r.items() if k != "geometry_report"}, indent=2))
