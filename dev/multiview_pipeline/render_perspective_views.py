"""Render deterministic calibrated perspective RGB(A) views matching Pixal3D-MV camera."""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera import camera_bundle

HERE = Path(__file__).resolve().parent


def render_perspective(mesh_path: str, out_dir: str, labels=("000", "090", "180", "270"),
                       resolution: int = 1024, samples: int = 24,
                       fov_deg: float = 20.0, distance: float = 3.119205):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cams = camera_bundle(labels=list(labels), resolution=resolution, ortho_scale=1.15, distance=distance)
    cams["camera_type"] = "perspective"
    import math
    focal = resolution / (2 * math.tan(math.radians(fov_deg) / 2))
    cams["intrinsics"] = {"type": "perspective", "W": resolution, "H": resolution, "focal_length_px": focal, "fx": focal, "fy": focal, "cx": (resolution-1)/2, "cy": (resolution-1)/2}
    cams["fov_deg"] = float(fov_deg)
    cams["camera_distance"] = float(distance)
    cams["note"] = "Pixal3D-MV pinhole calibration: horizontal FOV fov_deg, camera distance d, shared c2w"
    for cam in cams["cameras"]:
        cam["fov_deg"] = float(fov_deg)
        cam["distance"] = float(distance)
    cam_path = out / "cameras_perspective.json"
    cam_path.write_text(json.dumps(cams, indent=2))
    cmd = ["blender", "-b", "--factory-startup", "--python",
           str(HERE / "blender_render_anchor.py"), "--",
           "--mesh", str(mesh_path), "--out", str(out), "--cameras", str(cam_path),
           "--samples", str(samples)]
    log = out / "blender_perspective.log"
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"perspective render failed rc={r.returncode}; see {log}")
    # Write standard view_<label>.png aliases for generic reconstruction input.
    for lab in labels:
        src = out / "rgb" / f"view_{lab}.png"
        if src.exists():
            dst = out / f"view_{lab}.png"
            if dst != src:
                dst.write_bytes(src.read_bytes())
    return {"out": str(out), "cameras": str(cam_path), "labels": list(labels)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="000,090,180,270")
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--fov", type=float, default=20.0)
    ap.add_argument("--distance", type=float, default=3.119205)
    a = ap.parse_args()
    print(json.dumps(render_perspective(a.mesh, a.out, a.labels.split(","), a.resolution,
                                        a.samples, a.fov, a.distance), indent=2))
