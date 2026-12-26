"""Deterministic orthographic camera rig shared by the Pixal3D-MV pipeline.

Coordinate conventions (canonical object space, Z up):
  * Front of the object faces -Y, camera at azimuth 0 sits at (0, -d, 0).
  * Azimuth increases counter-clockwise around +Z (right-hand rule), matching
    Pixal3D's official training camera convention:
        eye = d * (cos(el)*sin(az), -cos(el)*cos(az), sin(el)).
  * c2w columns are (right, up, back); the camera looks along -back.
  * Orthographic projection: square canvas, ortho_width=ortho_height=ortho_scale.
"""
from __future__ import annotations
import math, json
import numpy as np

AZIMUTHS_8 = [0, 45, 90, 135, 180, 225, 270, 315]
AZIMUTHS_4 = [0, 90, 180, 270]
AZIMUTHS_12 = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
ALL_LABELS = [f"{a:03d}" for a in AZIMUTHS_8] + ["top", "bottom"]
VIEW_LABELS_8 = [f"{a:03d}" for a in AZIMUTHS_8]


def view_spec(label: str, distance: float = 3.0):
    if label == "top":
        az, el = 0.0, 90.0
    elif label == "bottom":
        az, el = 0.0, -90.0
    else:
        az, el = float(label), 0.0
    return {"label": label, "azimuth_deg": az, "elevation_deg": el, "distance": distance}


def c2w(label_or_az, elevation_deg: float = 0.0, distance: float = 3.0) -> np.ndarray:
    if isinstance(label_or_az, str):
        spec = view_spec(label_or_az, distance)
        az, el = spec["azimuth_deg"], spec["elevation_deg"]
    else:
        az, el = float(label_or_az), float(elevation_deg)
    az_r, el_r = math.radians(az), math.radians(el)
    eye = np.array([
        math.cos(el_r) * math.sin(az_r),
        -math.cos(el_r) * math.cos(az_r),
        math.sin(el_r),
    ], dtype=np.float64) * float(distance)
    if el >= 89.999:
        back = np.array([0.0, 0.0, 1.0])
        right = np.array([1.0, 0.0, 0.0])
        up = np.array([0.0, 1.0, 0.0])
    elif el <= -89.999:
        back = np.array([0.0, 0.0, -1.0])
        right = np.array([1.0, 0.0, 0.0])
        up = np.array([0.0, -1.0, 0.0])
    else:
        back = eye / (np.linalg.norm(eye) + 1e-12)
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(world_up, back)
        right /= np.linalg.norm(right) + 1e-12
        up = np.cross(back, right)
        up /= np.linalg.norm(up) + 1e-12
    c = np.eye(4, dtype=np.float64)
    c[:3, 0] = right
    c[:3, 1] = up
    c[:3, 2] = back
    c[:3, 3] = eye
    return c


def camera_bundle(labels=None, resolution: int = 1024, ortho_scale: float = 1.15,
                  distance: float = 3.0) -> dict:
    labels = list(labels or ALL_LABELS)
    W = H = int(resolution)
    cams = []
    for label in labels:
        C = c2w(label, distance=distance)
        R = C[:3, :3]
        t = C[:3, 3]
        cams.append({
            "label": label,
            "azimuth_deg": view_spec(label)["azimuth_deg"],
            "elevation_deg": view_spec(label)["elevation_deg"],
            "c2w": C.tolist(),
            "w2c": np.linalg.inv(C).tolist(),
            "eye": t.tolist(),
            "right": R[:, 0].tolist(),
            "up": R[:, 1].tolist(),
            "back": R[:, 2].tolist(),
            "view_dir": (-R[:, 2]).tolist(),
        })
    return {
        "convention": "orthographic; canonical Z-up; front=-Y; az CCW around +Z; c2w columns right,up,back; looks along -back",
        "resolution": [W, H],
        "ortho_scale": float(ortho_scale),
        "ortho_width": float(ortho_scale),
        "ortho_height": float(ortho_scale) * H / W,
        "intrinsics": {
            "type": "orthographic",
            "W": W, "H": H,
            "cx": (W - 1) * 0.5, "cy": (H - 1) * 0.5,
            "pixel_size": float(ortho_scale) / W,
            "ortho_scale": float(ortho_scale),
            "focal_length_px": None,
            "note": "u = cx + dot(p-eye,right)/pixel_size; v = cy - dot(p-eye,up)/pixel_size",
        },
        "cameras": cams,
    }


def project_points(points: np.ndarray, camera: dict, resolution: int = 1024,
                   ortho_scale: float = 1.15) -> np.ndarray:
    """Project Nx3 canonical points into pixel coordinates + view depth [u,v,depth]."""
    p = np.asarray(points, dtype=np.float64)
    eye = np.asarray(camera["eye"])
    right = np.asarray(camera["right"])
    up = np.asarray(camera["up"])
    back = np.asarray(camera["back"])
    W = H = resolution
    px = ortho_scale / W
    u = (W - 1) * 0.5 + ((p - eye) @ right) / px
    v = (H - 1) * 0.5 - ((p - eye) @ up) / px
    depth = (p - eye) @ back
    return np.stack([u, v, depth], axis=-1)


def save_camera_bundle(path, labels=None, resolution=1024, ortho_scale=1.15):
    b = camera_bundle(labels=labels, resolution=resolution, ortho_scale=ortho_scale)
    with open(path, "w") as f:
        json.dump(b, f, indent=2)
    return b
