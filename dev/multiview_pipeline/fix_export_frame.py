"""Convert raw Z-up trimesh/Pixal3D GLB coordinates to standard glTF Y-up.

Pixal3D-MV postprocess/export writes Z-up coordinates into a GLB container with
no axis transform.  Standard glTF viewers/Blender assume Y-up and apply
(x, y, z)_gltf -> (x, -z, y)_blender, which lays the mesh down.

Writing g=(x, z, -y) into the GLB makes the standard glTF Y-up importer recover
the intended Z-up canonical coordinates q=(x, y, z).  Optional yaw is applied in
the canonical Z-up frame before conversion.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import trimesh


def transform_glb(src: str, dst: str, source_up: str = "z", yaw_deg: float = 0.0,
                  keep_colors: bool = True, flip_axis: str = None):
    """flip_axis: optional 180-degree rotation around 'x', 'y' or 'z' in the
    source/canonical frame; used to correct Pixal3D-MV export frame inversion."""
    import struct
    data = Path(src).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError("Invalid GLB")
    chunks = []
    offset = 12
    while offset < len(data):
        n, kind = struct.unpack_from("<II", data, offset)
        chunks.append((kind, data[offset+8:offset+8+n]))
        offset += 8+n
    doc = json.loads(chunks[0][1])
    R = np.array([[1,0,0],[0,0,-1],[0,1,0]], dtype=float) if source_up == "y" else np.eye(3)
    if flip_axis:
        D = -np.eye(3)
        D["xyz".index(flip_axis), "xyz".index(flip_axis)] = 1
        R = D @ R
    a = np.radians(yaw_deg)
    R = np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]]) @ R
    R = np.array([[1,0,0],[0,0,1],[0,-1,0]]) @ R
    T = np.eye(4)
    T[:3,:3] = R
    # Preserve scale and position: no hidden normalization.
    for scene in doc["scenes"]:
        roots = scene.get("nodes", [])
        idx = len(doc["nodes"])
        doc["nodes"].append({"name":"Export frame correction","matrix":T.T.flatten().tolist(),"children":roots})
        scene["nodes"] = [idx]
    raw = json.dumps(doc, separators=(",",":")).encode()
    raw += b" " * (-len(raw) % 4)
    body = b"".join(struct.pack("<II",len(b),k)+b for k,b in [(chunks[0][0],raw)]+chunks[1:])
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_bytes(struct.pack("<4sII",b"glTF",2,12+len(body))+body)
    meta = {"source":str(src),"destination":str(dst),"source_up":source_up,
            "flip_axis":flip_axis,"yaw_deg":yaw_deg,"matrix":T.tolist(),
            "normalized":False,"materials_preserved":True}
    Path(str(dst)+".json").write_text(json.dumps(meta,indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--source-up", choices=["y", "z"], default="z")
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--flip-axis", choices=["x", "y", "z"], default=None)
    a = ap.parse_args()
    print(json.dumps(transform_glb(a.src, a.dst, a.source_up, a.yaw, flip_axis=a.flip_axis), indent=2))
