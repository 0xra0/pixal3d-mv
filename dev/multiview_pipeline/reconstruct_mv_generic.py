"""Generic N-view Pixal3D-MV reconstruction (4/8/12 azimuths, optional top/bottom).

Prepares equal-canvas RGBA cutouts from render/refined view PNGs, builds a calibrated
camera bundle JSON, and runs the generic multi-view node added to ComfyUI-Trellis2-GGUF.
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comfy_client import COMFY_ROOT, run_and_collect
from camera import view_spec
from validate_views import segment_image
from fix_export_frame import transform_glb

OUT = Path("/mnt/sata/projects/pixal3d-mv/output/Multiview/helmet")


def make_generic_workflow(views_json: str, seed: int, prefix: str, pipeline_type="1536_cascade",
                          steps=12, texture_size=2048, target_face_num=300000,
                          generate_texture_slat=True, fov_deg=20.0):
    return {
        "1": {"class_type": "Trellis2LoadPixal3DMV_GGUF", "inputs": {
            "model_format": "GGUF Q8_0", "backend": "sdpa", "device": "cuda",
            "low_vram": True, "keep_models_loaded": False}},
        "2": {"class_type": "Trellis2MeshWithVoxelMultiViewGeneric_GGUF", "inputs": {
            "pipeline": ["1", 0], "views_json": views_json, "seed": int(seed),
            "pipeline_type": pipeline_type,
            "sparse_structure_steps": int(steps),
            "sparse_structure_guidance_strength": 7.5,
            "sparse_structure_guidance_rescale": 0.7,
            "sparse_structure_rescale_t": 5.0,
            "shape_steps": int(steps), "shape_guidance_strength": 7.5,
            "shape_guidance_rescale": 0.5, "shape_rescale_t": 3.0,
            "texture_steps": int(steps), "texture_guidance_strength": 1.0,
            "texture_guidance_rescale": 0.0, "texture_rescale_t": 3.0,
            "max_num_tokens": 49152, "sparse_structure_resolution": 32,
            "generate_texture_slat": bool(generate_texture_slat),
            "use_tiled_decoder": True, "fov_deg": float(fov_deg), "mesh_scale": 1.0,
            "front_axis": "z", "blend_temperature": 1.0, "sampler": "euler"}},
        "3": {"class_type": "Trellis2PostProcessAndUnWrapAndRasterizer_GGUF", "inputs": {
            "mesh": ["2", 0], "bvh": ["2", 1],
            "mesh_cluster_threshold_cone_half_angle_rad": 60,
            "mesh_cluster_refine_iterations": 0,
            "mesh_cluster_global_iterations": 1,
            "mesh_cluster_smooth_strength": 1,
            "texture_size": int(texture_size), "remesh": True,
            "remesh_band": 1, "remesh_project": 0,
            "target_face_num": int(target_face_num), "simplify_method": "Cumesh",
            "fill_holes": True, "texture_alpha_mode": "OPAQUE",
            "dual_contouring_resolution": "1024", "double_side_material": False,
            "remove_floaters": True, "bake_on_vertices": False,
            "use_custom_normals": False, "uv_unwrap_method": "Xatlas",
            "remove_inner_faces": True}},
        "4": {"class_type": "Trellis2ExportMesh_GGUF", "inputs": {
            "trimesh": ["3", 0], "filename_prefix": prefix, "file_format": "glb"}},
    }


def prepare_rgba(src: Path, dst: Path, alpha_from_image=True):
    """Write full-canvas RGBA cutout; preserves source framing exactly."""
    arr = np.asarray(Image.open(src).convert("RGBA"))
    if arr[..., 3].min() < 250 and (arr[..., 3] > 127).mean() > 0.01:
        rgba = arr
    else:
        rgb = arr[..., :3]
        m = segment_image(rgb)
        rgba = np.dstack([rgb, (m.astype(np.uint8) * 255)])
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba).save(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--views-dir", required=True)
    ap.add_argument("--labels", default="000,045,090,135,180,225,270,315")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--pipeline-type", default="1536_cascade")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--face-num", type=int, default=300000)
    ap.add_argument("--no-texture", action="store_true")
    ap.add_argument("--camera-distance", type=float, default=None)
    ap.add_argument("--camera-json", required=True)
    ap.add_argument("--source-up", choices=["z", "y"], default="z")
    ap.add_argument("--flip-axis", choices=["x", "y", "z"], required=True)
    a = ap.parse_args()
    labels = a.labels.split(",")
    vd = Path(a.views_dir)
    bundle = json.loads(Path(a.camera_json).read_text())
    if bundle.get("camera_type") != "perspective":
        raise ValueError("Perspective camera bundle required")
    cameras = {c["label"]: c for c in bundle["cameras"]}
    fov = float(bundle["fov_deg"])
    distance = float(bundle["camera_distance"])
    if a.camera_distance is not None and not np.isclose(a.camera_distance, distance):
        raise ValueError("Camera distance mismatch")
    a.camera_distance = distance
    # copy RGBA views into Comfy input dir with absolute paths referenced in views_json
    prep_dir = COMFY_ROOT / "input" / "mv_helmet" / f"generic_{a.tag}"
    prep_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    for lab in labels:
        src = vd / f"view_{lab}.png"
        if not src.exists():
            src = vd / f"{lab}.png"
        if not src.exists():
            raise SystemExit(f"missing view {lab} in {vd}")
        dst = prep_dir / f"view_{lab}.png"
        prepare_rgba(src, dst)
        spec = cameras[lab]
        if not np.isclose(float(spec["distance"]), distance) or not np.isclose(float(spec["fov_deg"]), fov):
            raise ValueError(f"Inconsistent camera {lab}")
        if list(Image.open(src).size) != bundle["resolution"]:
            raise ValueError(f"Image size mismatch {lab}")
        specs.append({"image": str(dst), "label": lab, "azimuth_deg": spec["azimuth_deg"],
                      "elevation_deg": spec["elevation_deg"], "distance": a.camera_distance})
    views_json = json.dumps(specs)
    prefix = f"Multiview/helmet/recon/{a.tag}"
    prompt = make_generic_workflow(views_json, a.seed, prefix, pipeline_type=a.pipeline_type,
                                   steps=a.steps, target_face_num=a.face_num,
                                   generate_texture_slat=not a.no_texture, fov_deg=fov)
    t0 = time.time()
    res = run_and_collect(prompt, OUT / "logs", a.tag, timeout_s=14400)
    wall = time.time() - t0
    glbs = []
    for f in res["files"]:
        fp = Path(f) if Path(f).is_absolute() else (COMFY_ROOT / "output" / f)
        if fp.suffix.lower() == ".glb" and fp.exists():
            glbs.append(fp)
    
    if not glbs:
        raise RuntimeError(f"no GLB produced; files={res['files']}")
    src = max(glbs, key=lambda p: p.stat().st_mtime)
    out_dir = OUT / "recon"; out_dir.mkdir(parents=True, exist_ok=True)
    raw_dst = out_dir / f"{a.tag}_raw.glb"
    dst = out_dir / f"{a.tag}.glb"
    shutil.copy2(src, raw_dst)
    # Correct Pixal3D-MV raw Z-up/flipped export frame to standard glTF Y-up upright.
    fix_meta = transform_glb(str(raw_dst), str(dst), source_up=a.source_up,
                             flip_axis=a.flip_axis, keep_colors=True)
    meta = {"tag": a.tag, "views_dir": str(vd), "labels": labels, "seed": a.seed,
            "pipeline_type": a.pipeline_type, "steps": a.steps,
            "camera_distance": a.camera_distance,
            "face_num": a.face_num, "texture": not a.no_texture,
            "glb": str(dst), "raw_glb": str(raw_dst), "source_glb": str(src),
            "coordinate_fix": fix_meta, "wall_s": wall,
            "prompt_id": res["prompt_id"], "files": res["files"]}
    (out_dir / f"{a.tag}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
