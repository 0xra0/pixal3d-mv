"""Minimal ComfyUI API client + workflow helpers for the Pixal3D-MV pipeline."""
from __future__ import annotations
import json, time, urllib.request, urllib.error, os, sys
from pathlib import Path

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
COMFY_ROOT = Path("/mnt/ssd/ComfyUI")


def _post(path: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(COMFY_URL + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def queue_prompt(prompt: dict, client_id: str = "pixal3d-mv-pipeline") -> str:
    resp = _post("/prompt", {"prompt": prompt, "client_id": client_id})
    if "error" in resp:
        raise RuntimeError(f"ComfyUI rejected prompt: {resp}")
    return resp["prompt_id"]


def history(prompt_id: str) -> dict | None:
    try:
        with urllib.request.urlopen(f"{COMFY_URL}/history/{prompt_id}", timeout=30) as r:
            h = json.load(r)
        return h.get(prompt_id)
    except urllib.error.URLError:
        return None


def wait_for(prompt_id: str, timeout_s: float = 7200, log_every: float = 60) -> dict:
    t0 = time.time()
    last_log = t0
    while True:
        h = history(prompt_id)
        if h is not None:
            status = h.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {status}")
            if status.get("completed") or h.get("outputs"):
                return h
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"prompt {prompt_id} not finished in {timeout_s}s")
        if time.time() - last_log > log_every:
            print(f"[comfy] waiting prompt={prompt_id} elapsed={time.time()-t0:.0f}s", flush=True)
            last_log = time.time()
        time.sleep(2)


def upload_input(src: str | Path, name: str | None = None) -> str:
    """Copy an image into ComfyUI/input and return its relative input name."""
    import shutil
    src = Path(src)
    name = name or src.name
    dst = COMFY_ROOT / "input" / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return name


def make_single_view_workflow(
    image_name: str,
    model_name: str,
    seed: int,
    prefix: str,
    pipeline_type: str = "1536_cascade",
    model_format: str = "GGUF Q8_0",
    sparse_steps: int = 12,
    shape_steps: int = 12,
    texture_steps: int = 12,
    max_num_tokens: int = 49152,
    texture_size: int = 2048,
    target_face_num: int = 300000,
    generate_texture_slat: bool = True,
):
    return {
        "1": {"class_type": "Trellis2LoadImageWithTransparency_GGUF", "inputs": {"image": image_name}},
        "2": {"class_type": "Trellis2PreProcessImage_GGUF", "inputs": {
            "image": ["1", 2], "padding": 0, "remove_background": False}},
        "3": {"class_type": "Trellis2LoadModel_GGUF", "inputs": {
            "modelname": model_name, "model_format": model_format, "backend": "sdpa",
            "device": "cuda", "low_vram": True, "keep_models_loaded": False}},
        "4": {"class_type": "Trellis2MeshWithVoxelGenerator_GGUF", "inputs": {
            "pipeline": ["3", 0], "image": ["2", 0], "seed": int(seed),
            "pipeline_type": pipeline_type,
            "sparse_structure_steps": int(sparse_steps), "shape_steps": int(shape_steps),
            "texture_steps": int(texture_steps), "max_num_tokens": int(max_num_tokens),
            "max_views": 4,
            "sparse_structure_resolution": 32,
            "generate_texture_slat": bool(generate_texture_slat),
            "use_tiled_decoder": True}},
        "5": {"class_type": "Trellis2PostProcessAndUnWrapAndRasterizer_GGUF", "inputs": {
            "mesh": ["4", 0], "bvh": ["4", 1],
            "mesh_cluster_threshold_cone_half_angle_rad": 60,
            "mesh_cluster_refine_iterations": 0,
            "mesh_cluster_global_iterations": 1,
            "mesh_cluster_smooth_strength": 1,
            "texture_size": int(texture_size), "remesh": True,
            "remesh_band": 1, "remesh_project": 0,
            "target_face_num": int(target_face_num), "simplify_method": "Cumesh",
            "fill_holes": True, "texture_alpha_mode": "OPAQUE",
            "dual_contouring_resolution": "1024", "double_side_material": False,
            "remove_floaters": True, "bake_on_vertices": True,
            "use_custom_normals": False, "uv_unwrap_method": "Xatlas",
            "remove_inner_faces": True}},
        "6": {"class_type": "Trellis2ExportMesh_GGUF", "inputs": {
            "trimesh": ["5", 0], "filename_prefix": prefix, "file_format": "glb"}},
    }


def make_mv_workflow(
    front_name: str,
    right_name: str,
    back_name: str,
    left_name: str,
    seed: int,
    prefix: str,
    pipeline_type: str = "1536_cascade",
    model_format: str = "GGUF Q8_0",
    sparse_steps: int = 12,
    shape_steps: int = 12,
    texture_steps: int = 12,
    max_num_tokens: int = 49152,
    texture_size: int = 2048,
    target_face_num: int = 300000,
    generate_texture_slat: bool = True,
):
    # Official camera convention from workflows/03_mesh.json:
    # node 2 (left_image) is az270, node 4 (right_image) is az90.
    return {
        "1": {"class_type": "Trellis2LoadImageWithTransparency_GGUF", "inputs": {"image": front_name}},
        "2": {"class_type": "Trellis2LoadImageWithTransparency_GGUF", "inputs": {"image": left_name}},
        "3": {"class_type": "Trellis2LoadImageWithTransparency_GGUF", "inputs": {"image": back_name}},
        "4": {"class_type": "Trellis2LoadImageWithTransparency_GGUF", "inputs": {"image": right_name}},
        "5": {"class_type": "Trellis2LoadPixal3DMV_GGUF", "inputs": {
            "model_format": model_format, "backend": "sdpa", "device": "cuda",
            "low_vram": True, "keep_models_loaded": False}},
        "6": {"class_type": "Trellis2MeshWithVoxelMultiViewGenerator_GGUF", "inputs": {
            "pipeline": ["5", 0],
            "front_image": ["1", 2], "left_image": ["2", 2],
            "back_image": ["3", 2], "right_image": ["4", 2],
            "seed": int(seed), "pipeline_type": pipeline_type,
            "sparse_structure_steps": int(sparse_steps),
            "sparse_structure_guidance_strength": 7.5,
            "sparse_structure_guidance_rescale": 0.7,
            "sparse_structure_rescale_t": 5.0,
            "shape_steps": int(shape_steps), "shape_guidance_strength": 7.5,
            "shape_guidance_rescale": 0.5, "shape_rescale_t": 3.0,
            "texture_steps": int(texture_steps),
            "texture_guidance_strength": 1.0,
            "texture_guidance_rescale": 0.0, "texture_rescale_t": 3.0,
            "max_num_tokens": int(max_num_tokens), "max_views": 4,
            "sparse_structure_resolution": 32,
            "generate_texture_slat": bool(generate_texture_slat),
            "sparse_structure_guidance_interval_start": 0.6,
            "sparse_structure_guidance_interval_end": 1.0,
            "shape_guidance_interval_start": 0.6,
            "shape_guidance_interval_end": 1.0,
            "texture_guidance_interval_start": 0.6,
            "texture_guidance_interval_end": 0.9,
            "use_tiled_decoder": True, "front_axis": "z", "blend_temperature": 1.0,
            "sparse_structure_sampler": "euler", "shape_sampler": "euler",
            "texture_sampler": "euler"}},
        "7": {"class_type": "Trellis2PostProcessAndUnWrapAndRasterizer_GGUF", "inputs": {
            "mesh": ["6", 0], "bvh": ["6", 1],
            "mesh_cluster_threshold_cone_half_angle_rad": 60,
            "mesh_cluster_refine_iterations": 0,
            "mesh_cluster_global_iterations": 1,
            "mesh_cluster_smooth_strength": 1,
            "texture_size": int(texture_size), "remesh": True,
            "remesh_band": 1, "remesh_project": 0,
            "target_face_num": int(target_face_num), "simplify_method": "Cumesh",
            "fill_holes": True, "texture_alpha_mode": "OPAQUE",
            "dual_contouring_resolution": "1024", "double_side_material": False,
            "remove_floaters": True, "bake_on_vertices": True,
            "use_custom_normals": False, "uv_unwrap_method": "Xatlas",
            "remove_inner_faces": True}},
        "8": {"class_type": "Trellis2ExportMesh_GGUF", "inputs": {
            "trimesh": ["7", 0], "filename_prefix": prefix, "file_format": "glb"}},
    }


def run_and_collect(prompt: dict, out_dir: str | Path, tag: str, timeout_s: float = 7200) -> dict:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pid = queue_prompt(prompt)
    print(f"[{tag}] queued prompt {pid}", flush=True)
    (out_dir / f"{tag}.prompt.json").write_text(json.dumps(prompt, indent=2))
    h = wait_for(pid, timeout_s=timeout_s)
    (out_dir / f"{tag}.history.json").write_text(json.dumps(h, indent=2))
    outputs = h.get("outputs", {})
    files = []
    for node_id, node_out in outputs.items():
        for key, val in node_out.items():
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, str):
                        files.append(item)
            elif isinstance(val, str):
                files.append(val)
    return {"prompt_id": pid, "outputs": outputs, "files": files, "history": h}
