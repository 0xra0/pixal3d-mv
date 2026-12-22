"""Run SUPRA-Tex texture completion on an existing mesh, standalone.

Uses only the 2.1B completion model (no Qwen material stage): albedo/MRA maps
are supplied from the cutout and the rig's AI-free pbrgen maps, so no 33 GB
Qwen-Image-2.1 download is needed. The mesh must already line up with the
reference image, as Pixal3D/Sprint3D outputs do.

Run from pa.py, in the ComfyUI conda env with the pinned source on PYTHONPATH.
"""

import json
import shutil
import sys
from pathlib import Path

# The vendored SUPRA-Tex source calls utils3d.torch.intrinsics_from_fov_xy,
# which the rig's older site-packages utils3d lacks. Mirror the ComfyUI node's
# _add_runtime_paths() here so direct and pa.py invocations load the bundled
# copy instead of crashing mid-inference in _camera().
_SRC = Path(__file__).resolve().parent / "dev" / "supra" / "comfy"
for _p in (str(_SRC), str(_SRC / "runtime" / "utils3d")):
    if _p not in sys.path:
        sys.path.insert(1, _p)

import numpy as np
import trimesh
from PIL import Image

RESOLUTION = 1024
# Upstream's SupraTexTextureMesh node defaults to the MoGe-estimated horizontal
# FOV. camera.json couples this to distance = 0.5 / tan(fov / 2).
FOV_DEGREES = 49.13
# Sprint3D (and upstream Pixal3D) exports rotate the canonical frame into glTF:
# (x, y, z) -> (x, -z, y). run_completion expects the inverse, i.e. the mesh in
# ComfyUI's Pixal3D frame (Y up, camera on +Z).
CANONICAL_FROM_GLB = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]], dtype=np.float32)


def _project(verts, tan, distance):
    """Project canonical vertices to [0, 1] UV with the camera at +Z, +Y up."""
    depth = np.maximum(distance - verts[:, 2], 1e-6)
    return (0.5 + verts[:, 0] / (2 * tan * depth),
            0.5 - verts[:, 1] / (2 * tan * depth))


def fit_alignment(verts, condition):
    """Scale and translate the mesh so its projected box matches the cutout.

    Upstream's ``alignment='auto'`` rasterizes the silhouette on the GPU and
    searches four yaws; that is too heavy for this standalone path. A bounding
    box fit in the same canonical camera frame captures nearly all of the gain
    for meshes that already face the camera (the Pixal3D/Sprint3D case).
    Returns the aligned vertices and the final silhouette IoU.
    """
    alpha = np.asarray(Image.open(condition).convert("RGBA").getchannel("A"))
    ys, xs = np.where(alpha > 127)
    if not len(xs):
        raise RuntimeError(f"condition image has no foreground: {condition}")
    target = (xs.min() / RESOLUTION, ys.min() / RESOLUTION,
              xs.max() / RESOLUTION, ys.max() / RESOLUTION)
    tan = np.tan(np.deg2rad(FOV_DEGREES) / 2)
    distance = 0.5 / tan
    pivot = (verts.min(axis=0) + verts.max(axis=0)) / 2
    for _ in range(5):
        u, v = _project(verts, tan, distance)
        px, py = (u * RESOLUTION).astype(int), (v * RESOLUTION).astype(int)
        inside = (px >= 0) & (px < RESOLUTION) & (py >= 0) & (py < RESOLUTION)
        if not inside.any():
            break
        box = (px[inside].min() / RESOLUTION, py[inside].min() / RESOLUTION,
               px[inside].max() / RESOLUTION, py[inside].max() / RESOLUTION)
        ratio = max(target[2] - target[0], target[3] - target[1]) / max(
            box[2] - box[0], box[3] - box[1], 1e-6)
        depth = distance - pivot[2]
        shift = np.array([
            ((target[0] + target[2]) - (box[0] + box[2])) / 2 * 2 * tan * depth,
            -((target[1] + target[3]) - (box[1] + box[3])) / 2 * 2 * tan * depth,
            0.0], dtype=np.float32)
        verts = (verts - pivot) * ratio + pivot + shift
        if abs(ratio - 1.0) < 1e-3 and np.abs(shift).max() < 1e-4:
            break
    u, v = _project(verts, tan, distance)
    px, py = (u * RESOLUTION).astype(int), (v * RESOLUTION).astype(int)
    inside = (px >= 0) & (px < RESOLUTION) & (py >= 0) & (py < RESOLUTION)
    splat = np.zeros((RESOLUTION, RESOLUTION), np.uint8)
    splat[py[inside], px[inside]] = 255
    from PIL import ImageFilter
    silhouette = np.asarray(Image.fromarray(splat).filter(ImageFilter.MaxFilter(3))
                            .filter(ImageFilter.MinFilter(3))) > 0
    fg = np.asarray(Image.open(condition).convert("RGBA").getchannel("A").resize(
        (RESOLUTION, RESOLUTION), Image.Resampling.NEAREST)) > 127
    iou = float((silhouette & fg).sum()) / max(float((silhouette | fg).sum()), 1)
    return verts, iou


def load_mesh(glb, out_dir, condition=None):
    """Export a GLB as SUPRA-Tex geometry.npz in the canonical Pixal3D frame.

    Upstream voxelizes into a hard-coded [-0.5, 0.5]^3 AABB and places the
    camera on +Z. GLBs from Sprint3D/Pixal3D need the inverse of the export
    rotation (x, z, -y) before normalization; otherwise the projected silhouette
    does not line up with the condition image and completion textures the wrong
    surface. When ``condition`` is given, also fit silhouette alignment.
    """
    mesh = trimesh.load(glb, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if not len(verts) or not len(faces):
        raise RuntimeError(f"empty mesh in {glb}")
    verts = verts @ CANONICAL_FROM_GLB.T
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    span = float((hi - lo).max())
    if span <= 0:
        raise RuntimeError("degenerate mesh bounds")
    verts = (verts - (lo + hi) / 2) / span
    if condition is not None:
        verts, iou = fit_alignment(verts, condition)
        if iou < 0.5:
            raise RuntimeError(f"mesh silhouette matches the cutout poorly (IoU {iou:.3f}); "
                               "check that the mesh and image are the same object")
        print(f"SUPRA-Tex silhouette IoU: {iou:.3f}", flush=True)
    np.savez_compressed(out_dir / "geometry.npz", verts=verts, faces=faces)
    print(f"SUPRA-Tex mesh: {len(verts):,} vertices, {len(faces):,} faces", flush=True)


def square_rgba(image, path):
    """Fit a cutout into a 1024 square without changing its aspect ratio."""
    src = Image.open(image).convert("RGBA")
    canvas = Image.new("RGBA", (RESOLUTION, RESOLUTION), (255, 255, 255, 0))
    scale = min(RESOLUTION / src.width, RESOLUTION / src.height)
    size = (max(1, round(src.width * scale)), max(1, round(src.height * scale)))
    canvas.alpha_composite(src.resize(size, Image.Resampling.LANCZOS),
                           ((RESOLUTION - size[0]) // 2, (RESOLUTION - size[1]) // 2))
    canvas.save(path)


def square_rgb(image, path):
    """Fit an RGB map into a 1024 square, pad in white."""
    src = Image.open(image).convert("RGB")
    canvas = Image.new("RGB", (RESOLUTION, RESOLUTION), (255, 255, 255))
    scale = min(RESOLUTION / src.width, RESOLUTION / src.height)
    size = (max(1, round(src.width * scale)), max(1, round(src.height * scale)))
    canvas.paste(src.resize(size, Image.Resampling.LANCZOS),
                 ((RESOLUTION - size[0]) // 2, (RESOLUTION - size[1]) // 2))
    canvas.save(path)


def make_mra(roughness, metalness, meta, path):
    """Pack metallic, roughness and foreground coverage into MRA's R, G, B channels.

    Upstream's material adapter and node both use this exact order: R=metallic,
    G=roughness, B=observation coverage. The encoder consumes these as a single
    6-channel observation tensor (albedo RGB + MRA RGB), so swapping R and G
    would silently feed wrong materials to the flow without a shape error.
    """
    m = np.asarray(Image.open(metalness).convert("L").resize((RESOLUTION, RESOLUTION)), dtype=np.float32) / 255
    r = np.asarray(Image.open(roughness).convert("L").resize((RESOLUTION, RESOLUTION)), dtype=np.float32) / 255
    a = np.asarray(meta.convert("RGBA").resize((RESOLUTION, RESOLUTION)), dtype=np.float32)[..., 3:4] / 255
    arr = np.concatenate([m[..., None], r[..., None], a], axis=-1)
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), "RGB").save(path)


def main(glb, image, pbr_dir, output, texture_size, seed, vae_root, pretrained):
    glb, image, pbr_dir, output, vae_root, pretrained = map(Path, (glb, image, pbr_dir, output, vae_root, pretrained))
    work = output.parent / f"{output.stem}_supratex_input"
    if work.exists():
        raise RuntimeError(f"refusing to reuse input directory: {work}")
    work.mkdir(parents=True)
    try:
        meta = Image.open(image).convert("RGBA")
        square_rgba(image, work / "condition_rgba.png")
        load_mesh(glb, work, condition=work / "condition_rgba.png")
        square_rgb(pbr_dir / "base_color.png", work / "albedo.png")
        make_mra(pbr_dir / "roughness.png", pbr_dir / "metalness.png", meta, work / "mra.png")
        # Pixal3D conditioning camera: horizontal FOV in radians, eye at +Z.
        fov = np.deg2rad(FOV_DEGREES)
        camera = {"camera_angle_x": float(fov), "distance": float(0.5 / np.tan(fov / 2)), "mesh_scale": 1.0}
        (work / "camera.json").write_text(json.dumps(camera, indent=2) + "\n", encoding="utf-8")

        # This rig's HIP nvdiffrast build rasterizes nothing, so to_glb bakes an
        # all-black atlas from an otherwise healthy material volume. Install the
        # torch-rdna2 Wave32 GPU UV rasterizer before mesh_export is imported.
        from supra_hip_raster import backend_report, install_fallback
        install_fallback()
        backend_report()

        from supratex.inference.pipeline import run_completion

        checkpoint = pretrained / "completion" / "denoiser_step0030000.safetensors"
        config = pretrained / "completion" / "config.json"
        for path in (checkpoint, config):
            if not path.is_file():
                raise RuntimeError(f"missing SUPRA-Tex weight: {path}")
        print(f"SUPRA-Tex completion: {texture_size}px, seed {seed}", flush=True)
        run_completion(
            input_dir=str(work), output=output,
            model_config=str(config), checkpoint=str(checkpoint), trellis_root=str(vae_root),
            seed=seed, device="cuda", texture_size=texture_size, decimation_target=500000,
            texture_format="png", remove_floaters=False,
        )
        backend_report()  # post-run: confirms the GPU rasterizer was actually called
        print("SUPRA-Tex GLB:", output, flush=True)
    except BaseException:
        # A failed run must not block the next attempt with a stale staging dir.
        # Keep it on success, where it is useful for debugging the inputs.
        shutil.rmtree(work, ignore_errors=True)
        raise


if __name__ == "__main__":
    if len(sys.argv) != 9:
        sys.exit("usage: supra_runner.py <mesh.glb> <image.png> <pbr_dir> <out.glb> "
                 "<texture_size> <seed> <vae_root> <pretrained>")
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4],
         int(sys.argv[5]), int(sys.argv[6]), sys.argv[7], sys.argv[8])
