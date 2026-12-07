"""Direct3D-V3 cascade runner for ROCm gfx1030.

Stage dtypes: 512 keeps fp16 (deterministic here, ~2x faster); 1024 and 1536
run the sparse denoiser in full fp32 — under fp16 autocast their x0 output
runs away to the +1 clamp (nondeterministically), producing degenerate meshes.
The DINOv3 encoder also gets an fp32 retry when autocast NaNs it (1024/1536
image sizes); see pipeline.py patch.
"""
import sys
import time
import torch
import trimesh

from direct3d.pipeline import Direct3DV3Pipeline, RESOLUTIONS, DEFAULT_MAX_TOKENS
from direct3d.utils.image import prepare_image
from direct3d.utils.mesh import load_coarse
from direct3d.utils.voxelization import mesh_patches
from direct3d.utils.sparse_mc import sparse_mc_infer
from direct3d.schedulers import sample_x0

MODEL = "/mnt/ssd/ComfyUI/models/direct3d_v3/Direct3D-V3"
STAGE_DTYPE = {512: torch.float16, 1024: torch.float32, 1536: torch.bfloat16}


def run(image_path, coarse_path, out_path, resolution=1536, seed=2026,
        target_faces=None, verbose=True):
    pipe = Direct3DV3Pipeline.from_pretrained(MODEL)
    device = torch.device("cuda")
    mesh = load_coarse(coarse_path)
    vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device=device)
    faces = torch.tensor(mesh.faces, dtype=torch.int32, device=device)
    # RGBA input expected; skip the (broken-on-ROCm) BiRefNet removal.
    pixels = prepare_image(image_path)
    for stage in RESOLUTIONS:
        if stage > resolution:
            break
        dtype = STAGE_DTYPE[stage]
        pipe.dtype = dtype
        config, denoiser = pipe._denoisers[stage]
        if next(denoiser.parameters()).dtype != dtype:
            if verbose:
                print(f"[stage {stage}] reloading denoiser in {dtype}", flush=True)
            from direct3d.models.checkpoint import load_denoiser
            path = pipe._model_file(f"shape_transformers_{stage}/model.safetensors")
            denoiser = load_denoiser(path, config["denoiser"], dtype)
            pipe._denoisers[stage] = (config, denoiser)
        denoiser.to(device)
        t0 = time.time()
        patch_size = config["denoiser"]["patch_size"]
        coords = mesh_patches(vertices, faces, stage, patch_size, DEFAULT_MAX_TOKENS)
        enc = pipe._encoder.to(device)
        if dtype == torch.float32:
            enc.float()
        # Encoder always runs in fp16 autocast (bf16/fp32 SDPA falls back to the
        # math backend at 1536^2 and materialises a 6+ GB attention matrix).
        # This torch/ROCm build only has the math SDPA backend, so chunk the
        # queries to bound the attention-matrix memory.
        import torch.nn.functional as _F
        orig_sdpa = _F.scaled_dot_product_attention
        def chunked_sdpa(q, k, v, *a, **kw):
            if q.dim() == 4 and q.shape[2] > 2048:
                parts = [orig_sdpa(q[:, :, i:i+2048], k, v, *a, **kw)
                         for i in range(0, q.shape[2], 2048)]
                return torch.cat(parts, dim=2)
            return orig_sdpa(q, k, v, *a, **kw)
        _F.scaled_dot_product_attention = chunked_sdpa
        try:
            with torch.autocast("cuda", torch.float16, cache_enabled=False):
                context = enc(pixels.to(device), config["image_size"])
        finally:
            _F.scaled_dot_product_attention = orig_sdpa
        context = context.to(dtype)
        if torch.isnan(context.float()).any():
            _F.scaled_dot_product_attention = chunked_sdpa
            try:
                with torch.autocast("cuda", torch.float16, cache_enabled=False):
                    enc.float()
                    context = enc(pixels.float(), config["image_size"])
            finally:
                _F.scaled_dot_product_attention = orig_sdpa
            context = context.to(dtype)
        enc.cpu()
        with torch.autocast("cuda", dtype=pipe.dtype):
            sampling = config["sampling"].copy()
            sdf = sample_x0(denoiser, coords.int(), context, seed and
                            torch.Generator(device=device).manual_seed(seed),
                            patch_size=patch_size, resolution=stage, **sampling)
        vertices, faces = sparse_mc_infer(sdf.float(), coords[:, 1:], stage, patch_size,
                                          mc_threshold=config["mc_threshold"])
        if verbose:
            print(f"[stage {stage}] {time.time()-t0:.0f}s -> {len(faces)} faces", flush=True)
        denoiser.cpu()
        torch.cuda.empty_cache()
    out = trimesh.Trimesh(vertices.cpu().numpy(), faces.cpu().numpy())
    if target_faces:
        out = out.simplify_quadric_decimation(target_faces) if hasattr(out, "simplify_quadric_decimation") else out
    out.export(out_path)
    print(f"saved {out_path}: {len(out.vertices)} verts / {len(out.faces)} faces "
          f"extents {out.extents.round(3)}", flush=True)
    return out


if __name__ == "__main__":
    img, coarse, out = sys.argv[1], sys.argv[2], sys.argv[3]
    res = int(sys.argv[4]) if len(sys.argv) > 4 else 1536
    run(img, coarse, out, resolution=res)
