"""Standalone Sprint3D student inference with the rig's Pixal3D BF16 GGUF backend."""

import os
from pathlib import Path

import torch
from PIL import Image
from sprint3d.config import Sampling, stable_fine_shape_seed
from sprint3d.stages import shape, structure
from sprint3d.students.fold import fold_lora
from sprint3d.students.load import (
    FOLD_BF16, PIPELINE_MODEL_KEYS, check_target_modules, load_release, relative_state,
)
from sprint3d.students.lora import apply_lora, bind_lora_state, lora_parameter_names, lora_target_names
from trellis2_gguf.modules.sparse import SparseTensor
from trellis2_gguf.pipelines import Trellis2ImageTo3DPipeline
# The GGUF pipeline looks up the conditioner builder in loaded modules.
from trellis2.pipelines.trellis2_image_to_3d import build_pixal3d_image_cond_model  # noqa: F401

SAMPLING = Sampling()


def student(pipe, name):
    weights = load_release(Path(os.environ["PA_SPRINT3D_ROOT"]) / "students", [name])[name]
    spec = weights.spec
    if spec.model_key != PIPELINE_MODEL_KEYS[name]:
        raise ValueError(f"Wrong Sprint3D base model for {name}: {spec.model_key}")
    model = pipe.models[spec.model_key]
    targets = lora_target_names(model)
    check_target_modules(spec, targets)
    if any(model.get_submodule(key).weight.dtype != torch.bfloat16 for key in targets):
        raise ValueError(f"Sprint3D requires BF16 weights for {name}")
    apply_lora(model, rank=spec.rank, alpha=spec.alpha, init=False)
    state, _ = relative_state(weights.state, lora_parameter_names(model))
    count = bind_lora_state(model, state)
    folded = fold_lora(model) if spec.fold == FOLD_BF16 else 0
    print(f"Sprint3D {name}: {count} tensors, {folded} folded layers, t={spec.steps['t']}")
    return model.eval(), spec.steps


def load_pipeline():
    base = Path(os.environ["COMFY_DIR"]) / "models" / "Pixal3D-GGUF"
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(
        str(base), keep_models_loaded=False, enable_gguf=True, gguf_quant="BF16", isPixal3D=True,
    )
    pipe.low_vram = True
    pipe.cuda()
    return pipe


def official_cond(loader):
    """Load a Pixal3D conditioner with the official parameterless DINO norm.

    Sprint3D's adapters were trained against Pixal3D's released conditioners,
    which end extract_features() with F.layer_norm (no learned DINO affine).
    The multi-view extractor sets this flag in __init__, but the single-image
    extractor built here does not, so force it for every stage.
    """
    model = loader()
    model._pixal3d_official_final_norm = True
    return model


def prepare_image(pipe, path):
    with Image.open(path) as source:
        image = source.convert("RGBA")
    lo, hi = image.getchannel("A").getextrema()
    if lo == 255 or hi <= 204:
        raise ValueError("Sprint3D needs an opaque subject on a transparent background. Use pa.py cutout first.")
    return pipe.preprocess_image(image)


def structure_coords(pipe, image):
    cond = pipe.get_proj_cond_ss([image], image_cond_model=official_cond(pipe.load_pixal3d_image_cond_ss))["cond"]
    pipe.unload_pixal3d_image_cond_ss()
    pipe.load_sparse_structure_model()
    model, steps = student(pipe, "structure")
    noise = structure.initial_noise(pipe.device, SAMPLING.structure_noise_seed)
    z = structure.euler_rollout(model, noise, cond, steps["t"])
    logits = pipe._decode_sparse_structure_rocm_cpu(pipe.models["sparse_structure_decoder"], z)
    del model, cond
    pipe.unload_sparse_structure_model()
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid structure logits")
    ratio = logits.shape[2] // structure.SUPPORT_RESOLUTION
    occupied = torch.nn.functional.max_pool3d((logits > 0).float(), ratio)
    coords = torch.argwhere(occupied)[:, [0, 2, 3, 4]].int()
    if not len(coords):
        raise ValueError("Sprint3D found no occupied voxels")
    print(f"Sprint3D coarse support: {len(coords)} tokens")
    return coords.to(pipe.device)


def shape_step(pipe, model, coords, noise, cond, steps):
    # Use the local sparse tensor class so the GGUF projections preserve the support.
    x = SparseTensor(feats=noise, coords=coords)
    t = steps["t"][0]
    velocity = shape.student_velocity(model, x, t, cond["cond"])
    if velocity.feats.shape != x.feats.shape or not torch.equal(velocity.coords, coords):
        raise ValueError("Sprint3D changed the shape support")
    clean = shape.x0_from_v(x.feats, velocity.feats, t)
    if not torch.isfinite(clean).all():
        raise ValueError("Invalid Sprint3D shape features")
    norm = pipe.shape_slat_normalization
    std = torch.tensor(norm["std"], device=pipe.device)
    mean = torch.tensor(norm["mean"], device=pipe.device)
    return x.replace(clean.float() * std + mean)


def fine_support(pipe, image, coords, resolution):
    cond = pipe.get_proj_cond_shape(official_cond(pipe.load_pixal3d_image_cond_shape_512), [image], coords,
                                    grid_resolution_override=structure.SUPPORT_RESOLUTION)
    pipe.unload_pixal3d_image_cond_shape_512()
    pipe.load_shape_slat_flow_model_512()
    model, steps = student(pipe, "coarse_shape")
    noise = shape.coarse_initial_noise(len(coords), SAMPLING.coarse_noise_seed).to(pipe.device)
    coarse = shape_step(pipe, model, coords, noise, cond, steps)
    del model, cond
    pipe.unload_shape_slat_flow_model_512()
    pipe.load_shape_slat_decoder()
    up = pipe.models["shape_slat_decoder"].upsample(coarse, upsample_times=4)
    pipe.unload_shape_slat_decoder()
    coords, meta = shape.select_fine_support(up, resolution, SAMPLING.hr_max_tokens)
    print(f"Sprint3D fine support: {len(coords)} tokens at {meta['actual_resolution']}")
    return coords, meta["actual_resolution"]


def fine_shape(pipe, image, coords, resolution, seed):
    cond = pipe.get_proj_cond_shape(official_cond(pipe.load_pixal3d_image_cond_shape_1024), [image], coords,
                                    grid_resolution_override=resolution // 16)
    pipe.unload_pixal3d_image_cond_shape_1024()
    pipe.load_shape_slat_flow_model_1024()
    model, steps = student(pipe, "fine_shape")
    noise, _ = shape.fine_initial_noise(len(coords), seed, pipe.device)
    slat = shape_step(pipe, model, coords, noise, cond, steps)
    del model, cond
    pipe.unload_shape_slat_flow_model_1024()
    return slat


def texture(pipe, image, slat, resolution, seed):
    cond = pipe.get_proj_cond_shape(official_cond(pipe.load_pixal3d_image_cond_tex_1024), [image], slat.coords,
                                    grid_resolution_override=resolution // 16)
    pipe.unload_pixal3d_image_cond_tex_1024()
    pipe.load_tex_slat_flow_model_1024()
    model, steps = student(pipe, "texture")
    torch.manual_seed(SAMPLING.texture_seed_base + seed)
    tex = pipe.sample_tex_slat(cond, model, slat, {
        "steps": steps["num_steps"], "rescale_t": SAMPLING.texture_student_rescale_t,
        "guidance_strength": steps["guidance_strength"],
    })
    del model, cond
    pipe.unload_tex_slat_flow_model_1024()
    return tex


def prepare_mesh(mesh, resolution):
    """Hole-fill + narrow-band remesh, as Sprint3D's release does before export.

    The raw decoder output has hundreds of thousands of boundary edges. The
    release runs fill_holes(), builds a BVH, remeshes a narrow band of the
    distance field, then simplifies to 1M faces. We use the stock cumesh
    modules (the patched sprint3d_cumesh/cubvh are not installed here).
    """
    from sprint3d.mesh.bake import geometry_gpu_phase
    from sprint3d.mesh.simplify import mesh_module as pick_mesh_module

    mod = pick_mesh_module(False)  # stock cumesh; patched fast build is absent
    timings = {}
    ctx = geometry_gpu_phase(
        mesh.vertices.float(),
        mesh.faces.int(),
        resolution,
        1_000_000,
        4096,
        mesh_module=mod,
        bvh_cls=mod.cuBVH,
        remesh_divisor=1,
        fast_simplify=False,
        gpu_charts=True,
        timings=timings,
    )
    new_vertices = ctx["new_vertices_cpu"]            # CPU float32 [N,3]
    new_faces = ctx["chart_faces"].cpu().int()         # [M,3], gpu_charts path
    print(f"Sprint3D mesh prep: {timings}", flush=True)
    return new_vertices, new_faces


def export_glb(vertices, faces, colors, path):
    import trimesh

    if not len(faces) or not torch.isfinite(vertices).all():
        raise ValueError("Empty or invalid Sprint3D geometry")
    x, y, z = vertices.unbind(dim=1)
    glb = trimesh.Trimesh(vertices=torch.stack((x, z, -y), dim=1).numpy(),
                          faces=faces.numpy(), vertex_colors=colors, process=False)
    glb.export(path)
    print(f"Sprint3D: {len(glb.vertices):,} vertices, {len(glb.faces):,} triangles")


def sample_colors(mesh, vertices, resolution):
    """Sample the texture volume at the remeshed vertices."""
    if mesh.attrs is None:
        return None
    from rocm_safe_bake import sparse_trilinear_cpu

    attrs = sparse_trilinear_cpu(mesh.attrs, mesh.coords, [resolution] * 3, (vertices + 0.5) * resolution)
    rgb = attrs[:, mesh.layout["base_color"]]
    if not torch.isfinite(rgb).all():
        raise ValueError("Invalid Sprint3D vertex colors")
    return (rgb.clamp(0, 1) * 255).byte().numpy()


@torch.no_grad()
def generate(name, source, output, seed, resolution, geometry_only):
    pipe = load_pipeline()
    image = prepare_image(pipe, source)
    coords = structure_coords(pipe, image)
    coords, resolution = fine_support(pipe, image, coords, resolution)
    slat = fine_shape(pipe, image, coords, resolution, stable_fine_shape_seed(name, seed))
    tex = None if geometry_only else texture(pipe, image, slat, resolution, seed)
    mesh = pipe.decode_latent(slat, tex, resolution, use_tiled=True)[0]
    vertices, faces = prepare_mesh(mesh, resolution)
    colors = sample_colors(mesh, vertices, resolution)
    export_glb(vertices, faces, colors, output)


if __name__ == "__main__":
    import sys

    _, name, source, output, seed, resolution, mode = sys.argv
    generate(name, source, output, int(seed), int(resolution), mode == "geometry")
