"""Direct3D-V3 cascade runner for ROCm gfx1030.

Version 1.1 takes BF16 from the checkpoint index at all stages. With older
checkpoints, 512 keeps fp16 while 1024 and 1536 use bf16. fp16 makes x0 run
away to the +1 clamp at those stages; fp32 is safe
but its fa_forward_fp32_k kernel is ~27x slower than the bf16 path on gfx1030.
The DINOv3 encoder also gets an fp32 retry when autocast NaNs it (1024/1536
image sizes).
"""
import json
import os
import resource
import sys
import time
from pathlib import Path

import torch
import trimesh

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "dev" / "d3dv3"), str(_ROOT / "dev" / "torch-rdna2" / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from d3dv3_profiler import ENABLED as PROFILE, RECORDER, install_sparse_mc_hooks  # noqa: E402
from d3dv3_linear import denoiser_linears  # noqa: E402
from d3dv3_context_cache import context_projection_cache, zero_context_attention  # noqa: E402
from d3dv3_attention_layout import packed_window_offsets, separate_window_qkv  # noqa: E402
from d3dv3_encoder_attention import dino_rdna2_sdpa  # noqa: E402
from d3dv3_fused_trunk import fused_trunk  # noqa: E402
from d3dv3_prepared_attention import prepared_attention  # noqa: E402
from d3dv3_sparse_reuse import decoder_modulation_cache, sparse_window_cache  # noqa: E402
from torch_rdna2.adaptive_linear import AdaptiveLinear, adapt_linears  # noqa: E402
install_sparse_mc_hooks()

# Install the native gfx1030 voxelizer before direct3d.pipeline captures
# mesh_patches. This keeps the upstream cascade unchanged while removing both
# the pure-PyTorch SAT path and the DIM^3 dense bool grid.
from cudavoxelize_torch import backend_report, voxelize_patches as _hip_voxelize_patches  # noqa: E402
import direct3d.utils.voxelization as _voxelization  # noqa: E402


def gpu_voxelize(vertices, faces, dim, patch_size):
    vertices = vertices.to(torch.float32).contiguous() * 0.5
    faces = faces.to(device=vertices.device, dtype=torch.int32).contiguous()
    return _hip_voxelize_patches(vertices, faces, dim, patch_size, len(faces))


REFERENCE_VOXELIZER = os.environ.get("PA_D3DV3_VOXELIZER") == "reference"
VOXEL_BACKEND = "reference_pytorch" if REFERENCE_VOXELIZER else "gpu_hip"
if not REFERENCE_VOXELIZER:
    _voxelization.voxelize = gpu_voxelize

from direct3d.pipeline import Direct3DV3Pipeline, RESOLUTIONS, DEFAULT_MAX_TOKENS  # noqa: E402
from direct3d.models import sparse_atten, sparse_dit  # noqa: E402
from direct3d.utils.image import prepare_image  # noqa: E402
from direct3d.utils.mesh import load_coarse  # noqa: E402
from direct3d.utils.voxelization import mesh_patches  # noqa: E402
from direct3d.utils.sparse_mc import sparse_mc_infer  # noqa: E402
from direct3d.schedulers import sample_x0  # noqa: E402

MODEL = str(Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")) / "models/direct3d_v3/Direct3D-V3-1.1")
STAGE_DTYPE = {512: torch.float16, 1024: torch.bfloat16, 1536: torch.bfloat16}


def stage_dtype(stage, model_dtype=None):
    # fp16 at 1024 makes x0 run away to the clamp; fp32 works but its
    # fa_forward_fp32_k<96,16,16> kernel costs ~2.8 s per cross-attention call
    # on gfx1030. bf16 is numerically usable (paired validation: identical
    # silhouette IoU, 0.44% p95 surface deviation) and ~4x faster.
    if stage == 1024 and os.environ.get("PA_D3DV3_1024_DTYPE") == "fp32":
        return torch.float32  # explicit A/B research override
    if model_dtype == torch.bfloat16:
        return torch.bfloat16
    return STAGE_DTYPE[stage]


class StagedPipeline(Direct3DV3Pipeline):
    """Load each denoiser once, in its final dtype, when its stage starts."""

    def _load_stage(self, resolution, folder, checkpoint):
        config = self._read_config(f"{folder}/config.json")
        if config["resolution"] != resolution:
            raise ValueError(f"Expected the {resolution} stage config in {folder}.")
        # Geometry and albedo can share a resolution, but use different files.
        self._stage_files[id(config)] = (checkpoint or f"{folder}/model.safetensors", checkpoint is not None)
        return config, None

    def __init__(self, *args, **kwargs):
        self._stage_files = {}
        super().__init__(*args, **kwargs)

    def load_stage(self, config, dtype):
        from direct3d.models.checkpoint import load_denoiser

        file, wrapped = self._stage_files[id(config)]
        path = file if wrapped else self._model_file(file)
        return load_denoiser(path, config["denoiser"], dtype, allow_wrapped=wrapped)


def linear_context(denoiser, stage, mode, record):
    if mode != "adaptive":
        return denoiser_linears(denoiser, stage, mode)
    weight = next(denoiser.parameters())
    if weight.dtype != torch.bfloat16:
        return denoiser_linears(denoiser, stage, "reference")
    table = os.environ.get("PA_D3DV3_LINEAR_TABLE")
    if not table:
        raise ValueError("PA_D3DV3_LINEAR=adaptive requires PA_D3DV3_LINEAR_TABLE")
    backend = AdaptiveLinear(weight.device, table=table)
    record["adaptive_linear_table"] = backend.table_status
    return adapt_linears(denoiser, backend)


def sample_stage(sampling, step_cb, stage, sample, *args, **kwargs):
    """Capture a prefix of sampling without changing timesteps or step count."""
    trace_dir = os.environ.get("PA_D3DV3_TRACE_DIR")
    if not trace_dir:
        return sample(*args, **kwargs, **sampling)
    trace_steps = int(os.environ.get("PA_D3DV3_TRACE_PREFIX_STEPS", "2"))
    if trace_steps <= 0:
        raise ValueError("The trace prefix must include at least one step")
    prof = torch.profiler.profile(
        activities=(torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA),
        record_shapes=True, profile_memory=True,
    )
    def export_trace():
        nonlocal prof
        profiler = prof
        prof = None
        profiler.stop()
        profiler.export_chrome_trace(str(Path(trace_dir) / f"stage-{stage}.torch.json.gz"))

    def cb(resolution, step, total):
        if step_cb is not None:
            step_cb(resolution, step, total)
        if step == trace_steps:
            RECORDER.timed(f"stage_{stage}_trace_export", export_trace)

    prof.start()
    try:
        result = sample(*args, **kwargs, **dict(sampling, on_sampling_step=cb))
    finally:
        if prof is not None:
            RECORDER.timed(f"stage_{stage}_trace_export", export_trace)
    return result


def local_model_dir(variable):
    value = os.environ.get(variable)
    if value is None:
        return None
    path = Path(value).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise NotADirectoryError(path)
    return str(path)


def checkpoint_dtype(model):
    config = Path(model, "config.json")
    config = json.loads(config.read_text()) if config.is_file() else {}
    index = json.loads(Path(model, config.get("model_index", "model_index.json")).read_text())
    return {"float16": torch.float16, "bfloat16": torch.bfloat16}[index.get("inference_dtype", "float16")]


def run(image_path, coarse_path, out_path, resolution=1536, seed=2026,
        target_faces=None, verbose=True, *, cached_stage=None, sdf_path=None):
    if cached_stage is not None and (cached_stage not in RESOLUTIONS or cached_stage >= resolution):
        raise ValueError("cached_stage must be a cascade stage below the requested resolution")
    run_start = time.perf_counter()
    stages = tuple(s for s in RESOLUTIONS if (cached_stage or 0) < s <= resolution)
    device = torch.device("cuda")
    optimized_1024 = 1024 in stages and os.environ.get("PA_D3DV3_1024_OPTIMIZED") == "1"
    if optimized_1024 and stage_dtype(1024) != torch.bfloat16:
        raise ValueError("PA_D3DV3_1024_OPTIMIZED requires BF16 at 1024")
    encoder_sdpa = os.environ.get("PA_D3DV3_1536_ENCODER_SDPA", "math")
    if encoder_sdpa not in {"math", "rdna2"}:
        raise ValueError(f"Unknown Direct3D-V3 1536 encoder SDPA backend {encoder_sdpa!r}")
    if 1536 in stages and encoder_sdpa == "rdna2" and (
        not torch.version.hip or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1030"
    ):
        raise RuntimeError("Direct3D-V3 RDNA2 encoder SDPA requires gfx1030")
    model = local_model_dir("PA_D3DV3_MODEL_DIR") or MODEL
    model_dtype = checkpoint_dtype(model)
    encoder = local_model_dir("PA_D3DV3_ENCODER_DIR")
    load_mode = os.environ.get("PA_D3DV3_MODEL_LOAD", "eager")
    context_cache_bytes = int(os.environ.get("PA_D3DV3_CONTEXT_CACHE_MIB", "0")) << 20
    if context_cache_bytes < 0:
        raise ValueError("Context cache budget must be nonnegative")
    modulation_cache_bytes = int(os.environ.get("PA_D3DV3_1536_MODULATION_CACHE_MIB", "0")) << 20
    if modulation_cache_bytes < 0:
        raise ValueError("Decoder modulation cache budget must be nonnegative")
    if load_mode == "staged":
        pipe, _ = RECORDER.timed("model_load", StagedPipeline, model, image_encoder=encoder,
                                 torch_dtype=model_dtype, revision=None, local_files_only=True, stages=stages)
    elif load_mode != "eager":
        raise ValueError(f"Unknown Direct3D-V3 model loading policy {load_mode!r}")
    elif cached_stage is None:
        pipe, _ = RECORDER.timed("model_load", Direct3DV3Pipeline.from_pretrained,
                                 model, image_encoder=encoder, torch_dtype=model_dtype,
                                 local_files_only=encoder is not None)
    else:
        pipe, _ = RECORDER.timed(
            "model_load", Direct3DV3Pipeline, model, image_encoder=encoder,
            torch_dtype=model_dtype, revision=None, local_files_only=True, stages=stages)
    mesh, _ = RECORDER.timed("coarse_mesh_load", load_coarse, coarse_path)
    vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device=device)
    faces = torch.tensor(mesh.faces, dtype=torch.int32, device=device)
    # RGBA input expected; skip the (broken-on-ROCm) BiRefNet removal.
    pixels, _ = RECORDER.timed("image_prepare", prepare_image, image_path)
    for stage in stages:
        stage_start = time.perf_counter()
        stage_rec = {"resolution": stage}
        RECORDER.data["stages"].append(stage_rec)
        RECORDER.memory(f"stage_{stage}_start")
        if PROFILE:
            torch.cuda.reset_peak_memory_stats()
        dtype = stage_dtype(stage, model_dtype)
        pipe.dtype = dtype
        config, denoiser = pipe._denoisers[stage]
        if denoiser is None:
            denoiser, secs = RECORDER.timed(f"stage_{stage}_denoiser_load", pipe.load_stage, config, dtype)
            stage_rec["denoiser_load_seconds"] = secs
        elif next(denoiser.parameters()).dtype != dtype:
            if verbose:
                print(f"[stage {stage}] reloading denoiser in {dtype}", flush=True)
            from direct3d.models.checkpoint import load_denoiser
            path = pipe._model_file(f"shape_transformers_{stage}/model.safetensors")
            denoiser, secs = RECORDER.timed(f"stage_{stage}_denoiser_reload",
                                            load_denoiser, path, config["denoiser"], dtype)
            stage_rec["denoiser_reload_seconds"] = secs
            pipe._denoisers[stage] = (config, denoiser)
        denoiser, secs = RECORDER.timed_gpu(f"stage_{stage}_denoiser_to_gpu", denoiser.to, device)
        stage_rec["denoiser_to_gpu_seconds"] = secs
        t0 = time.time()
        patch_size = config["denoiser"]["patch_size"]
        coords, secs = RECORDER.timed_gpu(f"stage_{stage}_voxelization", mesh_patches,
                                      vertices, faces, stage, patch_size, DEFAULT_MAX_TOKENS)
        stage_rec["voxelization_seconds"] = secs
        if REFERENCE_VOXELIZER:
            print("[d3dv3] voxel backend=reference_pytorch (explicit paired-validation mode)",
                  flush=True)
        else:
            backend_report()  # explicit GPU execution evidence per cascade stage
        enc, secs = RECORDER.timed(f"stage_{stage}_encoder_to_gpu", pipe._encoder.to, device)
        stage_rec["encoder_to_gpu_seconds"] = secs
        if dtype == torch.float32:
            enc.float()
        # Keep the encoder autocast in the checkpoint's dtype. Chunk queries for the
        # default PyTorch math backend to bound its attention matrix.
        import torch.nn.functional as _F
        orig_sdpa = _F.scaled_dot_product_attention

        def measure_sdpa(fn, q, k, v, *args, **kwargs):
            if not PROFILE:
                return fn(q, k, v, *args, **kwargs)
            st = torch.cuda.Event(enable_timing=True)
            st.record()
            out = fn(q, k, v, *args, **kwargs)
            en = torch.cuda.Event(enable_timing=True)
            en.record()
            RECORDER.attention(st, en)
            return out

        def chunked_sdpa(q, k, v, *a, **kw):
            if q.dim() == 4 and q.shape[2] > 2048:
                parts = [measure_sdpa(orig_sdpa, q[:, :, i:i+2048], k, v, *a, **kw)
                         for i in range(0, q.shape[2], 2048)]
                return torch.cat(parts, dim=2)
            return measure_sdpa(orig_sdpa, q, k, v, *a, **kw)

        use_rdna2_encoder = stage == 1536 and encoder_sdpa == "rdna2"
        encoder_attention_calls = 0

        def rdna2_sdpa(q, k, v, *args, **kwargs):
            nonlocal encoder_attention_calls
            out = measure_sdpa(dino_rdna2_sdpa, q, k, v, *args, **kwargs)
            encoder_attention_calls += 1
            return out

        _F.scaled_dot_product_attention = rdna2_sdpa if use_rdna2_encoder else chunked_sdpa
        try:
            with torch.autocast("cuda", model_dtype, cache_enabled=False):
                context, secs = RECORDER.timed_gpu(
                    f"stage_{stage}_image_encoding", enc,
                    pixels.to(device), config["image_size"])
                stage_rec["image_encoding_seconds"] = secs
        finally:
            _F.scaled_dot_product_attention = orig_sdpa
        context, secs = RECORDER.timed_gpu(f"stage_{stage}_context_cast", context.to, dtype)
        stage_rec["context_cast_seconds"] = secs
        if use_rdna2_encoder:
            if not encoder_attention_calls:
                raise RuntimeError("DINOv3 did not call the requested RDNA2 encoder SDPA")
            if not torch.isfinite(context).all():
                raise RuntimeError("DINOv3 RDNA2 encoder SDPA produced nonfinite features")
            stage_rec["encoder_sdpa_backend"] = "rdna2"
            stage_rec["encoder_sdpa_calls"] = encoder_attention_calls
            print(f"[d3dv3] encoder SDPA stage={stage} backend=rdna2 calls={encoder_attention_calls}", flush=True)
        elif torch.isnan(context.float()).any():
            _F.scaled_dot_product_attention = chunked_sdpa
            try:
                with torch.autocast("cuda", model_dtype, cache_enabled=False):
                    enc.float()
                    context = enc(pixels.float(), config["image_size"])
            finally:
                _F.scaled_dot_product_attention = orig_sdpa
            context = context.to(dtype)
        _, secs = RECORDER.timed(f"stage_{stage}_encoder_offload", enc.cpu)
        stage_rec["encoder_offload_seconds"] = secs
        stage_rec["encoder_offload_mb"] = sum(
            p.numel() * p.element_size() for p in enc.parameters()) / 1e6 if PROFILE else 0
        linear_mode = os.environ.get("PA_D3DV3_LINEAR", "reference")
        if stage == 1024:
            linear_mode = os.environ.get("PA_D3DV3_1024_LINEAR", linear_mode)
        use_1024_profile = optimized_1024 and stage == 1024
        reuse_zero_context = use_1024_profile or (stage == 1536 and os.environ.get("PA_D3DV3_1536_ZERO_CONTEXT") == "1")
        batch_zero_checks = (stage == 1536 and reuse_zero_context
                             and os.environ.get("PA_D3DV3_1536_BATCH_ZERO_CHECKS") == "1")
        reuse_windows = use_1024_profile or (stage == 1536 and os.environ.get("PA_D3DV3_1536_WINDOW_CACHE") == "1")
        separate_qkv = use_1024_profile or (stage == 1536 and os.environ.get("PA_D3DV3_1536_SEPARATE_QKV") == "1")
        reuse_packed_offsets = stage == 1536 and not separate_qkv and os.environ.get("PA_D3DV3_1536_PACKED_OFFSETS") == "1"
        optimize_trunk = use_1024_profile or (stage == 1536 and os.environ.get("PA_D3DV3_1536_FUSED_TRUNK") == "1")
        prepare_attention = use_1024_profile or (stage == 1536 and os.environ.get("PA_D3DV3_1536_PREPARED_ATTENTION") == "1")
        modulation_budget = modulation_cache_bytes if stage == 1536 else (512 << 20 if use_1024_profile else 0)
        zero_contexts = {} if reuse_zero_context else None
        generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
        with (torch.autocast("cuda", dtype=pipe.dtype),
              linear_context(denoiser, stage, linear_mode, stage_rec) as linear_calls,
              fused_trunk(denoiser, enabled=optimize_trunk) as trunk_stats,
              prepared_attention(denoiser, sparse_atten.flash_attn, enabled=prepare_attention,
                                 budget=context_cache_bytes, zero_contexts=zero_contexts,
                                 native=prepare_attention) as prepared_stats,
              zero_context_attention(denoiser, zero_contexts, wrap_existing=prepare_attention,
                                     batch_checks=batch_zero_checks) as zero_context_stats,
              sparse_window_cache(sparse_dit, enabled=reuse_windows) as window_stats,
              packed_window_offsets(sparse_atten, enabled=reuse_packed_offsets) as packed_offset_stats,
              separate_window_qkv(denoiser, sparse_atten.flash_attn, enabled=separate_qkv) as layout_stats,
              decoder_modulation_cache(denoiser, modulation_budget) as modulation_stats,
              context_projection_cache(denoiser, 0 if prepare_attention else context_cache_bytes,
                                       zero_contexts=zero_contexts) as cache_stats):
            sampling = config["sampling"].copy()
            step_cb = RECORDER.step_callback(stage, time.perf_counter())
            if step_cb is not None:
                sampling["on_sampling_step"] = step_cb
            if (os.environ.get("PA_D3DV3_TORCH_PROFILE") == "1"
                    and stage == int(os.environ.get("PA_D3DV3_PROFILE_STAGE", resolution))):
                sampling["steps"] = int(os.environ.get("PA_D3DV3_PROFILE_STEPS", sampling["steps"]))
                stage_rec["trace_sampling_steps"] = sampling["steps"]
                with torch.profiler.profile(
                    activities=(torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA),
                    record_shapes=True,
                    profile_memory=True,
                ) as prof:
                    sdf, secs = RECORDER.timed_gpu(
                        f"stage_{stage}_denoising", sample_x0, denoiser, coords.int(), context, generator,
                        patch_size=patch_size, resolution=stage, **sampling)
                prof_path = os.environ.get(
                    "PA_D3DV3_TORCH_TRACE", ".benchmarks/phase3_d3dv3_torch_trace.json")
                prof.export_chrome_trace(prof_path)
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30),
                      flush=True)
                print(f"[d3dv3-profile] wrote {prof_path}", flush=True)
            else:
                sdf, secs = sample_stage(
                    sampling, step_cb, stage, RECORDER.timed_gpu,
                    f"stage_{stage}_denoising", sample_x0, denoiser, coords.int(), context, generator,
                    patch_size=patch_size, resolution=stage)
            stage_rec["denoising_seconds"] = secs
        if use_1024_profile:
            stage_rec["optimized_1024"] = True
        if prepare_attention:
            stage_rec["prepared_attention"] = prepared_stats
            print(f"[d3dv3] prepared attention stage={stage} {prepared_stats}", flush=True)
        if optimize_trunk:
            stage_rec["fused_trunk"] = trunk_stats
            print(f"[d3dv3] fused trunk stage={stage} {trunk_stats}", flush=True)
        if separate_qkv:
            stage_rec["separate_window_qkv"] = layout_stats
            print(f"[d3dv3] separate window QKV stage={stage} {layout_stats}", flush=True)
        if reuse_packed_offsets:
            stage_rec["packed_window_offsets"] = packed_offset_stats
            print(f"[d3dv3] packed window offsets stage={stage} {packed_offset_stats}", flush=True)
        if reuse_windows:
            stage_rec["sparse_window_cache"] = window_stats
            print(f"[d3dv3] sparse window cache stage={stage} {window_stats}", flush=True)
        if modulation_budget:
            stage_rec["decoder_modulation_cache"] = modulation_stats
            print(f"[d3dv3] decoder modulation cache stage={stage} {modulation_stats}", flush=True)
        if reuse_zero_context:
            stage_rec["zero_context_attention"] = zero_context_stats
            print(f"[d3dv3] zero-context attention stage={stage} {zero_context_stats}", flush=True)
        if context_cache_bytes and not prepare_attention:
            stage_rec["context_projection_cache"] = cache_stats
            print(f"[d3dv3] cached context projections stage={stage} hits={cache_stats['hits']} "
                  f"bytes={cache_stats['cached_bytes']}", flush=True)
        if linear_mode == "adaptive" and linear_calls:
            print(f"[d3dv3] adaptive linear table={stage_rec['adaptive_linear_table']} "
                  f"calls={sum(linear_calls.values())}", flush=True)
            stage_rec["adaptive_linear_calls"] = dict(linear_calls)
        elif linear_calls:
            print(f"[d3dv3] linear backend=torch_rdna2.widened_bf16_linear mode={linear_mode} "
                  f"calls={sum(linear_calls.values())}",
                  flush=True)
        if PROFILE:
            stage_rec.update(linear_backend=linear_mode,
                             widened_linear_calls=linear_calls if linear_mode in {"widened", "bounded"} else {})
        (vertices, faces), secs = RECORDER.timed_gpu(
            f"stage_{stage}_mesh_extraction", sparse_mc_infer, sdf.float(),
            coords[:, 1:], stage, patch_size, mc_threshold=config["mc_threshold"])
        stage_rec["mesh_extraction_seconds"] = secs
        stage_rec["faces"] = int(len(faces))
        if verbose:
            print(f"[stage {stage}] {time.time()-t0:.0f}s -> {len(faces)} faces", flush=True)
        if load_mode == "staged":
            del denoiser
        else:
            _, secs = RECORDER.timed(f"stage_{stage}_denoiser_offload", denoiser.cpu)
            stage_rec["denoiser_offload_seconds"] = secs
            stage_rec["denoiser_offload_mb"] = sum(
                p.numel() * p.element_size() for p in denoiser.parameters()) / 1e6 if PROFILE else 0
        _, secs = RECORDER.timed(f"stage_{stage}_empty_cache", torch.cuda.empty_cache)
        stage_rec["empty_cache_seconds"] = secs
        RECORDER.memory(f"stage_{stage}_end")
        RECORDER.data["events"][f"stage_{stage}_total"] = time.time() - t0
        if PROFILE:
            stage_rec.update(dtype=str(dtype), tokens=len(coords), sampling=config["sampling"],
                             wall_seconds=time.perf_counter() - stage_start,
                             peak_vram_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_vram_reserved_bytes=torch.cuda.max_memory_reserved())
        if os.environ.get("PA_D3DV3_SAVE_STAGES") == "1":
            stage_out = str(Path(out_path).with_name(
                Path(out_path).stem + f"_stage{stage}.glb"))
            stage_mesh, _ = RECORDER.timed(
                f"stage_{stage}_save",
                lambda: trimesh.Trimesh(vertices.cpu().numpy(), faces.cpu().numpy()))
            stage_mesh.export(stage_out)
            print(f"[d3dv3] saved stage {stage} -> {stage_out}", flush=True)
    out, secs = RECORDER.timed(
        "final_mesh_to_cpu", lambda: trimesh.Trimesh(vertices.cpu().numpy(), faces.cpu().numpy()))
    stage_rec["final_cpu_transfer_seconds"] = secs
    if target_faces:
        out = out.simplify_quadric_decimation(target_faces) if hasattr(out, "simplify_quadric_decimation") else out
    RECORDER.timed("final_export", out.export, out_path)
    print(f"saved {out_path}: {len(out.vertices)} verts / {len(out.faces)} faces "
          f"extents {out.extents.round(3)}", flush=True)
    if PROFILE:
        RECORDER.data.update(wall_seconds=time.perf_counter() - run_start,
                             max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                             cached_stage=cached_stage, coarse_path=str(coarse_path),
                             model_load_policy=load_mode,
                             image_path=str(image_path), seed=seed, model_path=str(Path(model).resolve()),
                             encoder_path=encoder,
                             torch_version=torch.__version__,
                             hip_version=torch.version.hip,
                             gpu=str(torch.cuda.get_device_properties(device)))
        RECORDER.dump()
    if sdf_path is not None:
        torch.save({"coords": coords.cpu(), "sdf": sdf.cpu()}, sdf_path)
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("coarse")
    parser.add_argument("output")
    parser.add_argument("resolution", nargs="?", type=int, choices=RESOLUTIONS, default=1536)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cached-stage", type=int, choices=RESOLUTIONS[:-1])
    parser.add_argument("--sdf-output", type=Path)
    args = parser.parse_args()
    run(args.image, args.coarse, args.output, resolution=args.resolution,
        seed=args.seed, cached_stage=args.cached_stage, sdf_path=args.sdf_output)
