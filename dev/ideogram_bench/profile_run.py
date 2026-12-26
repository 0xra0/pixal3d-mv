"""Reproducible phase-level profiler for local Ideogram 4.6 Dev GGUF on ROCm.

Runs the exact ComfyUI Ideogram 4.6 graph in-process (same GGUF loader, ops,
scheduler, sampler and VAE as the HTTP server) with:

  - wall-clock phase timers (CLIP load, vision/text encode, UNet load,
    denoising steps, VAE load, VAE decode)
  - per-step latent timings
  - GGMLLayer weight-transfer + dequantization instrumentation
  - torch.profiler CPU/HIP kernel attribution on selected steps
  - peak VRAM / RSS / GPU free memory

Usage:
  /mnt/ssd/conda-envs/ComfyUI/bin/python3.12 dev/ideogram_bench/profile_run.py \
      --steps 12 --seed 2071 --ref output/Ideogram46/vampire_dark_lord_helmet_gray.png \
      --out /tmp/opencode/profile_turbo.json
"""

import argparse
import gc
import importlib.util
import json
import math
import os
import resource
import sys
import threading
import time

COMFY = "/mnt/ssd/ComfyUI"
PY = "/mnt/ssd/conda-envs/ComfyUI/bin/python3.12"
os.environ["PYTHONPATH"] = f"{COMFY}/.runtime-deps" + (
    ":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
os.environ["LD_LIBRARY_PATH"] = f"{COMFY}/.runtime-deps/llama_cpp/lib:/opt/rocm/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ.setdefault("MIOPEN_FIND_MODE", "3")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:False")
os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.join(COMFY, ".runtime-deps"))
# Match launch_comfy_qwen.sh / launch_best_cpu_vae.sh before comfy.cli_args parses argv
SCRIPT_ARGV = list(sys.argv[1:])
sys.argv = [sys.argv[0], "--cache-none", "--disable-smart-memory", "--reserve-vram", "2",
            "--disable-dynamic-vram", "--disable-async-offload", "--disable-pinned-memory",
            "--cpu-vae", "--fp32-vae"]

import numpy as np
import torch
import comfy.model_management as mm
import comfy.samplers
import comfy.utils
import nodes
from PIL import Image

from comfy_extras.nodes_ideogram4 import Ideogram4Scheduler
from comfy_extras.nodes_custom_sampler import (
    BasicGuider, CFGOverride, KSamplerSelect, RandomNoise, SamplerCustomAdvanced,
)
from comfy_extras.nodes_flux import EmptyFlux2LatentImage

sys.path.insert(0, os.path.join(COMFY, "custom_nodes"))
import importlib  # noqa: E402
gguf_nodes = importlib.import_module("ComfyUI-GGUF.nodes")
gguf_ops = importlib.import_module("ComfyUI-GGUF.ops")
UnetLoaderGGUF, CLIPLoaderGGUF = gguf_nodes.UnetLoaderGGUF, gguf_nodes.CLIPLoaderGGUF
GGMLLayer = gguf_ops.GGMLLayer


UNET = "ideogram-4.6-dev-Q8_0.gguf"
CLIP = "Qwen3-VL-8B-Instruct-Q8_0.gguf"
VAE = "flux2-vae.safetensors"

QWEN_TEMPLATE = (
    "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, "
    "background), then explain how the user's text instruction should alter or modify the image. Generate a "
    "new image that meets the user's requirements while maintaining consistency with the original input "
    "where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)


def rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


def vram_used_gib():
    """True GPU VRAM occupied (includes GGUF/comfy_aimdo mmap outside PyTorch allocator)."""
    if not torch.cuda.is_available():
        return 0.0
    free, total = torch.cuda.mem_get_info()
    return (total - free) / (1024 ** 3)


class MemWatch(threading.Thread):
    def __init__(self, interval=0.25):
        super().__init__(daemon=True)
        self.interval = interval
        self.done = threading.Event()
        self.peak_vram = 0.0
        self.peak_rss = 0.0

    def run(self):
        while not self.done.is_set():
            self.peak_vram = max(self.peak_vram, vram_used_gib())
            self.peak_rss = max(self.peak_rss, rss_gib())
            self.done.wait(self.interval)


def load_reference(path):
    """Return [1,H,W,3] float tensor in [0,1] as ComfyUI IMAGE (same as LoadImage)."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def vision_resize(image):
    samples = image.movedim(-1, 1)
    scale_by = math.sqrt((384 * 384) / (samples.shape[3] * samples.shape[2]))
    w = round(samples.shape[3] * scale_by)
    h = round(samples.shape[2] * scale_by)
    return comfy.utils.common_upscale(samples, w, h, "area", "disabled").movedim(1, -1)


def encode_conditioning(clip, prompt, ref_image):
    images_vl = [vision_resize(ref_image)]
    text = "Picture 1: <|vision_start|><|image_pad|><|vision_end|>" + prompt
    tokens = clip.tokenize(text, images=images_vl, llama_template=QWEN_TEMPLATE)
    return clip.encode_from_tokens_scheduled(tokens)


def install_gguf_instrumentation(stats):
    """Wrap GGMLLayer.cast_bias_weight to time weight transfer and dequantization."""
    orig = GGMLLayer.cast_bias_weight

    def wrapped(s, *args, **kwargs):
        t0 = time.perf_counter()
        w = s.weight
        qtype = getattr(w, "tensor_type", None)
        target = kwargs.get("device") or (args[0].device if args and isinstance(args[0], torch.Tensor) else None)
        t1 = time.perf_counter()
        result = orig(s, *args, **kwargs)
        t2 = time.perf_counter()
        stats["calls"] += 1
        stats["to_device_s"] += t1 - t0
        stats["dequant_s"] += t2 - t1
        if qtype is not None:
            stats["quantized_calls"] += 1
        if target is not None and hasattr(w, "numel"):
            stats["weight_bytes_est"] += w.numel()  # approx bytes of GGUF weight
        return result

    GGMLLayer.cast_bias_weight = wrapped
    return lambda: setattr(GGMLLayer, "cast_bias_weight", orig)


def profiler_table(prof, top=20):
    events = prof.key_averages()
    def cuda_ms(e):
        return getattr(e, "self_device_time_total", 0.0) / 1000.0
    def cpu_ms(e):
        return getattr(e, "self_cpu_time_total", 0.0) / 1000.0
    gpu = sorted(events, key=cuda_ms, reverse=True)[:top]
    cpu = sorted(events, key=cpu_ms, reverse=True)[:top]
    return {
        "top_gpu": [{"name": e.key, "ms": round(cuda_ms(e), 2), "count": e.count} for e in gpu],
        "top_cpu": [{"name": e.key, "ms": round(cpu_ms(e), 2), "count": e.count} for e in cpu],
        "totals": {
            "gpu_ms": round(sum(cuda_ms(e) for e in events), 2),
            "cpu_ms": round(sum(cpu_ms(e) for e in events), 2),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2071)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--preset", default="turbo", choices=["turbo", "default", "quality"])
    ap.add_argument("--ref", default="output/Ideogram46/vampire_dark_lord_helmet_gray.png")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--profile-steps", type=int, nargs="*", default=[1])
    ap.add_argument("--out", default="/tmp/opencode/ideogram_profile.json")
    ap.add_argument("--image-out", default=None)
    ap.add_argument("--no-instrument", action="store_true")
    ap.add_argument("--vae-gpu", action="store_true", help="Load VAE on GPU instead of CPU")
    ap.add_argument("--skip-vae", action="store_true")
    ap.add_argument("--full-load", action="store_true", help="Force entire GGUF into VRAM (phase-separated)")
    ap.add_argument("--gpu-weights", action="store_true", help="Materialize quantized GGUF weights on GPU once")
    ap.add_argument("--cond-cache", default=None, help="Path to save/load encoded Qwen3-VL conditioning (.pt)")
    ap.add_argument("--fp16-unet", action="store_true", help="Cast Ideogram UNet to FP16 compute (Q8_0 weights unchanged)")
    ap.add_argument("--fused-q8", action="store_true", help="Route Q8_0 Linear layers through fused dequant+GEMM")
    ap.add_argument("--q8-budget-gib", type=float, default=0.0, help="GPU budget for persistent packed Q8_0 weights (0 = module default)")
    ap.add_argument("--fast-attn", action="store_true", help="Use opt-in FP16-compute attention_sub_quad replacement")
    ap.add_argument("--fast-ops", action="store_true", help="Use opt-in fused FP32 pointwise kernels")
    a = ap.parse_args(SCRIPT_ARGV)

    preset = {"turbo": (12, 0.5, 1.75), "default": (20, 0.0, 1.75), "quality": (48, 0.0, 1.5)}[a.preset]
    steps = a.steps or preset[0]
    mu, std = preset[1], preset[2]
    prompt = a.prompt or (
        "Generate a precise orthographic 45-degree rotated view of the exact helmet from the reference image. "
        "Three-quarter front-left view, NOT a front view. Maintain consistent object scale and camera elevation, "
        "uniform diffuse studio lighting, solid neutral gray background, generous empty margins. "
        "No redesign, no checkerboard pattern, no text, no pedestal."
    )

    watch = MemWatch()
    watch.start()
    report = {"config": vars(a), "timings": {}, "step_times": [], "gguf": {}, "profiles": {}}
    t_all = time.perf_counter()

    def mark(name, t0):
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        report["timings"][name] = round(dt, 3)
        print(f"[phase] {name}: {dt:.2f}s  vram={vram_used_gib():.2f}GiB rss={rss_gib():.1f}GiB", flush=True)
        return dt

    # 1. CLIP load + conditioning (or cached conditioning)
    def to_cpu(x):
        if isinstance(x, dict):
            return {k: to_cpu(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(to_cpu(v) for v in x)
        if isinstance(x, torch.Tensor):
            return x.cpu()
        return x

    cond_cpu = None
    if a.cond_cache and os.path.isfile(a.cond_cache):
        t0 = time.perf_counter()
        cond_cpu = torch.load(a.cond_cache, map_location="cpu", weights_only=True)
        mark("cond_cache_load", t0)
    else:
        t0 = time.perf_counter()
        clip = CLIPLoaderGGUF().load_clip(CLIP, "ideogram4")[0]
        mark("clip_load", t0)
        t0 = time.perf_counter()
        ref = load_reference(a.ref)
        cond = encode_conditioning(clip, prompt, ref)
        cond_cpu = to_cpu(cond)
        mark("vision_text_encode", t0)
        if a.cond_cache:
            os.makedirs(os.path.dirname(os.path.abspath(a.cond_cache)), exist_ok=True)
            torch.save(cond_cpu, a.cond_cache)
        del clip, cond
        mm.unload_all_models()
        mm.soft_empty_cache(force=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        report["after_clip_unload_vram_gib"] = round(mm.get_free_memory(torch.device("cuda")) / (1024 ** 3), 3)

    # 2. UNet load
    t0 = time.perf_counter()
    model = UnetLoaderGGUF().load_unet(UNET)[0]
    fq_stats = {}
    cache = None
    if a.fused_q8:
        import fused_q8
        budget = int(a.q8_budget_gib * 1024 ** 3) if a.q8_budget_gib > 0 else fused_q8.DEFAULT_BUDGET_BYTES
        cache = fused_q8.install(gguf_ops, stats=fq_stats, budget_bytes=budget)
        report["fused_q8_installed"] = cache is not None
        report["fused_q8_stats"] = fq_stats
    if a.fast_attn:
        import attention_opt
        attention_opt.install(True)
        report["fast_attn_installed"] = True
    if a.fast_ops:
        import fused_ops
        fused_ops.install(True)
        report["fast_ops_installed"] = True
    if a.fp16_unet:
        model.model.diffusion_model.to(torch.float16)
    if a.full_load or a.gpu_weights:
        model.load(torch.device("cuda"), lowvram_model_memory=1e30, full_load=True)
    # Warm AFTER model.load: the loading pass is what parks packed tensors on CPU,
    # so warming first just gets overwritten. Uploading once here means no step pays.
    if cache is not None:
        resident, moved, skipped = fused_q8.warm(model, gguf_ops)
        report["q8_resident_layers"] = resident
        report["q8_warm_bytes_gib"] = round(moved / 1024 ** 3, 3)
        report["q8_warm_skipped"] = skipped
        report["q8_cache_after_warm"] = cache.status()
    mark("unet_load", t0)
    report["unet_size_gib"] = round(model.size / (1024 ** 3), 3)
    report["unet_lowvram"] = str(mm.lowvram_available)
    report["unet_vram_state"] = str(mm.vram_state)

    stats = {"calls": 0, "quantized_calls": 0, "to_device_s": 0.0, "dequant_s": 0.0, "weight_bytes_est": 0}
    restore = install_gguf_instrumentation(stats) if not a.no_instrument else (lambda: None)

    # 3. Sampling
    pst, mu, std = preset
    sigmas = Ideogram4Scheduler.execute(steps=steps, width=a.size, height=a.size, mu=mu, std=std).args[0]
    latent = EmptyFlux2LatentImage.execute(width=a.size, height=a.size, batch_size=1).args[0]
    noise = RandomNoise.execute(noise_seed=a.seed).args[0]
    sampler = KSamplerSelect.execute(sampler_name="euler").args[0]
    def to_device(x, device):
        if isinstance(x, dict):
            return {k: to_device(v, device) for k, v in x.items()}
        if isinstance(x, torch.Tensor):
            return x.to(device)
        return x

    cond_gpu = to_device(cond_cpu, torch.device("cuda"))
    model = CFGOverride.execute(model, 1.0, 0.7, 1.0).args[0]
    guider = BasicGuider.execute(model, cond_gpu).args[0]

    step_times = []
    apply_counter = {"n": 0}

    def cb(step, x0, x, total=None, **kwargs):
        now = time.perf_counter()
        if hasattr(cb, "last"):
            step_times.append(now - cb.last)
        cb.last = now

    # torch.profiler on selected denoising steps
    orig_apply = guider.model_patcher.model.apply_model

    def profiled_apply(*args, **kwargs):
        idx = apply_counter["n"]
        apply_counter["n"] += 1
        if idx in a.profile_steps:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                acc_events=True,
            ) as prof:
                out = orig_apply(*args, **kwargs)
            report["profiles"][str(idx)] = profiler_table(prof)
            return out
        return orig_apply(*args, **kwargs)

    guider.model_patcher.model.apply_model = profiled_apply
    t0 = time.perf_counter()
    try:
        samples = guider.sample(
            noise.generate_noise(latent), latent["samples"], sampler, sigmas,
            callback=cb, disable_pbar=True, seed=a.seed,
        )
    finally:
        restore()
    mark("denoising", t0)
    report["step_times"] = [round(x, 3) for x in step_times]
    if step_times:
        report["step_median_s"] = round(float(np.median(step_times)), 3)
        report["step_mean_s"] = round(float(np.mean(step_times)), 3)
        report["step_std_s"] = round(float(np.std(step_times)), 3)
    report["fused_q8_stats_final"] = dict(fq_stats)
    if a.fast_attn:
        import attention_opt
        report["fast_attn_stats"] = attention_opt.stats()
    if a.fast_ops:
        import fused_ops
        report["fast_ops_stats"] = fused_ops.stats()
    if cache is not None:
        report["q8_cache_final"] = cache.status()
    report["gguf"] = {
        "calls": stats["calls"],
        "quantized_calls": stats["quantized_calls"],
        "to_device_s": round(stats["to_device_s"], 3),
        "dequant_s": round(stats["dequant_s"], 3),
        "weight_bytes_est_gib": round(stats["weight_bytes_est"] / (1024 ** 3), 3),
    }
    report["peak_vram_alloc_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    report["peak_vram_reserved_gib"] = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)

    # 4. VAE decode
    del profiled_apply, orig_apply, model, guider, cond_gpu, cond_cpu
    mm.unload_all_models()
    mm.soft_empty_cache(force=True)
    gguf_nodes.GGUFModelPatcher.named_modules_to_munmap = {}
    gguf_nodes.GGUFModelPatcher.mmap_released = False
    gc.collect()
    torch.cuda.empty_cache()
    import comfy_aimdo.model_vbar as vbar
    report["aimdo_after_unload"] = str(vbar.vbars_analyze(None))
    print("[phase] after unload vram:", round(vram_used_gib(), 3), "aimdo:", report["aimdo_after_unload"], flush=True)
    if not a.skip_vae:
        t0 = time.perf_counter()
        vae = nodes.VAELoader().load_vae(VAE)[0]
        if a.vae_gpu:
            print("[warn] --vae-gpu in-process is disabled: MIOpen conv2d wedges gfx1030 on this stack; "
                  "use persistent_worker.py --decode-vae --gpu-vae (fresh native-conv process). "
                  "Falling back to CPU FP32 VAE.", flush=True)
        mark("vae_load", t0)
        t0 = time.perf_counter()
        img = nodes.VAEDecode().decode(vae, {"samples": samples})[0]
        mark("vae_decode", t0)
        if a.image_out:
            arr = (img[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            Image.fromarray(arr).save(a.image_out)
            report["image_out"] = a.image_out

    watch.done.set()
    report["peak_vram_thread_gib"] = round(watch.peak_vram, 3)
    report["peak_rss_gib"] = round(max(rss_gib(), watch.peak_rss), 3)
    report["total_s"] = round(time.perf_counter() - t_all, 3)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("step_times",)}, indent=2))
    print("saved:", a.out)


if __name__ == "__main__":
    main()
