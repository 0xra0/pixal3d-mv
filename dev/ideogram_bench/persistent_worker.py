"""Persistent Ideogram 4.6 inference worker with phase separation and caching.

Opt-in mode. Keeps Q8_0 weights resident in GPU VRAM after the first image,
reuses cached Qwen3-VL conditioning keyed by hashes, and decodes VAE in a
final phase after releasing the transformer.

Usage:
  python dev/ideogram_bench/persistent_worker.py --requests requests.json --out-dir out/
"""
import argparse
import gc
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time

COMFY = "/mnt/ssd/ComfyUI"
PY = "/mnt/ssd/conda-envs/ComfyUI/bin/python3.12"

# Two-stage fresh-process orchestration: when --decode-vae is requested, this
# parent process stays GPU-free, runs the denoising worker as a child (which
# exits and fully releases GPU memory), then decodes each saved latent in its
# own fresh process.  The denoiser retains ~14 GiB until process exit on this
# ROCm stack, so decoding must never share its process.
if "--decode-vae" in sys.argv and os.environ.get("PA_PIPELINE_CHILD") != "1":
    _pipe_t0 = time.perf_counter()
    child_args = [a for a in sys.argv[1:] if a != "--decode-vae"]
    out_dir = None
    for i, arg in enumerate(sys.argv):
        if arg == "--out-dir" and i + 1 < len(sys.argv):
            out_dir = sys.argv[i + 1]
        elif arg.startswith("--out-dir="):
            out_dir = arg.split("=", 1)[1]
    if not out_dir:
        sys.exit("--decode-vae requires --out-dir")
    env = os.environ.copy()
    env["PA_PIPELINE_CHILD"] = "1"
    rc = subprocess.call([PY, os.path.abspath(__file__)] + child_args, env=env)
    if rc != 0:
        sys.exit(rc)
    import json as _json
    report_path = os.path.join(out_dir, "report.json")
    report = _json.load(open(report_path))
    gpu_vae = "--gpu-vae" in sys.argv
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if gpu_vae and report.get("runs"):
        # One persistent native-GPU VAE worker for all latents: model load and
        # FP16 conversion happen once; each decode reuses the resident module.
        worker_cmd = [PY, os.path.join(script_dir, "decode_latent.py"), "--worker", "--gpu-vae"]
        worker = subprocess.Popen(worker_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1)
        ready = False
        for line in worker.stdout:
            print(line.rstrip(), flush=True)
            if "[decode-worker] ready" in line:
                ready = True
                break
        if not ready:
            worker.wait()
            sys.exit("GPU VAE worker failed to start")
        reuse_ok = True
        for run in report.get("runs", []):
            rid = run["request"]
            latent = os.path.join(out_dir, f"latent_{rid:02d}.pt")
            out = os.path.join(out_dir, f"image_{rid:02d}_seed{run['seed']}.png")
            t0 = time.perf_counter()
            worker.stdin.write(f"{latent}\t{out}\n")
            worker.stdin.flush()
            ok = False
            rc = 1
            for line in worker.stdout:
                print(line.rstrip(), flush=True)
                if line.startswith("OK\t"):
                    ok = True
                    rc = 0
                    break
                if line.startswith("ERR\t"):
                    rc = 1
                    break
            run["vae_decode_s"] = round(time.perf_counter() - t0, 3)
            run["image_out"] = out if ok else None
            run["vae_mode"] = "gpu-native-fp16"
            print(f"[vae] {rid}: {run['vae_decode_s']:.2f}s rc={rc} mode={run['vae_mode']} -> {out}", flush=True)
            if not ok:
                reuse_ok = False
                break
        try:
            worker.stdin.write("quit\n")
            worker.stdin.flush()
        except Exception:
            pass
        try:
            worker.wait(timeout=30)
        except Exception:
            worker.kill()
        report["vae_worker_reused"] = reuse_ok
    else:
        for run in report.get("runs", []):
            rid = run["request"]
            latent = os.path.join(out_dir, f"latent_{rid:02d}.pt")
            out = os.path.join(out_dir, f"image_{rid:02d}_seed{run['seed']}.png")
            cmd = [PY, os.path.join(script_dir, "decode_latent.py"),
                   "--latent", latent, "--out", out]
            t0 = time.perf_counter()
            rc = subprocess.call(cmd)
            run["vae_decode_s"] = round(time.perf_counter() - t0, 3)
            run["image_out"] = out if rc == 0 else None
            run["vae_mode"] = "cpu-fp32"
            print(f"[vae] {rid}: {run['vae_decode_s']:.2f}s rc={rc} mode={run['vae_mode']} -> {out}", flush=True)
    report["after_unload_vram_gib"] = 0.0
    report["pipeline_total_s"] = round(time.perf_counter() - _pipe_t0, 3)
    with open(report_path, "w") as f:
        _json.dump(report, f, indent=2)
    print(_json.dumps(report, indent=2), flush=True)
    sys.exit(0)

sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.join(COMFY, ".runtime-deps"))
sys.path.insert(0, os.path.join(COMFY, "custom_nodes"))
SCRIPT_ARGV = list(sys.argv[1:])
sys.argv = [sys.argv[0], "--cache-none", "--disable-smart-memory", "--reserve-vram", "2",
            "--disable-dynamic-vram", "--disable-async-offload", "--disable-pinned-memory",
            "--cpu-vae", "--fp32-vae"]

os.environ["PYTHONPATH"] = f"{COMFY}/.runtime-deps" + (
    ":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
os.environ["LD_LIBRARY_PATH"] = f"{COMFY}/.runtime-deps/llama_cpp/lib:/opt/rocm/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ.setdefault("MIOPEN_FIND_MODE", "3")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:False")

import numpy as np
import torch
import comfy.model_management as mm
import comfy.utils
import nodes
from PIL import Image
from comfy_extras.nodes_ideogram4 import Ideogram4Scheduler
from comfy_extras.nodes_custom_sampler import (
    BasicGuider, CFGOverride, KSamplerSelect, RandomNoise, SamplerCustomAdvanced,
)
from comfy_extras.nodes_flux import EmptyFlux2LatentImage

gguf_nodes = importlib.import_module("ComfyUI-GGUF.nodes")
gguf_ops = importlib.import_module("ComfyUI-GGUF.ops")
UnetLoaderGGUF = gguf_nodes.UnetLoaderGGUF
CLIPLoaderGGUF = gguf_nodes.CLIPLoaderGGUF

UNET = "ideogram-4.6-dev-Q8_0.gguf"
CLIP = "Qwen3-VL-8B-Instruct-Q8_0.gguf"
VAE = "flux2-vae.safetensors"
QWEN_TEMPLATE = (
    "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, "
    "background), then explain how the user's text instruction should alter or modify the image. Generate a "
    "new image that meets the user's requirements while maintaining consistency with the original input "
    "where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
PRESETS = {"turbo": (12, 0.5, 1.75), "default": (20, 0.0, 1.75), "quality": (48, 0.0, 1.5)}


_HASH_CACHE = {}


def sha256_file(path):
    st = os.stat(path)
    key = os.path.abspath(path)
    ent = _HASH_CACHE.get(key)
    if ent and ent[0] == st.st_size and ent[1] == st.st_mtime_ns:
        return ent[2]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _HASH_CACHE[key] = (st.st_size, st.st_mtime_ns, digest)
    return digest


def cond_key(req, model_dir):
    parts = [
        sha256_file(os.path.join(model_dir, "text_encoders", CLIP)),
        sha256_file(req["ref"]),
        req["prompt"],
        QWEN_TEMPLATE,
        str(req.get("size", 1024)),
    ]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:24]


def load_reference(path):
    arr = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def vision_resize(image):
    samples = image.movedim(-1, 1)
    scale_by = (384 * 384 / (samples.shape[3] * samples.shape[2])) ** 0.5
    w, h = round(samples.shape[3] * scale_by), round(samples.shape[2] * scale_by)
    return comfy.utils.common_upscale(samples, w, h, "area", "disabled").movedim(1, -1)


def encode_conditioning(clip, prompt, ref_image):
    images_vl = [vision_resize(ref_image)]
    text = "Picture 1: <|vision_start|><|image_pad|><|vision_end|>" + prompt
    tokens = clip.tokenize(text, images=images_vl, llama_template=QWEN_TEMPLATE)
    return clip.encode_from_tokens_scheduled(tokens)


def to_cpu(x):
    if isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_cpu(v) for v in x)
    if isinstance(x, torch.Tensor):
        return x.cpu()
    return x


def to_device(x, device):
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, device) for v in x)
    if isinstance(x, torch.Tensor):
        return x.to(device)
    return x


def vram_gib():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / (1024 ** 3)


def _read_text(path):
    try:
        with open(path, "r") as f:
            return f.read().strip().replace("\n", " ")
    except Exception:
        return ""


def _host_snapshot():
    snap = {
        "t": round(time.time(), 3),
        "loadavg": _read_text("/proc/loadavg"),
        "pressure_cpu": _read_text("/proc/pressure/cpu"),
        "pressure_io": _read_text("/proc/pressure/io"),
        "pressure_mem": _read_text("/proc/pressure/memory"),
    }
    try:
        import glob
        temps = sorted(glob.glob("/sys/class/drm/card0/device/hwmon/hwmon*/temp1_input"))
        if temps:
            v = _read_text(temps[0])
            if v:
                snap["gpu_temp_c"] = round(int(v) / 1000.0, 1)
    except Exception:
        pass
    snap["sclk"] = _read_text("/sys/class/drm/card0/device/pp_dpm_sclk")
    return snap


def main():
    import fused_q8
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True, help="JSON list of {prompt, ref, seed, preset, steps?, size?}")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-dir", default="/mnt/ssd/ComfyUI/models")
    ap.add_argument("--cache-dir", default="/tmp/opencode/ideogram_cond_cache")
    ap.add_argument("--no-gpu-weights", action="store_true")
    ap.add_argument("--decode-vae", action="store_true")
    ap.add_argument("--fused-q8", action="store_true", help="Use fused Q8_0 dequant+GEMM for Ideogram Linear layers")
    ap.add_argument("--q8-budget-gib", type=float, default=0.0, help="GPU budget for persistent packed Q8_0 weights (0 = default)")
    ap.add_argument("--fast-attn", action="store_true", help="Use opt-in FP16-compute attention_sub_quad replacement")
    ap.add_argument("--gpu-vae", action="store_true", help="Decode VAE in fresh process with native RDNA2 FP16 conv2d")
    ap.add_argument("--fast-ops", action="store_true", help="Use opt-in fused FP32 pointwise kernels")
    ap.add_argument("--dequant-bf16", action="store_true", help="Evaluation: dequantize Q8_0 weights to BF16 on load (no fused Q8 cache)")
    ap.add_argument("--act-mode", choices=["exact", "row", "hybrid"], default="exact", help="Activation quantization mode for fused Q8_0")
    ap.add_argument("--attn-backend", choices=["native", "rocblas"], default="native", help="Attention fast-path backend")
    ap.add_argument("--sync-steps", action="store_true", help="Synchronize GPU at each step callback for true per-step timing")
    a = ap.parse_args(SCRIPT_ARGV)
    os.environ["PA_Q8_ACT_MODE"] = a.act_mode
    if a.attn_backend == "rocblas":
        os.environ["IDEOGRAM_ATTN_NATIVE"] = "0"
    else:
        os.environ.pop("IDEOGRAM_ATTN_NATIVE", None)

    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.cache_dir, exist_ok=True)
    hash_path = os.path.join(a.cache_dir, "file_hashes.json")
    try:
        raw_h = json.load(open(hash_path))
        for k, v in raw_h.items():
            if isinstance(v, list) and len(v) == 3:
                _HASH_CACHE[k] = (v[0], v[1], v[2])
    except Exception:
        pass
    requests = json.load(open(a.requests))
    report = {"runs": [], "config": vars(a)}
    t_all = time.perf_counter()

    # Phase 1: conditioning for all requests, then fully release Qwen3-VL
    t0 = time.perf_counter()
    clip = None
    for req in requests:
        key = cond_key(req, a.model_dir)
        cache_path = os.path.join(a.cache_dir, key + ".pt")
        if os.path.isfile(cache_path):
            continue
        if clip is None:
            clip = CLIPLoaderGGUF().load_clip(CLIP, "ideogram4")[0]
        tc = time.perf_counter()
        cond = encode_conditioning(clip, req["prompt"], load_reference(req["ref"]))
        torch.save(to_cpu(cond), cache_path)
        print(f"[cond] {key} encoded in {time.perf_counter()-tc:.2f}s", flush=True)
        del cond
    if clip is not None:
        del clip
    mm.unload_all_models()
    mm.soft_empty_cache(force=True)
    gc.collect()
    torch.cuda.empty_cache()
    try:
        with open(hash_path, "w") as f:
            json.dump({k: list(v) for k, v in _HASH_CACHE.items()}, f)
    except Exception:
        pass
    report["conditioning_total_s"] = round(time.perf_counter() - t0, 3)
    print(f"[phase] conditioning_all: {report['conditioning_total_s']:.2f}s vram={vram_gib():.2f}GiB", flush=True)

    # Phase 2: load Ideogram Q8_0 once, keep resident for all latents
    t0 = time.perf_counter()
    if a.dequant_bf16:
        if a.fused_q8:
            sys.exit("--dequant-bf16 cannot be combined with --fused-q8")
        model = UnetLoaderGGUF().load_unet(UNET, dequant_dtype="bfloat16")[0]
    else:
        model = UnetLoaderGGUF().load_unet(UNET)[0]
    cache = None
    if a.fast_attn:
        import attention_opt
        attention_opt.install(True)
        report["fast_attn"] = True
    if a.fast_ops:
        import fused_ops
        fused_ops.install(True)
        report["fast_ops"] = True
    if a.fused_q8:
        stats = {}
        budget = int(a.q8_budget_gib * 1024 ** 3) if a.q8_budget_gib > 0 else fused_q8.DEFAULT_BUDGET_BYTES
        cache = fused_q8.install(gguf_ops, stats=stats, budget_bytes=budget)
        report["fused_q8"] = stats
    if not a.no_gpu_weights and cache is None and not a.dequant_bf16:
        model.load(torch.device("cuda"), lowvram_model_memory=1e30, full_load=True)
        report["gpu_weight_tensors"] = 0
    # Warm after load: the loading pass parks packed tensors on CPU, so warming
    # first would be overwritten and every step would pay for the upload.
    if cache is not None:
        resident, moved, skipped = fused_q8.warm(model, gguf_ops)
        report["q8_resident_layers"] = resident
        report["q8_warm_bytes_gib"] = round(moved / 1024 ** 3, 3)
        report["q8_warm_skipped"] = skipped
    mark = mm.get_free_memory(torch.device("cuda")) / (1024 ** 3)
    report["unet_load_s"] = round(time.perf_counter() - t0, 3)
    print(f"[phase] unet_load: {report['unet_load_s']:.2f}s free_vram={mark:.2f}GiB", flush=True)

    latents = []
    for i, req in enumerate(requests):
        key = cond_key(req, a.model_dir)
        cond_cpu = torch.load(os.path.join(a.cache_dir, key + ".pt"), map_location="cpu", weights_only=True)
        cond_gpu = to_device(cond_cpu, torch.device("cuda"))
        preset = req.get("preset", "quality")
        steps = req.get("steps") or PRESETS[preset][0]
        mu, std = PRESETS[preset][1], PRESETS[preset][2]
        sigmas = Ideogram4Scheduler.execute(steps=steps, width=req.get("size", 1024),
                                            height=req.get("size", 1024), mu=mu, std=std).args[0]
        latent = EmptyFlux2LatentImage.execute(width=req.get("size", 1024),
                                                height=req.get("size", 1024), batch_size=1).args[0]
        noise = RandomNoise.execute(noise_seed=req["seed"]).args[0]
        sampler = KSamplerSelect.execute(sampler_name="euler").args[0]
        patch = CFGOverride.execute(model, 1.0, 0.7, 1.0).args[0]
        guider = BasicGuider.execute(patch, cond_gpu).args[0]
        step_times = []
        stall_events = []
        submit_times = []
        cb_last = {"t": time.perf_counter()}
        def cb(step, x0, x, total=None, **kwargs):
            if a.sync_steps:
                torch.cuda.synchronize()
            now = time.perf_counter()
            gap = now - cb_last["t"]
            cb_last["t"] = now
            step_times.append(gap)
            if gap > 8.0:
                ev = {"step": int(step), "gap_s": round(gap, 3)}
                ev.update(_host_snapshot())
                stall_events.append(ev)
                print(f"[stall] step={step} gap={gap:.2f}s load={ev.get('loadavg')} "
                      f"cpu_pressure={ev.get('pressure_cpu')} io_pressure={ev.get('pressure_io')} "
                      f"mem_pressure={ev.get('pressure_mem')} temp={ev.get('gpu_temp_c')}", flush=True)
        orig_apply = guider.model_patcher.model.apply_model
        def timed_apply(*args, **kwargs):
            t_s = time.perf_counter()
            out = orig_apply(*args, **kwargs)
            submit_times.append(time.perf_counter() - t_s)
            return out
        guider.model_patcher.model.apply_model = timed_apply
        print(f"[run] {i} sampling seed={req['seed']} steps={steps} ...", flush=True)
        ts = time.perf_counter()
        try:
            samples = guider.sample(noise.generate_noise(latent), latent["samples"], sampler, sigmas,
                                    callback=cb, disable_pbar=True, seed=req["seed"])
        finally:
            guider.model_patcher.model.apply_model = orig_apply
        dt = time.perf_counter() - ts
        arr = np.asarray(step_times, dtype=np.float64)
        run = {"request": i, "seed": req["seed"], "preset": preset, "steps": steps,
               "total_s": round(dt, 3),
               "step_min_s": round(float(arr.min()), 3) if len(arr) else 0,
               "step_median_s": round(float(np.median(arr)), 3) if len(arr) else 0,
               "step_mean_s": round(float(np.mean(arr)), 3) if len(arr) else 0,
               "step_p95_s": round(float(np.percentile(arr, 95)), 3) if len(arr) else 0,
               "step_max_s": round(float(arr.max()), 3) if len(arr) else 0,
               "step_std_s": round(float(arr.std()), 3) if len(arr) else 0,
               "step_count": int(len(arr)),
               "cpu_submit_ms_median": round(float(np.median(submit_times)) * 1e3, 3) if submit_times else 0,
               "cpu_submit_ms_p95": round(float(np.percentile(submit_times, 95)) * 1e3, 3) if submit_times else 0,
               "cpu_submit_ms_max": round(float(np.max(submit_times)) * 1e3, 3) if submit_times else 0,
               "cpu_submit_times_ms": [round(float(v) * 1e3, 2) for v in submit_times],
               "cpu_submit_count": len(submit_times),
               "stall_events": stall_events,
               "step_times": [round(float(v), 3) for v in arr],
               "peak_vram_gib": round(vram_gib(), 3)}
        report["runs"].append(run)
        print(f"[run] {i} seed={req['seed']} {steps} steps: {dt:.2f}s median={run['step_median_s']:.3f}s vram={run['peak_vram_gib']:.2f}GiB", flush=True)
        latents.append({"samples": samples, "run": run})
        try:
            torch.save(samples, os.path.join(a.out_dir, f"latent_{run['request']:02d}.pt"))
        except Exception:
            pass
        del cond_gpu, guider, patch, samples

    # Phase 3: release Ideogram, then decode VAE in a fresh process.
    # After a long denoise the HIP runtime holds ~13 GiB outside the PyTorch
    # allocator on this stack, so in-process decode OOMs even at 1024x1024.
    for item in latents:
        torch.save(item["samples"], os.path.join(a.out_dir, f"latent_{item['run']['request']:02d}.pt"))
    del latents
    del model
    mm.unload_all_models()
    mm.soft_empty_cache(force=True)
    gguf_nodes.GGUFModelPatcher.named_modules_to_munmap = {}
    gguf_nodes.GGUFModelPatcher.mmap_released = False
    gc.collect()
    torch.cuda.empty_cache()
    report["after_unload_vram_gib"] = round(vram_gib(), 3)
    # Decoding is handled by the fresh-process orchestrator above.

    if cache is not None:
        report["q8_cache_final"] = cache.status()
    if a.fast_attn:
        import attention_opt
        report["fast_attn_stats"] = attention_opt.stats()
    if a.fast_ops:
        import fused_ops
        report["fast_ops_stats"] = fused_ops.stats()
    report["total_s"] = round(time.perf_counter() - t_all, 3)
    with open(os.path.join(a.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
