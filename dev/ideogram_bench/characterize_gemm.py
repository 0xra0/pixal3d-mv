"""Phase-1 workload characterization: instrument gguf_linear in a real denoising step.

Records per-call (M,N,K), GPU event time (quant+gemm), call count, total per shape,
and checks activation-tensor reuse across calls (Q8_1 sharing opportunities).

Run with the ComfyUI python (same environment as profile_run.py):
  /mnt/ssd/conda-envs/ComfyUI/bin/python3.12 dev/ideogram_bench/characterize_gemm.py \
      --steps 3 --cond-cache /tmp/opencode/cond_2071.pt --out /tmp/opencode/gemm_shapes.json
"""
import argparse
import gc
import json
import os
import sys
import time

# Reuse profile_run's environment bootstrap (paths, argv sanitization, imports).
CLI_ARGS = list(sys.argv[1:])
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profile_run as pr  # noqa: E402
sys.argv = [sys.argv[0]] + CLI_ARGS

import torch  # noqa: E402
import comfy.model_management as mm  # noqa: E402
import comfy.samplers  # noqa: E402
from comfy_extras.nodes_ideogram4 import Ideogram4Scheduler  # noqa: E402
from comfy_extras.nodes_custom_sampler import (  # noqa: E402
    BasicGuider, CFGOverride, KSamplerSelect, RandomNoise, SamplerCustomAdvanced,
)
from comfy_extras.nodes_flux import EmptyFlux2LatentImage  # noqa: E402

sys.path.insert(0, "/mnt/sata/projects/pixal3d-mv/dev/torch-rdna2/python")
import torch_rdna2.gguf as gg  # noqa: E402
import fused_q8  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2071)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--preset", default="turbo", choices=["turbo", "default", "quality"])
    ap.add_argument("--cond-cache", default="/tmp/opencode/cond_2071.pt")
    ap.add_argument("--out", default="/tmp/opencode/gemm_shapes.json")
    a = ap.parse_args()

    preset = {"turbo": (12, 0.5, 1.75), "default": (20, 0.0, 1.75), "quality": (48, 0.0, 1.5)}[a.preset]
    steps = a.steps or preset[0]
    mu, std = preset[1], preset[2]
    prompt = (
        "Generate a precise orthographic 45-degree rotated view of the exact helmet from the reference image. "
        "Three-quarter front-left view, NOT a front view. Maintain consistent object scale and camera elevation, "
        "uniform diffuse studio lighting, solid neutral gray background, generous empty margins. "
        "No redesign, no checkerboard pattern, no text, no pedestal."
    )

    cond_cpu = torch.load(a.cond_cache, map_location="cpu", weights_only=True)
    model = pr.UnetLoaderGGUF().load_unet(pr.UNET)[0]

    # Wrap gguf_linear BEFORE fused_q8.install so the closure binds the wrapper.
    records = []
    originals = {"gg": gg.gguf_linear}
    active = {"on": False, "step": -1}

    def timed_linear(x, raw, kind, shape, bias=None, out_dtype=None):
        if not active["on"]:
            return originals["gg"](x, raw, kind, shape, bias=bias, out_dtype=out_dtype)
        N, K = int(shape[0]), int(shape[1])
        M = int(x.numel() // K)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        out = originals["gg"](x, raw, kind, shape, bias=bias, out_dtype=out_dtype)
        ev1.record()
        records.append({
            "step": active["step"], "M": M, "N": N, "K": K,
            "dtype": str(x.dtype), "ptr": x.data_ptr(),
            "out_dtype": str(out.dtype), "bias": bias is not None,
            "ev0": ev0, "ev1": ev1,
        })
        return out

    gg.gguf_linear = timed_linear
    fq_stats = {}
    cache = fused_q8.install(pr.gguf_ops, stats=fq_stats)
    resident, moved, skipped = fused_q8.warm(model, pr.gguf_ops)
    print(f"[warm] resident={resident} gib={moved/1024**3:.3f} skipped={skipped}", flush=True)
    print("[cache]", cache.status(), flush=True)

    pst, mu, std = preset
    sigmas = Ideogram4Scheduler.execute(steps=steps, width=a.size, height=a.size, mu=mu, std=std).args[0]
    latent = EmptyFlux2LatentImage.execute(width=a.size, height=a.size, batch_size=1).args[0]
    noise = RandomNoise.execute(noise_seed=a.seed).args[0]
    sampler = KSamplerSelect.execute(sampler_name="euler").args[0]

    def to_device(x, device):
        if isinstance(x, dict):
            return {k: to_device(v, device) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(to_device(v, device) for v in x)
        if isinstance(x, torch.Tensor):
            return x.to(device)
        return x

    cond_gpu = to_device(cond_cpu, torch.device("cuda"))
    model = CFGOverride.execute(model, 1.0, 0.7, 1.0).args[0]
    guider = BasicGuider.execute(model, cond_gpu).args[0]

    # capture per-step boundaries by wrapping apply_model
    orig_apply = guider.model_patcher.model.apply_model
    step_times = []
    last = {"t": None}

    def apply_model(*args, **kwargs):
        active["step"] += 1
        active["on"] = True
        t0 = time.perf_counter()
        out = orig_apply(*args, **kwargs)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        active["on"] = False
        step_times.append(dt)
        return out

    guider.model_patcher.model.apply_model = apply_model

    t0 = time.perf_counter()
    samples = guider.sample(
        noise.generate_noise(latent), latent["samples"], sampler, sigmas,
        disable_pbar=True, seed=a.seed,
    )
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    print(f"[done] wall={wall:.2f}s steps={[round(x,3) for x in step_times]}", flush=True)

    # collect event timings per step (exclude warmup step 0 if multiple)
    torch.cuda.synchronize()
    by_step = {}
    for r in records:
        by_step.setdefault(r["step"], []).append(r)

    # Aggregate across all captured steps, and report per-step separately
    agg_all = {}
    per_step_summary = {}
    for st, recs in sorted(by_step.items()):
        agg = {}
        total_ms = 0.0
        for r in recs:
            ms = r["ev0"].elapsed_time(r["ev1"])
            total_ms += ms
            key = (r["M"], r["N"], r["K"])
            e = agg.setdefault(key, {"count": 0, "ms": 0.0})
            e["count"] += 1
            e["ms"] += ms
        # activation reuse within step: group by (ptr, shape)
        reuse = {}
        for r in recs:
            k = (r["ptr"], r["M"], r["K"])
            reuse[k] = reuse.get(k, 0) + 1
        shared = {str(k): v for k, v in reuse.items() if v > 1}
        per_step_summary[st] = {
            "calls": len(recs),
            "event_total_ms": round(total_ms, 2),
            "shapes": {str(k): {"count": v["count"], "ms": round(v["ms"], 2)}
                       for k, v in sorted(agg.items(), key=lambda kv: -kv[1]["ms"])},
            "shared_activation_groups": len(shared),
            "shared_activation_calls": sum(shared.values()),
            "shared_activation_redundant_calls": sum(v - 1 for v in shared.values()),
        }
        for k, v in agg.items():
            e = agg_all.setdefault(k, {"count": 0, "ms": 0.0})
            e["count"] += v["count"]
            e["ms"] += v["ms"]

    report = {
        "config": vars(a),
        "warm": {"resident": resident, "bytes": moved, "skipped": skipped},
        "step_times": step_times,
        "per_step": per_step_summary,
        "all_steps_shapes": {
            str(k): {
                "count": v["count"],
                "total_ms": round(v["ms"], 2),
                "per_call_ms": round(v["ms"] / v["count"], 3),
            }
            for k, v in sorted(agg_all.items(), key=lambda kv: -kv[1]["ms"])
        },
        "fused_stats": fq_stats,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"[out] {a.out}", flush=True)
    for st, s in per_step_summary.items():
        print(f"--- step {st}: calls={s['calls']} event_total={s['event_total_ms']}ms "
              f"shared_groups={s['shared_activation_groups']} "
              f"redundant={s['shared_activation_redundant_calls']}", flush=True)


if __name__ == "__main__":
    main()
