"""Decode one saved Ideogram/Flux2 latent in a fresh process.

CPU FP32 mode (default) is the proven quality-preserving path.
--gpu-vae uses the native RDNA2 FP16 conv2d engine (torch_rdna2) for all
decoder conv layers, explicitly avoiding MIOpen conv2d (which wedges gfx1030
on this stack), plus FP16/FP32 BatchNorm-latent adjustment and PyTorch
attention/norm ops.  Fresh-process execution is required because the denoiser
process retains GPU memory until it exits.
"""
import argparse
import math
import os
import sys
import time

COMFY = "/mnt/ssd/ComfyUI"
SCRIPT_ARGV = list(sys.argv[1:])
GPU_MODE = "--gpu-vae" in SCRIPT_ARGV

sys.argv = [sys.argv[0], "--cache-none"]
if not GPU_MODE:
    sys.argv = [sys.argv[0], "--cache-none", "--disable-smart-memory", "--reserve-vram", "2",
                "--disable-dynamic-vram", "--disable-async-offload", "--disable-pinned-memory",
                "--cpu-vae", "--fp32-vae"]

os.environ["PYTHONPATH"] = f"{COMFY}/.runtime-deps" + (
    ":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
os.environ["LD_LIBRARY_PATH"] = f"{COMFY}/.runtime-deps/llama_cpp/lib:/opt/rocm/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ.setdefault("MIOPEN_FIND_MODE", "3")
os.environ.setdefault("OMP_NUM_THREADS", "8")
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.join(COMFY, ".runtime-deps"))
sys.path.insert(0, "/mnt/sata/projects/pixal3d-mv/dev/torch-rdna2/python")

import numpy as np
import torch
import nodes
from PIL import Image

VAE = "flux2-vae.safetensors"


def _load_vae():
    vae = nodes.VAELoader().load_vae(VAE)[0]
    return vae


def _decode_cpu(vae, samples):
    cpu = torch.device("cpu")
    if getattr(vae, "patcher", None) is not None:
        vae.patcher.load_device = cpu
        vae.patcher.offload_device = cpu
    vae.first_stage_model = vae.first_stage_model.to(cpu)
    vae.device = cpu
    samples = samples.to(cpu)
    with torch.inference_mode():
        img = nodes.VAEDecode().decode(vae, {"samples": samples})[0]
    return img


def _prepare_gpu_native(vae):
    """Move decoder to GPU FP16 and install fail-closed native conv2d patch."""
    import torch.nn.functional as F
    import torch_rdna2 as rd

    fsm = vae.first_stage_model
    fsm = fsm.to("cuda")
    for p in fsm.parameters():
        p.data = p.data.half()
    for name, buf in fsm.named_buffers():
        if "running_" in name or "num_batches" in name:
            continue
        if buf.is_floating_point():
            buf.data = buf.data.half()
    convs = 0
    for m in fsm.modules():
        if isinstance(m, torch.nn.Conv2d):
            m.weight.data = m.weight.data.half().contiguous(memory_format=torch.channels_last)
            if m.bias is not None:
                m.bias.data = m.bias.data.half()
            convs += 1

    orig_conv2d = F.conv2d
    stats = {"native": 0, "fallback": 0}

    def safe_conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        s = (stride, stride) if isinstance(stride, int) else tuple(stride)
        p = (padding, padding) if isinstance(padding, int) else tuple(padding)
        d = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
        eligible = (
            input.is_cuda and input.dtype == torch.float16 and weight.dtype == torch.float16
            and weight.device == input.device and groups == 1
            and s == (1, 1) and d == (1, 1) and weight.ndim == 4
            and weight.shape[2] <= 3 and weight.shape[3] <= 3
            and (bias is None or (bias.dtype == torch.float16 and bias.device == input.device))
        )
        if not eligible:
            stats["fallback"] += 1
            raise RuntimeError(
                "GPU VAE conv2d is not eligible for the native RDNA2 kernel "
                f"(x={tuple(input.shape)}:{input.dtype} w={tuple(weight.shape)}:{weight.dtype} "
                f"s={s} p={p} d={d} g={groups}); refusing MIOpen fallback"
            )
        if not (weight.stride(1) == 1 and all(v > 0 for v in weight.stride())):
            weight = weight.contiguous(memory_format=torch.channels_last)
        stats["native"] += 1
        return rd.fp16_conv2d(input, weight, bias, stride=s, padding=p)

    # Route both the functional module attribute and the alias used by
    # torch.nn.modules.conv._conv_forward.
    F.conv2d = safe_conv2d
    torch.nn.functional.conv2d = safe_conv2d
    return {"fsm": fsm, "convs": convs, "stats": stats, "orig_conv2d": orig_conv2d}


def _restore_gpu_native(state):
    import torch.nn.functional as F
    F.conv2d = state["orig_conv2d"]
    torch.nn.functional.conv2d = state["orig_conv2d"]


def _decode_gpu_prepared(state, samples):
    """Decode one latent with an already-prepared native GPU VAE state."""
    fsm = state["fsm"]
    convs = state["convs"]
    stats = state["stats"]
    with torch.inference_mode():
        z = samples.to("cuda").float()
        bn = getattr(fsm, "bn", None)
        if bn is not None:
            var = bn.running_var.to("cuda").float().view(1, -1, 1, 1)
            mean = bn.running_mean.to("cuda").float().view(1, -1, 1, 1)
            z = z * torch.sqrt(var + bn.eps) + mean
            ps = fsm.ps
            B, C, H, W = z.shape
            c = C // (ps[0] * ps[1])
            z = (z.reshape(B, c, ps[0], ps[1], H, W)
                  .permute(0, 1, 4, 2, 5, 3)
                  .reshape(B, c, H * ps[0], W * ps[1]))
        z = z.half()
        dec = fsm.post_quant_conv(z) if hasattr(fsm, "post_quant_conv") else z
        out = fsm.decoder(dec)
        out = out.float()
        # Same output mapping as ComfyUI VAE.decode: (x + 1) / 2 clamped.
        vae = fsm  # process_output only uses module state independent of wrapper
        out = torch.clamp((out + 1.0) / 2.0, 0.0, 1.0)
        out = out.to(torch.float32)
    return out.permute(0, 2, 3, 1).cpu(), convs, stats


def _decode_gpu_native(vae, samples):
    state = _prepare_gpu_native(vae)
    try:
        return _decode_gpu_prepared(state, samples)
    finally:
        _restore_gpu_native(state)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent")
    ap.add_argument("--out")
    ap.add_argument("--gpu-vae", action="store_true", help="Decode on GPU via native RDNA2 FP16 conv2d")
    ap.add_argument("--worker", action="store_true", help="Persistent GPU VAE worker reading latent/out pairs from stdin")
    a = ap.parse_args(SCRIPT_ARGV)

    if a.worker:
        if not a.gpu_vae:
            sys.exit("--worker requires --gpu-vae")
        free, total = torch.cuda.mem_get_info()
        print(f"[decode] worker init free={free/1024**3:.2f}GiB", flush=True)
        t0 = time.perf_counter()
        vae = _load_vae()
        state = _prepare_gpu_native(vae)
        torch.cuda.synchronize()
        print(f"[decode-worker] ready load={time.perf_counter()-t0:.2f}s "
              f"convs={state['convs']}", flush=True)
        for line in sys.stdin:
            line = line.strip()
            if not line or line == "quit":
                break
            try:
                latent_path, out_path = line.split("\t", 1)
                t1 = time.perf_counter()
                samples = torch.load(latent_path, map_location="cpu", weights_only=True)
                img, convs, stats = _decode_gpu_prepared(state, samples)
                torch.cuda.synchronize()
                if stats["fallback"]:
                    raise RuntimeError(f"native VAE conv fallback={stats['fallback']}")
                arr = (img[0].numpy() * 255).clip(0, 255).astype(np.uint8)
                os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
                Image.fromarray(arr).save(out_path)
                dt = time.perf_counter() - t1
                print(f"[decode] gpu-native convs={convs} executed={stats['native']} "
                      f"fallback={stats['fallback']} time={dt:.2f}s", flush=True)
                print(f"OK\t{dt:.3f}\t{out_path}", flush=True)
            except Exception as exc:
                print(f"ERR\t{type(exc).__name__}: {exc}", flush=True)
                sys.exit(1)
        return

    if not a.latent or not a.out:
        sys.exit("--latent and --out are required unless --worker is used")
    samples = torch.load(a.latent, map_location="cpu", weights_only=True)
    free, total = torch.cuda.mem_get_info()
    print(f"[decode] init free={free/1024**3:.2f}GiB", flush=True)
    t0 = time.perf_counter()
    vae = _load_vae()
    if a.gpu_vae:
        img, convs, stats = _decode_gpu_native(vae, samples)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"[decode] gpu-native convs={convs} executed={stats['native']} "
              f"fallback={stats['fallback']} time={dt:.2f}s", flush=True)
        arr = (img[0].numpy() * 255).clip(0, 255).astype(np.uint8)
    else:
        img = _decode_cpu(vae, samples)
        dt = time.perf_counter() - t0
        print(f"[decode] cpu-fp32 time={dt:.2f}s", flush=True)
        arr = (img[0].detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    Image.fromarray(arr).save(a.out)
    print(f"saved {a.out} shape={arr.shape}", flush=True)


if __name__ == "__main__":
    main()
