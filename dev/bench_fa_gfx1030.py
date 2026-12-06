#!/usr/bin/env python3
"""Speed + accuracy comparison on gfx1030 (RX 6800) for the pixal3d-mv pipeline:

  1. torch SDPA (native backend PyTorch picks on ROCm)
  2. fable_attn (flash-attention-rdna2, HIP kernels) via flash_attn_func
  3. torch_rdna2 SDPA hook (if the package is importable)

Layouts: ComfyUI uses [B,S,H,D]; fable_attn takes [B,S,H,D] directly.
TFLOP/s = 4*B*H*S^2*D/(2 if causal else 1) / t.
"""
import math, sys, json, os, subprocess
import torch

def tflops(B, H, S, D, t_ms, causal):
    flops = 4.0 * B * H * S * S * D * (0.5 if causal else 1.0)
    return flops / (t_ms * 1e-3) / 1e12

def bench(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters

def ref_attention(q, k, v, scale, causal, chunk=256):
    """Explicit fp32 attention oracle in query blocks (no SDPA backend variance,
    no bool-mask semantics). On gfx1030 a single full fp32 SDPA materializes S*S
    and OOMs, hence chunking. Causal = bottom-right, exact -inf masking."""
    B, S, H, D = q.shape
    qf = q.transpose(1, 2).float()
    kf = k.transpose(1, 2).float()
    vf = v.transpose(1, 2).float()
    outs = []
    for qs in range(0, S, chunk):
        qe = min(qs + chunk, S)
        s = (qf[:, :, qs:qe] @ kf.transpose(-1, -2)) * scale
        if causal:
            g = torch.arange(qs, qe, device=q.device).view(1, 1, qe - qs, 1)
            j = torch.arange(S, device=q.device).view(1, 1, 1, S)
            s = s.masked_fill(j > g, float("-inf"))
        p = s.softmax(-1)
        outs.append((p @ vf).transpose(1, 2))
    return torch.cat(outs, dim=1)

def run_case(B, H, S, D, causal, dtype=torch.float16):
    torch.manual_seed(0)
    q = torch.randn(B, S, H, D, device="cuda", dtype=dtype)
    k = torch.randn(B, S, H, D, device="cuda", dtype=dtype)
    v = torch.randn(B, S, H, D, device="cuda", dtype=dtype)
    scale = 1.0 / math.sqrt(D)
    res = {"case": f"B{B} H{H} S{S} D{D} {'causal' if causal else 'full'} {str(dtype).split('.')[-1]}"}

    # reference in fp32 for accuracy
    with torch.no_grad():
        ref = ref_attention(q, k, v, scale, causal)

    # 1. native SDPA fp16
    def sdpa():
        with torch.no_grad():
            return torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale, is_causal=causal).transpose(1, 2)
    try:
        t = bench(sdpa)
        out = sdpa()
        res["sdpa"] = {"ms": round(t, 3), "tflops": round(tflops(B, H, S, D, t, causal), 2),
                       "max_err_vs_fp32": round(float((out.float() - ref).abs().max()), 6)}
    except Exception as ex:
        res["sdpa"] = {"error": str(ex)[:120]}

    # 2. fable_attn
    try:
        from flash_attn import flash_attn_func
        def fa():
            with torch.no_grad():
                return flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=scale, causal=causal)
        t = bench(fa)
        out = fa()
        res["fable_attn"] = {"ms": round(t, 3), "tflops": round(tflops(B, H, S, D, t, causal), 2),
                             "max_err_vs_fp32": round(float((out.float() - ref).abs().max()), 6)}
    except Exception as ex:
        res["fable_attn"] = {"error": str(ex)[:120]}

    # 3. torch_rdna2 hook
    try:
        import torch_rdna2
        with torch_rdna2.enabled():
            def tr():
                with torch.no_grad():
                    return torch.nn.functional.scaled_dot_product_attention(
                        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale, is_causal=causal).transpose(1, 2)
            t = bench(tr)
            out = tr()
            res["torch_rdna2"] = {"ms": round(t, 3), "tflops": round(tflops(B, H, S, D, t, causal), 2),
                                  "max_err_vs_fp32": round(float((out.float() - ref).abs().max()), 6)}
    except Exception as ex:
        res["torch_rdna2"] = {"error": str(ex)[:120]}

    del q, k, v, ref
    torch.cuda.empty_cache()
    return res

CASES = [
    (2, 24, 4096, 128, False),   # Qwen-Image joint attention-ish
    (2, 24, 4096, 128, True),
    (1, 16, 8192, 128, False),   # long sequence
    (1, 16, 8192, 128, True),
    (4, 10, 1024, 64, True),     # small/fast path (Trellis2-ish D=64)
    (1, 24, 2048, 128, True),
]

def main():
    # One process per case: kernels and allocator state must not leak between cases
    # (same discipline as upstream lab/bench_e2e.py).
    if len(sys.argv) > 2 and sys.argv[1] == "--case":
        B, H, S, D, causal = json.loads(sys.argv[2])
        print(json.dumps(run_case(B, H, S, D, causal), ensure_ascii=False))
        return
    only = sys.argv[1] if len(sys.argv) > 1 else None
    print(f"device: {torch.cuda.get_device_name(0)}  torch {torch.__version__} hip {torch.version.hip}")
    results = []
    for B, H, S, D, causal in CASES:
        if only and only not in f"{B}x{H}x{S}x{D}":
            continue
        out = subprocess.run([sys.executable, os.path.abspath(__file__), "--case",
                              json.dumps([B, H, S, D, causal])],
                             capture_output=True, text=True)
        line = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
        if not line:
            print(f"case B{B} H{H} S{S} D{D} failed: {out.stderr[-300:]}")
            continue
        r = json.loads(line[-1])
        results.append(r)
        print(json.dumps(r, ensure_ascii=False))
    with open("/mnt/sata/projects/pixal3d-mv/dev/bench_results.json", "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)

if __name__ == "__main__":
    main()
