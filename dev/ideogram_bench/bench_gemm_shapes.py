"""Standalone per-shape benchmark of the fused Q8_0 GGUF GEMM kernel."""
import sys, json, time, argparse
sys.path.insert(0, "/mnt/sata/projects/pixal3d-mv/dev/torch-rdna2/python")
import torch
from torch_rdna2.gguf import quantize_q8_1
from torch_rdna2._loader import load_extension

load_extension()

SHAPES = [
    (4383, 12288, 4608, 2, 28.05),
    (4383, 13824, 4608, 1, 31.46),
    (4383, 4608, 12288, 1, 31.17),
    (4383, 4608, 4608, 1, 10.81),
]

def make_raw(N, K, qt, device="cuda"):
    block = 32 if qt in (2, 8) else 256
    size = {2: 18, 8: 34, 12: 144, 13: 176}[qt]
    g = torch.Generator(device=device).manual_seed(1234)
    nb = N * (K // block)
    if qt == 8:
        # random int8 codes + sane fp16 scale
        q = torch.randint(-127, 128, (nb, 32), dtype=torch.int8, device=device)
        sc = (torch.rand((nb, 1), device=device, generator=g) * 0.02 + 0.001).to(torch.float16)
        raw = torch.empty((nb, 34), dtype=torch.uint8, device=device)
        raw[:, :2] = sc.view(torch.uint8).view(nb, 2)
        raw[:, 2:] = q.view(torch.uint8).view(nb, 32)
        return raw.reshape(-1).contiguous()
    elif qt == 2:
        q = torch.randint(0, 16, (nb, 32), dtype=torch.uint8, device=device)
        sc = (torch.rand((nb, 1), device=device, generator=g) * 0.02 + 0.001).to(torch.float16)
        raw = torch.empty((nb, 18), dtype=torch.uint8, device=device)
        raw[:, :2] = sc.view(torch.uint8).view(nb, 2)
        # pack nibbles
        q0 = q[:, :16] & 0x0f
        q1 = q[:, 16:32] & 0x0f
        raw[:, 2:] = (q0 | (q1 << 4))
        return raw.reshape(-1).contiguous()
    raise SystemExit("qt not tested")

def bench(M, N, K, qt=8, iters=10, warmup=3):
    torch.manual_seed(0)
    x = (torch.randn((M, K), dtype=torch.float32, device="cuda") * 1.5).to(torch.bfloat16)
    raw = make_raw(N, K, qt)
    q, ds = quantize_q8_1(x)
    out = torch.empty((M, N), dtype=x.dtype, device="cuda")
    fn = lambda: torch.ops.torch_rdna2.gguf_gemm_v03(q, ds, raw, out, None, qt)
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        ev0.record(); fn(); ev1.record(); torch.cuda.synchronize()
        ts.append(ev0.elapsed_time(ev1))
    ts.sort()
    med = ts[len(ts)//2]
    flops = 2.0*M*N*K
    print(f"qt={qt} M={M:5d} N={N:5d} K={K:5d} median={med:7.2f}ms min={ts[0]:7.2f}ms TOPS={flops/med/1e9:6.2f}", flush=True)
    return med, flops/med/1e9

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--qt", type=int, default=8)
    ap.add_argument("--iters", type=int, default=8)
    a = ap.parse_args()
    for M,N,K,_,_ in SHAPES:
        bench(M,N,K,a.qt,a.iters)
