"""Offline autotuner for the repacked Q8_0 GEMM candidate set.

Benchmarks the kernel candidate table on real Ideogram shapes (or shapes passed
with --shapes) and writes the cached dispatch table consumed by
torch_rdna2.gguf_tuned.  Runtime inference never benchmarks.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/mnt/sata/projects/pixal3d-mv/dev/torch-rdna2/python")
import torch  # noqa: E402
from torch_rdna2._loader import load_extension  # noqa: E402
from torch_rdna2.gguf import quantize_q8_1, repack_q8_0  # noqa: E402
from torch_rdna2.gguf_tuned import (  # noqa: E402
    CANDIDATES, KERNEL_VERSION, PACKED_LAYOUT_VERSION, arch_key,
)

DEFAULT_SHAPES = [(4383, 12288, 4608), (4383, 13824, 4608),
                  (4383, 4608, 12288), (4383, 4608, 4608)]
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def make_packed(n: int, k: int, device="cuda") -> torch.Tensor:
    nsub = k // 32
    raw = torch.empty((n * nsub, 34), dtype=torch.uint8, device=device)
    raw[:, :2] = torch.tensor([0x00, 0x3C], dtype=torch.uint8, device=device)  # fp16 1.0
    raw[:, 2:] = torch.randint(0, 256, (n * nsub, 32), dtype=torch.uint8, device=device)
    raw = raw.reshape(-1).contiguous()
    return repack_q8_0(raw, n, k)


def benchmark(op, iters=5, warmup=2):
    for _ in range(warmup):
        op()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(True)
    e1 = torch.cuda.Event(True)
    ts = []
    for _ in range(iters):
        e0.record()
        op()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return min(ts), sorted(ts)[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=None, help="path to JSON list of [M,N,K]")
    ap.add_argument("--dtypes", default="fp32,bf16,fp16")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out", default=str(
        Path("/mnt/sata/projects/pixal3d-mv/dev/torch-rdna2/python/torch_rdna2/data/gguf_tuned_v1.json")))
    a = ap.parse_args()
    shapes = [tuple(s) for s in json.load(open(a.shapes))] if a.shapes else DEFAULT_SHAPES
    dtypes = [d.strip() for d in a.dtypes.split(",") if d.strip()]
    device = torch.device("cuda")
    load_extension()
    decisions = {}
    for m, n, k in shapes:
        packed = make_packed(n, k, device)
        for dt_name in dtypes:
            dt = DTYPES[dt_name]
            x = (torch.randn((m, k), dtype=torch.float32, device=device) * 1.3).to(dt)
            q, ds = quantize_q8_1(x)
            out0 = torch.empty((m, n), dtype=dt, device=device)
            all_ms = {}
            chosen = (None, float("inf"))
            ref = None
            for cid in range(len(CANDIDATES)):
                out = torch.empty((m, n), dtype=dt, device=device)
                op = lambda cid=cid, out=out: torch.ops.torch_rdna2.gguf_gemm_packed_v1(
                    q, ds, packed, out, None, n, k, cid)
                op()
                torch.cuda.synchronize()
                if ref is None:
                    ref = out.clone()
                else:
                    if not torch.equal(out.view(torch.uint8), ref.view(torch.uint8)):
                        raise RuntimeError(f"candidate {cid} is not bit-exact for {m}x{n}x{k} {dt_name}")
                mn, med = benchmark(op, iters=a.iters)
                all_ms[str(cid)] = round(med, 3)
                if med < chosen[1]:
                    chosen = (cid, med)
            key = f"{m}x{n}x{k}:{dt_name}"
            decisions[key] = {"candidate": chosen[0], "ms": round(chosen[1], 3), "all_ms": all_ms}
            print(f"{key}: cand={chosen[0]} ms={chosen[1]:.2f} {all_ms}", flush=True)
            del x, q, ds, out0, ref
            torch.cuda.empty_cache()
        del packed
        torch.cuda.empty_cache()
    data = {
        "schema": 1,
        "arch": arch_key(device),
        "kernel": KERNEL_VERSION,
        "layout": PACKED_LAYOUT_VERSION,
        "candidate_group_m": list(CANDIDATES),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decisions": decisions,
    }
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=1) + "\n")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
