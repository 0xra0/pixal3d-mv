"""Temporary probe: per-shape fused GEMM cost and redundant Q8_1 activation quantizes."""
import sys

sys.argv = [sys.argv[0], "--steps", "3", "--preset", "turbo", "--seed", "2071",
            "--cond-cache", "/tmp/opencode/cond_2071.pt", "--no-instrument", "--profile-steps",
            "--skip-vae", "--fused-q8", "--out", "/tmp/opencode/p_shapes.json"]
import time  # noqa: E402

import torch  # noqa: E402
import profile_run as pr  # noqa: E402

sys.path.insert(0, "/mnt/sata/projects/pixal3d-mv/dev/torch-rdna2/python")
import torch_rdna2.gguf as gg  # noqa: E402

STATS = {}
_orig = gg.gguf_linear


def timed(x, raw, kind, shape, bias=None, out_dtype=None):
    key = (int(shape[0]), int(shape[1]), int(x.numel() // shape[1]))
    t0 = time.perf_counter()
    out = _orig(x, raw, kind, shape, bias=bias, out_dtype=out_dtype)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    s = STATS.setdefault(key, {"n": 0, "s": 0.0})
    s["n"] += 1
    s["s"] += dt
    return out


gg.gguf_linear = timed
# fused_q8 bound a direct reference at install time, so repoint the module attr it uses
import fused_q8  # noqa: E402

fused_q8.GK = timed

try:
    pr.main()
finally:
    print("=== PER-SHAPE (N,K,M) — ms/call ===", flush=True)
    total = 0.0
    for (N, K, M), s in sorted(STATS.items(), key=lambda kv: -kv[1]["s"]):
        total += s["s"]
        print(f"N={N:6d} K={K:5d} M={M:5d} calls={s['n']:5d} total={s['s']:7.2f}s "
              f"per_call={s['s']/s['n']*1000:7.2f}ms", flush=True)
    print(f"TOTAL gemm {total:.2f}s over {sum(s['n'] for s in STATS.values())} calls", flush=True)

# count how many Layer calls share the same activation tensor (redundant quantize)
import importlib  # noqa: E402

gn = importlib.import_module("ComfyUI-GGUF.nodes")
CLS = gn.GGMLOps.Linear
seen = {}
orig_fwd = CLS.forward_ggml_cast_weights


def fwd(self, inp):
    seen[id(inp)] = seen.get(id(inp), 0) + 1
    return orig_fwd(self, inp)


CLS.forward_ggml_cast_weights = fwd
print("activation-sharing probe installed (re-run sampling to populate)", flush=True)
