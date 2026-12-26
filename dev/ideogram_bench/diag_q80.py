"""Attribute Q8_0 dequant/transfer time with minimal overhead."""
import sys, time
from collections import Counter
sys.argv = [sys.argv[0], "--steps", "2", "--no-instrument", "--profile-steps", "--seed", "2071",
            "--out", "/tmp/opencode/diag_q80.json"]
import profile_run as pr
import importlib, torch
dq = importlib.import_module("ComfyUI-GGUF.dequant")
ops = importlib.import_module("ComfyUI-GGUF.ops")
STAT = Counter()
orig = dq.dequantize_blocks_Q8_0
def wrapped(blocks, block_size, type_size, dtype=None):
    key = (str(blocks.device), str(dtype))
    t0 = time.perf_counter()
    out = orig(blocks, block_size, type_size, dtype)
    dt = time.perf_counter() - t0
    STAT[('dq', key)] += dt
    STAT[('n', key)] += 1
    STAT[('bytes', key)] += blocks.numel()
    return out
dq.dequantize_blocks_Q8_0 = wrapped
orig_to = ops.GGMLTensor.to
def wrapped_to(self, *args, **kwargs):
    target = args[0] if args else kwargs.get('device')
    key = (str(self.device), str(target), str(getattr(self, 'tensor_type', None)))
    t0 = time.perf_counter()
    out = orig_to(self, *args, **kwargs)
    STAT[('to', key)] += time.perf_counter() - t0
    STAT[('n_to', key)] += 1
    return out
ops.GGMLTensor.to = wrapped_to
try:
    pr.main()
finally:
    print("=== Q8_0 STATS ===", flush=True)
    for k,v in STAT.most_common(30): print(" ",k,round(v,3) if isinstance(v,float) else v,flush=True)
print('=== Q8_0 DEQUANT STATS ===', flush=True)
for k, v in STAT.most_common(30):
    print(' ', k, round(v, 3) if isinstance(v, float) else v, flush=True)
