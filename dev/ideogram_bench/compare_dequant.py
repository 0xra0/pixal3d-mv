"""Compare eager GGUF dequant path with pre-dequantized-F16 cache on identical Q8_0 weights."""
import sys, os, time, math, gc, json
from collections import Counter
sys.argv = [sys.argv[0], "--steps", "2", "--no-instrument", "--profile-steps", "--seed", "2071",
            "--skip-vae", "--out", "/tmp/opencode/compare_dequant.json"]
import profile_run as pr
import torch, importlib
import comfy.model_management as mm
dq = importlib.import_module("ComfyUI-GGUF.dequant")
ops = importlib.import_module("ComfyUI-GGUF.ops")

orig_dq = dq.dequantize_blocks_Q8_0
STAT = Counter()
def wrapped_dq(blocks, block_size, type_size, dtype=None):
    t0=time.perf_counter(); r=orig_dq(blocks,block_size,type_size,dtype); STAT['dq_s']+=time.perf_counter()-t0
    STAT['dq_n']+=1; STAT['dq_bytes']+=blocks.numel()
    return r
dq.dequantize_blocks_Q8_0 = wrapped_dq

orig_to = ops.GGMLTensor.to
def wrapped_to(self, *args, **kwargs):
    dest=args[0] if args else kwargs.get('device')
    if str(getattr(self,'tensor_type',None))=='8' and str(dest)=='cuda:0' and str(self.device)=='cpu':
        t0=time.perf_counter(); r=orig_to(self,*args,**kwargs); STAT['q80_to_s']+=time.perf_counter()-t0
        STAT['q80_to_n']+=1; STAT['q80_to_bytes']+=self.numel()
        return r
    return orig_to(self,*args,**kwargs)
ops.GGMLTensor.to = wrapped_to

pr.main()
print('=== COMPARE DEQUANT ===',flush=True)
for k,v in STAT.items(): print(k, round(v,3) if isinstance(v,float) else v,flush=True)
