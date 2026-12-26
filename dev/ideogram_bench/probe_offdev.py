"""Temporary probe: log which Linear layers see off-device packed weights at call time."""
import sys

sys.argv = [sys.argv[0], "--steps", "2", "--preset", "turbo", "--seed", "2071",
            "--cond-cache", "/tmp/opencode/cond_2071.pt", "--no-instrument", "--profile-steps",
            "--skip-vae", "--fused-q8", "--gpu-weights", "--out", "/tmp/opencode/p_probe.json"]
import importlib  # noqa: E402

import torch  # noqa: E402
import profile_run as pr  # noqa: E402

gn = importlib.import_module("ComfyUI-GGUF.nodes")
CLS = gn.GGMLOps.Linear
orig = CLS.forward_ggml_cast_weights
SEEN = {}


def probe(self, inp):
    w = getattr(self, "weight", None)
    raw = w if (isinstance(w, torch.Tensor) and w.dtype == torch.uint8) else getattr(w, "data", None)
    if w is not None and getattr(w, "tensor_type", None) == 8 and raw is not None and raw.device != inp.device:
        key = (tuple(getattr(w, "tensor_shape", ())), str(w.device), str(raw.device), str(w.dtype), type(w).__name__)
        SEEN[key] = SEEN.get(key, 0) + 1
    return orig(self, inp)


CLS.forward_ggml_cast_weights = probe
try:
    pr.main()
finally:
    print("=== OFFDEV ===", flush=True)
    for k, v in sorted(SEEN.items(), key=lambda x: -x[1])[:10]:
        print(k, v, flush=True)
