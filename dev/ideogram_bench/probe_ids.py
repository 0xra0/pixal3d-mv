"""Temporary probe: map off-device module object ids to qualified names and their patcher."""
import sys

sys.argv = [sys.argv[0], "--steps", "2", "--preset", "turbo", "--seed", "2071",
            "--cond-cache", "/tmp/opencode/cond_2071.pt", "--no-instrument", "--profile-steps",
            "--skip-vae", "--fused-q8", "--gpu-weights", "--out", "/tmp/opencode/p_ids.json"]
import importlib  # noqa: E402

import torch  # noqa: E402
import profile_run as pr  # noqa: E402

gn = importlib.import_module("ComfyUI-GGUF.nodes")
CLS = gn.GGMLOps.Linear
orig = CLS.forward_ggml_cast_weights
OFF = {}

LIVE = []


def probe(self, inp):
    w = getattr(self, "weight", None)
    raw = w if (isinstance(w, torch.Tensor) and w.dtype == torch.uint8) else getattr(w, "data", None)
    if w is not None and getattr(w, "tensor_type", None) == 8 and raw is not None and raw.device != inp.device:
        OFF[id(self)] = OFF.get(id(self), 0) + 1
    return orig(self, inp)


CLS.forward_ggml_cast_weights = probe


def census(tag):
    """Walk every known composition of the model and report Q8_0 residency."""
    out = []
    for patcher in LIVE:
        for n, m in patcher.model.named_modules():
            w = getattr(m, "weight", None)
            if w is not None and getattr(w, "tensor_type", None) == 8:
                out.append((id(m), n, w.device.type))
        break
    return out


pr.main()

print("=== OFFDEV IDS -> NAMES ===", flush=True)
try:
    import comfy.model_management as mm
    ids = set(OFF)
    names = {}
    for lm in mm.current_loaded_models:
        for n, m in lm.model.model.named_modules():
            if id(m) in ids:
                names[id(m)] = n
    named = sorted(names.values())
    print(f"matched {len(names)} of {len(ids)}", flush=True)
    for n in named[:50]:
        print(" ", n, flush=True)
except Exception as exc:
    print("census failed", exc, flush=True)
print("distinct_offdev", len(OFF), "total_calls", sum(OFF.values()), flush=True)
