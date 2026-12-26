"""Temporary probe: which operation moves Q8_0 packed weights back to CPU, and their names."""
import sys
import traceback

sys.argv = [sys.argv[0], "--steps", "2", "--preset", "turbo", "--seed", "2071",
            "--cond-cache", "/tmp/opencode/cond_2071.pt", "--no-instrument", "--profile-steps",
            "--skip-vae", "--fused-q8", "--gpu-weights", "--out", "/tmp/opencode/p_move.json"]
import importlib  # noqa: E402

import torch  # noqa: E402
import profile_run as pr  # noqa: E402

gn = importlib.import_module("ComfyUI-GGUF.nodes")
REPORTS = []
SEEN = set()
CAPTURE = [False]

_orig_setattr = torch.nn.Module.__setattr__


def patched_setattr(self, name, value):
    if (CAPTURE[0] and name in ("weight", "bias") and isinstance(value, torch.Tensor)
            and getattr(value, "tensor_type", None) == 8 and value.device.type != "cuda"):
        key = (id(self), name)
        if key not in SEEN:
            SEEN.add(key)
            tag = getattr(self, "_pa_name", f"{type(self).__name__}@{id(self)}")
            stack = traceback.extract_stack()[:-1]
            REPORTS.append((tag, [f"{f.filename.split('/')[-1]}:{f.name}:{f.lineno}" for f in stack[-6:]]))
    return _orig_setattr(self, name, value)


torch.nn.Module.__setattr__ = patched_setattr

_orig_load = gn.GGUFModelPatcher.load


def tagged_load(self, *a, **kw):
    # tag modules with their qualified names so probe reports are readable
    for n, m in self.model.named_modules():
        try:
            object.__setattr__(m, "_pa_name", n)
        except Exception:
            pass
    CAPTURE[0] = True
    try:
        return _orig_load(self, *a, **kw)
    finally:
        pass


gn.GGUFModelPatcher.load = tagged_load

try:
    pr.main()
finally:
    torch.nn.Module.__setattr__ = _orig_setattr
    print("=== MOVED TO CPU ===", flush=True)
    for tag, stack in REPORTS[:12]:
        print(tag, "|", " <- ".join(stack), flush=True)
    print("distinct_moves", len(REPORTS), flush=True)
