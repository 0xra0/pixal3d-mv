"""Temporary probe: map off-device module ids to qualified names via the live model."""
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
HOLDER = {}


def probe(self, inp):
    w = getattr(self, "weight", None)
    raw = w if (isinstance(w, torch.Tensor) and w.dtype == torch.uint8) else getattr(w, "data", None)
    if w is not None and getattr(w, "tensor_type", None) == 8 and raw is not None and raw.device != inp.device:
        OFF[id(self)] = OFF.get(id(self), 0) + 1
    return orig(self, inp)


CLS.forward_ggml_cast_weights = probe

_orig_unet = pr.UnetLoaderGGUF


class Capture:
    def __call__(self):
        m = _orig_unet()()
        HOLDER["model"] = m[0]
        return m


pr.UnetLoaderGGUF = Capture()

_orig_print = print


def quiet(*a, **k):
    # suppress the giant JSON dump so the probe report stays readable
    if a and isinstance(a[0], str) and a[0].startswith("{"):
        return
    return _orig_print(*a, **k)


pr.print = quiet

try:
    pr.main()
finally:
    _orig_print("=== OFFDEV IDS -> NAMES ===", flush=True)
    model = HOLDER.get("model")
    if model is None:
        _orig_print("no model captured", flush=True)
    else:
        ids = set(OFF)
        names = {}
        for n, m in model.model.named_modules():
            if id(m) in ids:
                names[id(m)] = n
        _orig_print(f"matched {len(names)} of {len(ids)}", flush=True)
        for n in sorted(names.values()):
            _orig_print(" ", n, flush=True)
    _orig_print("distinct_offdev", len(OFF), "total_calls", sum(OFF.values()), flush=True)
