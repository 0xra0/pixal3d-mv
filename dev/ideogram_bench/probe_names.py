"""Temporary probe: fully-qualified name + storage identity of off-device Q8_0 Layers."""
import sys

sys.argv = [sys.argv[0], "--steps", "2", "--preset", "turbo", "--seed", "2071",
            "--cond-cache", "/tmp/opencode/cond_2071.pt", "--no-instrument", "--profile-steps",
            "--skip-vae", "--fused-q8", "--gpu-weights", "--out", "/tmp/opencode/p_names.json"]
import importlib  # noqa: E402

import torch  # noqa: E402
import profile_run as pr  # noqa: E402

gn = importlib.import_module("ComfyUI-GGUF.nodes")
CLS = gn.GGMLOps.Linear
orig = CLS.forward_ggml_cast_weights
CALLS = {}
FIRST = {}


def probe(self, inp):
    w = getattr(self, "weight", None)
    raw = w if (isinstance(w, torch.Tensor) and w.dtype == torch.uint8) else getattr(w, "data", None)
    if w is not None and getattr(w, "tensor_type", None) == 8 and raw is not None and raw.device != inp.device:
        key = id(self)
        CALLS[key] = CALLS.get(key, 0) + 1
        if key not in FIRST:
            FIRST[key] = (type(self).__name__, tuple(getattr(w, "tensor_shape", ())),
                          id(w), raw.data_ptr(), str(w.device), raw.numel() * raw.element_size())
    return orig(self, inp)


CLS.forward_ggml_cast_weights = probe

_orig_apply = None


def run():
    pr.main()
    print("=== OFFDEV BY MODULE ===", flush=True)
    # map id(self) back to names via the loaded model is not available here; use shapes+pointers
    for key, (cls, shape, wid, ptr, dev, nbytes) in list(FIRST.items())[:12]:
        print(f"id={key} {cls} shape={shape} weight_id={wid} ptr={ptr} dev={dev} bytes={nbytes} calls={CALLS[key]}", flush=True)
    print(f"distinct_offdev_layers={len(FIRST)} total_calls={sum(CALLS.values())}", flush=True)


run()
