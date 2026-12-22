# SPDX-License-Identifier: MIT
"""Offline-selected, BF16-in/BF16-out ROCm projections for inference."""
import ctypes
import ctypes.util
import json
import math
import os
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from .bf16_linear import bf16_linear, widened_bf16_linear

BACKENDS = ("reference", "widened", "wave32")


@lru_cache
def rocblas_version():
    """Query the rocBLAS loaded by this PyTorch distribution."""
    if not torch.version.hip:
        return None
    bundled = Path(torch.__file__).parent / "lib/librocblas.so"
    path = str(bundled) if bundled.is_file() else ctypes.util.find_library("rocblas")
    if path is None:
        raise RuntimeError("Cannot locate the PyTorch rocBLAS runtime")
    lib = ctypes.CDLL(path)
    get_version = lib.rocblas_get_version_string
    get_version.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    get_version.restype = ctypes.c_int
    buf = ctypes.create_string_buffer(256)
    if get_version(buf, len(buf)):
        raise RuntimeError("rocBLAS version query failed")
    return buf.value.decode()


def fingerprint(device):
    props = torch.cuda.get_device_properties(device)
    return {
        "arch": props.gcnArchName,
        "torch_multiprocessors": props.multi_processor_count,
        "vram_bytes": props.total_memory,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "rocblas": rocblas_version(),
        "fp32_matmul_precision": torch.get_float32_matmul_precision(),
        "tunable_op": torch.cuda.tunable.is_enabled(),
        "preferred_blas_library": str(torch.backends.cuda.preferred_blas_library()),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "rocblas_environment": {k: v for k, v in sorted(os.environ.items())
                                 if k.startswith(("ROCBLAS_", "PYTORCH_TUNABLEOP_"))
                                 and "LOG" not in k and k != "ROCBLAS_LAYER"},
    }


def contiguous_key(m, n, k, bias):
    # All admitted tensors are dense and contiguous. Collapsing the leading
    # axes gives strides (K,1), (K,1), (1,) for input, weight and optional bias.
    return f"bf16:bf16:bf16:row-major:{m},{n},{k},{int(bias)}"


def _signature(x, weight, bias):
    tensors = (x, weight) if bias is None else (x, weight, bias)
    if (not x.is_cuda or not torch.is_inference_mode_enabled() or x.ndim < 2
            or weight.ndim != 2 or x.shape[-1] == 0 or x.shape[-1] != weight.shape[-1]
            or (bias is not None and bias.shape != (weight.shape[0],))
            or any(t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous() for t in tensors)
            or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16)
            or torch.get_float32_matmul_precision() != "highest"):
        return None
    return contiguous_key(math.prod(x.shape[:-1]), *weight.shape, bias is not None)


class AdaptiveLinear:
    """Dispatch from a read-only offline table, with an optional scoped weight cache.

    Use one instance for one inference session. When caching, the caller must
    keep weights immutable until the session ends. Cache admission is limited
    to the constructing HIP stream and to the supplied byte budgets.
    """

    def __init__(self, device, *, mode="auto", table=None, weight_cache_bytes=0,
                 min_free_bytes=0, workspace_limit_bytes=None):
        self.mode = mode
        if mode not in (*BACKENDS, "auto"):
            raise ValueError(f"Unknown adaptive linear backend {mode!r}")
        if (weight_cache_bytes < 0 or min_free_bytes < 0
                or (workspace_limit_bytes is not None and workspace_limit_bytes < 0)):
            raise ValueError("Linear memory budgets must be nonnegative")
        if not torch.version.hip:
            raise ValueError("AdaptiveLinear requires ROCm")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("AdaptiveLinear requires a GPU device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.hardware = fingerprint(self.device)
        self.decisions = {}
        self.table_status = "none"
        if table is not None:
            data = json.loads(Path(table).read_text())
            if data["schema"] != 1 or any(b not in BACKENDS for b in data["decisions"].values()):
                raise ValueError("Invalid adaptive linear table")
            if data["hardware"] == self.hardware:
                self.decisions = data["decisions"]
                self.table_status = "matched"
            else:
                self.table_status = "hardware_or_software_mismatch"
        self.workspace_limit_bytes = workspace_limit_bytes
        self.weight_cache_bytes = weight_cache_bytes
        self.min_free_bytes = min_free_bytes
        self.cache_bytes = 0
        self.stats = Counter()
        self._weights = {}
        self._stream = torch.cuda.current_stream(self.device) if weight_cache_bytes else None

    def _cached_weight(self, weight, bias, temporary_bytes):
        if self._stream is None or torch.cuda.current_stream(self.device) != self._stream:
            return None
        key = (weight, bias)
        packed = self._weights.get(key)
        if packed is not None:
            self.stats["weight_cache_hit"] += 1
            return packed
        if self.weight_cache_bytes - self.cache_bytes <= 0:
            return None
        size = 4 * (weight.numel() + (bias.numel() if bias is not None else 0))
        if size > self.weight_cache_bytes - self.cache_bytes:
            return None
        if torch.cuda.mem_get_info(self.device)[0] < self.min_free_bytes + temporary_bytes + size:
            self.stats["weight_cache_skipped_memory"] += 1
            return None
        packed = weight.float(), bias.float() if bias is not None else None
        self._weights[key] = packed
        self.cache_bytes += size
        self.stats["weight_cache_insert"] += 1
        return packed

    def __call__(self, x, weight, bias=None, *, reference=None, reuse_weight=False):
        if x.device != self.device:
            raise ValueError(f"AdaptiveLinear expects input on {self.device}, got {x.device}")
        signature = _signature(x, weight, bias)
        if signature is None:
            backend, reason = "reference", "unsupported_input"
        elif self.mode == "auto":
            backend = self.decisions.get(signature, "reference")
            reason = "offline_table" if signature in self.decisions else "unmeasured_shape"
        else:
            backend, reason = self.mode, "override"
        if backend == "wave32" and self.mode == "auto":
            if (self.hardware["arch"].split(":")[0] != "gfx1030" or weight.shape[1] % 16
                    or (x.data_ptr() | weight.data_ptr()) & 15):
                backend, reason = "reference", "wave32_layout"
        if backend == "widened":
            rows = x.numel() // x.shape[-1]
            activation_bytes = 4 * (x.numel() + rows * weight.shape[0])
            weight_bytes = 4 * (weight.numel() + (bias.numel() if bias is not None else 0))
            if self.workspace_limit_bytes is not None and activation_bytes + weight_bytes > self.workspace_limit_bytes:
                backend, reason = "reference", "workspace_budget"
        self.stats[f"{backend}:{reason}:{signature or 'unsupported'}"] += 1
        if backend == "widened":
            packed = self._cached_weight(weight, bias, activation_bytes) if reuse_weight else None
            if packed is not None:
                with torch.autocast("cuda", enabled=False):
                    return F.linear(x.float(), *packed).bfloat16()
            return widened_bf16_linear(x, weight, bias)
        if backend == "wave32":
            return bf16_linear(x, weight, bias)
        return reference(x) if reference is not None else F.linear(x, weight, bias)

    def clear(self):
        self._weights.clear()
        self.cache_bytes = 0


@contextmanager
def adapt_linears(model, backend, *, reuse_weight=False):
    """Adapt plain nn.Linear submodules for a single, exclusive inference run."""
    replaced = []
    try:
        for module in model.modules():
            if type(module) is not torch.nn.Linear or "forward" in vars(module):
                continue
            forward = module.forward

            def projected(input, _module=module, _forward=forward):
                return backend(input, _module.weight, _module.bias, reference=_forward, reuse_weight=reuse_weight)

            module.forward = projected
            replaced.append(module)
        yield backend.stats
    finally:
        for module in replaced:
            del module.forward
        backend.clear()
