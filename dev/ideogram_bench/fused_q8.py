"""Fused Q8_0 dequant+GEMM for ComfyUI-GGUF Linear layers on RDNA2.

Two pieces, both opt-in and both falling back to the original ComfyUI-GGUF path
whenever the contract is not provably safe:

* ``install`` routes Q8_0 ``GGMLOps.Linear`` forwards through
  ``torch_rdna2.gguf.gguf_linear``: block-scaled INT8 GEMM with Q8_1 activation
  quantization. Compressed bytes keep their original uint8 layout.
* the packed-weight cache keeps one GPU copy of each Q8_0 weight on the module
  itself, so ComfyUI's lowvram eviction (which rewrites ``param.data`` and parks
  the mmap-backed tensor back on CPU) cannot drag a weight back over PCIe on the
  next step. Cached bytes are dropped if the module's weight is ever patched.

No weight is duplicated: the module's own CPU tensor stays mmap-backed and costs
no resident RAM, and the cache holds the single GPU copy the kernel reads.
"""
import torch

_SENTINEL = "_pa_fused_q8_installed"
_CACHE_ATTR = "_pa_q8_gpu"
GK = None  # gguf_linear, bound lazily so importing this module stays cheap
GKP = None  # gguf_linear_packed, bound lazily
GQ = None  # quantize_q8_1, bound lazily
GQR = None  # quantize_q8_0_row, bound lazily
GKPR = None  # gguf_linear_packed_row, bound lazily
_repack_q8_0 = None
_F32_ATTR = "_pa_f32_gpu"


def _plain(t):
    return t if type(t) is torch.Tensor else t.as_subclass(torch.Tensor)
DEFAULT_F32_BUDGET_BYTES = 2 * 1024 ** 3

# Bytes of packed Q8_0 weights allowed to stay GPU-resident across the model.
# The whole Ideogram Q8_0 transformer is ~11 GiB packed, which fits in 16 GiB
# alongside ~2 GiB of activations; the cap exists so a much larger model degrades
# into uncached (transient) uploads instead of OOM.
DEFAULT_BUDGET_BYTES = 12 * 1024 ** 3


def _bind_gguf_linear():
    global GK, GKP, GQ, GQR, GKPR, _repack_q8_0
    if GK is None:
        import sys

        path = "/mnt/sata/projects/pixal3d-mv/dev/torch-rdna2/python"
        if path not in sys.path:
            sys.path.insert(0, path)
        from torch_rdna2.gguf import (
            gguf_linear, gguf_linear_packed, quantize_q8_1, repack_q8_0,
            quantize_q8_0_row, gguf_linear_packed_row,
        )

        GK = gguf_linear
        GKP = gguf_linear_packed
        GQ = quantize_q8_1
        GQR = quantize_q8_0_row
        GKPR = gguf_linear_packed_row
        _repack_q8_0 = repack_q8_0
    return GK


class PackedCache:
    """GPU-resident packed Q8_0 bytes, budgeted, with residency statistics."""

    def __init__(self, budget_bytes=DEFAULT_BUDGET_BYTES):
        self.budget = int(budget_bytes)
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.uploads = 0
        self.upload_bytes = 0
        self.skipped_over_budget = 0
        self.evicted = 0

    def lookup(self, module):
        return getattr(module, _CACHE_ATTR, None)

    def _fits(self, nbytes, device):
        if self.bytes + nbytes > self.budget:
            return False
        try:
            free, _total = torch.cuda.mem_get_info(device)
        except (RuntimeError, AssertionError):
            return False
        # keep headroom for activations and the scratch the GEMM allocates
        return free > nbytes * 1.25 + 512 * 1024 ** 2

    def store(self, module, raw, n=None, k=None):
        """Upload Q8_0 bytes and store the GPU-repacked v1 layout (same byte count)."""
        if n is None or k is None or k % 64 or n % 32:
            self.skipped_over_budget += 1
            return None
        if not self._fits(raw.numel(), torch.device("cuda")):
            self.skipped_over_budget += 1
            return None
        _bind_gguf_linear()
        staging = raw.to(torch.device("cuda"), copy=True).contiguous() if raw.device.type != "cuda" else raw
        if not staging.is_contiguous():
            staging = staging.contiguous()
        staging = staging.reshape(-1)
        try:
            staging = _plain(staging)
            cached = torch.empty_like(staging)
            _repack_q8_0(staging, n, k, out=cached)
        finally:
            if staging is not raw:
                del staging
        self.uploads += 1
        self.upload_bytes += cached.numel()
        setattr(module, _CACHE_ATTR, cached)
        self.bytes += cached.numel()
        return cached

    def drop(self, module):
        cached = getattr(module, _CACHE_ATTR, None)
        if cached is None:
            return
        self.bytes -= cached.numel()
        self.evicted += 1
        try:
            object.__delattr__(module, _CACHE_ATTR)
        except AttributeError:
            pass

    def status(self):
        return {
            "resident_gib": round(self.bytes / 1024 ** 3, 3),
            "budget_gib": round(self.budget / 1024 ** 3, 3),
            "hits": self.hits,
            "misses": self.misses,
            "uploads": self.uploads,
            "uploaded_mib": round(self.upload_bytes / 1024 ** 2, 1),
            "skipped_over_budget": self.skipped_over_budget,
            "evicted": self.evicted,
            "f32_gib": round(getattr(self, "f32_bytes", 0) / 1024 ** 3, 3),
            "f32_modules": getattr(self, "f32_modules", 0),
        }


def install(gguf_ops, min_out_features=256, min_rows=256, stats=None,
            budget_bytes=DEFAULT_BUDGET_BYTES):
    """Patch GGMLOps.Linear.forward_ggml_cast_weights. Returns the PackedCache."""
    cls = gguf_ops.GGMLOps.Linear
    if getattr(cls, _SENTINEL, False):
        return getattr(cls, "_pa_q8_cache", None)
    orig = cls.forward_ggml_cast_weights
    orig_fccw = cls.forward_comfy_cast_weights
    _bind_gguf_linear()
    cache = PackedCache(budget_bytes)
    counters = stats if stats is not None else {}
    counters.setdefault("fused", 0)
    counters.setdefault("fallback", 0)
    counters.setdefault("reasons", {})
    lastq = {"x": None, "q": None, "ds": None, "ver": None}
    lastq_r = {"x": None, "q": None, "sc": None, "ver": None}
    import os as _os
    act_mode = _os.environ.get("PA_Q8_ACT_MODE", "exact")
    if act_mode not in ("exact", "row", "hybrid"):
        act_mode = "exact"
    counters["act_mode"] = act_mode
    counters["row_calls"] = 0
    f32_state = {"bytes": 0, "modules": 0, "hits": 0, "misses": 0}
    counters["f32"] = f32_state
    cache.f32_state = f32_state

    def f32_forward(self, input, w):
        entry = getattr(self, _F32_ATTR, None)
        if entry is None:
            f32_state["misses"] += 1
            return orig(self, input)
        if getattr(w, "patches", ()):
            try:
                object.__delattr__(self, _F32_ATTR)
            except AttributeError:
                pass
            return orig(self, input)
        if (not isinstance(input, torch.Tensor) or input.device.type != "cuda"
                or input.dtype not in (torch.float32, torch.float16)
                or input.requires_grad or torch.is_grad_enabled()):
            return orig(self, input)
        w16, b16 = entry
        if w16.device != input.device:
            return orig(self, input)
        x = input if input.dtype == torch.float16 else input.half()
        out = torch.nn.functional.linear(x, w16, b16)
        if out.dtype != input.dtype:
            out = out.to(input.dtype)
        f32_state["hits"] += 1
        return out

    def f32_forward_comfy(self, input):
        w = getattr(self, "weight", None)
        if w is not None and getattr(w, "tensor_type", None) == 0:
            entry = getattr(self, _F32_ATTR, None)
            if entry is not None and not getattr(w, "patches", ()) and not getattr(self, "weight_function", None) and not getattr(self, "bias_function", None):
                if (isinstance(input, torch.Tensor) and input.device.type == "cuda"
                        and input.dtype in (torch.float32, torch.float16)
                        and not input.requires_grad and not torch.is_grad_enabled()):
                    w16, b16 = entry
                    if w16.device == input.device:
                        if w16.dtype == torch.float16:
                            x = input if input.dtype == torch.float16 else input.half()
                        else:
                            x = input if input.dtype == w16.dtype else input.float()
                        out = torch.nn.functional.linear(x, w16, b16)
                        if out.dtype != input.dtype:
                            out = out.to(input.dtype)
                        f32_state["hits"] += 1
                        return out
            f32_state["misses"] += 1
        return orig_fccw(self, input)

    def bail(self, reason, inp):
        counters["fallback"] += 1
        reasons = counters["reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1
        return orig(self, inp)

    def forward(self, input):
        w = getattr(self, "weight", None)
        if getattr(self, "weight_function", None) or getattr(self, "bias_function", None):
            return bail(self, "lowvram_patch", input)
        if w is None:
            return bail(self, "no_weight", input)
        if getattr(w, "tensor_type", None) == 0:
            return f32_forward(self, input, w)
        if getattr(self, "bias", None) is not None:
            return bail(self, "bias", input)
        if getattr(w, "patches", ()):
            # a patched weight no longer matches the bytes we cached
            cache.drop(self)
            return bail(self, "patches", input)
        if getattr(w, "tensor_type", None) != 8:
            cache.drop(self)
            return bail(self, "not_q8_0", input)
        if (not isinstance(input, torch.Tensor) or input.device.type != "cuda"
                or input.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or input.ndim < 2 or input.requires_grad or torch.is_grad_enabled()):
            return bail(self, "input_contract", input)
        shape = getattr(w, "tensor_shape", None)
        if not isinstance(shape, (tuple, list, torch.Size)) or len(shape) != 2:
            return bail(self, "shape_meta", input)
        N, K = int(shape[0]), int(shape[1])
        if K != input.shape[-1]:
            return bail(self, "k_mismatch", input)
        if N < min_out_features:
            return bail(self, "tiny_output", input)
        if input.numel() // K < min_rows:
            return bail(self, "tiny_rows", input)
        if K % 32:
            return bail(self, "k_alignment", input)
        if K % 64 or N % 32:
            return bail(self, "packed_shape", input)
        expected = N * (K // 32) * 34

        packed = cache.lookup(self)
        if packed is None:
            src = w if isinstance(w, torch.Tensor) and w.dtype == torch.uint8 else getattr(w, "data", None)
            if src is None or src.dtype != torch.uint8:
                return bail(self, "packed_dtype", input)
            if src.numel() != expected:
                return bail(self, "byte_count", input)
            if not src.is_contiguous():
                src = src.contiguous()
            packed = cache.store(self, src, N, K)
            if packed is None:
                return bail(self, "cache_budget", input)
            cache.misses += 1
        else:
            cache.hits += 1
            if packed.device != input.device:
                return bail(self, "cache_device", input)
            if packed.numel() != expected:
                cache.drop(self)
                return bail(self, "cached_byte_count", input)

        use_row = (act_mode == "row") or (
            act_mode == "hybrid" and (N == 12288 or K == 12288))
        try:
            ver = getattr(input, "_version", None)
            if use_row:
                if (lastq_r["x"] is input and lastq_r["q"] is not None
                        and lastq_r["ver"] == ver):
                    q, sc = lastq_r["q"], lastq_r["sc"]
                    counters["quant_reuse"] = counters.get("quant_reuse", 0) + 1
                else:
                    q, sc = GQR(input)
                    counters["quant_calls"] = counters.get("quant_calls", 0) + 1
                    lastq_r.update(x=input, q=q, sc=sc, ver=ver)
                out = GKPR(input, packed, (N, K), out_dtype=input.dtype, quantized=(q, sc))
                counters["row_calls"] += 1
            else:
                if (lastq["x"] is input and lastq["q"] is not None
                        and lastq["ver"] == ver):
                    q, ds = lastq["q"], lastq["ds"]
                    counters["quant_reuse"] = counters.get("quant_reuse", 0) + 1
                else:
                    q, ds = GQ(input)
                    counters["quant_calls"] = counters.get("quant_calls", 0) + 1
                    lastq.update(x=input, q=q, ds=ds, ver=ver)
                out = GKP(input, packed, (N, K), out_dtype=input.dtype, quantized=(q, ds))
        except (RuntimeError, ValueError) as exc:
            counters["fallback"] += 1
            reasons = counters["reasons"]
            key = "kernel_" + type(exc).__name__
            reasons[key] = reasons.get(key, 0) + 1
            return orig(self, input)
        counters["fused"] += 1
        return out

    cls.forward_ggml_cast_weights = forward
    cls.forward_comfy_cast_weights = f32_forward_comfy
    setattr(cls, _SENTINEL, True)
    setattr(cls, "_pa_q8_cache", cache)
    return cache


def cache_of(gguf_ops):
    return getattr(gguf_ops.GGMLOps.Linear, "_pa_q8_cache", None)


def warm(model, gguf_ops, min_out_features=256, min_rows=256):
    """Pre-upload every Q8_0 weight once, before sampling, so no step pays for it.

    Returns (resident_layers, resident_bytes, skipped_layers).
    """
    cache = cache_of(gguf_ops)
    if cache is None:
        raise RuntimeError("install() must run before warm()")
    device = torch.device("cuda")
    resident = bytes_moved = skipped = 0
    for mod in model.model.modules():
        w = getattr(mod, "weight", None)
        if (w is None or getattr(w, "tensor_type", None) != 8 or getattr(w, "patches", ())
                or getattr(mod, "bias", None) is not None):
            continue
        shape = getattr(w, "tensor_shape", None)
        if not isinstance(shape, (tuple, list, torch.Size)) or len(shape) != 2:
            skipped += 1
            continue
        N, K = int(shape[0]), int(shape[1])
        if N < min_out_features or K % 32:
            skipped += 1
            continue
        expected = N * (K // 32) * 34
        src = w if isinstance(w, torch.Tensor) and w.dtype == torch.uint8 else getattr(w, "data", None)
        if src is None or src.dtype != torch.uint8 or src.numel() != expected:
            skipped += 1
            continue
        if cache.lookup(mod) is not None:
            resident += 1
            continue
        if src.device.type != "cuda" and not src.is_contiguous():
            src = src.contiguous()
        cached = cache.store(mod, src, N, K)
        if cached is None:
            skipped += 1
            continue
        if cached.device != device:
            cached = cached.to(device)
            setattr(mod, _CACHE_ATTR, cached)
        resident += 1
        bytes_moved += expected
    # Second cache: small non-Q8_0 (F32) linears (adaln modulation, condition
    # projections) kept as FP16 on GPU so they stop streaming over PCIe per step.
    f32_bytes = 0
    f32_count = 0
    import os as _os
    mode32 = _os.environ.get("PA_F32_MODE") == "fp32"
    budget = 0 if _os.environ.get("PA_DISABLE_F32_CACHE") == "1" else (3 * 1024 ** 3 if mode32 else DEFAULT_F32_BUDGET_BYTES)
    name_filter = [x for x in _os.environ.get("PA_F32_FILTER", "").split(",") if x]
    for mod_name, mod in model.model.named_modules():
        if name_filter and not any(key in mod_name for key in name_filter):
            continue
        w = getattr(mod, "weight", None)
        if getattr(w, "tensor_type", None) != 0:
            continue
        if getattr(mod, "weight_function", None) or getattr(mod, "bias_function", None):
            continue
        if getattr(w, "patches", ()):
            continue
        shape = getattr(w, "tensor_shape", None)
        if not isinstance(shape, (tuple, list, torch.Size)) or len(shape) != 2:
            continue
        if getattr(mod, _F32_ATTR, None) is not None:
            f32_count += 1
            continue
        bias = getattr(mod, "bias", None)
        elem = 4 if mode32 else 2
        nb = int(shape[0]) * int(shape[1]) * elem + (int(shape[0]) * elem if bias is not None else 0)
        if f32_bytes + nb > budget:
            continue
        try:
            dt = torch.float32 if mode32 else torch.float16
            w16 = _plain(w.to(device=device, dtype=dt)).contiguous()
            b16 = _plain(bias.to(device=device, dtype=dt)).contiguous() if bias is not None else None
        except Exception:
            continue
        setattr(mod, _F32_ATTR, (w16, b16))
        f32_bytes += nb
        f32_count += 1
    st = cache_of(gguf_ops)
    if st is not None:
        st.f32_bytes = f32_bytes
        st.f32_modules = f32_count
        sts = getattr(st, "f32_state", None)
        if sts is not None:
            sts["bytes"] = f32_bytes
            sts["modules"] = f32_count
    return resident, bytes_moved, skipped


def linear_prequantized(module, q, ds, rows, out_dtype):
    """Run a cached packed-Q8 Linear with already-quantized activations (q, ds).

    Returns None when the module is not in the exact fused fast-path contract so
    callers can fall back to the normal module forward.
    """
    if _repack_q8_0 is None:
        _bind_gguf_linear()
    packed = getattr(module, _CACHE_ATTR, None)
    if packed is None:
        return None
    w = getattr(module, "weight", None)
    if w is None or getattr(w, "patches", ()) or getattr(module, "bias", None) is not None:
        return None
    if getattr(module, "weight_function", None) or getattr(module, "bias_function", None):
        return None
    shape = getattr(w, "tensor_shape", None)
    if not isinstance(shape, (tuple, list, torch.Size)) or len(shape) != 2:
        return None
    N, K = int(shape[0]), int(shape[1])
    if K != q.shape[1] or K % 64 or N % 32 or q.shape[0] != rows or q.dtype != torch.int8:
        return None
    if ds.shape != (rows, K // 32, 2) or ds.dtype != torch.float32 or not ds.is_contiguous():
        return None
    if packed.device != q.device or packed.numel() != N * (K // 32) * 34:
        return None
    if out_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    try:
        import torch_rdna2._C  # ensure ops registered
        from torch_rdna2.gguf_tuned import select_candidate
        dt_name = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}[out_dtype]
        cand = select_candidate(int(rows), int(N), int(K), dt_name, q.device)
        out = torch.empty((rows, N), dtype=out_dtype, device=q.device)
        rc = int(torch.ops.torch_rdna2.gguf_gemm_packed_v1(q, ds, packed, out, None, N, K, int(cand)))
        if rc != 0:
            return None
        return out
    except Exception:
        return None
