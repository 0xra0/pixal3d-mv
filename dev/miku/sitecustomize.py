"""Scoped ROCm fixes for the MIKU child process (loaded via PYTHONPATH at startup).

1. Flash attention for MIKU's joint-attention context (gfx1030 has math-only SDPA).
2. Sequential offload for the PBR stage (its 16 GB text encoder cannot fit at once).
3. fp32 fallback for large fp16 MIOpen convolutions (VAE decode crashes/resets gfx1030).
4. accelerate/peft hook cleanup after the multiview model is released.
5. peft 0.19's broken gptqmodel availability probe.

This directory is placed first on the MIKU subprocess PYTHONPATH, so Python imports this
`sitecustomize` at interpreter startup. peft's dispatch_gptq / dispatch_awq (reached by
`load_lora_into_transformer`) call `is_gptqmodel_available()`, which RAISES ImportError when
`gptqmodel` is installed but `optimum` is not — as on this rig. That has nothing to do with
MIKU's unquantized LoRA, so making the probe return False is the faithful behaviour.

Many peft modules do `from peft.import_utils import is_gptqmodel_available` at import time,
binding the lru_cache wrapper object. Replacing the module attribute alone does not update
those bound references. Instead we rewrite the wrapper's underlying function code to a
constant-False function: every existing bound wrapper then returns False. Nothing is
installed or changed in the shared ComfyUI env; this lives only in the MIKU child.
"""
import importlib.util


def _enable_flash_attention():
    """Route diffusers attention through the working flash-attn kernel on gfx1030.

    diffusers' own FLASH backend is disabled here: importing its `_wrapped_flash_attn_backward`
    symbol fails against this env's flash-attn 2.8.3+fable build, so the registry falls back to
    NATIVE (math-only SDPA on ROCm). MIKU's joint attention concatenates the 4096 reference
    tokens with the latents/control canvas (~11.5K tokens), and math SDPA materialises a
    >15 GiB score matrix - impossible on a 16 GB card. `flash_attn_func` itself works; this
    replaces the registered FLASH backend with a direct wrapper around it and makes it the
    active backend. The shim lives only in the MIKU child; ComfyUI and other integrations keep
    their untouched diffusers defaults.
    """
    from diffusers.models import attention_dispatch as ad
    from flash_attn import flash_attn_func

    torch = ad.torch
    native = ad._AttentionBackendRegistry._backends[ad.AttentionBackendName.NATIVE]
    flash_name = ad.AttentionBackendName.FLASH
    supported_head_dims = {32, 64, 96, 128, 160, 192, 224, 256}

    def miku_flash_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                             is_causal=False, scale=None, window_size=(-1, -1),
                             enable_gqa=False, return_lse=False, _parallel_config=None):
        # Flash attention cannot express masks/GQA here; keep diffusers' SDPA path for
        # those (and for CPU/non-fp16 tensors) rather than changing model semantics.
        if (attn_mask is not None or enable_gqa or _parallel_config is not None or return_lse or
                query.device.type != "cuda" or
                query.dtype not in (torch.float16, torch.bfloat16, torch.float32) or
                query.shape[-1] not in supported_head_dims):
            return native(query=query, key=key, value=value, attn_mask=attn_mask,
                          dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                          enable_gqa=enable_gqa, return_lse=return_lse,
                          _parallel_config=_parallel_config)
        # diffusers' rotary embedding can leave q/k/v as fp32; flash-attn needs fp16/bf16.
        # The model weights are fp16 and flash accumulates softmax in fp32, so casting
        # here matches the intended precision. Return in the caller's dtype.
        dtype = query.dtype
        if dtype == torch.float32:
            query, key, value = (x.to(torch.float16) for x in (query, key, value))
        out = flash_attn_func(q=query, k=key, v=value, dropout_p=dropout_p,
                              softmax_scale=scale, causal=is_causal,
                              window_size=window_size)
        return out if out.dtype == dtype else out.to(dtype)

    ad._AttentionBackendRegistry._backends[flash_name] = miku_flash_attention
    ad._CAN_USE_FLASH_ATTN = True  # also satisfies attention_backend()'s requirement check
    ad.flash_attn_func = flash_attn_func  # keep other flash call sites consistent
    ad._AttentionBackendRegistry.set_active_backend(flash_name)
    ad._MIKU_FLASH_PATCHED = True


try:
    _enable_flash_attention()
except Exception as exc:
    # Never break interpreter startup; the native backend remains active and MIKU will
    # report its usual OOM if flash attention is unavailable.
    print(f"[miku sitecustomize] flash-attn backend unavailable: {exc}")


def _fix_accelerate_peft_cleanup():
    """Let MIKU release its multiview model without accelerate tripping over peft.

    MIKU's `model.close()` calls `pipeline.remove_all_hooks()`. accelerate stored
    offload metadata for the original Linear's `weight`, but peft has since wrapped
    that layer in a `ModulesToSaveWrapper` (no direct `weight` parameter), so
    detach_hook raises. Its recursive remover also mistakes the wrapper's delegated
    `_hf_hook` for a real one and fails on delattr. The pipeline is being discarded
    here, so skipping stale entries is safe; other modules still detach normally.
    """
    from accelerate import hooks as ah

    def safe_detach_hook(self, module):
        if getattr(self, "offload", False):
            for name, device in getattr(self, "original_devices", {}).items():
                if device == ah.torch.device("meta"):
                    continue
                if name not in module._parameters and name not in module._buffers:
                    continue  # peft wrapper replaced this parameter after hook attach
                ah.set_module_tensor_to_device(module, name, device,
                                               value=self.weights_map.get(name, None))
        return module

    def safe_remove_hook_from_module(module, recurse=False):
        # ModulesToSaveWrapper.__getattr__ forwards to its active child, so a plain
        # hasattr(module, '_hf_hook') can be true even when the wrapper itself has no
        # hook; the original remover then fails on delattr. Only touch real entries.
        hook = module.__dict__.get("_hf_hook")
        if hook is not None:
            hook.detach_hook(module)
            module.__dict__.pop("_hf_hook", None)
        if "_old_forward" in module.__dict__:
            if "GraphModuleImpl" in str(type(module)):
                module.__class__.forward = module.__dict__["_old_forward"]
            else:
                module.forward = module.__dict__["_old_forward"]
            module.__dict__.pop("_old_forward", None)
        for attr in ah._accelerate_added_attributes:
            module.__dict__.pop(attr, None)
        if recurse:
            for child in module.children():
                safe_remove_hook_from_module(child, recurse)
        return module

    ah.AlignDevicesHook.detach_hook = safe_detach_hook
    ah.remove_hook_from_module = safe_remove_hook_from_module
    ah._MIKU_SAFE_DETACH = True


try:
    _fix_accelerate_peft_cleanup()
except Exception as exc:
    print(f"[miku sitecustomize] accelerate cleanup shim unavailable: {exc}")


def _avoid_fp16_miopen_conv_fault():
    """Run large fp16 convolutions in fp32 on gfx1030.

    MIOpen's fp16 algorithms for the VAE decoder's convolutions fault asynchronously
    on this card at >=256px (the InvSR investigation found the same `Empty code object
    path` / `hipErrorLaunchFailure` failure). MIOPEN_FIND_MODE=3 avoids it at 256px but
    not at 512px, which the bundled assets use — and filtering by channel count still
    misses the failing conv. Casting all large fp16 convs to fp32 is numerically
    faithful, needs no extra weights, and the tensors fit easily.
    """
    import torch
    import torch.nn.functional as F

    conv2d = F.conv2d

    def safe_conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if (input.is_cuda and input.dtype == torch.float16 and input.ndim == 4 and
                min(input.shape[-2:]) >= 256):
            result = conv2d(input.float(), weight.float(),
                            None if bias is None else bias.float(),
                            stride, padding, dilation, groups)
            return result.to(torch.float16)
        return conv2d(input, weight, bias, stride, padding, dilation, groups)

    F.conv2d = safe_conv2d
    F._MIKU_FP32_CONV = True


try:
    _avoid_fp16_miopen_conv_fault()
except Exception as exc:
    print(f"[miku sitecustomize] fp32 MIOpen conv shim unavailable: {exc}")


def _use_sequential_offload_in_pbr():
    """Keep the PBR stage's 16 GB text encoder off the 16 GB card in one piece.

    MIKU's PBR model is configured with `pbr_offload: model`, which calls diffusers'
    `enable_model_cpu_offload`. That moves the whole pipeline component to GPU on its
    first forward: the Qwen3 text encoder is ~16 GB in fp16, so it alone OOMs here.
    The albedo stage already uses `enable_sequential_cpu_offload` successfully. Redirect
    the PBR call to the same method (module-by-module offload); nothing is changed for
    any other process or integration.
    """
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline

    def model_offload_as_sequential(self, *args, **kwargs):
        return self.enable_sequential_cpu_offload(*args, **kwargs)

    DiffusionPipeline.enable_model_cpu_offload = model_offload_as_sequential
    DiffusionPipeline._MIKU_SEQUENTIAL_PBR = True


try:
    _use_sequential_offload_in_pbr()
except Exception as exc:
    print(f"[miku sitecustomize] sequential PBR offload shim unavailable: {exc}")


def _optimum_missing():
    return importlib.util.find_spec("optimum") is None


try:
    import peft.import_utils as _peft_utils

    if _optimum_missing():
        def _gptq_unavailable():
            return False

        _probe = _peft_utils.is_gptqmodel_available
        # The @lru_cache wrapper exposes its undecorated function via __wrapped__.
        # Rewriting that function's code object mutates the wrapper in place, so all
        # `from ... import is_gptqmodel_available` bindings see the fix too.
        _inner = getattr(_probe, "__wrapped__", _probe)
        _inner.__code__ = _gptq_unavailable.__code__
        if hasattr(_probe, "cache_clear"):
            _probe.cache_clear()
except Exception:
    # sitecustomize must never break interpreter startup; if peft is not importable yet
    # (or its layout changed), the normal MIKU error path will report it.
    pass
