"""Select measured torch-rdna2 linear shapes for the BF16 1536 denoiser."""
from contextlib import contextmanager

import torch

from torch_rdna2.bf16_linear import widened_bf16_linear


# Sizes are (output channels, input channels). Small pixel projections and
# timestep vectors stay on the standard route. Sparse token counts can vary
# by input, so use bounded ranges around the measured large GEMMs.
_TRUNK = {(1536, 1536), (6144, 1536), (1536, 6144), (1536, 3072)}
_DECODER = {(24576, 1536), (4096, 1536), (1536, 4096)}
_CANDIDATES = _TRUNK | _DECODER | {(1536, 5120)}
_BOUNDED_ROWS = 16384


def _eligible(x, shape, mode):
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.ndim < 2:
        return False
    rows = x.numel() // x.shape[-1]
    if shape in _TRUNK:
        if mode == "bounded":
            return rows >= 8192
        return 22_000 <= rows <= 26_000
    if shape in _DECODER:
        return rows == 1024
    return rows == 9221


def _make_forward(linear, counts, mode):
    forward = linear.forward
    shape = (linear.out_features, linear.in_features)

    def projected(x):
        if not _eligible(x, shape, mode) or torch.get_float32_matmul_precision() != "highest":
            return forward(x)
        rows = x.numel() // x.shape[-1]
        key = f"{rows},{shape[0]},{shape[1]}"
        counts[key] = counts.get(key, 0) + 1
        if mode != "bounded" or rows <= _BOUNDED_ROWS:
            return widened_bf16_linear(x, linear.weight, linear.bias)

        flat = x.view(rows, shape[1])
        output = x.new_empty((rows, shape[0]))
        for start in range(0, rows, _BOUNDED_ROWS):
            part = slice(start, start + _BOUNDED_ROWS)
            output[part].copy_(widened_bf16_linear(flat[part], linear.weight, linear.bias))
        return output.view(*x.shape[:-1], shape[0])

    return projected


@contextmanager
def denoiser_linears(denoiser, stage, mode):
    if mode not in {"reference", "widened", "bounded"}:
        raise ValueError(f"Unknown Direct3D-V3 linear backend {mode!r}")
    counts = {}
    replaced = []
    try:
        if mode != "reference" and stage == 1536:
            param = next(denoiser.parameters())
            if (not torch.version.hip or not param.is_cuda or param.dtype != torch.bfloat16
                    or torch.cuda.get_device_properties(param.device).gcnArchName.split(":")[0] != "gfx1030"):
                raise RuntimeError("The widened 1536 linear backend requires BF16 weights on gfx1030")
            for module in denoiser.modules():
                if (type(module) is torch.nn.Linear and "forward" not in vars(module)
                        and (module.out_features, module.in_features) in _CANDIDATES):
                    module.forward = _make_forward(module, counts, mode)
                    replaced.append(module)
        yield counts
    finally:
        for module in replaced:
            del module.forward
