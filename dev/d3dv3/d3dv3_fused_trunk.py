"""Single-layout BF16 trunk execution for the Direct3D-V3 1536 stage."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F
from torch_rdna2.trunk_pointwise import load_trunk_pointwise, trunk_pointwise


def native_layer_norm(norm, x):
    # ROCm LayerNorm accumulates BF16 inputs in FP32 and writes BF16 output.
    with torch.autocast("cuda", enabled=False):
        return F.layer_norm(x, norm.normalized_shape, norm.weight, norm.bias, norm.eps)


def _single_layout_forward(block, stats):
    forward = block.forward

    def run(x, c=None, text_states=None, index=None, layout=None, skip_value=None,
            window_size=None, window_cache=None):
        if (not torch.is_inference_mode_enabled() or x.dtype != torch.bfloat16 or x.ndim != 2
                or layout != [slice(0, len(x))] or c is None or c.shape[0] != 1):
            return forward(x, c, text_states, index, layout, skip_value, window_size, window_cache)

        if block.skip_linear is not None:
            x = native_layer_norm(block.skip_norm, block.skip_linear(torch.cat((skip_value, x), dim=-1)))

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            block.adaLN_modulation(c).squeeze(1).chunk(6, dim=1)
        )
        msa_input = trunk_pointwise(native_layer_norm(block.norm1, x), scale_msa, shift_msa, residual=False)
        msa = block.attn1(msa_input, index, window_size=window_size, window_cache=window_cache)
        x = trunk_pointwise(msa, gate_msa, x, residual=True)
        x = x + block.attn2(native_layer_norm(block.norm2, x), text_states, layout)
        mlp_input = trunk_pointwise(native_layer_norm(block.norm3, x), scale_mlp, shift_mlp, residual=False)
        out = trunk_pointwise(block.mlp(mlp_input), gate_mlp, x, residual=True)
        stats["blocks"] += 1
        return out

    return run


@contextmanager
def fused_trunk(denoiser, *, enabled):
    stats = {"blocks": 0}
    if not enabled:
        yield stats
        return

    parameter = next(denoiser.parameters())
    if (not torch.version.hip or not parameter.is_cuda or parameter.dtype != torch.bfloat16
            or torch.cuda.get_device_properties(parameter.device).gcnArchName.split(":")[0] != "gfx1030"):
        raise RuntimeError("The fused Direct3D-V3 trunk requires BF16 weights on gfx1030")
    load_trunk_pointwise()
    previous = []
    try:
        for block in denoiser.blocks:
            previous.append((block, vars(block).get("forward")))
            block.forward = _single_layout_forward(block, stats)
        yield stats
    finally:
        for block, forward in previous:
            if forward is None:
                del block.forward
            else:
                block.forward = forward
