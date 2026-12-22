// SPDX-License-Identifier: MIT
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

using Bf16 = __hip_bfloat16;

template<bool Residual>
__global__ void trunk_pointwise(const Bf16* input, const Bf16* multiplier,
                                const Bf16* addend, Bf16* output, int count, int width) {
    const int offset = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (offset >= count) return;
    const int column = offset % width;
    for (int i = 0; i < 2; ++i) {
        const int index = offset + i;
        const float coefficient = float(multiplier[column + i]);
        // Preserve the BF16 roundings of (1 + scale), multiplication and addition.
        const float scale = Residual ? coefficient : float(Bf16(1.0f + coefficient));
        const Bf16 product(float(input[index]) * scale);
        output[index] = Bf16(float(product) + float(addend[Residual ? index : column + i]));
    }
}

extern "C" int rdna2_trunk_pointwise_launch(
    const Bf16* input, const Bf16* multiplier, const Bf16* addend, Bf16* output,
    int count, int width, int residual, hipStream_t stream) {
    constexpr int threads = 256;
    const int blocks = (count - 1) / (2 * threads) + 1;
    if (residual) {
        trunk_pointwise<true><<<blocks, threads, 0, stream>>>(input, multiplier, addend, output, count, width);
    } else {
        trunk_pointwise<false><<<blocks, threads, 0, stream>>>(input, multiplier, addend, output, count, width);
    }
    return hipGetLastError();
}
