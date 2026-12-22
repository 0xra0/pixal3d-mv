// SPDX-License-Identifier: MIT
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

using Bf16 = __hip_bfloat16;

__global__ void rotary_d96(const Bf16* q, const Bf16* k, Bf16* q_out, Bf16* k_out,
                           const float2* phases, int pairs, int heads,
                           int64_t q_row, int64_t q_head, int64_t k_row, int64_t k_head) {
    constexpr int pairs_per_head = 48;
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= pairs) return;

    const bool key = blockIdx.y != 0;
    const int component = pair % pairs_per_head;
    const int row_head = pair / pairs_per_head;
    const int token = row_head / heads;
    const int head = row_head % heads;
    const int64_t offset = token * (key ? k_row : q_row) + head * (key ? k_head : q_head) + 2 * component;
    const Bf16* input = key ? k : q;
    Bf16* output = key ? k_out : q_out;
    const float real = float(input[offset]);
    const float imag = float(input[offset + 1]);
    const float2 phase = phases[token * pairs_per_head + component];

    // Match the contraction order of the tested PyTorch ROCm complex product.
    output[2 * pair] = Bf16(fmaf(real, phase.x, -imag * phase.y));
    output[2 * pair + 1] = Bf16(fmaf(imag, phase.x, real * phase.y));
}

extern "C" int rdna2_rotary_d96_launch(const Bf16* q, const Bf16* k, Bf16* q_out, Bf16* k_out,
                                         const float2* phases, int pairs, int heads,
                                         int64_t q_row, int64_t q_head, int64_t k_row, int64_t k_head,
                                         hipStream_t stream) {
    constexpr int threads = 256;
    const dim3 grid((pairs - 1) / threads + 1, 2);
    rotary_d96<<<grid, threads, 0, stream>>>(q, k, q_out, k_out, phases, pairs, heads, q_row, q_head, k_row, k_head);
    return hipGetLastError();
}
