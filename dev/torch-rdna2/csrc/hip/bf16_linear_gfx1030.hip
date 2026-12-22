// SPDX-License-Identifier: MIT
#include "../common/rdna2_isa.cuh"

namespace {

// Each 256-thread workgroup forms one 128x64 output tile. Each lane owns
// eight rows and four columns. LDS holds BF16 pairs transposed by K so lanes
// can broadcast activations and read adjacent weights.
constexpr int rows = 128;
constexpr int cols = 64;
constexpr int depth = 16;
constexpr int threads = 256;

__global__ __launch_bounds__(threads) void linear_bf16(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ out,
    int m, int n, int k) {
    __shared__ uint32_t a[depth / 2][rows];
    __shared__ uint32_t b[depth / 2][cols];
    const int tid = threadIdx.x;
    const int row_base = blockIdx.y * rows;
    const int col_base = blockIdx.x * cols;
    const int row = tid / 16;
    const int col = tid % 16;
    const int load_row = tid / 2;
    const int load_pair = (tid % 2) * 4;
    float sum[8][4] = {};

    for (int offset = 0; offset < k; offset += depth) {
        uint4 av{};
        if (row_base + load_row < m) {
            av = *reinterpret_cast<const uint4*>(x + (row_base + load_row) * k
                                                + offset + 2 * load_pair);
        }
        a[load_pair + 0][load_row] = av.x;
        a[load_pair + 1][load_row] = av.y;
        a[load_pair + 2][load_row] = av.z;
        a[load_pair + 3][load_row] = av.w;
        if (load_row < cols) {
            uint4 bv{};
            if (col_base + load_row < n) {
                bv = *reinterpret_cast<const uint4*>(weight + (col_base + load_row) * k
                                                    + offset + 2 * load_pair);
            }
            b[load_pair + 0][load_row] = bv.x;
            b[load_pair + 1][load_row] = bv.y;
            b[load_pair + 2][load_row] = bv.z;
            b[load_pair + 3][load_row] = bv.w;
        }
        __syncthreads();
        #pragma unroll
        for (int pair = 0; pair < depth / 2; ++pair) {
            float b0[4], b1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t packed = b[pair][col + j * 16];
                b0[j] = __uint_as_float(packed << 16);
                b1[j] = __uint_as_float(packed & 0xffff0000u);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t packed = a[pair][row + i * 16];
                const float a0 = __uint_as_float(packed << 16);
                const float a1 = __uint_as_float(packed & 0xffff0000u);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sum[i][j] = fmaf(a0, b0[j], sum[i][j]);
                    sum[i][j] = fmaf(a1, b1[j], sum[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = col_base + col + j * 16;
        if (c < n) {
            const float offset = bias ? rdna2_isa::bf16_to_f32(bias[c]) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = row_base + row + i * 16;
                if (r < m) {
                    out[static_cast<size_t>(r) * n + c] = rdna2_isa::f32_to_bf16_rne(sum[i][j] + offset);
                }
            }
        }
    }
}

}  // namespace

extern "C" int rdna2_bf16_linear_launch(
    const uint16_t* x, const uint16_t* weight, const uint16_t* bias,
    uint16_t* out, int m, int n, int k, hipStream_t stream) {
    if (!x || !weight || !out || m <= 0 || n <= 0 || k <= 0 || (k % depth)) {
        return hipErrorInvalidValue;
    }
    linear_bf16<<<dim3((n + cols - 1) / cols, (m + rows - 1) / rows), threads, 0, stream>>>(
        x, weight, bias, out, m, n, k);
    return hipGetLastError();
}
