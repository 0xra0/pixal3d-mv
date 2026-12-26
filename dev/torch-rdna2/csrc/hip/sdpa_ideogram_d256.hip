// SPDX-License-Identifier: MIT
// Native RDNA2 (gfx1030/1031/1032) fused attention for Ideogram 4 D=256.
//
// Shape-specialized kernel for BHSD fp16 Q/K/V, fp32 output, full (unmasked)
// sequence attention:
//   BM=64, BN=128, WG=256 (16 ty groups x 16 tx lanes), R=4 Q rows/thread,
//   8 K columns/thread (two 4-token groups at offsets 0 and 64).
//   Q in LDS: 128 half2 features x 64 rows = 32 KiB.
//   K streams in 8 chunks of CH_F=16 half2 features: 16 x 128 x 4B = 8 KiB.
//   Softmax probabilities are staged into the same 8 KiB LDS buffer in two
//   32-pair phases. V is read directly from a pre-packed global token-pair
//   layout (uint32 = two fp16 token values per channel), avoiding the slow
//   per-tile V LDS repack and keeping occupancy at 3 CTAs/CU (6 waves/SIMD).
//   Resource use: VGPR ~150, LDS 40 KiB, zero spills.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

namespace {

typedef __fp16 fp16x2_ideo __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float fdot2_ideo(uint32_t a, uint32_t b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    fp16x2_ideo va = __builtin_bit_cast(fp16x2_ideo, a);
    fp16x2_ideo vb = __builtin_bit_cast(fp16x2_ideo, b);
    return __builtin_amdgcn_fdot2(va, vb, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t pack_h2_ideo(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return __builtin_bit_cast(uint32_t, h);
}

__global__ __launch_bounds__(256)
void ideo_pack_v_pairs(const __half* __restrict__ V, uint32_t* __restrict__ VP,
                       int Htot, int N, int NPp) {
    constexpr int D = 256;
    const int h = blockIdx.y;
    const size_t head_off = static_cast<size_t>(h) * N * D;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(NPp) * D;
    if (idx >= total) return;
    const int rp = static_cast<int>(idx / D);
    const int ch = static_cast<int>(idx % D);
    const int t0 = rp * 2, t1 = t0 + 1;
    const uint16_t a = (t0 < N) ? reinterpret_cast<const uint16_t*>(V + head_off + static_cast<size_t>(t0) * D)[ch] : 0;
    const uint16_t b = (t1 < N) ? reinterpret_cast<const uint16_t*>(V + head_off + static_cast<size_t>(t1) * D)[ch] : 0;
    VP[static_cast<size_t>(h) * NPp * D + idx] =
        static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

constexpr int CH_F = 16;
constexpr int BM = 64, BN = 128, F_DIM = 128, R_ROWS = 4, DC = 16, DC4 = 4;

__attribute__((amdgpu_waves_per_eu(4, 8)))
__launch_bounds__(256)
__global__ void ideo_attn_d256_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ K,
    const uint32_t* __restrict__ VP, float* __restrict__ O,
    int Hq, int N, int NPp, float sm_scale_log2e) {
    constexpr int D = 256;
    constexpr int NCH = F_DIM / CH_F; // 8
    constexpr int KPT = 8;
    __shared__ uint32_t qlds[F_DIM * BM];
    __shared__ uint32_t kvlds[CH_F * BN]; // 8 KiB; reused as probability stage
    const int q_blk = blockIdx.x, hq = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int qo = ty * 4;
    const int ko = tx * 4, ko2 = 64 + tx * 4;
    const int q_start = q_blk * BM;
    const size_t head_off = (static_cast<size_t>(b) * Hq + hq) * N * D;
    const __half* Qh = Q + head_off;
    const __half* Kh = K + head_off;
    const uint32_t* VPh = VP + static_cast<size_t>(b * Hq + hq) * NPp * D;
    float* Oh = O + head_off;

    {
        constexpr int T_PER_ROW = D / 8;
        constexpr int ROWS_PER_IT = 256 / T_PER_ROW;
        const int ld_r0 = tid / T_PER_ROW;
        const int ld_c8 = (tid % T_PER_ROW) * 8;
        const int ld_feat = ld_c8 >> 1;
        #pragma unroll
        for (int it = 0; it < BM / ROWS_PER_IT; ++it) {
            const int r = it * ROWS_PER_IT + ld_r0;
            const int gr = q_start + r;
            uint4 qv = (gr < N) ? *reinterpret_cast<const uint4*>(Qh + static_cast<size_t>(gr) * D + ld_c8)
                                : make_uint4(0,0,0,0);
            const int c = ld_feat / CH_F;
            const int dl = ld_feat % CH_F;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int f = dl + j;
                qlds[(c * CH_F + f) * BM + (r ^ ((f / (CH_F/4)) * 8))] =
                    (j==0?qv.x:(j==1?qv.y:(j==2?qv.z:qv.w)));
            }
        }
    }
    float m[R_ROWS], l[R_ROWS], acc[R_ROWS][DC];
    #pragma unroll
    for (int i = 0; i < R_ROWS; ++i) {
        m[i] = -INFINITY; l[i] = 0.0f;
        #pragma unroll
        for (int j = 0; j < DC; ++j) acc[i][j] = 0.0f;
    }
    const int ntiles = (N + BN - 1) / BN;
    for (int tile = 0; tile < ntiles; ++tile) {
        const int ks0 = tile * BN;
        float sf[R_ROWS][KPT];
        #pragma unroll
        for (int i = 0; i < R_ROWS; ++i)
            #pragma unroll
            for (int j = 0; j < KPT; ++j) sf[i][j] = 0.0f;
        #pragma unroll 1
        for (int c = 0; c < NCH; ++c) {
            {
                constexpr int CH_D = CH_F * 2;
                constexpr int U_PER_ROW = CH_D / 8;
                constexpr int ROWS_PER_IT = 256 / U_PER_ROW;
                const int r0 = tid / U_PER_ROW;
                const int u = tid % U_PER_ROW;
                const int c8 = u * 8;
                const int dl0 = u * 4;
                #pragma unroll
                for (int it = 0; it < BN / ROWS_PER_IT; ++it) {
                    const int r = it * ROWS_PER_IT + r0;
                    const int gn = ks0 + r;
                    uint4 kv = (gn < N) ? *reinterpret_cast<const uint4*>(Kh + static_cast<size_t>(gn) * D + c * CH_D + c8)
                                        : make_uint4(0,0,0,0);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int f = dl0 + j;
                        kvlds[f * BN + (r ^ ((f / (CH_F/4)) * 8))] =
                            (j==0?kv.x:(j==1?kv.y:(j==2?kv.z:kv.w)));
                    }
                }
            }
            __syncthreads();
            #pragma unroll 2
            for (int dl = 0; dl < CH_F; ++dl) {
                const int f = c * CH_F + dl;
                const int swz = (dl / (CH_F/4)) * 8;
                const int qidx = f * BM + (qo ^ swz);
                const int kidx = dl * BN + (ko ^ swz);
                const int kidx2 = dl * BN + (ko2 ^ swz);
                uint4 qa = *reinterpret_cast<const uint4*>(&qlds[qidx]);
                uint4 kb0 = *reinterpret_cast<const uint4*>(&kvlds[kidx]);
                uint4 kb1 = *reinterpret_cast<const uint4*>(&kvlds[kidx2]);
                sf[0][0]=fdot2_ideo(qa.x,kb0.x,sf[0][0]); sf[0][1]=fdot2_ideo(qa.x,kb0.y,sf[0][1]);
                sf[0][2]=fdot2_ideo(qa.x,kb0.z,sf[0][2]); sf[0][3]=fdot2_ideo(qa.x,kb0.w,sf[0][3]);
                sf[0][4]=fdot2_ideo(qa.x,kb1.x,sf[0][4]); sf[0][5]=fdot2_ideo(qa.x,kb1.y,sf[0][5]);
                sf[0][6]=fdot2_ideo(qa.x,kb1.z,sf[0][6]); sf[0][7]=fdot2_ideo(qa.x,kb1.w,sf[0][7]);
                sf[1][0]=fdot2_ideo(qa.y,kb0.x,sf[1][0]); sf[1][1]=fdot2_ideo(qa.y,kb0.y,sf[1][1]);
                sf[1][2]=fdot2_ideo(qa.y,kb0.z,sf[1][2]); sf[1][3]=fdot2_ideo(qa.y,kb0.w,sf[1][3]);
                sf[1][4]=fdot2_ideo(qa.y,kb1.x,sf[1][4]); sf[1][5]=fdot2_ideo(qa.y,kb1.y,sf[1][5]);
                sf[1][6]=fdot2_ideo(qa.y,kb1.z,sf[1][6]); sf[1][7]=fdot2_ideo(qa.y,kb1.w,sf[1][7]);
                sf[2][0]=fdot2_ideo(qa.z,kb0.x,sf[2][0]); sf[2][1]=fdot2_ideo(qa.z,kb0.y,sf[2][1]);
                sf[2][2]=fdot2_ideo(qa.z,kb0.z,sf[2][2]); sf[2][3]=fdot2_ideo(qa.z,kb0.w,sf[2][3]);
                sf[2][4]=fdot2_ideo(qa.z,kb1.x,sf[2][4]); sf[2][5]=fdot2_ideo(qa.z,kb1.y,sf[2][5]);
                sf[2][6]=fdot2_ideo(qa.z,kb1.z,sf[2][6]); sf[2][7]=fdot2_ideo(qa.z,kb1.w,sf[2][7]);
                sf[3][0]=fdot2_ideo(qa.w,kb0.x,sf[3][0]); sf[3][1]=fdot2_ideo(qa.w,kb0.y,sf[3][1]);
                sf[3][2]=fdot2_ideo(qa.w,kb0.z,sf[3][2]); sf[3][3]=fdot2_ideo(qa.w,kb0.w,sf[3][3]);
                sf[3][4]=fdot2_ideo(qa.w,kb1.x,sf[3][4]); sf[3][5]=fdot2_ideo(qa.w,kb1.y,sf[3][5]);
                sf[3][6]=fdot2_ideo(qa.w,kb1.z,sf[3][6]); sf[3][7]=fdot2_ideo(qa.w,kb1.w,sf[3][7]);
            }
            __syncthreads();
        }
        const bool need_tail = (ks0 + BN > N);
        uint32_t pp[R_ROWS][4];
        #pragma unroll
        for (int i = 0; i < R_ROWS; ++i) {
            float p[KPT];
            #pragma unroll
            for (int j = 0; j < KPT; ++j) {
                const int kc = ks0 + ((j < 4) ? (ko + j) : (ko2 + (j - 4)));
                const bool ok = !need_tail || (kc < N);
                p[j] = ok ? sf[i][j] * sm_scale_log2e : -INFINITY;
            }
            float rm = p[0];
            #pragma unroll
            for (int j = 1; j < KPT; ++j) rm = fmaxf(rm, p[j]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) rm = fmaxf(rm, __shfl_xor(rm, off, 16));
            const float mn = fmaxf(m[i], rm);
            if (mn > m[i] && l[i] > 0.0f) {
                const float al = exp2f(m[i] - mn);
                l[i] *= al;
                #pragma unroll
                for (int j = 0; j < DC; ++j) acc[i][j] *= al;
            }
            m[i] = mn;
            #pragma unroll
            for (int j = 0; j < KPT; ++j) p[j] = (p[j] == -INFINITY) ? 0.0f : exp2f(p[j] - mn);
            float sum = ((p[0]+p[1])+(p[2]+p[3])) + ((p[4]+p[5])+(p[6]+p[7]));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);
            l[i] += sum;
            #pragma unroll
            for (int q = 0; q < 4; ++q) pp[i][q] = pack_h2_ideo(p[2*q], p[2*q+1]);
        }
        uint32_t* P = kvlds;
        const size_t pair_base = static_cast<size_t>(ks0 >> 1);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int i = 0; i < R_ROWS; ++i) {
                P[(2 * tx + 0) * BM + qo + i] = pp[i][half * 2 + 0];
                P[(2 * tx + 1) * BM + qo + i] = pp[i][half * 2 + 1];
            }
            __syncthreads();
            const uint32_t* Vtile = VPh + (pair_base + half * 32) * D;
            #pragma unroll 2
            for (int rp = 0; rp < 32; ++rp) {
                uint4 pvv = *reinterpret_cast<const uint4*>(&P[rp * BM + qo]);
                uint32_t pv[4] = {pvv.x, pvv.y, pvv.z, pvv.w};
                uint4 vv[DC4];
                const size_t basev = static_cast<size_t>(rp) * D + tx * 4;
                #pragma unroll
                for (int g = 0; g < DC4; ++g)
                    vv[g] = *reinterpret_cast<const uint4*>(&Vtile[basev + g * 64]);
                #pragma unroll
                for (int i = 0; i < R_ROWS; ++i)
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g*4+0] = fdot2_ideo(pv[i], vv[g].x, acc[i][g*4+0]);
                        acc[i][g*4+1] = fdot2_ideo(pv[i], vv[g].y, acc[i][g*4+1]);
                        acc[i][g*4+2] = fdot2_ideo(pv[i], vv[g].z, acc[i][g*4+2]);
                        acc[i][g*4+3] = fdot2_ideo(pv[i], vv[g].w, acc[i][g*4+3]);
                    }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i = 0; i < R_ROWS; ++i) {
        const int qr = q_start + qo + i;
        if (qr >= N) continue;
        const float inv_l = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
        float* orow = Oh + static_cast<size_t>(qr) * D;
        #pragma unroll
        for (int g = 0; g < DC4; ++g) {
            const int col = g * 64 + tx * 4;
            orow[col+0] = acc[i][g*4+0] * inv_l;
            orow[col+1] = acc[i][g*4+1] * inv_l;
            orow[col+2] = acc[i][g*4+2] * inv_l;
            orow[col+3] = acc[i][g*4+3] * inv_l;
        }
    }
}

// ---------------------------------------------------------------------------
// Strided FP32 input path: avoids Python-level reshape/cast copies for
// Ideogram's BLHD Q/K and interleaved QKV V views.
//   Q: FP32 [B,H,N,D] arbitrary positive strides (D contiguous)
//   K: cast once to FP16 contiguous BLHD [B,N,H,D] (cached workspace)
//   V: FP32 strided -> packed token-pair uint32 workspace
//   O: FP32 contiguous BLHD [B,N,H,D]
__global__ __launch_bounds__(256)
void ideo_pack_v_pairs_f32(const float* __restrict__ V, uint32_t* __restrict__ VP,
                           int B, int Hq, int N, int NPp,
                           int64_t v_bs, int64_t v_hs, int64_t v_ts) {
    constexpr int D = 256;
    const int bh = blockIdx.y;
    const int b = bh / Hq;
    const int h = bh - b * Hq;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(NPp) * 64; // 64 float4 channel-quads
    if (idx >= total) return;
    const int d4 = static_cast<int>(idx & 63);
    const int rp = static_cast<int>(idx >> 6);
    const int t0 = rp * 2, t1 = t0 + 1;
    const float* vh = V + static_cast<int64_t>(b) * v_bs + static_cast<int64_t>(h) * v_hs;
    float4 a = make_float4(0,0,0,0), c = make_float4(0,0,0,0);
    if (t0 < N) a = *reinterpret_cast<const float4*>(vh + static_cast<int64_t>(t0) * v_ts + d4 * 4);
    if (t1 < N) c = *reinterpret_cast<const float4*>(vh + static_cast<int64_t>(t1) * v_ts + d4 * 4);
    uint32_t p0 = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, __float2half_rn(a.x))) |
                  (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, __float2half_rn(c.x))) << 16);
    uint32_t p1 = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, __float2half_rn(a.y))) |
                  (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, __float2half_rn(c.y))) << 16);
    uint32_t p2 = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, __float2half_rn(a.z))) |
                  (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, __float2half_rn(c.z))) << 16);
    uint32_t p3 = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, __float2half_rn(a.w))) |
                  (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, __float2half_rn(c.w))) << 16);
    *reinterpret_cast<uint4*>(VP + static_cast<size_t>(bh) * NPp * D + static_cast<size_t>(rp) * D + d4 * 4)
        = make_uint4(p0, p1, p2, p3);
}

__global__ __launch_bounds__(256)
void ideo_cast_k_f32_f16(const float* __restrict__ K, __half* __restrict__ K16,
                         int B, int Hq, int N,
                         int64_t k_bs, int64_t k_hs, int64_t k_ts) {
    constexpr int D = 256;
    const size_t quads = static_cast<size_t>(B) * Hq * N * (D / 4);
    const size_t qidx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (qidx >= quads) return;
    const int d4 = static_cast<int>(qidx & 63);          // D/4 = 64
    size_t t = qidx >> 6;
    const int row = static_cast<int>(t % N); t /= N;
    const int h = static_cast<int>(t % Hq);
    const int b = static_cast<int>(t / Hq);
    const float* src = K + static_cast<int64_t>(b) * k_bs + static_cast<int64_t>(h) * k_hs
                        + static_cast<int64_t>(row) * k_ts + d4 * 4;
    float4 v = *reinterpret_cast<const float4*>(src);
    __half2 lo = __floats2half2_rn(v.x, v.y);
    __half2 hi = __floats2half2_rn(v.z, v.w);
    uint2 out = make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi));
    size_t dst = ((static_cast<size_t>(b) * Hq + h) * N + row) * D + d4 * 4;
    *reinterpret_cast<uint2*>(K16 + dst) = out;
}

__attribute__((amdgpu_waves_per_eu(4, 8)))
__launch_bounds__(256)
__global__ void ideo_attn_d256_strided_f32_kernel(
    const float* __restrict__ Q, const __half* __restrict__ K,
    const uint32_t* __restrict__ VP, float* __restrict__ O,
    int Hq, int N, int NPp, float sm_scale_log2e,
    int64_t q_bs, int64_t q_hs, int64_t q_ts,
    int64_t k_bs, int64_t k_hs, int64_t k_ts,
    int64_t o_bs, int64_t o_hs, int64_t o_ts) {
    constexpr int D = 256;
    constexpr int NCH = F_DIM / CH_F;
    constexpr int KPT = 8;
    __shared__ uint32_t qlds[F_DIM * BM];
    __shared__ uint32_t kvlds[CH_F * BN];
    const int q_blk = blockIdx.x, hq = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int qo = ty * 4;
    const int ko = tx * 4, ko2 = 64 + tx * 4;
    const int q_start = q_blk * BM;
    const float* Qh = Q + static_cast<int64_t>(b) * q_bs + static_cast<int64_t>(hq) * q_hs;
    const __half* Kh = K + static_cast<int64_t>(b) * k_bs + static_cast<int64_t>(hq) * k_hs;
    const uint32_t* VPh = VP + static_cast<size_t>(b * Hq + hq) * NPp * D;
    float* Oh = O + static_cast<int64_t>(b) * o_bs + static_cast<int64_t>(hq) * o_hs;

    {
        constexpr int T_PER_ROW = D / 8;
        constexpr int ROWS_PER_IT = 256 / T_PER_ROW;
        const int ld_r0 = tid / T_PER_ROW;
        const int ld_c8 = (tid % T_PER_ROW) * 8;
        const int ld_feat = ld_c8 >> 1;
        #pragma unroll
        for (int it = 0; it < BM / ROWS_PER_IT; ++it) {
            const int r = it * ROWS_PER_IT + ld_r0;
            const int gr = q_start + r;
            uint4 qv = make_uint4(0,0,0,0);
            if (gr < N) {
                const float* qrow = Qh + static_cast<int64_t>(gr) * q_ts + ld_c8;
                float4 f0 = *reinterpret_cast<const float4*>(qrow);
                float4 f1 = *reinterpret_cast<const float4*>(qrow + 4);
                qv.x = __builtin_bit_cast(uint32_t, __floats2half2_rn(f0.x, f0.y));
                qv.y = __builtin_bit_cast(uint32_t, __floats2half2_rn(f0.z, f0.w));
                qv.z = __builtin_bit_cast(uint32_t, __floats2half2_rn(f1.x, f1.y));
                qv.w = __builtin_bit_cast(uint32_t, __floats2half2_rn(f1.z, f1.w));
            }
            const int c = ld_feat / CH_F;
            const int dl = ld_feat % CH_F;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int f = dl + j;
                qlds[(c * CH_F + f) * BM + (r ^ ((f / (CH_F/4)) * 8))] =
                    (j==0?qv.x:(j==1?qv.y:(j==2?qv.z:qv.w)));
            }
        }
    }
    float m[R_ROWS], l[R_ROWS], acc[R_ROWS][DC];
    #pragma unroll
    for (int i = 0; i < R_ROWS; ++i) {
        m[i] = -INFINITY; l[i] = 0.0f;
        #pragma unroll
        for (int j = 0; j < DC; ++j) acc[i][j] = 0.0f;
    }
    const int ntiles = (N + BN - 1) / BN;
    for (int tile = 0; tile < ntiles; ++tile) {
        const int ks0 = tile * BN;
        float sf[R_ROWS][KPT];
        #pragma unroll
        for (int i = 0; i < R_ROWS; ++i)
            #pragma unroll
            for (int j = 0; j < KPT; ++j) sf[i][j] = 0.0f;
        #pragma unroll 1
        for (int c = 0; c < NCH; ++c) {
            {
                constexpr int CH_D = CH_F * 2;
                constexpr int U_PER_ROW = CH_D / 8;
                constexpr int ROWS_PER_IT = 256 / U_PER_ROW;
                const int r0 = tid / U_PER_ROW;
                const int u = tid % U_PER_ROW;
                const int c8 = u * 8;
                const int dl0 = u * 4;
                #pragma unroll
                for (int it = 0; it < BN / ROWS_PER_IT; ++it) {
                    const int r = it * ROWS_PER_IT + r0;
                    const int gn = ks0 + r;
                    uint4 kv = (gn < N) ? *reinterpret_cast<const uint4*>(
                        Kh + static_cast<int64_t>(gn) * k_ts + c * CH_D + c8)
                                        : make_uint4(0,0,0,0);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int f = dl0 + j;
                        kvlds[f * BN + (r ^ ((f / (CH_F/4)) * 8))] =
                            (j==0?kv.x:(j==1?kv.y:(j==2?kv.z:kv.w)));
                    }
                }
            }
            __syncthreads();
            #pragma unroll 2
            for (int dl = 0; dl < CH_F; ++dl) {
                const int f = c * CH_F + dl;
                const int swz = (dl / (CH_F/4)) * 8;
                const int qidx = f * BM + (qo ^ swz);
                const int kidx = dl * BN + (ko ^ swz);
                const int kidx2 = dl * BN + (ko2 ^ swz);
                uint4 qa = *reinterpret_cast<const uint4*>(&qlds[qidx]);
                uint4 kb0 = *reinterpret_cast<const uint4*>(&kvlds[kidx]);
                uint4 kb1 = *reinterpret_cast<const uint4*>(&kvlds[kidx2]);
                sf[0][0]=fdot2_ideo(qa.x,kb0.x,sf[0][0]); sf[0][1]=fdot2_ideo(qa.x,kb0.y,sf[0][1]);
                sf[0][2]=fdot2_ideo(qa.x,kb0.z,sf[0][2]); sf[0][3]=fdot2_ideo(qa.x,kb0.w,sf[0][3]);
                sf[0][4]=fdot2_ideo(qa.x,kb1.x,sf[0][4]); sf[0][5]=fdot2_ideo(qa.x,kb1.y,sf[0][5]);
                sf[0][6]=fdot2_ideo(qa.x,kb1.z,sf[0][6]); sf[0][7]=fdot2_ideo(qa.x,kb1.w,sf[0][7]);
                sf[1][0]=fdot2_ideo(qa.y,kb0.x,sf[1][0]); sf[1][1]=fdot2_ideo(qa.y,kb0.y,sf[1][1]);
                sf[1][2]=fdot2_ideo(qa.y,kb0.z,sf[1][2]); sf[1][3]=fdot2_ideo(qa.y,kb0.w,sf[1][3]);
                sf[1][4]=fdot2_ideo(qa.y,kb1.x,sf[1][4]); sf[1][5]=fdot2_ideo(qa.y,kb1.y,sf[1][5]);
                sf[1][6]=fdot2_ideo(qa.y,kb1.z,sf[1][6]); sf[1][7]=fdot2_ideo(qa.y,kb1.w,sf[1][7]);
                sf[2][0]=fdot2_ideo(qa.z,kb0.x,sf[2][0]); sf[2][1]=fdot2_ideo(qa.z,kb0.y,sf[2][1]);
                sf[2][2]=fdot2_ideo(qa.z,kb0.z,sf[2][2]); sf[2][3]=fdot2_ideo(qa.z,kb0.w,sf[2][3]);
                sf[2][4]=fdot2_ideo(qa.z,kb1.x,sf[2][4]); sf[2][5]=fdot2_ideo(qa.z,kb1.y,sf[2][5]);
                sf[2][6]=fdot2_ideo(qa.z,kb1.z,sf[2][6]); sf[2][7]=fdot2_ideo(qa.z,kb1.w,sf[2][7]);
                sf[3][0]=fdot2_ideo(qa.w,kb0.x,sf[3][0]); sf[3][1]=fdot2_ideo(qa.w,kb0.y,sf[3][1]);
                sf[3][2]=fdot2_ideo(qa.w,kb0.z,sf[3][2]); sf[3][3]=fdot2_ideo(qa.w,kb0.w,sf[3][3]);
                sf[3][4]=fdot2_ideo(qa.w,kb1.x,sf[3][4]); sf[3][5]=fdot2_ideo(qa.w,kb1.y,sf[3][5]);
                sf[3][6]=fdot2_ideo(qa.w,kb1.z,sf[3][6]); sf[3][7]=fdot2_ideo(qa.w,kb1.w,sf[3][7]);
            }
            __syncthreads();
        }
        const bool need_tail = (ks0 + BN > N);
        uint32_t pp[R_ROWS][4];
        #pragma unroll
        for (int i = 0; i < R_ROWS; ++i) {
            float p[KPT];
            #pragma unroll
            for (int j = 0; j < KPT; ++j) {
                const int kc = ks0 + ((j < 4) ? (ko + j) : (ko2 + (j - 4)));
                const bool ok = !need_tail || (kc < N);
                p[j] = ok ? sf[i][j] * sm_scale_log2e : -INFINITY;
            }
            float rm = p[0];
            #pragma unroll
            for (int j = 1; j < KPT; ++j) rm = fmaxf(rm, p[j]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) rm = fmaxf(rm, __shfl_xor(rm, off, 16));
            const float mn = fmaxf(m[i], rm);
            if (mn > m[i] && l[i] > 0.0f) {
                const float al = exp2f(m[i] - mn);
                l[i] *= al;
                #pragma unroll
                for (int j = 0; j < DC; ++j) acc[i][j] *= al;
            }
            m[i] = mn;
            #pragma unroll
            for (int j = 0; j < KPT; ++j) p[j] = (p[j] == -INFINITY) ? 0.0f : exp2f(p[j] - mn);
            float sum = ((p[0]+p[1])+(p[2]+p[3])) + ((p[4]+p[5])+(p[6]+p[7]));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);
            l[i] += sum;
            #pragma unroll
            for (int q = 0; q < 4; ++q) pp[i][q] = pack_h2_ideo(p[2*q], p[2*q+1]);
        }
        uint32_t* P = kvlds;
        const size_t pair_base = static_cast<size_t>(ks0 >> 1);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int i = 0; i < R_ROWS; ++i) {
                P[(2 * tx + 0) * BM + qo + i] = pp[i][half * 2 + 0];
                P[(2 * tx + 1) * BM + qo + i] = pp[i][half * 2 + 1];
            }
            __syncthreads();
            const uint32_t* Vtile = VPh + (pair_base + half * 32) * D;
            #pragma unroll 2
            for (int rp = 0; rp < 32; ++rp) {
                uint4 pvv = *reinterpret_cast<const uint4*>(&P[rp * BM + qo]);
                uint32_t pv[4] = {pvv.x, pvv.y, pvv.z, pvv.w};
                uint4 vv[DC4];
                const size_t basev = static_cast<size_t>(rp) * D + tx * 4;
                #pragma unroll
                for (int g = 0; g < DC4; ++g)
                    vv[g] = *reinterpret_cast<const uint4*>(&Vtile[basev + g * 64]);
                #pragma unroll
                for (int i = 0; i < R_ROWS; ++i)
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g*4+0] = fdot2_ideo(pv[i], vv[g].x, acc[i][g*4+0]);
                        acc[i][g*4+1] = fdot2_ideo(pv[i], vv[g].y, acc[i][g*4+1]);
                        acc[i][g*4+2] = fdot2_ideo(pv[i], vv[g].z, acc[i][g*4+2]);
                        acc[i][g*4+3] = fdot2_ideo(pv[i], vv[g].w, acc[i][g*4+3]);
                    }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i = 0; i < R_ROWS; ++i) {
        const int qr = q_start + qo + i;
        if (qr >= N) continue;
        const float inv_l = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
        float* orow = Oh + static_cast<int64_t>(qr) * o_ts;
        #pragma unroll
        for (int g = 0; g < DC4; ++g) {
            const int col = g * 64 + tx * 4;
            orow[col+0] = acc[i][g*4+0] * inv_l;
            orow[col+1] = acc[i][g*4+1] * inv_l;
            orow[col+2] = acc[i][g*4+2] * inv_l;
            orow[col+3] = acc[i][g*4+3] * inv_l;
        }
    }
}

} // namespace

extern "C" int rdna2_sdpa_ideogram_d256_launch(
    const void* Q, const void* K, const void* V,
    void* O, void* VP,
    int B, int H, int N, float sm_scale_log2e, void* stream) {
    if (!Q || !K || !V || !O || !VP || B <= 0 || H <= 0 || N <= 0) return -1;
    if (B > 65535 || H > 65535) return -2;
    const int NPp = ((N + BN - 1) / BN) * (BN / 2);
    auto st = static_cast<hipStream_t>(stream);
    dim3 pgrid((static_cast<unsigned>(NPp * 256) + 255) / 256,
               static_cast<unsigned>(B * H), 1);
    hipLaunchKernelGGL(ideo_pack_v_pairs, pgrid, dim3(256), 0, st,
        static_cast<const __half*>(V), static_cast<uint32_t*>(VP),
        B * H, N, NPp);
    dim3 grid((static_cast<unsigned>(N) + BM - 1) / BM,
              static_cast<unsigned>(H), static_cast<unsigned>(B));
    hipLaunchKernelGGL(ideo_attn_d256_kernel, grid, dim3(256), 0, st,
        static_cast<const __half*>(Q), static_cast<const __half*>(K),
        static_cast<const uint32_t*>(VP), static_cast<float*>(O),
        H, N, NPp, sm_scale_log2e);
    return static_cast<int>(hipGetLastError());
}
extern "C" int rdna2_sdpa_ideogram_d256_strided_f32_launch(
    const void* Q, const void* K, const void* V,
    void* O, void* K16, void* VP,
    int B, int H, int N, float sm_scale_log2e,
    int64_t q_bs, int64_t q_hs, int64_t q_ts,
    int64_t k_bs, int64_t k_hs, int64_t k_ts,
    int64_t v_bs, int64_t v_hs, int64_t v_ts, void* stream) {
    if (!Q || !K || !V || !O || !K16 || !VP || B <= 0 || H <= 0 || N <= 0) return -1;
    if (B > 65535 || H > 65535) return -2;
    const int NPp = ((N + BN - 1) / BN) * (BN / 2);
    auto st = static_cast<hipStream_t>(stream);
    dim3 pgrid((static_cast<unsigned>(NPp * 64) + 255) / 256,
               static_cast<unsigned>(B * H), 1);
    hipLaunchKernelGGL(ideo_pack_v_pairs_f32, pgrid, dim3(256), 0, st,
        static_cast<const float*>(V), static_cast<uint32_t*>(VP),
        B, H, N, NPp, v_bs, v_hs, v_ts);
    const size_t kquads = static_cast<size_t>(B) * H * N * 64;
    dim3 kgrid(static_cast<unsigned>((kquads + 255) / 256));
    hipLaunchKernelGGL(ideo_cast_k_f32_f16, kgrid, dim3(256), 0, st,
        static_cast<const float*>(K), static_cast<__half*>(K16),
        B, H, N, k_bs, k_hs, k_ts);
    const int64_t k16_bs = static_cast<int64_t>(H) * N * 256;
    const int64_t k16_hs = static_cast<int64_t>(N) * 256;
    const int64_t k16_ts = 256;
    const int64_t o_bs = static_cast<int64_t>(N) * H * 256;
    const int64_t o_hs = 256;
    const int64_t o_ts = static_cast<int64_t>(H) * 256;
    dim3 grid((static_cast<unsigned>(N) + BM - 1) / BM,
              static_cast<unsigned>(H), static_cast<unsigned>(B));
    hipLaunchKernelGGL(ideo_attn_d256_strided_f32_kernel, grid, dim3(256), 0, st,
        static_cast<const float*>(Q), static_cast<const __half*>(K16),
        static_cast<const uint32_t*>(VP), static_cast<float*>(O),
        H, N, NPp, sm_scale_log2e,
        q_bs, q_hs, q_ts, k16_bs, k16_hs, k16_ts, o_bs, o_hs, o_ts);
    return static_cast<int>(hipGetLastError());
}
