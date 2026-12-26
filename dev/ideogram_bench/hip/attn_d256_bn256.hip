// BN=256, WG=256, R=4 Q rows/thread, 16 K cols/thread (4 groups of 4).
// Q LDS 32 KiB + K chunk (CH_F=8 half2 features) 8 KiB = 40 KiB; P staged in
// the same 8 KiB buffer in four 32-pair phases. V pre-packed global pairs.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <vector>
#include <algorithm>

typedef __fp16 fp16x2_v2 __attribute__((ext_vector_type(2)));
template<int D>
__device__ __forceinline__ float fdot2_v2(uint32_t a, uint32_t b, float c) {
    fp16x2_v2 va = __builtin_bit_cast(fp16x2_v2, a);
    fp16x2_v2 vb = __builtin_bit_cast(fp16x2_v2, b);
    return __builtin_amdgcn_fdot2(va, vb, c, false);
}
__device__ __forceinline__ uint32_t pack_h2_f32_v2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return __builtin_bit_cast(uint32_t, h);
}

__global__ __launch_bounds__(256)
void pack_v_pairs_pad(const __half* __restrict__ V, uint32_t* __restrict__ VP,
                      int H, int N, int NPp) {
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
    VP[static_cast<size_t>(h) * NPp * D + idx] = static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

template <int CH_F, int AMIN, int AMAX>
__attribute__((amdgpu_waves_per_eu(AMIN, AMAX)))
__launch_bounds__(256)
__global__ void attn_d256_bn256(
    const __half* __restrict__ Q, const __half* __restrict__ K,
    const uint32_t* __restrict__ VP, float* __restrict__ O,
    int Hq, int N, int NPp, float sm_scale_log2e) {
    constexpr int D = 256, BM = 64, BN = 256, F = D / 2, R = 4, DC = D / 16, DC4 = DC / 4;
    constexpr int NCH = F / CH_F;
    constexpr int KPT = 16;
    __shared__ uint32_t qlds[F * BM];
    __shared__ uint32_t kvlds[CH_F * BN]; // 8 KiB for CH_F=8; reused as P buffer (32 pairs)
    const int q_blk = blockIdx.x, hq = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int qo = ty * 4;
    const int q_start = q_blk * BM;
    const size_t head_off = (static_cast<size_t>(b) * Hq + hq) * N * D;
    const __half* Qh = Q + head_off;
    const __half* Kh = K + head_off;
    const uint32_t* VPh = VP + static_cast<size_t>((b * Hq + hq)) * NPp * D;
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
    float m[R], l[R], acc[R][DC];
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        m[i] = -INFINITY; l[i] = 0.0f;
        #pragma unroll
        for (int j = 0; j < DC; ++j) acc[i][j] = 0.0f;
    }
    const int ntiles = (N + BN - 1) / BN;
    for (int tile = 0; tile < ntiles; ++tile) {
        const int ks0 = tile * BN;
        float sf[R][KPT];
        #pragma unroll
        for (int i = 0; i < R; ++i)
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
                uint4 qa = *reinterpret_cast<const uint4*>(&qlds[qidx]);
                uint4 kb[4];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int token_pos = g * 64 + tx * 4;
                    kb[g] = *reinterpret_cast<const uint4*>(&kvlds[dl * BN + (token_pos ^ swz)]);
                }
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    uint32_t qv = (i==0?qa.x:(i==1?qa.y:(i==2?qa.z:qa.w)));
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        sf[i][g*4+0] = fdot2_v2<D>(qv, kb[g].x, sf[i][g*4+0]);
                        sf[i][g*4+1] = fdot2_v2<D>(qv, kb[g].y, sf[i][g*4+1]);
                        sf[i][g*4+2] = fdot2_v2<D>(qv, kb[g].z, sf[i][g*4+2]);
                        sf[i][g*4+3] = fdot2_v2<D>(qv, kb[g].w, sf[i][g*4+3]);
                    }
                }
            }
            __syncthreads();
        }
        const bool need_tail = (ks0 + BN > N);
        uint32_t pp[R][8];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            float p[KPT];
            #pragma unroll
            for (int j = 0; j < KPT; ++j) {
                const int tok = (j / 4) * 64 + tx * 4 + (j % 4);
                const int kc = ks0 + tok;
                bool ok = !need_tail || (kc < N);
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
            for (int j = 0; j < KPT; ++j) {
                p[j] = (p[j] == -INFINITY) ? 0.0f : exp2f(p[j] - mn);
                if (j & 1) pp[i][j >> 1] = pack_h2_f32_v2(p[j-1], p[j]);
            }
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < KPT; ++j) sum += p[j];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);
            l[i] += sum;
        }
        uint32_t* P = kvlds;
        const size_t pair_base = static_cast<size_t>(ks0 >> 1);
        #pragma unroll
        for (int phase = 0; phase < 4; ++phase) {
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                P[(2 * tx + 0) * BM + qo + i] = pp[i][phase * 2 + 0];
                P[(2 * tx + 1) * BM + qo + i] = pp[i][phase * 2 + 1];
            }
            __syncthreads();
            const uint32_t* Vtile = VPh + (pair_base + phase * 32) * D;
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
                for (int i = 0; i < R; ++i)
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g*4+0] = fdot2_v2<D>(pv[i], vv[g].x, acc[i][g*4+0]);
                        acc[i][g*4+1] = fdot2_v2<D>(pv[i], vv[g].y, acc[i][g*4+1]);
                        acc[i][g*4+2] = fdot2_v2<D>(pv[i], vv[g].z, acc[i][g*4+2]);
                        acc[i][g*4+3] = fdot2_v2<D>(pv[i], vv[g].w, acc[i][g*4+3]);
                    }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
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

int main() {
    const int B = 1, H = 18, N = 4383, D = 256;
    const int ntiles = (N + 255) / 256;
    const int NPp = ntiles * 128;
    size_t n = (size_t)B * H * N * D;
    __half *dQ, *dK, *dV; float *dO, *dO2; uint32_t *dVP;
    hipMalloc(&dQ, n*2); hipMalloc(&dK, n*2); hipMalloc(&dV, n*2);
    hipMalloc(&dO, n*4); hipMalloc(&dO2, n*4); hipMalloc(&dVP, (size_t)B*H*NPp*D*4);
    std::vector<__half> h(n);
    for (size_t i = 0; i < n; ++i)
        h[i] = __float2half((float)((i * 2654435761u) % 1000) / 1000.0f - 0.5f);
    hipMemcpy(dQ, h.data(), n*2, hipMemcpyHostToDevice);
    hipMemcpy(dK, h.data(), n*2, hipMemcpyHostToDevice);
    hipMemcpy(dV, h.data(), n*2, hipMemcpyHostToDevice);
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    float scale = (1.0f / sqrtf((float)D)) * 1.4426950408889634f;
    dim3 pgrid((NPp * D + 255) / 256, H, 1);
    pack_v_pairs_pad<<<pgrid, 256>>>(dV, dVP, H, N, NPp);
    auto timeit = [&](const char* name, auto fn) {
        fn(); hipDeviceSynchronize();
        float best = 1e9;
        for (int r = 0; r < 7; ++r) {
            hipEventRecord(e0); fn(); hipEventRecord(e1); hipEventSynchronize(e1);
            float ms; hipEventElapsedTime(&ms, e0, e1); best = std::min(best, ms);
        }
        double flops = 4.0 * H * N * N * D;
        printf("%-20s %8.2f ms  %6.2f TF/s\n", name, best, flops / best / 1e9);
    };
    dim3 grid((N + 63) / 64, H, B);
    timeit("bn256 CH8 a4,8", [&](){ attn_d256_bn256<8,4,8><<<grid, 256>>>(dQ,dK,dVP,dO,H,N,NPp,scale); });
    timeit("bn256 CH8 a4,4", [&](){ attn_d256_bn256<8,4,4><<<grid, 256>>>(dQ,dK,dVP,dO2,H,N,NPp,scale); });
    timeit("bn256 CH8 a2,8", [&](){ attn_d256_bn256<8,2,8><<<grid, 256>>>(dQ,dK,dVP,dO,H,N,NPp,scale); });
    attn_d256_bn256<8,4,8><<<grid, 256>>>(dQ,dK,dVP,dO,H,N,NPp,scale);
    attn_d256_bn256<8,4,8><<<grid, 256>>>(dQ,dK,dVP,dO2,H,N,NPp,scale);
    hipDeviceSynchronize();
    std::vector<float> a(n), b(n);
    hipMemcpy(a.data(), dO, n*4, hipMemcpyDeviceToHost);
    hipMemcpy(b.data(), dO2, n*4, hipMemcpyDeviceToHost);
    size_t na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) { if (!std::isfinite(a[i])) na++; if (!std::isfinite(b[i])) nb++; }
    printf("finite check na=%zu nb=%zu a0=%g b0=%g\n", na, nb, a[0], b[0]);
    return 0;
}
