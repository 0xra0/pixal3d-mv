// Experimental fused FlashAttention D=256 kernels for gfx1030, BHSD fp16 in, fp32 out.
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
template <int F>
__device__ __forceinline__ int qk_swz(int feat, int tok) {
    constexpr int PER = F / 4;
    return feat * 64 + (tok ^ ((feat / PER) * 8));
}
template <int D>
__device__ __forceinline__ int v_swz(int pair, int d_col) {
    return pair * D + (d_col ^ ((pair & 3) * 8));
}

// D=256 specialized: BM=64, BN=64, WG=256 (16x16), R=4, DC=16, DC4=4
__attribute__((amdgpu_waves_per_eu(4, 4)))
__launch_bounds__(256)
__global__ void attn_d256_base(
    const __half* __restrict__ Q, const __half* __restrict__ K,
    const __half* __restrict__ V, float* __restrict__ O,
    int Hq, int N, float sm_scale_log2e) {
    constexpr int D = 256, BM = 64, BN = 64, F = D/2, R = 4, DC = D/16, DC4 = DC/4;
    __shared__ uint32_t qlds[F * BM];
    __shared__ uint32_t kvlds[F * BN];
    const int q_blk = blockIdx.x, hq = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int qo = ty * 4, ko = tx * 4;
    const int q_start = q_blk * BM;
    const size_t head_off = (static_cast<size_t>(b) * Hq + hq) * N * D;
    const __half* Qh = Q + head_off;
    const __half* Kh = K + head_off;
    const __half* Vh = V + head_off;
    float* Oh = O + head_off;

    constexpr int T_PER_ROW = D / 8; // 32 lanes per row -> 8 threads per row? Actually 32 uint4 per row
    constexpr int ROWS_PER_IT = 256 / T_PER_ROW; // 8
    const int ld_r0 = tid / T_PER_ROW;
    const int ld_c8 = (tid % T_PER_ROW) * 8; // 8 halfs
    const int ld_f0 = ld_c8 >> 1;

    #pragma unroll
    for (int it = 0; it < BM / ROWS_PER_IT; ++it) {
        const int r = it * ROWS_PER_IT + ld_r0;
        const int gr = q_start + r;
        uint4 qv = (gr < N) ? *reinterpret_cast<const uint4*>(Qh + static_cast<size_t>(gr) * D + ld_c8)
                            : make_uint4(0,0,0,0);
        qlds[qk_swz<F>(ld_f0+0, r)] = qv.x;
        qlds[qk_swz<F>(ld_f0+1, r)] = qv.y;
        qlds[qk_swz<F>(ld_f0+2, r)] = qv.z;
        qlds[qk_swz<F>(ld_f0+3, r)] = qv.w;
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
        #pragma unroll
        for (int it = 0; it < BN / ROWS_PER_IT; ++it) {
            const int r = it * ROWS_PER_IT + ld_r0;
            const int gn = ks0 + r;
            uint4 kv = (gn < N) ? *reinterpret_cast<const uint4*>(Kh + static_cast<size_t>(gn) * D + ld_c8)
                                : make_uint4(0,0,0,0);
            kvlds[qk_swz<F>(ld_f0+0, r)] = kv.x;
            kvlds[qk_swz<F>(ld_f0+1, r)] = kv.y;
            kvlds[qk_swz<F>(ld_f0+2, r)] = kv.z;
            kvlds[qk_swz<F>(ld_f0+3, r)] = kv.w;
        }
        __syncthreads();
        float sf[R][4];
        #pragma unroll
        for (int i = 0; i < R; ++i) { sf[i][0]=sf[i][1]=sf[i][2]=sf[i][3]=0.0f; }
        #pragma nounroll
        for (int d = 0; d < F; ++d) {
            uint4 qa = *reinterpret_cast<const uint4*>(&qlds[qk_swz<F>(d, qo)]);
            uint4 kb = *reinterpret_cast<const uint4*>(&kvlds[qk_swz<F>(d, ko)]);
            __builtin_amdgcn_sched_barrier(0);
            sf[0][0]=fdot2_v2<D>(qa.x,kb.x,sf[0][0]); sf[0][1]=fdot2_v2<D>(qa.x,kb.y,sf[0][1]);
            sf[0][2]=fdot2_v2<D>(qa.x,kb.z,sf[0][2]); sf[0][3]=fdot2_v2<D>(qa.x,kb.w,sf[0][3]);
            sf[1][0]=fdot2_v2<D>(qa.y,kb.x,sf[1][0]); sf[1][1]=fdot2_v2<D>(qa.y,kb.y,sf[1][1]);
            sf[1][2]=fdot2_v2<D>(qa.y,kb.z,sf[1][2]); sf[1][3]=fdot2_v2<D>(qa.y,kb.w,sf[1][3]);
            sf[2][0]=fdot2_v2<D>(qa.z,kb.x,sf[2][0]); sf[2][1]=fdot2_v2<D>(qa.z,kb.y,sf[2][1]);
            sf[2][2]=fdot2_v2<D>(qa.z,kb.z,sf[2][2]); sf[2][3]=fdot2_v2<D>(qa.z,kb.w,sf[2][3]);
            sf[3][0]=fdot2_v2<D>(qa.w,kb.x,sf[3][0]); sf[3][1]=fdot2_v2<D>(qa.w,kb.y,sf[3][1]);
            sf[3][2]=fdot2_v2<D>(qa.w,kb.z,sf[3][2]); sf[3][3]=fdot2_v2<D>(qa.w,kb.w,sf[3][3]);
            __builtin_amdgcn_sched_barrier(0);
        }
        const bool need_tail = (ks0 + BN > N);
        uint32_t pp0[R], pp1[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            float p[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kc = ks0 + ko + j;
                bool ok = !need_tail || (kc < N);
                p[j] = ok ? sf[i][j] * sm_scale_log2e : -INFINITY;
            }
            float rm = fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3]));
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
            for (int j = 0; j < 4; ++j) p[j] = (p[j] == -INFINITY) ? 0.0f : exp2f(p[j] - mn);
            float sum = (p[0]+p[1])+(p[2]+p[3]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);
            l[i] += sum;
            pp0[i] = pack_h2_f32_v2(p[0], p[1]);
            pp1[i] = pack_h2_f32_v2(p[2], p[3]);
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 32 / ROWS_PER_IT; ++it) {
            const int rp = it * ROWS_PER_IT + ld_r0;
            const int gn0 = ks0 + rp * 2, gn1 = gn0 + 1;
            uint4 va = (gn0 < N) ? *reinterpret_cast<const uint4*>(Vh + static_cast<size_t>(gn0) * D + ld_c8) : make_uint4(0,0,0,0);
            uint4 vb = (gn1 < N) ? *reinterpret_cast<const uint4*>(Vh + static_cast<size_t>(gn1) * D + ld_c8) : make_uint4(0,0,0,0);
            uint4 vlo, vhi;
            // pack two tokens' 8 channels: each u32 = low16 a, low16 b? Replicate original pack
            vlo.x = (va.x & 0xffffu) | ((vb.x & 0xffffu) << 16);
            vlo.y = (va.x >> 16) | (vb.x & 0xffff0000u);
            vlo.z = (va.y & 0xffffu) | ((vb.y & 0xffffu) << 16);
            vlo.w = (va.y >> 16) | (vb.y & 0xffff0000u);
            vhi.x = (va.z & 0xffffu) | ((vb.z & 0xffffu) << 16);
            vhi.y = (va.z >> 16) | (vb.z & 0xffff0000u);
            vhi.z = (va.w & 0xffffu) | ((vb.w & 0xffffu) << 16);
            vhi.w = (va.w >> 16) | (vb.w & 0xffff0000u);
            *reinterpret_cast<uint4*>(&kvlds[v_swz<D>(rp, ld_c8+0)]) = vlo;
            *reinterpret_cast<uint4*>(&kvlds[v_swz<D>(rp, ld_c8+4)]) = vhi;
        }
        __syncthreads();
        #pragma nounroll
        for (int pair = 0; pair < 16; ++pair) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rp = pair * 2 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) pv[i] = __shfl(h ? pp1[i] : pp0[i], pair, 16);
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g)
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g*64 + tx*4)]);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i)
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g*4+0] = fdot2_v2<D>(pv[i], vv[g].x, acc[i][g*4+0]);
                        acc[i][g*4+1] = fdot2_v2<D>(pv[i], vv[g].y, acc[i][g*4+1]);
                        acc[i][g*4+2] = fdot2_v2<D>(pv[i], vv[g].z, acc[i][g*4+2]);
                        acc[i][g*4+3] = fdot2_v2<D>(pv[i], vv[g].w, acc[i][g*4+3]);
                    }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const int qr = q_start + qo + i;
        if (qr >= N) continue;
        const float inv_l = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
        float* orow = Oh + static_cast<size_t>(qr) * D;
        #pragma unroll
        for (int g = 0; g < DC4; ++g) {
            const int col = g*64 + tx*4;
            orow[col+0] = acc[i][g*4+0]*inv_l;
            orow[col+1] = acc[i][g*4+1]*inv_l;
            orow[col+2] = acc[i][g*4+2]*inv_l;
            orow[col+3] = acc[i][g*4+3]*inv_l;
        }
    }
}


// Pack V [H,N,D] fp16 -> VP [H,ceil(N/2),D] u32 where each u32 packs the two
// tokens' fp16 values for one channel (paired tokens 2rp, 2rp+1).
__global__ __launch_bounds__(256)
void pack_v_pairs(const __half* __restrict__ V, uint32_t* __restrict__ VP,
                  int H, int N) {
    constexpr int D = 256;
    const int h = blockIdx.y;
    const size_t head_off = static_cast<size_t>(h) * N * D;
    const int np = (N + 1) >> 1;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(np) * D;
    if (idx >= total) return;
    const int rp = static_cast<int>(idx / D);
    const int ch = static_cast<int>(idx % D);
    const int t0 = rp * 2, t1 = t0 + 1;
    const uint16_t a = (t0 < N) ? reinterpret_cast<const uint16_t*>(V + head_off + static_cast<size_t>(t0) * D)[ch] : 0;
    const uint16_t b = (t1 < N) ? reinterpret_cast<const uint16_t*>(V + head_off + static_cast<size_t>(t1) * D)[ch] : 0;
    VP[static_cast<size_t>(h) * np * D + idx] = static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

// Chunked K QK + direct packed-V PV; BM=64, BN=64, WG=256, D=256.
// LDS = Q 32 KiB + K chunk 8 KiB = 40 KiB -> 3 CTAs/CU (6 waves/SIMD).
template<int CH_F>
__attribute__((amdgpu_waves_per_eu(6, 6)))
__launch_bounds__(256)
__global__ void attn_d256_chunk(
    const __half* __restrict__ Q, const __half* __restrict__ K,
    const uint32_t* __restrict__ VP, float* __restrict__ O,
    int Hq, int N, int NP, float sm_scale_log2e) {
    constexpr int D = 256, BM = 64, BN = 64, F = D/2, R = 4, DC = D/16, DC4 = DC/4;
    constexpr int NCH = F / CH_F; // 4 for CH_F=32
    __shared__ uint32_t qlds[F * BM];
    __shared__ uint32_t kvlds[CH_F * BN];
    const int q_blk = blockIdx.x, hq = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int qo = ty * 4, ko = tx * 4;
    const int q_start = q_blk * BM;
    const size_t head_off = (static_cast<size_t>(b) * Hq + hq) * N * D;
    const __half* Qh = Q + head_off;
    const __half* Kh = K + head_off;
    const uint32_t* VPh = VP + static_cast<size_t>((b * Hq + hq)) * NP * D;
    float* Oh = O + head_off;

    // Q load: 32 threads/row, 8 rows/iter, 8 iters; each load 8 fp16 = 4 half2.
    {
        constexpr int T_PER_ROW = D / 8; // 32
        constexpr int ROWS_PER_IT = 256 / T_PER_ROW; // 8
        const int ld_r0 = tid / T_PER_ROW;
        const int ld_c8 = (tid % T_PER_ROW) * 8;
        const int ld_feat = ld_c8 >> 1; // half2 feature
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
                qlds[(c * CH_F + f) * 64 + (r ^ ((f / (CH_F/4)) * 8))] = (j==0?qv.x:(j==1?qv.y:(j==2?qv.z:qv.w)));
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
        // QK: stream K in NCH feature chunks of CH_F half2 features.
        float sf[R][4];
        #pragma unroll
        for (int i = 0; i < R; ++i) { sf[i][0]=sf[i][1]=sf[i][2]=sf[i][3]=0.0f; }
        #pragma unroll 1
        for (int c = 0; c < NCH; ++c) {
            // cooperative load K chunk: 64 tokens x 64 channels = 512 uint4 -> 2/thread
            {
                constexpr int CH_D = CH_F * 2; // channels per chunk (64)
                constexpr int U_PER_ROW = CH_D / 8; // 8 uint4 per token row
                const int r0 = tid / U_PER_ROW; // 0..31
                const int u = tid % U_PER_ROW; // 0..7
                const int c8 = u * 8;
                const int dl0 = u * 4;
                #pragma unroll
                for (int it = 0; it < BN / (256 / U_PER_ROW); ++it) {
                    const int r = it * (256 / U_PER_ROW) + r0;
                    const int gn = ks0 + r;
                    uint4 kv = (gn < N) ? *reinterpret_cast<const uint4*>(Kh + static_cast<size_t>(gn) * D + c * CH_D + c8)
                                        : make_uint4(0,0,0,0);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int f = dl0 + j;
                        kvlds[f * 64 + (r ^ ((f / (CH_F/4)) * 8))] = (j==0?kv.x:(j==1?kv.y:(j==2?kv.z:kv.w)));
                    }
                }
            }
            __syncthreads();
            #pragma unroll 2
            for (int dl = 0; dl < CH_F; ++dl) {
                const int f = c * CH_F + dl;
                const int qidx = f * 64 + (qo ^ ((dl / (CH_F/4)) * 8));
                const int kidx = dl * 64 + (ko ^ ((dl / (CH_F/4)) * 8));
                uint4 qa = *reinterpret_cast<const uint4*>(&qlds[qidx]);
                uint4 kb = *reinterpret_cast<const uint4*>(&kvlds[kidx]);
                sf[0][0]=fdot2_v2<D>(qa.x,kb.x,sf[0][0]); sf[0][1]=fdot2_v2<D>(qa.x,kb.y,sf[0][1]);
                sf[0][2]=fdot2_v2<D>(qa.x,kb.z,sf[0][2]); sf[0][3]=fdot2_v2<D>(qa.x,kb.w,sf[0][3]);
                sf[1][0]=fdot2_v2<D>(qa.y,kb.x,sf[1][0]); sf[1][1]=fdot2_v2<D>(qa.y,kb.y,sf[1][1]);
                sf[1][2]=fdot2_v2<D>(qa.y,kb.z,sf[1][2]); sf[1][3]=fdot2_v2<D>(qa.y,kb.w,sf[1][3]);
                sf[2][0]=fdot2_v2<D>(qa.z,kb.x,sf[2][0]); sf[2][1]=fdot2_v2<D>(qa.z,kb.y,sf[2][1]);
                sf[2][2]=fdot2_v2<D>(qa.z,kb.z,sf[2][2]); sf[2][3]=fdot2_v2<D>(qa.z,kb.w,sf[2][3]);
                sf[3][0]=fdot2_v2<D>(qa.w,kb.x,sf[3][0]); sf[3][1]=fdot2_v2<D>(qa.w,kb.y,sf[3][1]);
                sf[3][2]=fdot2_v2<D>(qa.w,kb.z,sf[3][2]); sf[3][3]=fdot2_v2<D>(qa.w,kb.w,sf[3][3]);
            }
            __syncthreads();
        }
        const bool need_tail = (ks0 + BN > N);
        uint32_t pp0[R], pp1[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            float p[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kc = ks0 + ko + j;
                bool ok = !need_tail || (kc < N);
                p[j] = ok ? sf[i][j] * sm_scale_log2e : -INFINITY;
            }
            float rm = fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3]));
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
            for (int j = 0; j < 4; ++j) p[j] = (p[j] == -INFINITY) ? 0.0f : exp2f(p[j] - mn);
            float sum = (p[0]+p[1])+(p[2]+p[3]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);
            l[i] += sum;
            pp0[i] = pack_h2_f32_v2(p[0], p[1]);
            pp1[i] = pack_h2_f32_v2(p[2], p[3]);
        }
        // PV directly from packed global V pairs.
        const uint32_t* Vtile = VPh + static_cast<size_t>(ks0 >> 1) * D;
        #pragma unroll 2
        for (int pair = 0; pair < 16; ++pair) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rp = pair * 2 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) pv[i] = __shfl(h ? pp1[i] : pp0[i], pair, 16);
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
            const int col = g*64 + tx*4;
            orow[col+0] = acc[i][g*4+0]*inv_l;
            orow[col+1] = acc[i][g*4+1]*inv_l;
            orow[col+2] = acc[i][g*4+2]*inv_l;
            orow[col+3] = acc[i][g*4+3]*inv_l;
        }
    }
}


int main(int argc, char** argv) {
    const int B=1, H=18, N=4383, D=256, NP=(N+1)/2;
    size_t n = (size_t)B*H*N*D;
    __half *dQ,*dK,*dV; float* dO,*dO2; uint32_t* dVP;
    hipMalloc(&dQ, n*2); hipMalloc(&dK, n*2); hipMalloc(&dV, n*2);
    hipMalloc(&dO, n*4); hipMalloc(&dO2, n*4); hipMalloc(&dVP, (size_t)B*H*NP*D*4);
    // fill with deterministic pseudo-random-ish half values (small)
    std::vector<__half> h(n);
    for (size_t i=0;i<n;i++) h[i] = __float2half((float)((i*2654435761u)%1000)/1000.0f - 0.5f);
    hipMemcpy(dQ,h.data(),n*2,hipMemcpyHostToDevice);
    hipMemcpy(dK,h.data(),n*2,hipMemcpyHostToDevice);
    hipMemcpy(dV,h.data(),n*2,hipMemcpyHostToDevice);
    hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
    float scale = (1.0f/sqrtf((float)D)) * 1.4426950408889634f;
    dim3 grid((N+63)/64, H, B);
    auto timeit=[&](const char* name, auto fn, int reps=5){
        fn(); hipDeviceSynchronize();
        float best=1e9;
        for(int r=0;r<reps;r++){hipEventRecord(e0);fn();hipEventRecord(e1);hipEventSynchronize(e1);float ms;hipEventElapsedTime(&ms,e0,e1);best=std::min(best,ms);}
        double flops=4.0*H*N*N*D;
        printf("%-24s %8.2f ms  %6.2f TF/s\n",name,best,flops/best/1e9);
    };
    timeit("base", [&](){ attn_d256_base<<<grid,256>>>(dQ,dK,dV,dO,H,N,scale); });
    // pack V pairs
    dim3 pgrid((NP*D + 255)/256, H, 1);
    timeit("pack_v_pairs", [&](){ pack_v_pairs<<<pgrid,256>>>(dV,dVP,H,N); }, 5);
    timeit("chunk CH_F=32", [&](){ attn_d256_chunk<32><<<grid,256>>>(dQ,dK,dVP,dO2,H,N,NP,scale); });
    // validate chunk vs base
    std::vector<float> a(n), b(n);
    hipMemcpy(a.data(),dO,n*4,hipMemcpyDeviceToHost);
    hipMemcpy(b.data(),dO2,n*4,hipMemcpyDeviceToHost);
    double maxd=0, sumd=0; size_t cnt=0;
    for(size_t i=0;i<n;i+=17){ double d=fabs(a[i]-b[i]); if(d>maxd)maxd=d; sumd+=d; cnt++; }
    printf("chunk vs base sample maxdiff=%.6g meandiff=%.6g\n",maxd,sumd/cnt);
    return 0;
}
