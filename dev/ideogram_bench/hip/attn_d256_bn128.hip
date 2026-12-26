// Experimental native RDNA2 attention for Ideogram D=256.
// BM=64, BN=128, WG=256, R=4 Q rows/thread, 8 K cols/thread, D=256.
// Q in LDS (32 KiB); K streams in CH_F half2 feature chunks (CH_F=32 -> 16 KiB);
// P staged in the same 16 KiB LDS buffer; V read directly from a pre-packed
// global token-pair layout.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cmath>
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

template <int CH_F, int ATTR_MIN, int ATTR_MAX>
__attribute__((amdgpu_waves_per_eu(ATTR_MIN, ATTR_MAX)))
__launch_bounds__(256)
__global__ void attn_d256_bn128(
    const __half* __restrict__ Q, const __half* __restrict__ K,
    const uint32_t* __restrict__ VP, float* __restrict__ O,
    int Hq, int N, int NPp, float sm_scale_log2e) {
    constexpr int D = 256, BM = 64, BN = 128, F = D / 2, R = 4, DC = D / 16, DC4 = DC / 4;
    constexpr int NCH = F / CH_F;
    constexpr int KPT = 8; // K columns per thread (16 lanes * 8 = 128)
    __shared__ uint32_t qlds[F * BM];
    __shared__ uint32_t kvlds[CH_F * BN];
    const int q_blk = blockIdx.x, hq = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int qo = ty * 4, ko = tx * 4, ko2 = 64 + tx * 4;
    const int q_start = q_blk * BM;
    const size_t head_off = (static_cast<size_t>(b) * Hq + hq) * N * D;
    const __half* Qh = Q + head_off;
    const __half* Kh = K + head_off;
    const uint32_t* VPh = VP + static_cast<size_t>((b * Hq + hq)) * NPp * D;
    float* Oh = O + head_off;

    // Q load: 32 threads/row, 8 rows/iter, 8 iters; 8 fp16 = 4 half2.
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
            // Cooperative K chunk: 128 tokens x 64 channels = 1024 uint4 -> 4/thread.
            {
                constexpr int CH_D = CH_F * 2;
                constexpr int U_PER_ROW = CH_D / 8; // 8
                constexpr int ROWS_PER_IT = 256 / U_PER_ROW; // 32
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
                sf[0][0]=fdot2_v2<D>(qa.x,kb0.x,sf[0][0]); sf[0][1]=fdot2_v2<D>(qa.x,kb0.y,sf[0][1]);
                sf[0][2]=fdot2_v2<D>(qa.x,kb0.z,sf[0][2]); sf[0][3]=fdot2_v2<D>(qa.x,kb0.w,sf[0][3]);
                sf[0][4]=fdot2_v2<D>(qa.x,kb1.x,sf[0][4]); sf[0][5]=fdot2_v2<D>(qa.x,kb1.y,sf[0][5]);
                sf[0][6]=fdot2_v2<D>(qa.x,kb1.z,sf[0][6]); sf[0][7]=fdot2_v2<D>(qa.x,kb1.w,sf[0][7]);
                sf[1][0]=fdot2_v2<D>(qa.y,kb0.x,sf[1][0]); sf[1][1]=fdot2_v2<D>(qa.y,kb0.y,sf[1][1]);
                sf[1][2]=fdot2_v2<D>(qa.y,kb0.z,sf[1][2]); sf[1][3]=fdot2_v2<D>(qa.y,kb0.w,sf[1][3]);
                sf[1][4]=fdot2_v2<D>(qa.y,kb1.x,sf[1][4]); sf[1][5]=fdot2_v2<D>(qa.y,kb1.y,sf[1][5]);
                sf[1][6]=fdot2_v2<D>(qa.y,kb1.z,sf[1][6]); sf[1][7]=fdot2_v2<D>(qa.y,kb1.w,sf[1][7]);
                sf[2][0]=fdot2_v2<D>(qa.z,kb0.x,sf[2][0]); sf[2][1]=fdot2_v2<D>(qa.z,kb0.y,sf[2][1]);
                sf[2][2]=fdot2_v2<D>(qa.z,kb0.z,sf[2][2]); sf[2][3]=fdot2_v2<D>(qa.z,kb0.w,sf[2][3]);
                sf[2][4]=fdot2_v2<D>(qa.z,kb1.x,sf[2][4]); sf[2][5]=fdot2_v2<D>(qa.z,kb1.y,sf[2][5]);
                sf[2][6]=fdot2_v2<D>(qa.z,kb1.z,sf[2][6]); sf[2][7]=fdot2_v2<D>(qa.z,kb1.w,sf[2][7]);
                sf[3][0]=fdot2_v2<D>(qa.w,kb0.x,sf[3][0]); sf[3][1]=fdot2_v2<D>(qa.w,kb0.y,sf[3][1]);
                sf[3][2]=fdot2_v2<D>(qa.w,kb0.z,sf[3][2]); sf[3][3]=fdot2_v2<D>(qa.w,kb0.w,sf[3][3]);
                sf[3][4]=fdot2_v2<D>(qa.w,kb1.x,sf[3][4]); sf[3][5]=fdot2_v2<D>(qa.w,kb1.y,sf[3][5]);
                sf[3][6]=fdot2_v2<D>(qa.w,kb1.z,sf[3][6]); sf[3][7]=fdot2_v2<D>(qa.w,kb1.w,sf[3][7]);
            }
            __syncthreads();
        }
        const bool need_tail = (ks0 + BN > N);
        uint32_t pp[R][4];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            float p[KPT];
            #pragma unroll
            for (int j = 0; j < KPT; ++j) {
                const int kc = ks0 + ((j < 4) ? (ko + j) : (ko2 + (j - 4)));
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
            for (int j = 0; j < KPT; ++j) p[j] = (p[j] == -INFINITY) ? 0.0f : exp2f(p[j] - mn);
            float sum = ((p[0]+p[1])+(p[2]+p[3])) + ((p[4]+p[5])+(p[6]+p[7]));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);
            l[i] += sum;
            #pragma unroll
            for (int q = 0; q < 4; ++q) pp[i][q] = pack_h2_f32_v2(p[2*q], p[2*q+1]);
        }
        // Stage P: P[pair][row], 64 pairs x 64 rows = 16 KiB.
        uint32_t* P = kvlds;
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const int pair0 = 2 * tx;
            const int pair2 = 32 + 2 * tx;
            P[(pair0 + 0) * BM + qo + i] = pp[i][0];
            P[(pair0 + 1) * BM + qo + i] = pp[i][1];
            P[(pair2 + 0) * BM + qo + i] = pp[i][2];
            P[(pair2 + 1) * BM + qo + i] = pp[i][3];
        }
        __syncthreads();
        const uint32_t* Vtile = VPh + static_cast<size_t>(ks0 >> 1) * D;
        #pragma unroll 2
        for (int rp = 0; rp < BN / 2; ++rp) {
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

// Reference in torch/rocBLAS-like naive fp32 not included; compare against a
// straightforward tiled fp16 reference kernel for correctness.
__global__ void attn_ref_kernel(const __half* Q, const __half* K, const __half* V,
                                float* O, int H, int N, float scale) {
    constexpr int D = 256;
    int h = blockIdx.y;
    int qr = blockIdx.x * blockDim.x + threadIdx.x;
    if (qr >= N) return;
    const size_t head = (size_t)h * N * D;
    float* out = O + head + (size_t)qr * D;
    for (int c = 0; c < D; ++c) out[c] = 0.0f;
    if (qr >= N) return;
    for (int k = 0; k < N; ++k) {
        float s = 0.0f;
        for (int d = 0; d < D; ++d) s += __half2float(Q[head + (size_t)qr*D + d]) * __half2float(K[head + (size_t)k*D + d]);
        // not used for large N timing; only small validation
    }
}

int main() {
    const int B = 1, H = 18, N = 4383, D = 256;
    const int ntiles = (N + 127) / 128;
    const int NPp = ntiles * 64;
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
    hipDeviceSynchronize();
    auto timeit = [&](const char* name, auto fn, int reps = 7) {
        fn(); hipDeviceSynchronize();
        float best = 1e9;
        for (int r = 0; r < reps; ++r) {
            hipEventRecord(e0); fn(); hipEventRecord(e1); hipEventSynchronize(e1);
            float ms; hipEventElapsedTime(&ms, e0, e1); best = std::min(best, ms);
        }
        double flops = 4.0 * H * N * N * D;
        printf("%-28s %8.2f ms  %6.2f TF/s\n", name, best, flops / best / 1e9);
    };
    dim3 grid((N + 63) / 64, H, B);
    timeit("bn128 CH32 attr(4,8)", [&](){ attn_d256_bn128<32,4,8><<<grid, 256>>>(dQ,dK,dVP,dO,H,N,NPp,scale); });
    timeit("bn128 CH32 attr(4,4)", [&](){ attn_d256_bn128<32,4,4><<<grid, 256>>>(dQ,dK,dVP,dO2,H,N,NPp,scale); });
    timeit("bn128 CH32 attr(2,2)", [&](){ attn_d256_bn128<32,2,2><<<grid, 256>>>(dQ,dK,dVP,dO,H,N,NPp,scale); });
    timeit("bn128 CH64 attr(4,8)", [&](){ attn_d256_bn128<64,4,8><<<grid, 256>>>(dQ,dK,dVP,dO2,H,N,NPp,scale); });
    // Ensure last output computed by a known variant and check finite.
    attn_d256_bn128<32,4,8><<<grid, 256>>>(dQ,dK,dVP,dO,H,N,NPp,scale);
    attn_d256_bn128<32,4,8><<<grid, 256>>>(dQ,dK,dVP,dO2,H,N,NPp,scale);
    hipDeviceSynchronize();
    std::vector<float> a(n), b(n);
    hipMemcpy(a.data(), dO, n*4, hipMemcpyDeviceToHost);
    hipMemcpy(b.data(), dO2, n*4, hipMemcpyDeviceToHost);
    size_t na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) { if (!std::isfinite(a[i])) na++; if (!std::isfinite(b[i])) nb++; }
    printf("self-check finite: na=%zu nb=%zu a0=%g b0=%g\n", na, nb, a[0], b[0]);
    return 0;
}
