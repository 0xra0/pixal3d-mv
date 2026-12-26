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

int main(int argc, char** argv) {
    const int B=1, H=18, N=4383, D=256;
    size_t n = (size_t)B*H*N*D;
    __half *dQ,*dK,*dV; float* dO;
    hipMalloc(&dQ, n*2); hipMalloc(&dK, n*2); hipMalloc(&dV, n*2); hipMalloc(&dO, n*4);
    hipMemset(dQ, 0x3c, n*2); hipMemset(dK, 0x3c, n*2); hipMemset(dV, 0x3c, n*2);
    hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
    float scale = (1.0f/sqrtf((float)D)) * 1.4426950408889634f;
    dim3 grid((N+63)/64, H, B);
    auto run=[&](){ attn_d256_base<<<grid,256>>>(dQ,dK,dV,dO,H,N,scale); };
    run(); hipDeviceSynchronize();
    float best=1e9;
    for(int r=0;r<5;r++){hipEventRecord(e0);run();hipEventRecord(e1);hipEventSynchronize(e1);float ms;hipEventElapsedTime(&ms,e0,e1);best=std::min(best,ms);}
    double flops = 4.0*H*N*N*D;
    printf("attn_d256_base: %.2f ms  %.2f TF/s\n", best, flops/best/1e9);
    return 0;
}
