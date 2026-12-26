// Experimental Q8_0 W4A8 kernels: repacked weights + tiled sdot4 GEMM.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <string>
#include <string.h>

static void check_hip(hipError_t e, const char* msg) {
    if (e != hipSuccess) { fprintf(stderr, "HIP error %s: %s\n", msg, hipGetErrorString(e)); exit(1); }
}

__device__ __forceinline__ int32_t sdot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}
__device__ __forceinline__ float f16_to_f32_bits(uint16_t b) {
    union { uint16_t u; __half h; } v; v.u = b; return __half2float(v.h);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

// ---------------- repack ----------------
__global__ __launch_bounds__(256)
void repack_q8_0(const uint8_t* __restrict__ raw, int32_t* __restrict__ wd,
                 uint16_t* __restrict__ ws, int N, int nsub) {
    const int lane = threadIdx.x & 31;
    const int nblk = blockIdx.x / nsub;
    const int kb = blockIdx.x % nsub;
    const int n = nblk * 32 + lane;
    if (n >= N) return;
    const uint8_t* p = raw + ((size_t)n * nsub + kb) * 34;
    ws[((size_t)nblk * nsub + kb) * 32 + lane] = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    int32_t* dst = wd + (((size_t)nblk * nsub + kb) * 8) * 32 + lane;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t v = (uint32_t)p[2 + 4*j+0] | ((uint32_t)p[2 + 4*j+1] << 8) |
                     ((uint32_t)p[2 + 4*j+2] << 16) | ((uint32_t)p[2 + 4*j+3] << 24);
        dst[j * 32] = static_cast<int32_t>(v);
    }
}

template<int OD>
__device__ __forceinline__ void put_c(void* C, int r, int c, int N, float v) {
    if constexpr (OD == 0) static_cast<float*>(C)[(size_t)r * N + c] = v;
    else if constexpr (OD == 1) static_cast<__half*>(C)[(size_t)r * N + c] = __float2half(v);
    else __builtin_nontemporal_store(f32_to_bf16_rne(v),
            static_cast<uint16_t*>(C) + (size_t)r * N + c);
}

// BM,BN tile; TM,TN per-thread output tile; 256 threads; BK=64.
template<int BM, int BN, int TM, int TN, int OD, int UNROLL=1, int GM=8, int ZEROOPT=0>
__global__ __launch_bounds__(256)
void q8_gemm(const int8_t* __restrict__ A, const float2* __restrict__ AD,
             const int32_t* __restrict__ WD, const uint16_t* __restrict__ WS,
             void* __restrict__ C, const float* __restrict__ bias,
             int M, int N, int K, int nbegin, int ntiles) {
    constexpr int NR = BM / TM;
    constexpr int NC = BN / TN;
    static_assert(NR * NC == 256, "threads");
    constexpr int BK = 64;
    constexpr int KK = BK / 4;
    constexpr int NPAD = 4;
    constexpr int A_CHUNKS = (BM * (BK / 16)) / 256;
    constexpr int B_CHUNKS = ((BK / 32) * (BN / 32) * 64) / 256;
    static_assert(A_CHUNKS * 256 == BM * (BK / 16), "A chunks");
    static_assert(B_CHUNKS * 256 == (BK / 32) * (BN / 32) * 64, "B chunks");

    const int nm = (M + BM - 1) / BM;
    const int group = blockIdx.x / (GM * ntiles);
    const int mfirst = group * GM;
    const int gm = min(GM, nm - mfirst);
    const int in = blockIdx.x - group * GM * ntiles;
    const int bm = (mfirst + (in % gm)) * BM;
    const int bn = nbegin + (in / gm) * BN;

    const int tid = threadIdx.x;
    const int tx = tid % NC;
    const int ty = tid / NC;
    const int nsub = K >> 5;
    const int nblk0 = bn >> 5;
    const int nblk_cnt = BN >> 5;

    __shared__ __align__(16) int32_t As[KK][BM + NPAD];
    __shared__ __align__(16) int32_t Bs[KK][BN + NPAD];
    __shared__ float Asc[2][BM];
    __shared__ float Bsc[2][BN];

    int4 pa[A_CHUNKS], pb[B_CHUNKS];
    float s_a = 0.0f, s_b = 0.0f;
    const bool has_a = tid < 2 * BM;
    const bool has_b = tid < 2 * BN;

    auto load_stage = [&](int kb0) {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l) {
            int chunk = tid + l * 256;
            int row = chunk / (BK / 16);
            int c16 = chunk % (BK / 16);
            int gr = bm + row;
            int gk = kb0 * 32 + c16 * 16;
            int4 v = make_int4(0,0,0,0);
            if (gr < M && gk < K) {
                const int4* p = reinterpret_cast<const int4*>(A + (size_t)gr * K + gk);
                v = *p;
            }
            pa[l] = v;
        }
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l) {
            int chunk = tid + l * 256;
            int seg = chunk / 64;
            int cs = chunk % 64;
            int kk = cs >> 3;
            int rg = cs & 7;
            int kbl = seg & 1;
            int nbl = seg >> 1;
            int kb = kb0 + kbl;
            int nblk = nblk0 + nbl;
            int4 v = make_int4(0,0,0,0);
            if (bn + nbl * 32 < N && kb < nsub) {
                const int4* p = reinterpret_cast<const int4*>(
                    WD + (((size_t)nblk * nsub + kb) * 8 + kk) * 32 + rg * 4);
                v = *p;
            }
            pb[l] = v;
        }
        s_a = 0.0f;
        if (has_a) {
            int kbl = tid / BM;
            int row = tid % BM;
            int gr = bm + row;
            if (gr < M && kb0 + kbl < nsub) s_a = AD[(size_t)gr * nsub + kb0 + kbl].x;
        }
        s_b = 0.0f;
        if (has_b) {
            int kbl = tid / BN;
            int col = tid % BN;
            int gc = bn + col;
            if (gc < N && kb0 + kbl < nsub) {
                uint16_t bits = WS[((size_t)(gc >> 5) * nsub + kb0 + kbl) * 32 + (gc & 31)];
                s_b = f16_to_f32_bits(bits);
            }
        }
    };

    auto store_stage = [&]() {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l) {
            int chunk = tid + l * 256;
            int row = chunk / (BK / 16);
            int c16 = chunk % (BK / 16);
            int kk0 = c16 * 4;
            As[kk0+0][row] = pa[l].x;
            As[kk0+1][row] = pa[l].y;
            As[kk0+2][row] = pa[l].z;
            As[kk0+3][row] = pa[l].w;
        }
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l) {
            int chunk = tid + l * 256;
            int seg = chunk / 64;
            int cs = chunk % 64;
            int kk = cs >> 3;
            int rg = cs & 7;
            int kbl = seg & 1;
            int nbl = seg >> 1;
            int row = nbl * 32 + rg * 4;
            int kkg = kbl * 8 + kk;
            *reinterpret_cast<int4*>(&Bs[kkg][row]) = pb[l];
        }
        if (has_a) {
            int kbl = tid / BM;
            int row = tid % BM;
            Asc[kbl][row] = s_a;
        }
        if (has_b) {
            int kbl = tid / BN;
            int col = tid % BN;
            Bsc[kbl][col] = s_b;
        }
    };

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    load_stage(0);
    store_stage();
    __syncthreads();

    for (int kb0 = 0; kb0 < nsub; kb0 += 2) {
        const bool more = (kb0 + 2 < nsub);
        if (more) load_stage(kb0 + 2);
        #pragma unroll 1
        for (int sb = 0; sb < 2; ++sb) {
            int32_t dot[TM][TN];
            if constexpr (!ZEROOPT) {
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) dot[i][j] = 0;
            }
            #pragma unroll UNROLL
            for (int kk = 0; kk < 8; ++kk) {
                int kg = sb * 8 + kk;
                int32_t a[TM], b[TN];
                #pragma unroll
                for (int i4 = 0; i4 < TM / 4; ++i4) {
                    int4 v = *reinterpret_cast<const int4*>(&As[kg][ty * TM + i4 * 4]);
                    a[i4*4+0] = v.x; a[i4*4+1] = v.y; a[i4*4+2] = v.z; a[i4*4+3] = v.w;
                }
                #pragma unroll
                for (int j4 = 0; j4 < TN / 4; ++j4) {
                    int4 v = *reinterpret_cast<const int4*>(&Bs[kg][tx * TN + j4 * 4]);
                    b[j4*4+0] = v.x; b[j4*4+1] = v.y; b[j4*4+2] = v.z; b[j4*4+3] = v.w;
                }
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        if constexpr (ZEROOPT) {
                            if (kk == 0) dot[i][j] = sdot4(a[i], b[j], 0);
                            else dot[i][j] = sdot4(a[i], b[j], dot[i][j]);
                        } else {
                            dot[i][j] = sdot4(a[i], b[j], dot[i][j]);
                        }
                    }
            }
            float sa[TM], sbv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) sa[i] = Asc[sb][ty * TM + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) sbv[j] = Bsc[sb][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(static_cast<float>(dot[i][j]), sa[i] * sbv[j], acc[i][j]);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r = bm + ty * TM + i;
        if (r >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int c = bn + tx * TN + j;
            if (c < N) {
                float v = acc[i][j];
                if (bias) v += bias[c];
                put_c<OD>(C, r, c, N, v);
            }
        }
    }
}

// ===================== v2: pointer-hoisted, full-tile fast path =====================
__device__ __forceinline__ int32_t sdot4_z(int32_t a, int32_t b, int32_t z) {
    int32_t d;
    asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(z));
    return d;
}

template<int BM, int BN, int TM, int TN, int OD, int GM, int UNROLL, bool FULL>
__device__ __forceinline__ void q8_gemm_v2_body(
    const int8_t* __restrict__ A, const float2* __restrict__ AD,
    const int32_t* __restrict__ WD, const uint16_t* __restrict__ WS,
    void* __restrict__ C, const float* __restrict__ bias,
    int M, int N, int K, int bm, int bn, int nsub) {
    constexpr int NR = BM / TM;
    constexpr int NC = BN / TN;
    constexpr int BK = 64;
    constexpr int KK = BK / 4;
    constexpr int NPAD = 4;
    constexpr int A_CHUNKS = (BM * (BK / 16)) / 256;
    constexpr int B_CHUNKS = ((BK / 32) * (BN / 32) * 64) / 256;
    const int tid = threadIdx.x;
    const int tx = tid % NC;
    const int ty = tid / NC;
    const int nblk0 = bn >> 5;

    __shared__ __align__(16) int32_t As[KK][BM + NPAD];
    __shared__ __align__(16) int32_t Bs[KK][BN + NPAD];
    __shared__ float Asc[2][BM];
    __shared__ float Bsc[2][BN];

    // Precompute global pointers for this thread's loads.
    const int8_t* a_ptr[A_CHUNKS];
    int a_row[A_CHUNKS], a_kk0[A_CHUNKS];
    #pragma unroll
    for (int l = 0; l < A_CHUNKS; ++l) {
        int chunk = tid + l * 256;
        int row = chunk / (BK / 16);
        int c16 = chunk % (BK / 16);
        a_row[l] = row;
        a_kk0[l] = c16 * 4;
        int gr = bm + row;
        a_ptr[l] = A + (size_t)((FULL || gr < M) ? gr : 0) * K + c16 * 16;
    }
    const int32_t* b_ptr[B_CHUNKS];
    int b_kk[B_CHUNKS], b_row[B_CHUNKS];
    #pragma unroll
    for (int l = 0; l < B_CHUNKS; ++l) {
        int chunk = tid + l * 256;
        int seg = chunk / 64;
        int cs = chunk % 64;
        int kk = cs >> 3;
        int rg = cs & 7;
        int kbl = seg & 1;
        int nbl = seg >> 1;
        b_kk[l] = kbl * 8 + kk;
        b_row[l] = nbl * 32 + rg * 4;
        int nblk = nblk0 + nbl;
        b_ptr[l] = WD + (((size_t)nblk * nsub + kbl) * 8 + kk) * 32 + rg * 4;
    }
    const bool has_a = tid < 2 * BM;
    const bool has_b = tid < 2 * BN;
    const float2* sa_ptr = nullptr;
    const uint16_t* sb_ptr = nullptr;
    if (has_a) {
        int kbl = tid / BM;
        int row = tid % BM;
        int gr = bm + row;
        sa_ptr = AD + (size_t)((FULL || gr < M) ? gr : 0) * nsub + kbl;
    }
    if (has_b) {
        int kbl = tid / BN;
        int col = tid % BN;
        int gc = bn + col;
        sb_ptr = WS + ((size_t)(gc >> 5) * nsub + kbl) * 32 + (gc & 31);
    }

    int4 pa[A_CHUNKS], pb[B_CHUNKS];
    float s_a = 0.0f, s_b = 0.0f;

    auto load_stage = [&](int kb0) {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l) {
            int gr = bm + a_row[l];
            if constexpr (FULL) {
                pa[l] = *reinterpret_cast<const int4*>(a_ptr[l] + (size_t)kb0 * 32);
            } else {
                pa[l] = (gr < M) ? *reinterpret_cast<const int4*>(a_ptr[l] + (size_t)kb0 * 32)
                                 : make_int4(0,0,0,0);
            }
        }
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l) {
            if constexpr (FULL) {
                pb[l] = *reinterpret_cast<const int4*>(b_ptr[l] + (size_t)kb0 * 256);
            } else {
                // nblk check: bn + nbl*32 < N; b_row encodes nbl*32 + rg*4
                int gc = bn + (b_row[l] & ~31);
                pb[l] = (gc < N) ? *reinterpret_cast<const int4*>(b_ptr[l] + (size_t)kb0 * 256)
                                 : make_int4(0,0,0,0);
            }
        }
        if (has_a) {
            int gr = bm + (tid % BM);
            s_a = (FULL || gr < M) ? (sa_ptr + (size_t)(kb0 / 2) * 2)->x : 0.0f;
        }
        if (has_b) {
            int gc = bn + (tid % BN);
            s_b = (FULL || gc < N) ? f16_to_f32_bits(sb_ptr[(size_t)kb0 * 32]) : 0.0f;
        }
    };

    auto store_stage = [&]() {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l) {
            int row = a_row[l];
            int kk0 = a_kk0[l];
            As[kk0+0][row] = pa[l].x;
            As[kk0+1][row] = pa[l].y;
            As[kk0+2][row] = pa[l].z;
            As[kk0+3][row] = pa[l].w;
        }
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l) {
            *reinterpret_cast<int4*>(&Bs[b_kk[l]][b_row[l]]) = pb[l];
        }
        if (has_a) {
            int kbl = tid / BM;
            int row = tid % BM;
            Asc[kbl][row] = s_a;
        }
        if (has_b) {
            int kbl = tid / BN;
            int col = tid % BN;
            Bsc[kbl][col] = s_b;
        }
    };

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    load_stage(0);
    store_stage();
    __syncthreads();

    for (int kb0 = 0; kb0 < nsub; kb0 += 2) {
        const bool more = (kb0 + 2 < nsub);
        if (more) load_stage(kb0 + 2);
        #pragma unroll 1
        for (int sb = 0; sb < 2; ++sb) {
            int32_t dot[TM][TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) dot[i][j] = 0;
            #pragma unroll UNROLL
            for (int kk = 0; kk < 8; ++kk) {
                int kg = sb * 8 + kk;
                int32_t a[TM], b[TN];
                #pragma unroll
                for (int i4 = 0; i4 < TM / 4; ++i4) {
                    int4 v = *reinterpret_cast<const int4*>(&As[kg][ty * TM + i4 * 4]);
                    a[i4*4+0] = v.x; a[i4*4+1] = v.y; a[i4*4+2] = v.z; a[i4*4+3] = v.w;
                }
                #pragma unroll
                for (int j4 = 0; j4 < TN / 4; ++j4) {
                    int4 v = *reinterpret_cast<const int4*>(&Bs[kg][tx * TN + j4 * 4]);
                    b[j4*4+0] = v.x; b[j4*4+1] = v.y; b[j4*4+2] = v.z; b[j4*4+3] = v.w;
                }
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        dot[i][j] = sdot4(a[i], b[j], dot[i][j]);
                    }
            }
            float sa[TM], sbv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) sa[i] = Asc[sb][ty * TM + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) sbv[j] = Bsc[sb][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(static_cast<float>(dot[i][j]), sa[i] * sbv[j], acc[i][j]);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r = bm + ty * TM + i;
        if (r >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int c = bn + tx * TN + j;
            if (c < N) {
                float v = acc[i][j];
                if (bias) v += bias[c];
                put_c<OD>(C, r, c, N, v);
            }
        }
    }
}

template<int BM, int BN, int TM, int TN, int OD, int GM, int UNROLL>
__global__ __launch_bounds__(256)
void q8_gemm_v2(const int8_t* __restrict__ A, const float2* __restrict__ AD,
                const int32_t* __restrict__ WD, const uint16_t* __restrict__ WS,
                void* __restrict__ C, const float* __restrict__ bias,
                int M, int N, int K, int nbegin, int ntiles) {
    constexpr int NR = BM / TM;
    constexpr int NC = BN / TN;
    static_assert(NR * NC == 256, "threads");
    const int nm = (M + BM - 1) / BM;
    const int group = blockIdx.x / (GM * ntiles);
    const int mfirst = group * GM;
    const int gm = min(GM, nm - mfirst);
    const int in = blockIdx.x - group * GM * ntiles;
    const int bm = (mfirst + (in % gm)) * BM;
    const int bn = nbegin + (in / gm) * BN;
    const int nsub = K >> 5;
    if (bm + BM <= M && bn + BN <= N) {
        q8_gemm_v2_body<BM,BN,TM,TN,OD,GM,UNROLL,true>(A,AD,WD,WS,C,bias,M,N,K,bm,bn,nsub);
    } else {
        q8_gemm_v2_body<BM,BN,TM,TN,OD,GM,UNROLL,false>(A,AD,WD,WS,C,bias,M,N,K,bm,bn,nsub);
    }
}

template<int BM, int BN, int TM, int TN, int OD, int GM, int UNROLL>
float run_kernel_v2(const int8_t* A, const float2* AD, const int32_t* WD, const uint16_t* WS,
                    void* C, int M, int N, int K, int iters, bool validate_only=false) {
    int nm = (M + BM - 1) / BM;
    size_t rowbytes = (size_t)(K / 32) * 34;
    int slab = std::max(BN, (int)((64ull << 20) / rowbytes / BN) * BN);
    auto launch = [&]() {
        for (int n0 = 0; n0 < N; n0 += slab) {
            int snt = (std::min(slab, N - n0) + BN - 1) / BN;
            int grid = nm * snt;
            hipLaunchKernelGGL((q8_gemm_v2<BM,BN,TM,TN,OD,GM,UNROLL>), dim3(grid), dim3(256), 0, 0,
                               A, AD, WD, WS, C, (const float*)nullptr, M, N, K, n0, snt);
        }
    };
    launch(); check_hip(hipGetLastError(), "warmup v2");
    check_hip(hipDeviceSynchronize(), "sync v2");
    if (validate_only) return 0.0f;
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    std::vector<float> ts;
    for (int it = 0; it < iters; ++it) {
        hipEventRecord(e0, 0); launch(); hipEventRecord(e1, 0);
        hipEventSynchronize(e1);
        float ms; hipEventElapsedTime(&ms, e0, e1); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size()/2];
}


// ===================== v3: unified clamped pointers, no bounds checks =====================
template<int BM, int BN, int TM, int TN, int OD, int GM, int UNROLL, int NTHREADS>
__global__ __launch_bounds__(NTHREADS)
void q8_gemm_v3(const int8_t* __restrict__ A, const float2* __restrict__ AD,
                const int32_t* __restrict__ WD, const uint16_t* __restrict__ WS,
                void* __restrict__ C, const float* __restrict__ bias,
                int M, int N, int K, int nbegin, int ntiles) {
    constexpr int NR = BM / TM;
    constexpr int NC = BN / TN;
    static_assert(NR * NC == NTHREADS, "threads");
    constexpr int BK = 64;
    constexpr int KK = BK / 4;
    constexpr int NPAD = 4;
    constexpr int A_CHUNKS = (BM * (BK / 16) + NTHREADS - 1) / NTHREADS;
    constexpr int B_CHUNKS = ((BK / 32) * (BN / 32) * 64 + NTHREADS - 1) / NTHREADS;
    constexpr int A_TOTAL = BM * (BK / 16);
    constexpr int B_TOTAL = (BK / 32) * (BN / 32) * 64;

    const int nm = (M + BM - 1) / BM;
    const int group = blockIdx.x / (GM * ntiles);
    const int mfirst = group * GM;
    const int gm = min(GM, nm - mfirst);
    const int in = blockIdx.x - group * GM * ntiles;
    const int bm = (mfirst + (in % gm)) * BM;
    const int bn = nbegin + (in / gm) * BN;
    const int nsub = K >> 5;
    const int tid = threadIdx.x;
    const int tx = tid % NC;
    const int ty = tid / NC;
    const int nblk0 = bn >> 5;

    __shared__ __align__(16) int32_t As[KK][BM + NPAD];
    __shared__ __align__(16) int32_t Bs[KK][BN + NPAD];
    __shared__ float Asc[2][BM];
    __shared__ float Bsc[2][BN];

    int a_row[A_CHUNKS], a_kk0[A_CHUNKS];
    const int8_t* ap[A_CHUNKS];
    #pragma unroll
    for (int l = 0; l < A_CHUNKS; ++l) {
        int chunk = tid + l * NTHREADS;
        if (chunk < A_TOTAL) {
            int row = chunk / (BK / 16);
            int c16 = chunk % (BK / 16);
            a_row[l] = row;
            a_kk0[l] = c16 * 4;
            int gr = bm + row;
            if (gr >= M) gr = 0; // safe dummy row; output discarded
            ap[l] = A + (size_t)gr * K + c16 * 16;
        }
    }
    int b_kk[B_CHUNKS], b_row[B_CHUNKS];
    const int32_t* bp[B_CHUNKS];
    #pragma unroll
    for (int l = 0; l < B_CHUNKS; ++l) {
        int chunk = tid + l * NTHREADS;
        if (chunk < B_TOTAL) {
            int seg = chunk / 64;
            int cs = chunk % 64;
            int kk = cs >> 3;
            int rg = cs & 7;
            int kbl = seg & 1;
            int nbl = seg >> 1;
            b_kk[l] = kbl * 8 + kk;
            b_row[l] = nbl * 32 + rg * 4;
            int nblk = nblk0 + nbl;
            if (bn + nbl * 32 >= N) nblk = 0; // safe dummy; output discarded
            bp[l] = WD + (((size_t)nblk * nsub + kbl) * 8 + kk) * 32 + rg * 4;
        }
    }
    const bool has_a = tid < 2 * BM;
    const bool has_b = tid < 2 * BN;
    const float2* sap = nullptr;
    const uint16_t* sbp = nullptr;
    int sa_gr = 0, sb_col = 0;
    if (has_a) {
        int kbl = tid / BM;
        int row = tid % BM;
        sa_gr = bm + row;
        if (sa_gr >= M) sa_gr = 0;
        sap = AD + (size_t)sa_gr * nsub + kbl;
    }
    if (has_b) {
        int col = tid % BN;
        sb_col = bn + col;
        if (sb_col >= N) sb_col = 0;
        int kbl = tid / BN;
        sbp = WS + ((size_t)(sb_col >> 5) * nsub + kbl) * 32 + (sb_col & 31);
    }

    int4 pa[A_CHUNKS], pb[B_CHUNKS];
    float s_a = 0.0f, s_b = 0.0f;

    auto load_stage = [&]() {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l) {
            if (A_CHUNKS * NTHREADS == A_TOTAL || tid + l * NTHREADS < A_TOTAL)
                pa[l] = *reinterpret_cast<const int4*>(ap[l]);
        }
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l) {
            if (B_CHUNKS * NTHREADS == B_TOTAL || tid + l * NTHREADS < B_TOTAL)
                pb[l] = *reinterpret_cast<const int4*>(bp[l]);
        }
        if (has_a) s_a = sap->x;
        if (has_b) s_b = f16_to_f32_bits(*sbp);
    };
    auto advance_ptrs = [&]() {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l) ap[l] += 64;
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l) bp[l] += 512;
        if (has_a) sap += 2;
        if (has_b) sbp += 64;
    };
    auto store_stage = [&]() {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l) {
            if (A_CHUNKS * NTHREADS == A_TOTAL || tid + l * NTHREADS < A_TOTAL) {
                int row = a_row[l], kk0 = a_kk0[l];
                As[kk0+0][row] = pa[l].x;
                As[kk0+1][row] = pa[l].y;
                As[kk0+2][row] = pa[l].z;
                As[kk0+3][row] = pa[l].w;
            }
        }
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l) {
            if (B_CHUNKS * NTHREADS == B_TOTAL || tid + l * NTHREADS < B_TOTAL)
                *reinterpret_cast<int4*>(&Bs[b_kk[l]][b_row[l]]) = pb[l];
        }
        if (has_a) {
            int kbl = tid / BM, row = tid % BM;
            Asc[kbl][row] = s_a;
        }
        if (has_b) {
            int kbl = tid / BN, col = tid % BN;
            Bsc[kbl][col] = s_b;
        }
    };

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    load_stage();
    store_stage();
    __syncthreads();

    for (int kb0 = 0; kb0 < nsub; kb0 += 2) {
        const bool more = (kb0 + 2 < nsub);
        if (more) { advance_ptrs(); load_stage(); }
        #pragma unroll 1
        for (int sb = 0; sb < 2; ++sb) {
            int32_t dot[TM][TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) dot[i][j] = 0;
            #pragma unroll UNROLL
            for (int kk = 0; kk < 8; ++kk) {
                int kg = sb * 8 + kk;
                int32_t a[TM], b[TN];
                #pragma unroll
                for (int i4 = 0; i4 < TM / 4; ++i4) {
                    int4 v = *reinterpret_cast<const int4*>(&As[kg][ty * TM + i4 * 4]);
                    a[i4*4+0] = v.x; a[i4*4+1] = v.y; a[i4*4+2] = v.z; a[i4*4+3] = v.w;
                }
                #pragma unroll
                for (int j4 = 0; j4 < TN / 4; ++j4) {
                    int4 v = *reinterpret_cast<const int4*>(&Bs[kg][tx * TN + j4 * 4]);
                    b[j4*4+0] = v.x; b[j4*4+1] = v.y; b[j4*4+2] = v.z; b[j4*4+3] = v.w;
                }
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j)
                        dot[i][j] = sdot4(a[i], b[j], dot[i][j]);
            }
            float sa[TM], sbv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) sa[i] = Asc[sb][ty * TM + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) sbv[j] = Bsc[sb][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(static_cast<float>(dot[i][j]), sa[i] * sbv[j], acc[i][j]);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r = bm + ty * TM + i;
        if (r >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int c = bn + tx * TN + j;
            if (c < N) {
                float v = acc[i][j];
                if (bias) v += bias[c];
                put_c<OD>(C, r, c, N, v);
            }
        }
    }
}

template<int BM, int BN, int TM, int TN, int OD, int GM, int UNROLL, int NTHREADS=256>
float run_kernel_v3(const int8_t* A, const float2* AD, const int32_t* WD, const uint16_t* WS,
                    void* C, int M, int N, int K, int iters) {
    int nm = (M + BM - 1) / BM;
    size_t rowbytes = (size_t)(K / 32) * 34;
    int slab = std::max(BN, (int)((64ull << 20) / rowbytes / BN) * BN);
    auto launch = [&]() {
        for (int n0 = 0; n0 < N; n0 += slab) {
            int snt = (std::min(slab, N - n0) + BN - 1) / BN;
            int grid = nm * snt;
            hipLaunchKernelGGL((q8_gemm_v3<BM,BN,TM,TN,OD,GM,UNROLL,NTHREADS>),
                               dim3(grid), dim3(NTHREADS), 0, 0,
                               A, AD, WD, WS, C, (const float*)nullptr, M, N, K, n0, snt);
        }
    };
    launch(); check_hip(hipGetLastError(), "warmup v3");
    check_hip(hipDeviceSynchronize(), "sync v3");
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    std::vector<float> ts;
    for (int it = 0; it < iters; ++it) {
        hipEventRecord(e0, 0); launch(); hipEventRecord(e1, 0);
        hipEventSynchronize(e1);
        float ms; hipEventElapsedTime(&ms, e0, e1); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size()/2];
}

// ===================== v4: v3 + optional pipelined LDS / VOP3 zero =====================
__device__ __forceinline__ int32_t sdot4_3s(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
}
__device__ __forceinline__ int32_t sdot4_imm0(int32_t a, int32_t b) {
    int32_t d;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(d) : "v"(a), "v"(b));
    return d;
}
template<int BM, int BN, int TM, int TN, int OD, int GM, int UNROLL, int NTHREADS, int PIPE=0, int ZERO3=0, int ABL=0>
__global__ __launch_bounds__(NTHREADS)
void q8_gemm_v4(const int8_t* __restrict__ A, const float2* __restrict__ AD,
                const int32_t* __restrict__ WD, const uint16_t* __restrict__ WS,
                void* __restrict__ C, const float* __restrict__ bias,
                int M, int N, int K, int nbegin, int ntiles) {
    constexpr int NR = BM / TM;
    constexpr int NC = BN / TN;
    static_assert(NR * NC == NTHREADS, "threads");
    constexpr int BK = 64;
    constexpr int KK = BK / 4;
    constexpr int NPAD = 4;
    constexpr int A_CHUNKS = (BM * (BK / 16) + NTHREADS - 1) / NTHREADS;
    constexpr int B_CHUNKS = ((BK / 32) * (BN / 32) * 64 + NTHREADS - 1) / NTHREADS;
    constexpr int A_TOTAL = BM * (BK / 16);
    constexpr int B_TOTAL = (BK / 32) * (BN / 32) * 64;

    const int nm = (M + BM - 1) / BM;
    const int group = blockIdx.x / (GM * ntiles);
    const int mfirst = group * GM;
    const int gm = min(GM, nm - mfirst);
    const int in = blockIdx.x - group * GM * ntiles;
    const int bm = (mfirst + (in % gm)) * BM;
    const int bn = nbegin + (in / gm) * BN;
    const int nsub = K >> 5;
    const int tid = threadIdx.x;
    const int tx = tid % NC;
    const int ty = tid / NC;
    const int nblk0 = bn >> 5;

    __shared__ __align__(16) int32_t As[KK][BM + NPAD];
    __shared__ __align__(16) int32_t Bs[KK][BN + NPAD];
    __shared__ float Asc[2][BM];
    __shared__ float Bsc[2][BN];

    int a_row[A_CHUNKS], a_kk0[A_CHUNKS];
    const int8_t* ap[A_CHUNKS];
    #pragma unroll
    for (int l = 0; l < A_CHUNKS; ++l) {
        int chunk = tid + l * NTHREADS;
        if (chunk < A_TOTAL) {
            int row = chunk / (BK / 16);
            int c16 = chunk % (BK / 16);
            a_row[l] = row;
            a_kk0[l] = c16 * 4;
            int gr = bm + row;
            if (gr >= M) gr = 0; // safe dummy row; output discarded
            ap[l] = A + (size_t)gr * K + c16 * 16;
        }
    }
    int b_kk[B_CHUNKS], b_row[B_CHUNKS];
    const int32_t* bp[B_CHUNKS];
    #pragma unroll
    for (int l = 0; l < B_CHUNKS; ++l) {
        int chunk = tid + l * NTHREADS;
        if (chunk < B_TOTAL) {
            int seg = chunk / 64;
            int cs = chunk % 64;
            int kk = cs >> 3;
            int rg = cs & 7;
            int kbl = seg & 1;
            int nbl = seg >> 1;
            b_kk[l] = kbl * 8 + kk;
            b_row[l] = nbl * 32 + rg * 4;
            int nblk = nblk0 + nbl;
            if (bn + nbl * 32 >= N) nblk = 0; // safe dummy; output discarded
            bp[l] = WD + (((size_t)nblk * nsub + kbl) * 8 + kk) * 32 + rg * 4;
        }
    }
    const bool has_a = tid < 2 * BM;
    const bool has_b = tid < 2 * BN;
    const float2* sap = nullptr;
    const uint16_t* sbp = nullptr;
    int sa_gr = 0, sb_col = 0;
    if (has_a) {
        int kbl = tid / BM;
        int row = tid % BM;
        sa_gr = bm + row;
        if (sa_gr >= M) sa_gr = 0;
        sap = AD + (size_t)sa_gr * nsub + kbl;
    }
    if (has_b) {
        int col = tid % BN;
        sb_col = bn + col;
        if (sb_col >= N) sb_col = 0;
        int kbl = tid / BN;
        sbp = WS + ((size_t)(sb_col >> 5) * nsub + kbl) * 32 + (sb_col & 31);
    }

    int4 pa[A_CHUNKS], pb[B_CHUNKS];
    float s_a = 0.0f, s_b = 0.0f;

    auto load_stage = [&]() {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l) {
            if (A_CHUNKS * NTHREADS == A_TOTAL || tid + l * NTHREADS < A_TOTAL)
                pa[l] = *reinterpret_cast<const int4*>(ap[l]);
        }
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l) {
            if (B_CHUNKS * NTHREADS == B_TOTAL || tid + l * NTHREADS < B_TOTAL)
                pb[l] = *reinterpret_cast<const int4*>(bp[l]);
        }
        if (has_a) s_a = sap->x;
        if (has_b) s_b = f16_to_f32_bits(*sbp);
    };
    auto advance_ptrs = [&]() {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l) ap[l] += 64;
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l) bp[l] += 512;
        if (has_a) sap += 2;
        if (has_b) sbp += 64;
    };
    auto store_stage = [&]() {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l) {
            if (A_CHUNKS * NTHREADS == A_TOTAL || tid + l * NTHREADS < A_TOTAL) {
                int row = a_row[l], kk0 = a_kk0[l];
                As[kk0+0][row] = pa[l].x;
                As[kk0+1][row] = pa[l].y;
                As[kk0+2][row] = pa[l].z;
                As[kk0+3][row] = pa[l].w;
            }
        }
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l) {
            if (B_CHUNKS * NTHREADS == B_TOTAL || tid + l * NTHREADS < B_TOTAL)
                *reinterpret_cast<int4*>(&Bs[b_kk[l]][b_row[l]]) = pb[l];
        }
        if (has_a) {
            int kbl = tid / BM, row = tid % BM;
            Asc[kbl][row] = s_a;
        }
        if (has_b) {
            int kbl = tid / BN, col = tid % BN;
            Bsc[kbl][col] = s_b;
        }
    };

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    load_stage();
    store_stage();
    __syncthreads();

    for (int kb0 = 0; kb0 < nsub; kb0 += 2) {
        const bool more = (kb0 + 2 < nsub);
        if (more) { advance_ptrs(); load_stage(); }
        #pragma unroll 1
        for (int sb = 0; sb < 2; ++sb) {
            int32_t dot[TM][TN];
            int32_t zero3 = 0;
            if constexpr (ZERO3 == 0) {
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) dot[i][j] = 0;
            }
            if constexpr (PIPE) {
                int32_t a0[TM], b0[TN], a1[TM], b1[TN];
                auto ldab = [&](int kg, int32_t* aa, int32_t* bb) {
                    #pragma unroll
                    for (int i4 = 0; i4 < TM / 4; ++i4) {
                        int4 v = *reinterpret_cast<const int4*>(&As[kg][ty * TM + i4 * 4]);
                        aa[i4*4+0] = v.x; aa[i4*4+1] = v.y; aa[i4*4+2] = v.z; aa[i4*4+3] = v.w;
                    }
                    #pragma unroll
                    for (int j4 = 0; j4 < TN / 4; ++j4) {
                        int4 v = *reinterpret_cast<const int4*>(&Bs[kg][tx * TN + j4 * 4]);
                        bb[j4*4+0] = v.x; bb[j4*4+1] = v.y; bb[j4*4+2] = v.z; bb[j4*4+3] = v.w;
                    }
                };
                if constexpr (ABL == 4) {
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) { a0[i] = i; a1[i] = i+1; }
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) { b0[j] = j; b1[j] = j+1; }
                } else {
                    ldab(sb * 8, a0, b0);
                }
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    if (kk + 1 < 8) {
                        if constexpr (ABL == 4) {} else ldab(sb * 8 + kk + 1, a1, b1);
                    }
                    #pragma unroll
                    for (int i = 0; i < TM; ++i)
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            if constexpr (ZERO3 == 1) {
                                if (kk == 0) dot[i][j] = sdot4_3s(a0[i], b0[j], zero3);
                                else dot[i][j] = sdot4(a0[i], b0[j], dot[i][j]);
                            } else if constexpr (ZERO3 == 2) {
                                if (kk == 0) dot[i][j] = sdot4_imm0(a0[i], b0[j]);
                                else dot[i][j] = sdot4(a0[i], b0[j], dot[i][j]);
                            } else {
                                dot[i][j] = sdot4(a0[i], b0[j], dot[i][j]);
                            }
                        }
                    if (kk + 1 < 8) {
                        #pragma unroll
                        for (int i = 0; i < TM; ++i) a0[i] = a1[i];
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) b0[j] = b1[j];
                    }
                }
            } else {
                #pragma unroll UNROLL
                for (int kk = 0; kk < 8; ++kk) {
                    int kg = sb * 8 + kk;
                    int32_t a[TM], b[TN];
                    #pragma unroll
                    for (int i4 = 0; i4 < TM / 4; ++i4) {
                        int4 v = *reinterpret_cast<const int4*>(&As[kg][ty * TM + i4 * 4]);
                        a[i4*4+0] = v.x; a[i4*4+1] = v.y; a[i4*4+2] = v.z; a[i4*4+3] = v.w;
                    }
                    #pragma unroll
                    for (int j4 = 0; j4 < TN / 4; ++j4) {
                        int4 v = *reinterpret_cast<const int4*>(&Bs[kg][tx * TN + j4 * 4]);
                        b[j4*4+0] = v.x; b[j4*4+1] = v.y; b[j4*4+2] = v.z; b[j4*4+3] = v.w;
                    }
                    #pragma unroll
                    for (int i = 0; i < TM; ++i)
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            if constexpr (ZERO3 == 1) {
                                if (kk == 0) dot[i][j] = sdot4_3s(a[i], b[j], zero3);
                                else dot[i][j] = sdot4(a[i], b[j], dot[i][j]);
                            } else if constexpr (ZERO3 == 2) {
                                if (kk == 0) dot[i][j] = sdot4_imm0(a[i], b[j]);
                                else dot[i][j] = sdot4(a[i], b[j], dot[i][j]);
                            } else {
                                dot[i][j] = sdot4(a[i], b[j], dot[i][j]);
                            }
                        }
                }
            }
            if constexpr (ABL == 1) {
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j)
                        acc[i][j] += static_cast<float>(dot[i][j]);
            } else if constexpr (ABL == 2) {
                int s = 0;
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) s += dot[i][j];
                if (s == 12345) acc[0][0] += 1.0f;
            } else {
                float sa[TM], sbv[TN];
                #pragma unroll
                for (int i = 0; i < TM; ++i) sa[i] = Asc[sb][ty * TM + i];
                #pragma unroll
                for (int j = 0; j < TN; ++j) sbv[j] = Bsc[sb][tx * TN + j];
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j)
                        acc[i][j] = fmaf(static_cast<float>(dot[i][j]), sa[i] * sbv[j], acc[i][j]);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r = bm + ty * TM + i;
        if (r >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int c = bn + tx * TN + j;
            if (c < N) {
                float v = acc[i][j];
                if (bias) v += bias[c];
                put_c<OD>(C, r, c, N, v);
            }
        }
    }
}

template<int BM, int BN, int TM, int TN, int OD, int GM, int UNROLL, int NTHREADS=256, int PIPE=0, int ZERO3=0, int ABL=0>
float run_kernel_v4(const int8_t* A, const float2* AD, const int32_t* WD, const uint16_t* WS,
                    void* C, int M, int N, int K, int iters) {
    int nm = (M + BM - 1) / BM;
    size_t rowbytes = (size_t)(K / 32) * 34;
    int slab = std::max(BN, (int)((64ull << 20) / rowbytes / BN) * BN);
    auto launch = [&]() {
        for (int n0 = 0; n0 < N; n0 += slab) {
            int snt = (std::min(slab, N - n0) + BN - 1) / BN;
            int grid = nm * snt;
            hipLaunchKernelGGL((q8_gemm_v4<BM,BN,TM,TN,OD,GM,UNROLL,NTHREADS,PIPE,ZERO3,ABL>),
                               dim3(grid), dim3(NTHREADS), 0, 0,
                               A, AD, WD, WS, C, (const float*)nullptr, M, N, K, n0, snt);
        }
    };
    launch(); check_hip(hipGetLastError(), "warmup v3");
    check_hip(hipDeviceSynchronize(), "sync v3");
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    std::vector<float> ts;
    for (int it = 0; it < iters; ++it) {
        hipEventRecord(e0, 0); launch(); hipEventRecord(e1, 0);
        hipEventSynchronize(e1);
        float ms; hipEventElapsedTime(&ms, e0, e1); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size()/2];
}



// ===================== v5: double-buffered LDS, one barrier per stage =====================
template<int BM, int BN, int TM, int TN, int OD, int GM, int NTHREADS>
__global__ __launch_bounds__(NTHREADS)
void q8_gemm_v5(const int8_t* __restrict__ A, const float2* __restrict__ AD,
                const int32_t* __restrict__ WD, const uint16_t* __restrict__ WS,
                void* __restrict__ C, const float* __restrict__ bias,
                int M, int N, int K, int nbegin, int ntiles) {
    constexpr int NR = BM / TM;
    constexpr int NC = BN / TN;
    static_assert(NR * NC == NTHREADS, "threads");
    constexpr int BK = 64;
    constexpr int KK = BK / 4;
    constexpr int NPAD = 4;
    constexpr int A_CHUNKS = (BM * (BK / 16) + NTHREADS - 1) / NTHREADS;
    constexpr int B_CHUNKS = ((BK / 32) * (BN / 32) * 64 + NTHREADS - 1) / NTHREADS;
    constexpr int A_TOTAL = BM * (BK / 16);
    constexpr int B_TOTAL = (BK / 32) * (BN / 32) * 64;

    const int nm = (M + BM - 1) / BM;
    const int group = blockIdx.x / (GM * ntiles);
    const int mfirst = group * GM;
    const int gm = min(GM, nm - mfirst);
    const int in = blockIdx.x - group * GM * ntiles;
    const int bm = (mfirst + (in % gm)) * BM;
    const int bn = nbegin + (in / gm) * BN;
    const int nsub = K >> 5;
    const int tid = threadIdx.x;
    const int tx = tid % NC;
    const int ty = tid / NC;
    const int nblk0 = bn >> 5;

    __shared__ __align__(16) int32_t As[2][KK][BM + NPAD];
    __shared__ __align__(16) int32_t Bs[2][KK][BN + NPAD];
    __shared__ float Asc[2][2][BM];
    __shared__ float Bsc[2][2][BN];

    int a_row[A_CHUNKS], a_kk0[A_CHUNKS];
    const int8_t* ap[A_CHUNKS];
    #pragma unroll
    for (int l = 0; l < A_CHUNKS; ++l) {
        int chunk = tid + l * NTHREADS;
        if (chunk < A_TOTAL) {
            int row = chunk / (BK / 16);
            int c16 = chunk % (BK / 16);
            a_row[l] = row; a_kk0[l] = c16 * 4;
            int gr = bm + row; if (gr >= M) gr = 0;
            ap[l] = A + (size_t)gr * K + c16 * 16;
        }
    }
    int b_kk[B_CHUNKS], b_row[B_CHUNKS];
    const int32_t* bp[B_CHUNKS];
    #pragma unroll
    for (int l = 0; l < B_CHUNKS; ++l) {
        int chunk = tid + l * NTHREADS;
        if (chunk < B_TOTAL) {
            int seg = chunk / 64, cs = chunk % 64;
            int kk = cs >> 3, rg = cs & 7;
            int kbl = seg & 1, nbl = seg >> 1;
            b_kk[l] = kbl * 8 + kk;
            b_row[l] = nbl * 32 + rg * 4;
            int nblk = nblk0 + nbl;
            if (bn + nbl * 32 >= N) nblk = 0;
            bp[l] = WD + (((size_t)nblk * nsub + kbl) * 8 + kk) * 32 + rg * 4;
        }
    }
    const bool has_a = tid < 2 * BM;
    const bool has_b = tid < 2 * BN;
    const float2* sap = nullptr;
    const uint16_t* sbp = nullptr;
    if (has_a) {
        int gr = bm + (tid % BM); if (gr >= M) gr = 0;
        sap = AD + (size_t)gr * nsub + (tid / BM);
    }
    if (has_b) {
        int col = bn + (tid % BN); if (col >= N) col = 0;
        sbp = WS + ((size_t)(col >> 5) * nsub + (tid / BN)) * 32 + (col & 31);
    }

    int4 pa[A_CHUNKS], pb[B_CHUNKS];
    float s_a = 0.0f, s_b = 0.0f;
    auto load_stage = [&]() {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l)
            if (A_CHUNKS * NTHREADS == A_TOTAL || tid + l * NTHREADS < A_TOTAL)
                pa[l] = *reinterpret_cast<const int4*>(ap[l]);
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l)
            if (B_CHUNKS * NTHREADS == B_TOTAL || tid + l * NTHREADS < B_TOTAL)
                pb[l] = *reinterpret_cast<const int4*>(bp[l]);
        if (has_a) s_a = sap->x;
        if (has_b) s_b = f16_to_f32_bits(*sbp);
    };
    auto advance_ptrs = [&]() {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l) ap[l] += 64;
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l) bp[l] += 512;
        if (has_a) sap += 2;
        if (has_b) sbp += 64;
    };
    auto store_stage = [&](int buf) {
        #pragma unroll
        for (int l = 0; l < A_CHUNKS; ++l)
            if (A_CHUNKS * NTHREADS == A_TOTAL || tid + l * NTHREADS < A_TOTAL) {
                int row = a_row[l], kk0 = a_kk0[l];
                As[buf][kk0+0][row] = pa[l].x;
                As[buf][kk0+1][row] = pa[l].y;
                As[buf][kk0+2][row] = pa[l].z;
                As[buf][kk0+3][row] = pa[l].w;
            }
        #pragma unroll
        for (int l = 0; l < B_CHUNKS; ++l)
            if (B_CHUNKS * NTHREADS == B_TOTAL || tid + l * NTHREADS < B_TOTAL)
                *reinterpret_cast<int4*>(&Bs[buf][b_kk[l]][b_row[l]]) = pb[l];
        if (has_a) Asc[buf][tid / BM][tid % BM] = s_a;
        if (has_b) Bsc[buf][tid / BN][tid % BN] = s_b;
    };

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    load_stage();
    store_stage(0);
    __syncthreads();
    int buf = 0;
    for (int kb0 = 0; kb0 < nsub; kb0 += 2) {
        const bool more = (kb0 + 2 < nsub);
        if (more) { advance_ptrs(); load_stage(); }
        #pragma unroll 1
        for (int sb = 0; sb < 2; ++sb) {
            int32_t dot[TM][TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) dot[i][j] = 0;
            #pragma unroll 1
            for (int kk = 0; kk < 8; ++kk) {
                int kg = sb * 8 + kk;
                int32_t a[TM], b[TN];
                #pragma unroll
                for (int i4 = 0; i4 < TM / 4; ++i4) {
                    int4 v = *reinterpret_cast<const int4*>(&As[buf][kg][ty * TM + i4 * 4]);
                    a[i4*4+0] = v.x; a[i4*4+1] = v.y; a[i4*4+2] = v.z; a[i4*4+3] = v.w;
                }
                #pragma unroll
                for (int j4 = 0; j4 < TN / 4; ++j4) {
                    int4 v = *reinterpret_cast<const int4*>(&Bs[buf][kg][tx * TN + j4 * 4]);
                    b[j4*4+0] = v.x; b[j4*4+1] = v.y; b[j4*4+2] = v.z; b[j4*4+3] = v.w;
                }
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j)
                        dot[i][j] = sdot4(a[i], b[j], dot[i][j]);
            }
            float sa[TM], sbv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) sa[i] = Asc[buf][sb][ty * TM + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) sbv[j] = Bsc[buf][sb][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(static_cast<float>(dot[i][j]), sa[i] * sbv[j], acc[i][j]);
        }
        if (more) {
            store_stage(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r = bm + ty * TM + i;
        if (r >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int c = bn + tx * TN + j;
            if (c < N) {
                float v = acc[i][j];
                if (bias) v += bias[c];
                put_c<OD>(C, r, c, N, v);
            }
        }
    }
}

template<int BM, int BN, int TM, int TN, int OD, int GM, int NTHREADS=256>
float run_kernel_v5(const int8_t* A, const float2* AD, const int32_t* WD, const uint16_t* WS,
                    void* C, int M, int N, int K, int iters) {
    int nm = (M + BM - 1) / BM;
    size_t rowbytes = (size_t)(K / 32) * 34;
    int slab = std::max(BN, (int)((64ull << 20) / rowbytes / BN) * BN);
    auto launch = [&]() {
        for (int n0 = 0; n0 < N; n0 += slab) {
            int snt = (std::min(slab, N - n0) + BN - 1) / BN;
            int grid = nm * snt;
            hipLaunchKernelGGL((q8_gemm_v5<BM,BN,TM,TN,OD,GM,NTHREADS>),
                               dim3(grid), dim3(NTHREADS), 0, 0,
                               A, AD, WD, WS, C, (const float*)nullptr, M, N, K, n0, snt);
        }
    };
    launch(); check_hip(hipGetLastError(), "warmup v5");
    check_hip(hipDeviceSynchronize(), "sync v5");
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    std::vector<float> ts;
    for (int it = 0; it < iters; ++it) {
        hipEventRecord(e0, 0); launch(); hipEventRecord(e1, 0);
        hipEventSynchronize(e1);
        float ms; hipEventElapsedTime(&ms, e0, e1); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size()/2];
}

// ---------------- host ----------------
template<int BM, int BN, int TM, int TN, int OD, int UNROLL=1, int GM=8, int ZEROOPT=0>
float run_kernel(const int8_t* A, const float2* AD, const int32_t* WD, const uint16_t* WS,
                 void* C, int M, int N, int K, int iters, bool validate_only=false) {
    int nm = (M + BM - 1) / BM;
    int nt = (N + BN - 1) / BN;
    // mimic slab splitting: choose slab multiple of BN such that weight slab <= 64 MiB (roughly)
    size_t rowbytes = (size_t)(K / 32) * 34;
    int slab = std::max(BN, (int)((64ull << 20) / rowbytes / BN) * BN);
    auto launch = [&]() {
        for (int n0 = 0; n0 < N; n0 += slab) {
            int snt = (std::min(slab, N - n0) + BN - 1) / BN;
            int grid = nm * snt;
            hipLaunchKernelGGL((q8_gemm<BM,BN,TM,TN,OD,UNROLL,GM,ZEROOPT>), dim3(grid), dim3(256), 0, 0,
                               A, AD, WD, WS, C, (const float*)nullptr, M, N, K, n0, snt);
        }
    };
    launch(); check_hip(hipGetLastError(), "warmup");
    check_hip(hipDeviceSynchronize(), "sync");
    if (validate_only) return 0.0f;
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    std::vector<float> ts;
    for (int it = 0; it < iters; ++it) {
        hipEventRecord(e0, 0); launch(); hipEventRecord(e1, 0);
        hipEventSynchronize(e1);
        float ms; hipEventElapsedTime(&ms, e0, e1); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size()/2];
}

struct Shape { int M, N, K; };
int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "test";
    if (mode == "test") {
        // Small validation vs CPU reference
        int M = 260, N = 192, K = 320;
        int nsub = K / 32;
        int nb = N * nsub;
        std::vector<uint8_t> raw((size_t)N * nsub * 34);
        srand(42);
        for (int i = 0; i < nb; ++i) {
            float sc = 0.01f + 0.02f * (rand() % 100) / 100.0f;
            uint16_t bits; { __half h = __float2half(sc); memcpy(&bits, &h, 2); }
            raw[(size_t)i*34+0] = bits & 0xff; raw[(size_t)i*34+1] = bits >> 8;
            for (int j = 0; j < 32; ++j) raw[(size_t)i*34+2+j] = (uint8_t)(int8_t)(rand() % 255 - 127);
        }
        std::vector<int8_t> Aq((size_t)M*K);
        std::vector<float2> AD((size_t)M*nsub);
        for (int m = 0; m < M; ++m) {
            for (int kb = 0; kb < nsub; ++kb) {
                float d = 0.01f + 0.03f * (rand() % 100) / 100.0f;
                AD[(size_t)m*nsub+kb] = make_float2(d, 0.0f);
                for (int j = 0; j < 32; ++j) {
                    int v = rand() % 255 - 127;
                    Aq[(size_t)m*K + kb*32 + j] = (int8_t)v;
                }
            }
        }
        // CPU reference (FP32 accumulate over blocks, exact int dot)
        std::vector<float> ref((size_t)M*N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int kb = 0; kb < nsub; ++kb) {
                    const uint8_t* p = raw.data() + ((size_t)n*nsub+kb)*34;
                    uint16_t wb = (uint16_t)p[0] | ((uint16_t)p[1]<<8);
                    __half wh; memcpy(&wh, &wb, 2);
                    float dw = __half2float(wh);
                    int32_t dot = 0;
                    for (int j = 0; j < 32; ++j) {
                        int8_t w = (int8_t)p[2+j];
                        int8_t a = Aq[(size_t)m*K + kb*32 + j];
                        dot += (int32_t)w * (int32_t)a;
                    }
                    acc += (float)dot * AD[(size_t)m*nsub+kb].x * dw;
                }
                ref[(size_t)m*N+n] = acc;
            }
        }
        int8_t* dA; float2* dAD; uint8_t* dRaw; int32_t* dWD; uint16_t* dWS;
        check_hip(hipMalloc(&dA, Aq.size()), "malloc A");
        check_hip(hipMalloc(&dAD, AD.size()*sizeof(float2)), "malloc AD");
        check_hip(hipMalloc(&dRaw, raw.size()), "malloc raw");
        check_hip(hipMalloc(&dWD, (size_t)N*K), "malloc WD");
        check_hip(hipMalloc(&dWS, (size_t)N*nsub*2), "malloc WS");
        check_hip(hipMemcpy(dA, Aq.data(), Aq.size(), hipMemcpyHostToDevice), "cp A");
        check_hip(hipMemcpy(dAD, AD.data(), AD.size()*sizeof(float2), hipMemcpyHostToDevice), "cp AD");
        check_hip(hipMemcpy(dRaw, raw.data(), raw.size(), hipMemcpyHostToDevice), "cp raw");
        hipLaunchKernelGGL(repack_q8_0, dim3(N/32 * nsub), dim3(32), 0, 0, dRaw, dWD, dWS, N, nsub);
        check_hip(hipGetLastError(), "repack");
        check_hip(hipDeviceSynchronize(), "repack sync");
        auto testcfg = [&](const char* name, auto launchfn) {
            float* dC; check_hip(hipMalloc(&dC, (size_t)M*N*4), "C");
            hipMemset(dC, 0, (size_t)M*N*4);
            launchfn(dC);
            check_hip(hipDeviceSynchronize(), "test sync");
            std::vector<float> out((size_t)M*N);
            check_hip(hipMemcpy(out.data(), dC, out.size()*4, hipMemcpyDeviceToHost), "cp out");
            double maxerr = 0.0, maxrel = 0.0;
            for (size_t i = 0; i < out.size(); ++i) {
                double e = fabs(out[i] - ref[i]);
                maxerr = std::max(maxerr, e);
                maxrel = std::max(maxrel, e / (fabs(ref[i]) + 1e-3));
            }
            printf("%-22s max_abs=%.6g max_rel=%.6g\n", name, maxerr, maxrel);
            hipFree(dC);
        };
        testcfg("128x128 8x8", [&](float* C) {
            int nm = (M+127)/128, nt=(N+127)/128;
            hipLaunchKernelGGL((q8_gemm<128,128,8,8,0>), dim3(nm*nt), dim3(256), 0, 0,
                               dA, dAD, dWD, dWS, C, (const float*)nullptr, M, N, K, 0, nt);
        });
        testcfg("128x64 8x4", [&](float* C) {
            int nm = (M+127)/128, nt=(N+63)/64;
            hipLaunchKernelGGL((q8_gemm<128,64,8,4,0>), dim3(nm*nt), dim3(256), 0, 0,
                               dA, dAD, dWD, dWS, C, (const float*)nullptr, M, N, K, 0, nt);
        });
        testcfg("64x128 4x8", [&](float* C) {
            int nm = (M+63)/64, nt=(N+127)/128;
            hipLaunchKernelGGL((q8_gemm<64,128,4,8,0>), dim3(nm*nt), dim3(256), 0, 0,
                               dA, dAD, dWD, dWS, C, (const float*)nullptr, M, N, K, 0, nt);
        });
        testcfg("64x64 4x4", [&](float* C) {
            int nm = (M+63)/64, nt=(N+63)/64;
            hipLaunchKernelGGL((q8_gemm<64,64,4,4,0>), dim3(nm*nt), dim3(256), 0, 0,
                               dA, dAD, dWD, dWS, C, (const float*)nullptr, M, N, K, 0, nt);
        });
        testcfg("v2 128x128 8x8", [&](float* C) {
            int nm = (M+127)/128, nt=(N+127)/128;
            hipLaunchKernelGGL((q8_gemm_v2<128,128,8,8,0,8,8>), dim3(nm*nt), dim3(256), 0, 0,
                               dA, dAD, dWD, dWS, C, (const float*)nullptr, M, N, K, 0, nt);
        });
        testcfg("v2 128x64 8x4", [&](float* C) {
            int nm = (M+127)/128, nt=(N+63)/64;
            hipLaunchKernelGGL((q8_gemm_v2<128,64,8,4,0,8,8>), dim3(nm*nt), dim3(256), 0, 0,
                               dA, dAD, dWD, dWS, C, (const float*)nullptr, M, N, K, 0, nt);
        });
        testcfg("v5 128x64", [&](float* C) {
            int nm = (M+127)/128, nt=(N+63)/64;
            hipLaunchKernelGGL((q8_gemm_v5<128,64,8,4,0,2,256>), dim3(nm*nt), dim3(256), 0, 0,
                               dA, dAD, dWD, dWS, C, (const float*)nullptr, M, N, K, 0, nt);
        });
        testcfg("v4 128x64 p+imm0", [&](float* C) {
            int nm = (M+127)/128, nt=(N+63)/64;
            hipLaunchKernelGGL((q8_gemm_v4<128,64,8,4,0,8,8,256,1,2>), dim3(nm*nt), dim3(256), 0, 0,
                               dA, dAD, dWD, dWS, C, (const float*)nullptr, M, N, K, 0, nt);
        });
        testcfg("v3 128x64 8x4", [&](float* C) {
            int nm = (M+127)/128, nt=(N+63)/64;
            hipLaunchKernelGGL((q8_gemm_v3<128,64,8,4,0,8,8,256>), dim3(nm*nt), dim3(256), 0, 0,
                               dA, dAD, dWD, dWS, C, (const float*)nullptr, M, N, K, 0, nt);
        });
        return 0;
    }
    if (mode == "bench") {
        int iters = argc > 2 ? atoi(argv[2]) : 6;
        std::vector<Shape> shapes = {
            {4383, 12288, 4608}, {4383, 13824, 4608}, {4383, 4608, 12288}, {4383, 4608, 4608}
        };
        int maxN = 13824, maxK = 12288, maxM = 4383;
        int8_t* dA; float2* dAD; int32_t* dWD; uint16_t* dWS; uint8_t* dRaw; uint16_t* dC;
        check_hip(hipMalloc(&dA, (size_t)maxM*maxK), "A");
        check_hip(hipMalloc(&dAD, (size_t)maxM*(maxK/32)*sizeof(float2)), "AD");
        check_hip(hipMalloc(&dRaw, (size_t)maxN*(maxK/32)*34), "raw");
        check_hip(hipMalloc(&dWD, (size_t)maxN*maxK), "WD");
        check_hip(hipMalloc(&dWS, (size_t)maxN*(maxK/32)*2), "WS");
        check_hip(hipMalloc(&dC, (size_t)maxM*maxN*2), "C");
        hipMemset(dA, 1, (size_t)maxM*maxK);
        hipMemset(dAD, 0, (size_t)maxM*(maxK/32)*sizeof(float2));
        hipMemset(dRaw, 0, (size_t)maxN*(maxK/32)*34);
        auto prep = [&](Shape s) {
            int nsub = s.K/32;
            hipLaunchKernelGGL(repack_q8_0, dim3(s.N/32 * nsub), dim3(32), 0, 0, dRaw, dWD, dWS, s.N, nsub);
            check_hip(hipGetLastError(), "rep"); check_hip(hipDeviceSynchronize(), "repsync");
        };
        auto report = [&](const char* name, Shape s, float ms) {
            double tops = 2.0 * s.M * s.N * s.K / (ms * 1e9);
            printf("%-18s M=%5d N=%5d K=%5d  %7.2f ms  %6.2f TOPS\n", name, s.M, s.N, s.K, ms, tops);
        };
        for (auto s : shapes) {
            prep(s);
            printf("--- shape M=%d N=%d K=%d\n", s.M, s.N, s.K);
            report("base u1 gm8", s, run_kernel<128,64,8,4,2,1,8,0>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("u2 gm8", s, run_kernel<128,64,8,4,2,2,8,0>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("u4 gm8", s, run_kernel<128,64,8,4,2,4,8,0>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("u8 gm8", s, run_kernel<128,64,8,4,2,8,8,0>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("u8 gm8 zero", s, run_kernel<128,64,8,4,2,8,8,1>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("u8 gm4 zero", s, run_kernel<128,64,8,4,2,8,4,1>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("u8 gm2 zero", s, run_kernel<128,64,8,4,2,8,2,1>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("u8 gm16 zero", s, run_kernel<128,64,8,4,2,8,16,1>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("128x128 u8 z", s, run_kernel<128,128,8,8,2,8,8,1>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("64x64 u8 z", s, run_kernel<64,64,4,4,2,8,8,1>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v2 128x64 u8", s, run_kernel_v2<128,64,8,4,2,8,8>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v2 128x64 gm2", s, run_kernel_v2<128,64,8,4,2,2,8>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v2 128x64 gm1", s, run_kernel_v2<128,64,8,4,2,1,8>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v2 128x128 8x8", s, run_kernel_v2<128,128,8,8,2,2,8>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v2 128x64 u4", s, run_kernel_v2<128,64,8,4,2,2,4>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v2 128x64 u1", s, run_kernel_v2<128,64,8,4,2,2,1>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v3 128x64 u1", s, run_kernel_v3<128,64,8,4,2,2,1,256>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v3 128x64 u2", s, run_kernel_v3<128,64,8,4,2,2,2,256>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v3 128x64 u4", s, run_kernel_v3<128,64,8,4,2,2,4,256>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v3 128x64 u8", s, run_kernel_v3<128,64,8,4,2,2,8,256>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v3 128x64 gm8u1", s, run_kernel_v3<128,64,8,4,2,8,1,256>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v3 128x128 512", s, run_kernel_v3<128,128,8,4,2,2,1,512>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v4 u4", s, run_kernel_v4<128,64,8,4,2,2,4,256,0,0>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v4 u4 z3", s, run_kernel_v4<128,64,8,4,2,2,4,256,0,1>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v4 pipe", s, run_kernel_v4<128,64,8,4,2,2,1,256,1,0>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v4 pipe z3", s, run_kernel_v4<128,64,8,4,2,2,1,256,1,1>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v4 256x64 512", s, run_kernel_v4<256,64,8,4,2,2,4,512,0,0>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v4 256x128 1024", s, run_kernel_v4<256,128,8,4,2,2,1,1024,0,0>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v4 pipe imm0", s, run_kernel_v4<128,64,8,4,2,2,1,256,1,2>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v4 u8 imm0", s, run_kernel_v4<128,64,8,4,2,2,8,256,0,2>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v4 pipe imm0 gm4", s, run_kernel_v4<128,64,8,4,2,4,1,256,1,2>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("128x128 8x8 pipe", s, run_kernel_v4<128,128,8,8,2,2,1,256,1,2>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("128x32 8x4 128t", s, run_kernel_v4<128,32,8,4,2,2,1,128,1,2>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("128x64 16x4 128t", s, run_kernel_v4<128,64,16,4,2,2,1,128,1,2>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("128x128 8x4 512t", s, run_kernel_v4<128,128,8,4,2,2,1,512,1,2>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("128x64 gm1", s, run_kernel_v4<128,64,8,4,2,1,1,256,1,2>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("128x64 gm8", s, run_kernel_v4<128,64,8,4,2,8,1,256,1,2>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v5 db gm1", s, run_kernel_v5<128,64,8,4,2,1>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
            report("v5 db gm2", s, run_kernel_v5<128,64,8,4,2,2>(dA,dAD,dWD,dWS,dC,s.M,s.N,s.K,iters));
        }
        return 0;
    }
    fprintf(stderr, "usage: %s test|bench [iters]\n", argv[0]);
    return 1;
}

