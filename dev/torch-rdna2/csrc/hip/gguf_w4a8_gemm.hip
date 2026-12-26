// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Native GGUF bytes -> cooperative LDS unpack -> exact int32 block dots.
// No full weight expansion, weight requantization, or floating point atomics.
#include "rdna2_isa.cuh"
#include <cmath>
using namespace rdna2_isa;
namespace {
template<int DT> __device__ __forceinline__ float get_x(const void* p, size_t i) {
    if constexpr(DT==0) return static_cast<const float*>(p)[i];
    if constexpr(DT==1) return __half2float(static_cast<const __half*>(p)[i]);
    return bf16_to_f32(static_cast<const uint16_t*>(p)[i]);
}
template<int DT> __device__ __forceinline__ void put_y(void* p,size_t i,float x) {
    if constexpr(DT==0) __builtin_nontemporal_store(x,static_cast<float*>(p)+i);
    else if constexpr(DT==1) {
        union { __half h; uint16_t u; } bits;
        bits.h=__float2half(x);
        __builtin_nontemporal_store(bits.u,static_cast<uint16_t*>(p)+i);
    }
    else __builtin_nontemporal_store(f32_to_bf16_rne(x),static_cast<uint16_t*>(p)+i);
}
template<int DT> __global__ __launch_bounds__(256)
void quant32(const void* x,int8_t* q,float2* ds,size_t blocks) {
    const size_t b=static_cast<size_t>(blockIdx.x)*8+(threadIdx.x>>5);
    const int lane=threadIdx.x&31;
    if(b>=blocks) return;
    const float v=get_x<DT>(x,b*32+lane);
    float a=fabsf(v);
    #pragma unroll
    for(int d=16;d;d>>=1) a=fmaxf(a,__shfl_xor(a,d));
    const float scale=a/127.0f;
    // Match the oracle's RNE and zero-block convention; scales remain FP32.
    const float inv=a>0.0f ? (1.0f/a)*127.0f : 0.0f;
    const int iv=static_cast<int>(nearbyintf(fminf(127.0f,fmaxf(-127.0f,v*inv))));
    q[b*32+lane]=static_cast<int8_t>(iv);
    int s=iv;
    #pragma unroll
    for(int d=16;d;d>>=1) s+=__shfl_xor(s,d);
    if(lane==0) ds[b]=make_float2(scale,scale*static_cast<float>(s));
}
// Fused SiLU(x1)*x3 + Q8_1 quantization (8 lanes / 32-element block).
__global__ __launch_bounds__(256)
void silu_mul_quant_f32_kernel(const float* __restrict__ x1, const float* __restrict__ x3,
                               int8_t* __restrict__ q, float2* __restrict__ ds, size_t blocks) {
    const int tid = threadIdx.x;
    const int lane8 = tid & 7;
    const int group = tid >> 3;
    const size_t b = static_cast<size_t>(blockIdx.x) * 32 + group;
    if (b >= blocks) return;
    const size_t base = b * 32 + lane8 * 4;
    const float4 a = *reinterpret_cast<const float4*>(x1 + base);
    const float4 c = *reinterpret_cast<const float4*>(x3 + base);
    float v[4];
    v[0] = (a.x / (1.0f + expf(-a.x))) * c.x;
    v[1] = (a.y / (1.0f + expf(-a.y))) * c.y;
    v[2] = (a.z / (1.0f + expf(-a.z))) * c.z;
    v[3] = (a.w / (1.0f + expf(-a.w))) * c.w;
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor(am, d, 8));
    const float scale = am / 127.0f;
    const float inv = am > 0.0f ? (1.0f / am) * 127.0f : 0.0f;
    int iv[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        iv[j] = static_cast<int>(nearbyintf(fminf(127.0f, fmaxf(-127.0f, v[j] * inv))));
    uint32_t packed = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv[0])))) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv[1]))) << 8) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv[2]))) << 16) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv[3]))) << 24);
    *reinterpret_cast<uint32_t*>(q + base) = packed;
    int s = iv[0] + iv[1] + iv[2] + iv[3];
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) s += __shfl_xor(s, d, 8);
    if (lane8 == 0) ds[b] = make_float2(scale, scale * static_cast<float>(s));
}

// Vectorized Q8_1 activation quantization: 8 lanes per 32-element block,
// each lane loads/quantizes/stores 4 consecutive elements.
template<int DT> __device__ __forceinline__ void load4_q31(const void* p, size_t i, float v[4]) {
    if constexpr (DT == 0) {
        float4 f = *reinterpret_cast<const float4*>(static_cast<const float*>(p) + i);
        v[0]=f.x; v[1]=f.y; v[2]=f.z; v[3]=f.w;
    } else if constexpr (DT == 1) {
        const __half* h = reinterpret_cast<const __half*>(p) + i;
        v[0]=__half2float(h[0]); v[1]=__half2float(h[1]);
        v[2]=__half2float(h[2]); v[3]=__half2float(h[3]);
    } else {
        const uint16_t* b = reinterpret_cast<const uint16_t*>(p) + i;
        v[0]=bf16_to_f32(b[0]); v[1]=bf16_to_f32(b[1]);
        v[2]=bf16_to_f32(b[2]); v[3]=bf16_to_f32(b[3]);
    }
}
template<int DT> __global__ __launch_bounds__(256)
void quant32_vec(const void* x, int8_t* q, float2* ds, size_t blocks) {
    const int tid = threadIdx.x;
    const int lane8 = tid & 7;
    const int group = tid >> 3;
    const size_t b = static_cast<size_t>(blockIdx.x) * 32 + group;
    if (b >= blocks) return;
    const size_t base = b * 32 + lane8 * 4;
    float v[4];
    load4_q31<DT>(x, base, v);
    float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) a = fmaxf(a, __shfl_xor(a, d, 8));
    const float scale = a / 127.0f;
    const float inv = a > 0.0f ? (1.0f / a) * 127.0f : 0.0f;
    int iv[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        iv[j] = static_cast<int>(nearbyintf(fminf(127.0f, fmaxf(-127.0f, v[j] * inv))));
    uint32_t packed = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv[0])))) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv[1]))) << 8) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv[2]))) << 16) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv[3]))) << 24);
    *reinterpret_cast<uint32_t*>(q + base) = packed;
    int s = iv[0] + iv[1] + iv[2] + iv[3];
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) s += __shfl_xor(s, d, 8);
    if (lane8 == 0) ds[b] = make_float2(scale, scale * static_cast<float>(s));
}

__device__ __forceinline__ uint32_t u32(const uint8_t* p) {
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
__device__ __forceinline__ float f16(const uint8_t* p) {
    union {uint16_t u;__half h;} v;
    v.u=uint16_t(p[0])|(uint16_t(p[1])<<8);
    return __half2float(v.h);
}
template<int QT> __device__ __forceinline__ void unpack32(
    const uint8_t* raw,int n,int sb,int nsub,int32_t* dest,int stride,float2& dm) {
    if constexpr(QT==2 || QT==8) {
        constexpr int bytes=QT==2?18:34;
        const uint8_t* p=raw+(static_cast<size_t>(n)*nsub+sb)*bytes;
        dm=make_float2(f16(p),0.0f);
        #pragma unroll
        for(int j=0;j<8;++j) {
            uint32_t v;
            if constexpr(QT==2) {
                v=(u32(p+2+(j&3)*4)>>((j>>2)*4))&0x0f0f0f0fu;
                v=(v+0x78787878u)^0x80808080u;
            } else v=u32(p+2+j*4);
            dest[j*stride]=static_cast<int32_t>(v);
        }
    } else {
        constexpr int bytes=QT==12?144:176;
        const uint8_t* p=raw+(static_cast<size_t>(n)*(nsub/8)+sb/8)*bytes;
        const int t=sb&7;
        const uint8_t* sc=p+4;
        const int s=t<4 ? sc[t]&63 : (sc[t+4]&15)|((sc[t-4]>>6)<<4);
        const int mn=t<4 ? sc[t+4]&63 : (sc[t+4]>>4)|((sc[t]>>6)<<4);
        dm=make_float2(f16(p)*s,f16(p+2)*mn);
        const uint8_t* qs=p+(QT==12?16:48)+(t>>1)*32;
        #pragma unroll
        for(int j=0;j<8;++j) {
            uint32_t v=(u32(qs+4*j)>>((t&1)*4))&0x0f0f0f0fu;
            if constexpr(QT==13) v|=((u32(p+16+4*j)>>t)&0x01010101u)<<4;
            dest[j*stride]=static_cast<int32_t>(v);
        }
    }
}
template<int QT,int OD>
__attribute__((amdgpu_waves_per_eu(4,4)))
__global__ __launch_bounds__(256)
void gemm(const int8_t* __restrict__ A,const float2* __restrict__ AD,
          const uint8_t* __restrict__ W,void* __restrict__ C,const float* bias,
          int M,int N,int K,int nbegin,int ntiles) {
    constexpr int BM=128,BN=128,SP=132;
    const int nm=(M+127)/128;
    // N slabs are separate launches. Inside each slab, eight M tiles share A
    // while neighbouring CTAs reuse compressed B through the cache hierarchy.
    constexpr int GM=8;
    const int group=blockIdx.x/(GM*ntiles);
    const int mfirst=group*GM;
    const int gm=min(GM,nm-mfirst);
    const int in=blockIdx.x-group*GM*ntiles;
    const int bm=(mfirst+in%gm)*BM;
    const int bn=nbegin+(in/gm)*BN;
    const int tid=threadIdx.x,ty=tid>>4,tx=tid&15;
    const int row=tid&127,sub=tid>>7,nsub=K/32;
    __shared__ __align__(16) int32_t as[16][SP],bs[16][SP];
    __shared__ float2 ads[2][128],bds[2][128];
    float acc[8][8]={};
    int32_t pa[8],pb[8];
    float2 pad,pbd;
    auto prefetch=[&](int kb) {
        const int si=kb+sub;
        if(bm+row<M && si<nsub) {
            typedef int ivec4 __attribute__((ext_vector_type(4)));
            const ivec4* ap=reinterpret_cast<const ivec4*>(A+(static_cast<size_t>(bm+row)*nsub+si)*32);
            const ivec4 a0=__builtin_nontemporal_load(ap),a1=__builtin_nontemporal_load(ap+1);
            #pragma unroll
            for(int j=0;j<4;++j) {pa[j]=a0[j];pa[j+4]=a1[j];}
            pad=AD[static_cast<size_t>(bm+row)*nsub+si];
        } else {
            #pragma unroll
            for(int j=0;j<8;++j) pa[j]=0;
            pad=make_float2(0,0);
        }
        pbd=make_float2(0,0);
        if(bn+row<N && si<nsub) unpack32<QT>(W,bn+row,si,nsub,pb,1,pbd);
        else {
            #pragma unroll
            for(int j=0;j<8;++j) pb[j]=0;
        }
    };
    auto stage=[&]() {
        #pragma unroll
        for(int j=0;j<8;++j) {as[sub*8+j][row]=pa[j];bs[sub*8+j][row]=pb[j];}
        ads[sub][row]=pad;bds[sub][row]=pbd;
    };
    prefetch(0);stage();__syncthreads();
    for(int kb=0;kb<nsub;kb+=2) {
        if(kb+2<nsub) prefetch(kb+2);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll 1
        for(int sb=0;sb<2;++sb) {
            int32_t dot[8][8]={};
            #pragma unroll 1
            for(int kk=0;kk<8;++kk) {
                const int4 a0=*reinterpret_cast<const int4*>(&as[sb*8+kk][ty*4]);
                const int4 a1=*reinterpret_cast<const int4*>(&as[sb*8+kk][ty*4+64]);
                const int4 b0=*reinterpret_cast<const int4*>(&bs[sb*8+kk][tx*4]);
                const int4 b1=*reinterpret_cast<const int4*>(&bs[sb*8+kk][tx*4+64]);
                const int aa[8]={a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
                const int bb[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
                #pragma unroll
                for(int i=0;i<8;++i)
                    #pragma unroll
                    for(int j=0;j<8;++j) dot[i][j]=sdot4_i8(aa[i],bb[j],dot[i][j]);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int i=0;i<8;++i) {
                const float2 a=ads[sb][ty*4+(i/4)*64+i%4];
                #pragma unroll
                for(int j=0;j<8;++j) {
                    const float2 b=bds[sb][tx*4+(j/4)*64+j%4];
                    acc[i][j]=fmaf(static_cast<float>(dot[i][j]),a.x*b.x,acc[i][j]);
                    if constexpr(QT==12 || QT==13)
                        acc[i][j]=fmaf(-a.y,b.y,acc[i][j]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if(kb+2<nsub) {
            __syncthreads();stage();__syncthreads();
        }
    }
    // Keep epilogue addresses out of the long-lived accumulator live range.
    int out_m=bm,out_n=bn;
    asm volatile("" : "+v"(out_m), "+v"(out_n));
    #pragma unroll
    for(int i=0;i<8;++i) {
        const int r=out_m+ty*4+(i/4)*64+i%4;
        #pragma unroll
        for(int j=0;j<8;++j) {
            const int c=out_n+tx*4+(j/4)*64+j%4;
            if(r<M && c<N) put_y<OD>(C,static_cast<size_t>(r)*N+c,acc[i][j]+(bias?bias[c]:0.0f));
        }
    }
}
template<int QT,int OD> int launch_gemm(const int8_t* a,const float2* ds,const uint8_t* w,
    void* c,const float* bias,int m,int n,int k,hipStream_t stream) {
    constexpr int qb=QT==2?18:QT==8?34:QT==12?144:176;
    constexpr int qe=(QT==2 || QT==8)?32:256;
    const size_t rowbytes=static_cast<size_t>(k/qe)*qb;
    // Keep the weight working set below 64 MiB; no strict MALL pin is assumed.
    const int slab=max(128,static_cast<int>((64ull<<20)/rowbytes/128)*128);
    for(int n0=0;n0<n;n0+=slab) {
        const int nt=(min(slab,n-n0)+127)/128;
        hipLaunchKernelGGL((gemm<QT,OD>),dim3(((m+127)/128)*nt),dim3(256),0,stream,a,ds,w,c,bias,m,n,k,n0,nt);
        const auto e=hipGetLastError(); if(e!=hipSuccess) return static_cast<int>(e);
    }
    return 0;
}
template<int QT> int launch_out(const int8_t* a,const float2* ds,const uint8_t* w,void* c,
    const float* bias,int m,int n,int k,int od,hipStream_t stream) {
    if(od==0)return launch_gemm<QT,0>(a,ds,w,c,bias,m,n,k,stream);
    if(od==1)return launch_gemm<QT,1>(a,ds,w,c,bias,m,n,k,stream);
    return launch_gemm<QT,2>(a,ds,w,c,bias,m,n,k,stream);
}

// ---------------------------------------------------------------------------
// Repacked Q8_0 fast path (layout v1).
// Weight bytes are repacked once (same total bytes, no expanded buffer) into
//   data  int32 [N/32][K/32][8][32]   (word = 4 consecutive K int8 values)
//   scale fp16  [N/32][K/32][32]
// appended after N*K data bytes.  The GEMM below consumes this layout with
// coalesced vector loads, full-tile pointer clamping (no inner bounds checks),
// a 128x64x64 tile (8x4 outputs/thread, 256 threads), one-kk-ahead LDS operand
// software pipelining, and V_DOT4C INT8 accumulation with per-32-block FP32
// scaling identical to the original Q8_0/Q8_1 semantics.
__device__ __forceinline__ float q8_f16_to_f32(uint16_t bits) {
    union { uint16_t u; __half h; } v;
    v.u = bits;
    return __half2float(v.h);
}

__device__ __forceinline__ int32_t q8_sdot4_imm0(int32_t a, int32_t b) {
    int32_t d;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(d) : "v"(a), "v"(b));
    return d;
}

__global__ __launch_bounds__(256)
void q8_0_repack_v1(const uint8_t* __restrict__ raw, uint8_t* __restrict__ packed,
                    int N, int nsub) {
    const int lane = threadIdx.x & 31;
    const int kb = blockIdx.x % nsub;
    const int nblk = blockIdx.x / nsub;
    const int n = nblk * 32 + lane;
    if (n >= N) return;
    const uint8_t* p = raw + (static_cast<size_t>(n) * nsub + kb) * 34;
    const size_t K = static_cast<size_t>(nsub) * 32;
    uint16_t* ws = reinterpret_cast<uint16_t*>(packed + static_cast<size_t>(N) * K);
    int32_t* wd = reinterpret_cast<int32_t*>(packed);
    ws[(static_cast<size_t>(nblk) * nsub + kb) * 32 + lane] =
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    int32_t* dst = wd + ((static_cast<size_t>(nblk) * nsub + kb) * 8) * 32 + lane;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t v = static_cast<uint32_t>(p[2 + 4*j + 0]) |
                     (static_cast<uint32_t>(p[2 + 4*j + 1]) << 8) |
                     (static_cast<uint32_t>(p[2 + 4*j + 2]) << 16) |
                     (static_cast<uint32_t>(p[2 + 4*j + 3]) << 24);
        dst[j * 32] = static_cast<int32_t>(v);
    }
}

template<int GM, int OD>
__global__ __launch_bounds__(256)
void q8_gemm_packed_v1(const int8_t* __restrict__ A, const float2* __restrict__ AD,
                       const uint8_t* __restrict__ W, void* __restrict__ C,
                       const float* __restrict__ bias,
                       int M, int N, int K, int nbegin, int ntiles) {
    constexpr int BM = 128, BN = 64, TM = 8, TN = 4;
    constexpr int KK = 16, NPAD = 4;
    const int nsub = K >> 5;
    const int32_t* WD = reinterpret_cast<const int32_t*>(W);
    const uint16_t* WS = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * K);

    const int nm = (M + BM - 1) / BM;
    const int group = blockIdx.x / (GM * ntiles);
    const int mfirst = group * GM;
    const int gm = min(GM, nm - mfirst);
    const int in = blockIdx.x - group * GM * ntiles;
    const int bm = (mfirst + (in % gm)) * BM;
    const int bn = nbegin + (in / gm) * BN;

    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int nblk0 = bn >> 5;

    __shared__ __align__(16) int32_t As[KK][BM + NPAD];
    __shared__ __align__(16) int32_t Bs[KK][BN + NPAD];
    __shared__ float Asc[2][BM];
    __shared__ float Bsc[2][BN];

    // A global pointers: 2 int4 chunks per thread (rows 0..63 then 64..127).
    const int8_t* ap0;
    const int8_t* ap1;
    int ar0, ar1, ak0, ak1;
    {
        int chunk0 = tid;
        int chunk1 = tid + 256;
        ar0 = chunk0 >> 2; ak0 = (chunk0 & 3) * 4;
        int gr0 = bm + ar0; if (gr0 >= M) gr0 = 0;
        ap0 = A + static_cast<size_t>(gr0) * K + ak0 * 4;
        ar1 = chunk1 >> 2; ak1 = (chunk1 & 3) * 4;
        int gr1 = bm + ar1; if (gr1 >= M) gr1 = 0;
        ap1 = A + static_cast<size_t>(gr1) * K + ak1 * 4;
    }
    // B: one int4 chunk per thread.
    const int b_nbl = tid >> 7;           // 0..1
    const int b_kbl = (tid >> 6) & 1;     // 0..1
    const int b_kk = (tid >> 3) & 7;      // 0..7
    const int b_rg = tid & 7;             // 0..7
    const int b_row = b_nbl * 32 + b_rg * 4;
    int b_nblk = nblk0 + b_nbl;
    if (bn + b_nbl * 32 >= N) b_nblk = 0;
    const int32_t* bp = WD + ((static_cast<size_t>(b_nblk) * nsub + b_kbl) * 8 + b_kk) * 32 + b_rg * 4;

    // A scales: every thread holds one (kbl,row) entry (2*BM == 256).
    const int sa_kbl = tid >> 7;
    const int sa_row = tid & 127;
    int sa_gr = bm + sa_row; if (sa_gr >= M) sa_gr = 0;
    const float2* sap = AD + static_cast<size_t>(sa_gr) * nsub + sa_kbl;

    // B scales: first 128 threads.
    const bool has_b = tid < 128;
    const int sb_kbl = tid >> 6;
    const int sb_col = tid & 63;
    const uint16_t* sbp = WS;
    if (has_b) {
        int gc = bn + sb_col; if (gc >= N) gc = 0;
        sbp = WS + ((static_cast<size_t>(gc >> 5) * nsub + sb_kbl) * 32) + (gc & 31);
    }

    int4 pa0, pa1, pb;
    float s_a = 0.0f, s_b = 0.0f;
    auto load_stage = [&]() {
        pa0 = *reinterpret_cast<const int4*>(ap0);
        pa1 = *reinterpret_cast<const int4*>(ap1);
        pb = *reinterpret_cast<const int4*>(bp);
        s_a = sap->x;
        if (has_b) s_b = q8_f16_to_f32(*sbp);
    };
    auto advance_ptrs = [&]() {
        ap0 += 64; ap1 += 64;
        bp += 512;
        sap += 2;
        if (has_b) sbp += 64;
    };
    auto store_stage = [&]() {
        As[ak0+0][ar0] = pa0.x; As[ak0+1][ar0] = pa0.y;
        As[ak0+2][ar0] = pa0.z; As[ak0+3][ar0] = pa0.w;
        As[ak1+0][ar1] = pa1.x; As[ak1+1][ar1] = pa1.y;
        As[ak1+2][ar1] = pa1.z; As[ak1+3][ar1] = pa1.w;
        *reinterpret_cast<int4*>(&Bs[b_kbl * 8 + b_kk][b_row]) = pb;
        Asc[sa_kbl][sa_row] = s_a;
        if (has_b) Bsc[sb_kbl][sb_col] = s_b;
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
            int32_t a0[TM], b0[TN], a1[TM], b1[TN];
            auto ldab = [&](int kg, int32_t* aa, int32_t* bb) {
                #pragma unroll
                for (int i4 = 0; i4 < 2; ++i4) {
                    int4 v = *reinterpret_cast<const int4*>(&As[kg][ty * 8 + i4 * 4]);
                    aa[i4*4+0] = v.x; aa[i4*4+1] = v.y;
                    aa[i4*4+2] = v.z; aa[i4*4+3] = v.w;
                }
                int4 vb = *reinterpret_cast<const int4*>(&Bs[kg][tx * 4]);
                bb[0] = vb.x; bb[1] = vb.y; bb[2] = vb.z; bb[3] = vb.w;
            };
            ldab(sb * 8, a0, b0);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                if (kk + 1 < 8) ldab(sb * 8 + kk + 1, a1, b1);
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        if (kk == 0) dot[i][j] = q8_sdot4_imm0(a0[i], b0[j]);
                        else dot[i][j] = sdot4_i8(a0[i], b0[j], dot[i][j]);
                    }
                if (kk + 1 < 8) {
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) a0[i] = a1[i];
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) b0[j] = b1[j];
                }
            }
            float sa[TM], sbv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) sa[i] = Asc[sb][ty * 8 + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) sbv[j] = Bsc[sb][tx * 4 + j];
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
        const int r = bm + ty * 8 + i;
        if (r >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = bn + tx * 4 + j;
            if (c < N) {
                const float v = acc[i][j] + (bias ? bias[c] : 0.0f);
                put_y<OD>(C, static_cast<size_t>(r) * N + c, v);
            }
        }
    }
}

template<int GM, int OD>
int launch_packed_gm(const int8_t* a, const float2* ds, const uint8_t* w, void* c,
                     const float* bias, int m, int n, int k, hipStream_t stream) {
    const size_t rowbytes = static_cast<size_t>(k / 32) * 34;
    const int slab = max(64, static_cast<int>((64ull << 20) / rowbytes / 64) * 64);
    const int nm = (m + 127) / 128;
    for (int n0 = 0; n0 < n; n0 += slab) {
        const int nt = (min(slab, n - n0) + 63) / 64;
        hipLaunchKernelGGL((q8_gemm_packed_v1<GM, OD>), dim3(nm * nt), dim3(256), 0, stream,
                           a, ds, w, c, bias, m, n, k, n0, nt);
        const auto e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }
    return 0;
}

template<int OD>
int launch_packed_cand(const int8_t* a, const float2* ds, const uint8_t* w, void* c,
                       const float* bias, int m, int n, int k, int cand, hipStream_t stream) {
    switch (cand) {
        case 0: return launch_packed_gm<1, OD>(a, ds, w, c, bias, m, n, k, stream);
        case 1: return launch_packed_gm<2, OD>(a, ds, w, c, bias, m, n, k, stream);
        case 2: return launch_packed_gm<4, OD>(a, ds, w, c, bias, m, n, k, stream);
        case 3: return launch_packed_gm<8, OD>(a, ds, w, c, bias, m, n, k, stream);
        default: return -4;
    }
}



// ---------------------------------------------------------------------------
// Experimental per-row activation quantization (opt-in):
//   activations: int8 [M,K] + one FP32 scale per row (absmax(row)/127)
//   weights: unchanged repacked Q8_0 v1 layout (per-32 block INT8 + fp16 scale)
//   out = AS[row] * sum_blocks dot_block(row,col) * sw_block(col) + bias
// The independent Q8_0 weight block scales remain: each K32 block still needs
// cvt(int32 dot) + FMA(weight_scale). This removes one FP32 multiply per block
// (the per-block activation scale product) vs the exact Q8_1 path, and adds one
// final multiply per output.
template<int DT> __global__ __launch_bounds__(256)
void quant_row_f32(const void* x, int8_t* q, float* scales, int M, int K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float amax = 0.0f;
    for (int k = tid; k < K; k += 256) {
        const float v = get_x<DT>(x, static_cast<size_t>(row) * K + k);
        amax = fmaxf(amax, fabsf(v));
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d));
    __shared__ float ws[8];
    if (lane == 0) ws[wid] = amax;
    __syncthreads();
    if (tid == 0) {
        float a = ws[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) a = fmaxf(a, ws[i]);
        scales[row] = a / 127.0f;
        ws[0] = a;
    }
    __syncthreads();
    const float a = ws[0];
    const float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
    for (int k = tid; k < K; k += 256) {
        const float v = get_x<DT>(x, static_cast<size_t>(row) * K + k);
        const int iv = static_cast<int>(nearbyintf(fminf(127.0f, fmaxf(-127.0f, v * inv))));
        q[static_cast<size_t>(row) * K + k] = static_cast<int8_t>(iv);
    }
}

template<int GM, int OD>
__global__ __launch_bounds__(256)
void q8_gemm_packed_row_v1(const int8_t* __restrict__ A, const float* __restrict__ AS,
                           const uint8_t* __restrict__ W, void* __restrict__ C,
                           const float* __restrict__ bias,
                           int M, int N, int K, int nbegin, int ntiles) {
    constexpr int BM = 128, BN = 64, TM = 8, TN = 4;
    constexpr int KK = 16, NPAD = 4;
    const int nsub = K >> 5;
    const int32_t* WD = reinterpret_cast<const int32_t*>(W);
    const uint16_t* WS = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * K);
    const int nm = (M + BM - 1) / BM;
    const int group = blockIdx.x / (GM * ntiles);
    const int mfirst = group * GM;
    const int gm = min(GM, nm - mfirst);
    const int in = blockIdx.x - group * GM * ntiles;
    const int bm = (mfirst + (in % gm)) * BM;
    const int bn = nbegin + (in / gm) * BN;
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int nblk0 = bn >> 5;

    __shared__ __align__(16) int32_t As[KK][BM + NPAD];
    __shared__ __align__(16) int32_t Bs[KK][BN + NPAD];
    __shared__ float Bsc[2][BN];

    const int8_t* ap0;
    const int8_t* ap1;
    int ar0, ar1, ak0, ak1;
    {
        int chunk0 = tid;
        int chunk1 = tid + 256;
        ar0 = chunk0 >> 2; ak0 = (chunk0 & 3) * 4;
        int gr0 = bm + ar0; if (gr0 >= M) gr0 = 0;
        ap0 = A + static_cast<size_t>(gr0) * K + ak0 * 4;
        ar1 = chunk1 >> 2; ak1 = (chunk1 & 3) * 4;
        int gr1 = bm + ar1; if (gr1 >= M) gr1 = 0;
        ap1 = A + static_cast<size_t>(gr1) * K + ak1 * 4;
    }
    const int b_nbl = tid >> 7;
    const int b_kbl = (tid >> 6) & 1;
    const int b_kk = (tid >> 3) & 7;
    const int b_rg = tid & 7;
    const int b_row = b_nbl * 32 + b_rg * 4;
    int b_nblk = nblk0 + b_nbl;
    if (bn + b_nbl * 32 >= N) b_nblk = 0;
    const int32_t* bp = WD + ((static_cast<size_t>(b_nblk) * nsub + b_kbl) * 8 + b_kk) * 32 + b_rg * 4;

    const bool has_b = tid < 128;
    const int sb_kbl = tid >> 6;
    const int sb_col = tid & 63;
    const uint16_t* sbp = WS;
    if (has_b) {
        int gc = bn + sb_col; if (gc >= N) gc = 0;
        sbp = WS + ((static_cast<size_t>(gc >> 5) * nsub + sb_kbl) * 32) + (gc & 31);
    }

    int4 pa0, pa1, pb;
    float s_b = 0.0f;
    auto load_stage = [&]() {
        pa0 = *reinterpret_cast<const int4*>(ap0);
        pa1 = *reinterpret_cast<const int4*>(ap1);
        pb = *reinterpret_cast<const int4*>(bp);
        if (has_b) s_b = q8_f16_to_f32(*sbp);
    };
    auto advance_ptrs = [&]() {
        ap0 += 64; ap1 += 64;
        bp += 512;
        if (has_b) sbp += 64;
    };
    auto store_stage = [&]() {
        As[ak0+0][ar0] = pa0.x; As[ak0+1][ar0] = pa0.y;
        As[ak0+2][ar0] = pa0.z; As[ak0+3][ar0] = pa0.w;
        As[ak1+0][ar1] = pa1.x; As[ak1+1][ar1] = pa1.y;
        As[ak1+2][ar1] = pa1.z; As[ak1+3][ar1] = pa1.w;
        *reinterpret_cast<int4*>(&Bs[b_kbl * 8 + b_kk][b_row]) = pb;
        if (has_b) Bsc[sb_kbl][sb_col] = s_b;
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
            int32_t a0[TM], b0[TN], a1[TM], b1[TN];
            auto ldab = [&](int kg, int32_t* aa, int32_t* bb) {
                #pragma unroll
                for (int i4 = 0; i4 < 2; ++i4) {
                    int4 v = *reinterpret_cast<const int4*>(&As[kg][ty * 8 + i4 * 4]);
                    aa[i4*4+0] = v.x; aa[i4*4+1] = v.y;
                    aa[i4*4+2] = v.z; aa[i4*4+3] = v.w;
                }
                int4 vb = *reinterpret_cast<const int4*>(&Bs[kg][tx * 4]);
                bb[0] = vb.x; bb[1] = vb.y; bb[2] = vb.z; bb[3] = vb.w;
            };
            ldab(sb * 8, a0, b0);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                if (kk + 1 < 8) ldab(sb * 8 + kk + 1, a1, b1);
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        if (kk == 0) dot[i][j] = q8_sdot4_imm0(a0[i], b0[j]);
                        else dot[i][j] = sdot4_i8(a0[i], b0[j], dot[i][j]);
                    }
                if (kk + 1 < 8) {
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) a0[i] = a1[i];
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) b0[j] = b1[j];
                }
            }
            float sbv[TN];
            #pragma unroll
            for (int j = 0; j < TN; ++j) sbv[j] = Bsc[sb][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(static_cast<float>(dot[i][j]), sbv[j], acc[i][j]);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = bm + ty * 8 + i;
        if (r >= M) continue;
        const float sa_row = AS[r];
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = bn + tx * 4 + j;
            if (c < N) {
                const float v = acc[i][j] * sa_row + (bias ? bias[c] : 0.0f);
                put_y<OD>(C, static_cast<size_t>(r) * N + c, v);
            }
        }
    }
}

template<int OD>
int launch_packed_row_cand(const int8_t* a, const float* as, const uint8_t* w, void* c,
                           const float* bias, int m, int n, int k, int cand, hipStream_t stream) {
    const size_t rowbytes = static_cast<size_t>(k / 32) * 34;
    const int slab = max(64, static_cast<int>((64ull << 20) / rowbytes / 64) * 64);
    const int nm = (m + 127) / 128;
    for (int n0 = 0; n0 < n; n0 += slab) {
        const int nt = (min(slab, n - n0) + 63) / 64;
        if (cand == 0) hipLaunchKernelGGL((q8_gemm_packed_row_v1<1, OD>), dim3(nm * nt), dim3(256), 0, stream, a, as, w, c, bias, m, n, k, n0, nt);
        else if (cand == 1) hipLaunchKernelGGL((q8_gemm_packed_row_v1<2, OD>), dim3(nm * nt), dim3(256), 0, stream, a, as, w, c, bias, m, n, k, n0, nt);
        else if (cand == 2) hipLaunchKernelGGL((q8_gemm_packed_row_v1<4, OD>), dim3(nm * nt), dim3(256), 0, stream, a, as, w, c, bias, m, n, k, n0, nt);
        else hipLaunchKernelGGL((q8_gemm_packed_row_v1<8, OD>), dim3(nm * nt), dim3(256), 0, stream, a, as, w, c, bias, m, n, k, n0, nt);
        const auto e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }
    return 0;
}


// ---------------------------------------------------------------------------
// Fused Ideogram FP32 norm/scale/residual kernels (opt-in).
// Fixed hidden width D=4608 (Ideogram 4.6), one 256-thread block per token row.
template<int D>
__global__ __launch_bounds__(256)
void rmsnorm_scale_f32_kernel(const float* __restrict__ x, const float* __restrict__ w,
                              const float* __restrict__ scale, float* __restrict__ out,
                              int rows, int scale_rows, int rows_per_scale, float eps) {
    constexpr int Q = D / 4;
    constexpr int T = 256;
    constexpr int MAXQ = (Q + T - 1) / T;
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float4 v[MAXQ];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAXQ; ++k) {
        const int q = tid + k * T;
        if (q < Q) {
            v[k] = *reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * D + q * 4);
            ss = fmaf(v[k].x, v[k].x, ss);
            ss = fmaf(v[k].y, v[k].y, ss);
            ss = fmaf(v[k].z, v[k].z, ss);
            ss = fmaf(v[k].w, v[k].w, ss);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    __shared__ float ws[8];
    if (lane == 0) ws[wid] = ss;
    __syncthreads();
    __shared__ float rstd;
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += ws[i];
        rstd = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float rs = rstd;
    const int srow = (scale_rows > 1) ? (row / rows_per_scale) : 0;
    const float* sc_row = scale + static_cast<size_t>(srow) * D;
    float* orow = out + static_cast<size_t>(row) * D;
    #pragma unroll
    for (int k = 0; k < MAXQ; ++k) {
        const int q = tid + k * T;
        if (q < Q) {
            const float4 wv = *reinterpret_cast<const float4*>(w + q * 4);
            const float4 sv = *reinterpret_cast<const float4*>(sc_row + q * 4);
            float4 o;
            o.x = __fmul_rn(__fmul_rn(__fmul_rn(v[k].x, rs), wv.x), sv.x);
            o.y = __fmul_rn(__fmul_rn(__fmul_rn(v[k].y, rs), wv.y), sv.y);
            o.z = __fmul_rn(__fmul_rn(__fmul_rn(v[k].z, rs), wv.z), sv.z);
            o.w = __fmul_rn(__fmul_rn(__fmul_rn(v[k].w, rs), wv.w), sv.w);
            *reinterpret_cast<float4*>(orow + q * 4) = o;
        }
    }
}

template<int D>
__global__ __launch_bounds__(256)
void residual_add_norm_scale_f32_kernel(
    const float* __restrict__ x, const float* __restrict__ y,
    const float* __restrict__ w, const float* __restrict__ gate,
    float* __restrict__ out, int rows, int scale_rows, int rows_per_scale, float eps) {
    constexpr int Q = D / 4;
    constexpr int T = 256;
    constexpr int MAXQ = (Q + T - 1) / T;
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float4 v[MAXQ];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAXQ; ++k) {
        const int q = tid + k * T;
        if (q < Q) {
            v[k] = *reinterpret_cast<const float4*>(y + static_cast<size_t>(row) * D + q * 4);
            ss = fmaf(v[k].x, v[k].x, ss);
            ss = fmaf(v[k].y, v[k].y, ss);
            ss = fmaf(v[k].z, v[k].z, ss);
            ss = fmaf(v[k].w, v[k].w, ss);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    __shared__ float ws[8];
    if (lane == 0) ws[wid] = ss;
    __syncthreads();
    __shared__ float rstd;
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += ws[i];
        rstd = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float rs = rstd;
    const int srow = (scale_rows > 1) ? (row / rows_per_scale) : 0;
    const float* g_row = gate + static_cast<size_t>(srow) * D;
    float* orow = out + static_cast<size_t>(row) * D;
    const float* xrow = x + static_cast<size_t>(row) * D;
    #pragma unroll
    for (int k = 0; k < MAXQ; ++k) {
        const int q = tid + k * T;
        if (q < Q) {
            const float4 wv = *reinterpret_cast<const float4*>(w + q * 4);
            const float4 gv = *reinterpret_cast<const float4*>(g_row + q * 4);
            const float4 xv = *reinterpret_cast<const float4*>(xrow + q * 4);
            float4 o;
            const float n0 = __fmul_rn(__fmul_rn(v[k].x, rs), wv.x);
            const float n1 = __fmul_rn(__fmul_rn(v[k].y, rs), wv.y);
            const float n2 = __fmul_rn(__fmul_rn(v[k].z, rs), wv.z);
            const float n3 = __fmul_rn(__fmul_rn(v[k].w, rs), wv.w);
            o.x = __fadd_rn(xv.x, __fmul_rn(gv.x, n0));
            o.y = __fadd_rn(xv.y, __fmul_rn(gv.y, n1));
            o.z = __fadd_rn(xv.z, __fmul_rn(gv.z, n2));
            o.w = __fadd_rn(xv.w, __fmul_rn(gv.w, n3));
            *reinterpret_cast<float4*>(orow + q * 4) = o;
        }
    }
}

// Fused SiLU(x1) * x3 elementwise kernel (FP32, contiguous).
__global__ __launch_bounds__(256)
void silu_mul_f32_kernel(const float* __restrict__ x1, const float* __restrict__ x3,
                         float* __restrict__ out, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (i + 3 < n) {
        const float4 a = *reinterpret_cast<const float4*>(x1 + i);
        const float4 b = *reinterpret_cast<const float4*>(x3 + i);
        float4 o;
        o.x = (a.x / (1.0f + expf(-a.x))) * b.x;
        o.y = (a.y / (1.0f + expf(-a.y))) * b.y;
        o.z = (a.z / (1.0f + expf(-a.z))) * b.z;
        o.w = (a.w / (1.0f + expf(-a.w))) * b.w;
        *reinterpret_cast<float4*>(out + i) = o;
    } else {
        for (size_t j = i; j < n && j < i + 4; ++j) {
            const float g = x1[j];
            out[j] = (g / (1.0f + expf(-g))) * x3[j];
        }
    }
}

} // namespace

extern "C" int rdna2_q8_1_quant_v03(const void* x,int8_t* q,void* ds,int m,int k,int dt,void* stream) {
    if(!x||!q||!ds||m<=0||k<=0||k%32||dt<0||dt>2)return -1;
    const size_t blocks=static_cast<size_t>(m)*(k/32);
    const dim3 grid((blocks+31)/32);
    auto st=static_cast<hipStream_t>(stream);
    if(dt==0)hipLaunchKernelGGL((quant32_vec<0>),grid,dim3(256),0,st,x,q,static_cast<float2*>(ds),blocks);
    else if(dt==1)hipLaunchKernelGGL((quant32_vec<1>),grid,dim3(256),0,st,x,q,static_cast<float2*>(ds),blocks);
    else hipLaunchKernelGGL((quant32_vec<2>),grid,dim3(256),0,st,x,q,static_cast<float2*>(ds),blocks);
    return static_cast<int>(hipGetLastError());
}
extern "C" int rdna2_gguf_gemm_v03(const int8_t* a,const void* ds,const uint8_t* w,void* c,
    const float* bias,int m,int n,int k,int qt,int od,void* stream) {
    if(!a||!ds||!w||!c||m<=0||n<=0||k<=0||k%32||od<0||od>2)return -1;
    if((qt==12||qt==13)&&k%256)return -2;
    auto st=static_cast<hipStream_t>(stream);
    auto d=static_cast<const float2*>(ds);
    switch(qt) {
        case 2:return launch_out<2>(a,d,w,c,bias,m,n,k,od,st);
        case 8:return launch_out<8>(a,d,w,c,bias,m,n,k,od,st);
        case 12:return launch_out<12>(a,d,w,c,bias,m,n,k,od,st);
        case 13:return launch_out<13>(a,d,w,c,bias,m,n,k,od,st);
        default:return -3;
    }
}

extern "C" int rdna2_q8_0_repack_v1(const uint8_t* raw, uint8_t* packed, int n, int k, void* stream) {
    if (!raw || !packed || n <= 0 || k <= 0 || n % 32 || k % 32) return -1;
    if ((reinterpret_cast<uintptr_t>(packed) & 15) != 0) return -4;
    const int nsub = k / 32;
    auto st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(q8_0_repack_v1, dim3((n / 32) * nsub), dim3(32), 0, st, raw, packed, n, nsub);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna2_gguf_gemm_packed_v1(const int8_t* a, const void* ds, const uint8_t* w,
    void* c, const float* bias, int m, int n, int k, int od, int cand, void* stream) {
    if (!a || !ds || !w || !c || m <= 0 || n <= 0 || k <= 0) return -1;
    if (k % 64 || n % 32 || od < 0 || od > 2 || cand < 0 || cand > 3) return -2;
    auto st = static_cast<hipStream_t>(stream);
    auto d = static_cast<const float2*>(ds);
    switch (od) {
        case 0: return launch_packed_cand<0>(a, d, w, c, bias, m, n, k, cand, st);
        case 1: return launch_packed_cand<1>(a, d, w, c, bias, m, n, k, cand, st);
        default: return launch_packed_cand<2>(a, d, w, c, bias, m, n, k, cand, st);
    }
}

extern "C" int rdna2_silu_mul_f32_v1(const float* x1, const float* x3, float* out,
                                     long long n, void* stream) {
    if (!x1 || !x3 || !out || n < 0) return -1;
    if (n == 0) return 0;
    auto st = static_cast<hipStream_t>(stream);
    const size_t quads = (static_cast<size_t>(n) + 3) / 4;
    hipLaunchKernelGGL(silu_mul_f32_kernel, dim3(static_cast<unsigned>((quads + 255) / 256)),
                       dim3(256), 0, st, x1, x3, out, static_cast<size_t>(n));
    return static_cast<int>(hipGetLastError());
}
extern "C" int rdna2_q8_0_row_quant_v1(const void* x, int8_t* q, float* scale,
    int m, int k, int dt, void* stream) {
    if (!x || !q || !scale || m <= 0 || k <= 0 || dt < 0 || dt > 2) return -1;
    auto st = static_cast<hipStream_t>(stream);
    if (dt == 0) hipLaunchKernelGGL((quant_row_f32<0>), dim3(m), dim3(256), 0, st, x, q, scale, m, k);
    else if (dt == 1) hipLaunchKernelGGL((quant_row_f32<1>), dim3(m), dim3(256), 0, st, x, q, scale, m, k);
    else hipLaunchKernelGGL((quant_row_f32<2>), dim3(m), dim3(256), 0, st, x, q, scale, m, k);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna2_gguf_gemm_packed_row_v1(const int8_t* a, const float* as,
    const uint8_t* w, void* c, const float* bias, int m, int n, int k, int od, int cand, void* stream) {
    if (!a || !as || !w || !c || m <= 0 || n <= 0 || k <= 0) return -1;
    if (k % 64 || n % 32 || od < 0 || od > 2 || cand < 0 || cand > 3) return -2;
    auto st = static_cast<hipStream_t>(stream);
    switch (od) {
        case 0: return launch_packed_row_cand<0>(a, as, w, c, bias, m, n, k, cand, st);
        case 1: return launch_packed_row_cand<1>(a, as, w, c, bias, m, n, k, cand, st);
        default: return launch_packed_row_cand<2>(a, as, w, c, bias, m, n, k, cand, st);
    }
}
extern "C" int rdna2_rmsnorm_scale_f32_v1(const float* x, const float* w, const float* scale,
    float* out, int rows, int d, int scale_rows, int rows_per_scale, float eps, void* stream) {
    if (!x || !w || !scale || !out || rows <= 0 || d != 4608 || scale_rows <= 0) return -1;
    auto st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL((rmsnorm_scale_f32_kernel<4608>), dim3(static_cast<unsigned>(rows)), dim3(256), 0, st,
        x, w, scale, out, rows, scale_rows, rows_per_scale, eps);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna2_residual_add_norm_scale_f32_v1(const float* x, const float* y,
    const float* w, const float* gate, float* out, int rows, int d,
    int scale_rows, int rows_per_scale, float eps, void* stream) {
    if (!x || !y || !w || !gate || !out || rows <= 0 || d != 4608 || scale_rows <= 0) return -1;
    auto st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL((residual_add_norm_scale_f32_kernel<4608>), dim3(static_cast<unsigned>(rows)), dim3(256), 0, st,
        x, y, w, gate, out, rows, scale_rows, rows_per_scale, eps);
    return static_cast<int>(hipGetLastError());
}
extern "C" int rdna2_silu_mul_quant_f32_v1(const float* x1, const float* x3,
    int8_t* q, void* ds, long long m, long long k, void* stream) {
    if (!x1 || !x3 || !q || !ds || m <= 0 || k <= 0 || (k & 31)) return -1;
    const size_t blocks = static_cast<size_t>(m) * (k / 32);
    auto st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(silu_mul_quant_f32_kernel, dim3(static_cast<unsigned>((blocks + 31) / 32)),
        dim3(256), 0, st, x1, x3, q, static_cast<float2*>(ds), blocks);
    return static_cast<int>(hipGetLastError());
}
