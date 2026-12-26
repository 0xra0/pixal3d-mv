#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdint.h>

__device__ __forceinline__ int32_t sdot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

// Register-only throughput: each thread has NACC independent accumulators,
// each iteration executes NACC sdot4. Vary total blocks to saturate.
template<int NACC, int ITERS>
__global__ __launch_bounds__(256) void sdot_bench(int32_t* out, int32_t seed) {
    int32_t a[NACC/16 + 1];
    for (int i=0;i<NACC/16+1;i++) a[i] = seed + i*0x01010101;
    int32_t b0 = seed ^ 0x03030303;
    int32_t acc[NACC];
    #pragma unroll
    for (int i=0;i<NACC;i++) acc[i]=threadIdx.x+i;
    #pragma unroll 1
    for (int it=0; it<ITERS; ++it) {
        #pragma unroll
        for (int i=0;i<NACC;++i) {
            // vary operands slightly with cheap xor to avoid constant folding
            acc[i] = sdot4(a[i&3], b0 + (i>>2), acc[i]);
        }
    }
    int32_t s=0;
    #pragma unroll
    for (int i=0;i<NACC;i++) s ^= acc[i];
    if (s == 123456789) out[threadIdx.x] = s;
}

// Peak FP32 FMA reference for clock estimation
template<int ITERS>
__global__ __launch_bounds__(256) void fma_bench(float* out, float seed) {
    float a0=seed, a1=seed+1, a2=seed+2, a3=seed+3, a4=seed+4, a5=seed+5, a6=seed+6, a7=seed+7;
    float b=1.000001f;
    #pragma unroll 1
    for (int it=0; it<ITERS; ++it) {
        #pragma unroll
        for (int j=0;j<8;j++) {
            a0=fmaf(a0,b,1e-6f); a1=fmaf(a1,b,1e-6f); a2=fmaf(a2,b,1e-6f); a3=fmaf(a3,b,1e-6f);
            a4=fmaf(a4,b,1e-6f); a5=fmaf(a5,b,1e-6f); a6=fmaf(a6,b,1e-6f); a7=fmaf(a7,b,1e-6f);
        }
    }
    float s=a0+a1+a2+a3+a4+a5+a6+a7;
    if (s == 12345.0f) out[threadIdx.x]=s;
}

int main() {
    int32_t *d_out; hipMalloc(&d_out, 4096);
    hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
    const int blocks=60*8; // plenty
    const int threads=256;
    auto run = [&](const char* name, auto fn, double ops_per_thread, int iters){
        // warmup
        fn(); hipDeviceSynchronize();
        int reps=5; float total=0;
        for (int r=0;r<reps;r++) {
            hipEventRecord(e0); fn(); hipEventRecord(e1);
            hipEventSynchronize(e1);
            float ms; hipEventElapsedTime(&ms,e0,e1); total+=ms;
        }
        double ms=total/reps;
        double wave_ops=(double)blocks*threads*ops_per_thread;
        printf("%-28s %8.3f ms  %8.2f TOPS  (blocks=%d)\n", name, ms, wave_ops/(ms*1e9), blocks);
    };
    // ops per thread = ITERS*NACC*4 MAC *2 ops
    run("sdot4 NACC=4 iters=4000", [&]{ sdot_bench<4,4000><<<blocks,threads>>>(d_out,1); }, 4000.0*4*8, 0);
    run("sdot4 NACC=16 iters=2000", [&]{ sdot_bench<16,2000><<<blocks,threads>>>(d_out,1); }, 2000.0*16*8, 0);
    run("sdot4 NACC=64 iters=500", [&]{ sdot_bench<64,500><<<blocks,threads>>>(d_out,1); }, 500.0*64*8, 0);
    run("reg fma 8x8 iters=20000", [&]{ fma_bench<20000><<<blocks,threads>>>((float*)d_out,1.0f); }, 20000.0*64*2, 0);
    return 0;
}
