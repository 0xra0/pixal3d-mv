#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdint.h>
__device__ __forceinline__ int32_t sdot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}
template<int ITERS>
__global__ __launch_bounds__(256) void sdot_pure(int32_t* out, int32_t a0,int32_t a1,int32_t b0,int32_t b1) {
    int32_t acc[64];
    #pragma unroll
    for(int i=0;i<64;i++) acc[i]=threadIdx.x+i;
    // use 2 A x 2 B operands cycling across 4 groups; keep operands invariant via asm barrier
    #pragma unroll 1
    for(int it=0; it<ITERS; ++it) {
        #pragma unroll
        for(int i=0;i<16;i++) {
            acc[i*4+0]=sdot4(a0,b0,acc[i*4+0]);
            acc[i*4+1]=sdot4(a0,b1,acc[i*4+1]);
            acc[i*4+2]=sdot4(a1,b0,acc[i*4+2]);
            acc[i*4+3]=sdot4(a1,b1,acc[i*4+3]);
        }
    }
    int32_t s=0;
    #pragma unroll
    for(int i=0;i<64;i++) s^=acc[i];
    if(s==123456789) out[threadIdx.x]=s;
}
int main(){
    int32_t* d; hipMalloc(&d,4096);
    hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
    const int threads=256;
    for (int blocks : {30,60,120,240,480,960}) {
        auto fn=[&]{ sdot_pure<20000><<<blocks,threads>>>(d,0x01010101,0x02020202,0x03030303,0x04040404); };
        fn(); hipDeviceSynchronize();
        int reps=3; float tot=0;
        for(int r=0;r<reps;r++){hipEventRecord(e0);fn();hipEventRecord(e1);hipEventSynchronize(e1);float ms;hipEventElapsedTime(&ms,e0,e1);tot+=ms;}
        double ms=tot/reps;
        double ops=(double)blocks*threads*20000.0*64*8;
        printf("blocks=%4d  %8.3f ms  %7.2f TOPS\n",blocks,ms,ops/(ms*1e9));
    }
    return 0;
}
