#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdint.h>
typedef __fp16 f16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float fd2(uint32_t a,uint32_t b,float c){
    f16x2 va=__builtin_bit_cast(f16x2,a), vb=__builtin_bit_cast(f16x2,b);
    return __builtin_amdgcn_fdot2(va,vb,c,false);
}
template<int ITERS>
__global__ __launch_bounds__(256) void bench(float* o,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1,uint32_t b2,uint32_t b3){
    float acc[64];
    #pragma unroll
    for(int i=0;i<64;i++) acc[i]=threadIdx.x+i;
    #pragma unroll 1
    for(int it=0;it<ITERS;it++){
        #pragma unroll
        for(int i=0;i<16;i++){
            acc[i*4+0]=fd2(a0,b0,acc[i*4+0]);
            acc[i*4+1]=fd2(a1,b1,acc[i*4+1]);
            acc[i*4+2]=fd2(a2,b2,acc[i*4+2]);
            acc[i*4+3]=fd2(a3,b3,acc[i*4+3]);
        }
    }
    float s=0;
    #pragma unroll
    for(int i=0;i<64;i++) s+=acc[i];
    o[threadIdx.x]=s;
}
int main(){
    float* d; hipMalloc(&d,4096);
    hipEvent_t e0,e1; hipEventCreate(&e0);hipEventCreate(&e1);
    const int ITERS=5000; const int blocks=240;
    auto run=[&](const char* name, auto fn, double ops){
        fn(); hipDeviceSynchronize();
        float tot=0;int reps=3;
        for(int r=0;r<reps;r++){hipEventRecord(e0);fn();hipEventRecord(e1);hipEventSynchronize(e1);float ms;hipEventElapsedTime(&ms,e0,e1);tot+=ms;}
        float ms=tot/reps; printf("%-18s %8.3f ms %7.2f TF/s\n",name,ms,ops/(ms*1e9));
    };
    double B=blocks*256.0,I=ITERS;
    run("fdot2 pure64", [&]{bench<ITERS><<<blocks,256>>>(d,0x3c003c00,0x3c003c00,0x3c003c00,0x3c003c00,0x3c003c00,0x3c003c00,0x3c003c00,0x3c003c00);}, B*I*64*4);
    return 0;
}
