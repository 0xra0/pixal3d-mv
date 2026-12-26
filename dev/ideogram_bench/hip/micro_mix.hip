#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdint.h>
__device__ __forceinline__ int32_t sdot4c(int32_t a,int32_t b,int32_t c){return __builtin_amdgcn_sdot4(a,b,c,false);}
__device__ __forceinline__ int32_t sdot4_3(int32_t a,int32_t b,int32_t c){int32_t d; asm("v_dot4_i32_i8 %0, %1, %2, %3":"=v"(d):"v"(a),"v"(b),"v"(c)); return d;}
template<int ITERS>
__global__ __launch_bounds__(256) void bench_dot3(int32_t* o,int a0,int b0){
    int32_t acc[64];
    #pragma unroll
    for(int i=0;i<64;i++) acc[i]=threadIdx.x+i;
    int32_t z=0;
    #pragma unroll 1
    for(int it=0;it<ITERS;it++){
        #pragma unroll
        for(int i=0;i<64;i++) acc[i]=sdot4_3(a0+(i&3),b0+(i>>2),z);
    }
    int s=0;
    #pragma unroll
    for(int i=0;i<64;i++) s^=acc[i];
    if(s==123456789)o[0]=s;
}
template<int ITERS,int MODE>
__global__ __launch_bounds__(256) void bench_mix(int32_t* o,int a0,int b0,float f0){
    int32_t acc[32];
    float facc[32];
    #pragma unroll
    for(int i=0;i<32;i++){acc[i]=threadIdx.x+i; facc[i]=threadIdx.x*1e-3f+i;}
    float g0=f0, g1=f0*1.0001f;
    #pragma unroll 1
    for(int it=0;it<ITERS;it++){
        #pragma unroll
        for(int i=0;i<32;i++) acc[i]=sdot4c(a0+(i&3),b0+(i>>2),acc[i]);
        if constexpr(MODE>=1){
            #pragma unroll
            for(int i=0;i<4;i++) {
                float sc = g0 * g1 + i;
                facc[i] = fmaf((float)acc[i], sc, facc[i]);
            }
        }
        if constexpr(MODE>=2){
            #pragma unroll
            for(int i=0;i<32;i++) facc[i]=fmaf(facc[i],g0,f0);
        }
    }
    int s=0; float fs=0;
    #pragma unroll
    for(int i=0;i<32;i++){s^=acc[i]; fs+=facc[i];}
    if(s==123456789 || fs==12345.0f) o[0]=s;
}
int main(){
    int32_t* d; hipMalloc(&d,4096);
    hipEvent_t e0,e1; hipEventCreate(&e0);hipEventCreate(&e1);
    auto run=[&](const char* name,auto fn,double ops,int blocks=240){
        fn(blocks); hipDeviceSynchronize();
        float tot=0; int reps=3;
        for(int r=0;r<reps;r++){hipEventRecord(e0);fn(blocks);hipEventRecord(e1);hipEventSynchronize(e1);float ms;hipEventElapsedTime(&ms,e0,e1);tot+=ms;}
        float ms=tot/reps;
        printf("%-30s %8.3f ms %8.2f TOPS\n",name,ms,ops/(ms*1e9));
    };
    const int ITERS=2000;
    run("dot4c 32", [&](int blocks){ bench_mix<ITERS,0><<<blocks,256>>>(d,0x01010101,0x03030303,1.0f); }, (double)240*256*ITERS*32*8);
    run("dot3 64", [&](int blocks){ bench_dot3<ITERS><<<blocks,256>>>(d,0x01010101,0x03030303); }, (double)240*256*ITERS*64*8);
    run("mix dots+12fp/32", [&](int blocks){ bench_mix<ITERS,1><<<blocks,256>>>(d,0x01010101,0x03030303,1.0f); }, (double)240*256*ITERS*32*8);
    run("mix dots+64fp/32", [&](int blocks){ bench_mix<ITERS,2><<<blocks,256>>>(d,0x01010101,0x03030303,1.0f); }, (double)240*256*ITERS*32*8);
    return 0;
}
