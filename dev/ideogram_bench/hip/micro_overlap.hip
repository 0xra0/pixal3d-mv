#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdint.h>
__device__ __forceinline__ int32_t sd4(int32_t a,int32_t b,int32_t c){return __builtin_amdgcn_sdot4(a,b,c,false);}
// mode 0: 32 dots; mode 1: 32 dots + 12 fp (like 4 outputs*3); mode 2: 32 dots + 48 fp; mode 3: 96 dots + 12 fp (ratio 8:1)
template<int ITERS,int MODE>
__global__ __launch_bounds__(256) void bench(int32_t* o, float* of, int32_t a0,int32_t a1,int32_t b0,int32_t b1, float f0,float f1){
    int32_t acc[32];
    float facc[32];
    #pragma unroll
    for(int i=0;i<32;i++){acc[i]=threadIdx.x+i; facc[i]=threadIdx.x*1e-3f+i;}
    #pragma unroll 1
    for(int it=0;it<ITERS;it++){
        if constexpr(MODE!=3){
            #pragma unroll
            for(int i=0;i<32;i++){
                int aa=(i&7)<4?a0:a1, bb=(i&3)<2?b0:b1;
                acc[i]=sd4(aa,bb,acc[i]);
            }
        } else {
            #pragma unroll
            for(int r=0;r<3;r++)
            #pragma unroll
            for(int i=0;i<32;i++){
                int aa=(i&7)<4?a0:a1, bb=(i&3)<2?b0:b1;
                acc[i]=sd4(aa,bb,acc[i]);
            }
        }
        if constexpr(MODE==1){
            #pragma unroll
            for(int i=0;i<4;i++){
                float sc=f0*f1+i;
                facc[i]=fmaf((float)acc[i],sc,facc[i]);
            }
        } else if constexpr(MODE==2){
            #pragma unroll
            for(int i=0;i<16;i++){
                float sc=f0*f1+i;
                facc[i]=fmaf((float)acc[i],sc,facc[i]);
            }
        } else if constexpr(MODE==3){
            #pragma unroll
            for(int i=0;i<4;i++){
                float sc=f0*f1+i;
                facc[i]=fmaf((float)acc[i],sc,facc[i]);
            }
        }
    }
    int s=0; float fs=0;
    #pragma unroll
    for(int i=0;i<32;i++){s^=acc[i]; fs+=facc[i];}
    o[threadIdx.x]=s; of[threadIdx.x]=fs;
}
int main(){
    int32_t* d; float* df; hipMalloc(&d,4096); hipMalloc(&df,4096);
    hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
    const int ITERS=3000; const int blocks=240;
    auto run=[&](const char* name, auto fn, double dots, double fps){
        fn(); hipDeviceSynchronize();
        float tot=0; int reps=3;
        for(int r=0;r<reps;r++){hipEventRecord(e0);fn();hipEventRecord(e1);hipEventSynchronize(e1);float ms;hipEventElapsedTime(&ms,e0,e1);tot+=ms;}
        float ms=tot/reps;
        printf("%-24s %8.3f ms  dots %6.2f TOPS  cycles/iter(approx@1.63GHz/32warps?) %s\n",name,ms,dots*8/(ms*1e9),"");
    };
    double B=blocks*256.0, I=ITERS;
    run("dots-only 32", [&]{bench<ITERS,0><<<blocks,256>>>(d,df,0x01010101,0x02020202,0x03030303,0x04040404,1.0001f,0.9999f);}, B*I*32, B*I*0);
    run("dots+12fp", [&]{bench<ITERS,1><<<blocks,256>>>(d,df,0x01010101,0x02020202,0x03030303,0x04040404,1.0001f,0.9999f);}, B*I*32, B*I*12);
    run("dots+48fp", [&]{bench<ITERS,2><<<blocks,256>>>(d,df,0x01010101,0x02020202,0x03030303,0x04040404,1.0001f,0.9999f);}, B*I*32, B*I*48);
    run("3xdots(96)+12fp", [&]{bench<ITERS,3><<<blocks,256>>>(d,df,0x01010101,0x02020202,0x03030303,0x04040404,1.0001f,0.9999f);}, B*I*96, B*I*12);
    return 0;
}
