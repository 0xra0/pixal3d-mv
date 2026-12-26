#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdint.h>
__device__ __forceinline__ int32_t sdot4c(int32_t a,int32_t b,int32_t c){return __builtin_amdgcn_sdot4(a,b,c,false);}
__device__ __forceinline__ int32_t sdot4i0(int32_t a,int32_t b){int32_t d; asm volatile("v_dot4_i32_i8 %0, %1, %2, 0":"=v"(d):"v"(a),"v"(b)); return d;}
template<int ITERS,int MODE>
__global__ __launch_bounds__(256) void bench(int32_t* o,int a0,int a1,int b0,int b1){
    int32_t acc[32];
    #pragma unroll
    for(int i=0;i<32;i++) acc[i]=0;
    #pragma unroll 1
    for(int it=0;it<ITERS;it++){
        #pragma unroll
        for(int i=0;i<32;i++){
            int aa=(i&7)<4?a0:a1, bb=(i&3)<2?b0:b1;
            if constexpr(MODE==0) acc[i]=sdot4c(aa,bb,acc[i]);
            else if constexpr(MODE==1) acc[i]=sdot4i0(aa,bb);
            else acc[i]=sdot4c(aa,bb,acc[i]);
        }
    }
    int s=0;
    #pragma unroll
    for(int i=0;i<32;i++) s^=acc[i];
    o[threadIdx.x]=s;
}
int main(){
    int32_t* d; hipMalloc(&d,4096);
    hipEvent_t e0,e1;hipEventCreate(&e0);hipEventCreate(&e1);
    const int ITERS=2000;
    auto run=[&](const char* name,auto fn){
        fn(240); hipDeviceSynchronize();
        float tot=0;int reps=3;
        for(int r=0;r<reps;r++){hipEventRecord(e0);fn(240);hipEventRecord(e1);hipEventSynchronize(e1);float ms;hipEventElapsedTime(&ms,e0,e1);tot+=ms;}
        float ms=tot/reps;
        double dots=(double)240*256*ITERS*32;
        printf("%-18s %8.3f ms %7.2f TOPS\n",name,ms,dots*8/(ms*1e9));
    };
    run("dot4c", [&](int b){bench<ITERS,0><<<b,256>>>(d,0x01010101,0x02020202,0x03030303,0x04040404);});
    run("dot4i0", [&](int b){bench<ITERS,1><<<b,256>>>(d,0x01010101,0x02020202,0x03030303,0x04040404);});
    int h[8]; hipMemcpy(h,d,32,hipMemcpyDeviceToHost); printf("out0=%d\n",h[0]);
    return 0;
}
