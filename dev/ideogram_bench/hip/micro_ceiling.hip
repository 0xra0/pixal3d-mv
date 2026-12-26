#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdint.h>
__device__ __forceinline__ int32_t sdot4c(int32_t a,int32_t b,int32_t c){return __builtin_amdgcn_sdot4(a,b,c,false);}
__device__ __forceinline__ int32_t sdot4i0(int32_t a,int32_t b){int32_t d; asm("v_dot4_i32_i8 %0, %1, %2, 0":"=v"(d):"v"(a),"v"(b)); return d;}
// Clean pure dot4c: 32 accumulators, 4 fixed operand regs
template<int ITERS>
__global__ __launch_bounds__(256) void pure_c(int32_t* o,int a0,int a1,int b0,int b1){
    int32_t acc[32];
    #pragma unroll
    for(int i=0;i<32;i++) acc[i]=threadIdx.x+i;
    #pragma unroll 1
    for(int it=0;it<ITERS;it++){
        #pragma unroll
        for(int i=0;i<32;i++){
            int aa = (i&7)<4?a0:a1;
            int bb = (i&3)<2?b0:b1;
            acc[i]=sdot4c(aa,bb,acc[i]);
        }
    }
    int s=0;
    #pragma unroll
    for(int i=0;i<32;i++) s^=acc[i];
    if(s==123456789)o[0]=s;
}
template<int ITERS>
__global__ __launch_bounds__(256) void pure_i0(int32_t* o,int a0,int a1,int b0,int b1){
    int32_t acc[32];
    #pragma unroll
    for(int i=0;i<32;i++) acc[i]=0;
    #pragma unroll 1
    for(int it=0;it<ITERS;it++){
        #pragma unroll
        for(int i=0;i<32;i++){
            int aa = (i&7)<4?a0:a1;
            int bb = (i&3)<2?b0:b1;
            acc[i]=sdot4i0(aa,bb);
        }
    }
    int s=0;
    #pragma unroll
    for(int i=0;i<32;i++) s^=acc[i];
    if(s==123456789)o[0]=s;
}
// Simulate per-block work: ITERS blocks of (zero 32 regs? + 8 kk x 32 dots + 32x(cvt+mul+fma))
template<int ITERS,int DOFP,int DOZERO,int DOFEED>
__global__ __launch_bounds__(256) void sim(int32_t* o,float* of,int a0,int a1,int b0,int b1,float sa,float sb){
    float facc[32];
    #pragma unroll
    for(int i=0;i<32;i++) facc[i]=threadIdx.x*1e-3f+i;
    #pragma unroll 1
    for(int it=0;it<ITERS;it++){
        int32_t acc[32];
        #pragma unroll
        for(int i=0;i<32;i++) acc[i]=0;
        #pragma unroll 1
        for(int kk=0;kk<8;kk++){
            #pragma unroll
            for(int i=0;i<32;i++){
                int aa = (i&7)<4?a0+kk:a1+kk; // avoid CSE across kk? adds maybe
                int bb = (i&3)<2?b0+kk:b1+kk;
                acc[i]=sdot4c(aa,bb,acc[i]);
            }
        }
        if constexpr(DOFP){
            #pragma unroll
            for(int i=0;i<32;i++) facc[i]=fmaf((float)acc[i],sa*sb,facc[i]);
        } else {
            #pragma unroll
            for(int i=0;i<32;i++) facc[i]+=(float)acc[i];
        }
    }
    float s=0;
    #pragma unroll
    for(int i=0;i<32;i++) s+=facc[i];
    if(s==12345.0f)of[0]=s;
}
int main(){
    int32_t* d; float* df; hipMalloc(&d,4096); hipMalloc(&df,4096);
    hipEvent_t e0,e1;hipEventCreate(&e0);hipEventCreate(&e1);
    auto run=[&](const char* name,auto fn,double dots){
        fn(240); hipDeviceSynchronize();
        float tot=0;int reps=3;
        for(int r=0;r<reps;r++){hipEventRecord(e0);fn(240);hipEventRecord(e1);hipEventSynchronize(e1);float ms;hipEventElapsedTime(&ms,e0,e1);tot+=ms;}
        float ms=tot/reps;
        printf("%-26s %8.3f ms %7.2f TOPS\n",name,ms,dots*8/(ms*1e9));
    };
    const int I=4000;
    run("pure dot4c 32", [&](int b){pure_c<I><<<b,256>>>(d,0x01010101,0x02020202,0x03030303,0x04040404);}, (double)240*256*I*32);
    run("pure dot4i0 32", [&](int b){pure_i0<I><<<b,256>>>(d,0x01010101,0x02020202,0x03030303,0x04040404);}, (double)240*256*I*32);
    const int B=200;
    // sim ITERS=B blocks: each block 256 dots + epilogue
    double dots=(double)240*256*B*256;
    run("sim dots only", [&](int b){sim<B,0,0,0><<<b,256>>>(d,df,0x01010101,0x02020202,0x03030303,0x04040404,1.001f,1.002f);}, dots);
    run("sim dots+fp3", [&](int b){sim<B,1,0,0><<<b,256>>>(d,df,0x01010101,0x02020202,0x03030303,0x04040404,1.001f,1.002f);}, dots);
    return 0;
}
