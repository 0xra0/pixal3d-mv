#include <hip/hip_runtime.h>
#include <stdio.h>
typedef float f2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ f2 pkfma(f2 a, f2 b, f2 c){
    f2 d;
    asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
}
__device__ __forceinline__ f2 pkmul(f2 a, f2 b){
    f2 d;
    asm("v_pk_mul_f32 %0, %1, %2" : "=v"(d) : "v"(a), "v"(b));
    return d;
}
__global__ __launch_bounds__(256) void bench_scalar(float* o, float a, float b, int iters){
    float x=threadIdx.x*1e-3f;
    float acc[8];
    #pragma unroll
    for(int i=0;i<8;i++) acc[i]=x+i;
    float g=a*b;
    #pragma unroll 1
    for(int it=0;it<iters;it++){
        #pragma unroll
        for(int i=0;i<8;i++) acc[i]=fmaf(acc[i],g,b);
    }
    float s=0;
    #pragma unroll
    for(int i=0;i<8;i++) s+=acc[i];
    if(s==12345.0f) o[0]=s;
}
__global__ __launch_bounds__(256) void bench_pk(float* o, float a, float b, int iters){
    float x=threadIdx.x*1e-3f;
    f2 acc[4];
    #pragma unroll
    for(int i=0;i<4;i++) acc[i]=(f2){x+i,x+i+0.5f};
    f2 g=(f2){a*b,a*b}; f2 bb=(f2){b,b};
    #pragma unroll 1
    for(int it=0;it<iters;it++){
        #pragma unroll
        for(int i=0;i<4;i++) acc[i]=pkfma(acc[i],g,bb);
    }
    float s=0;
    #pragma unroll
    for(int i=0;i<4;i++) s+=acc[i][0]+acc[i][1];
    if(s==12345.0f) o[0]=s;
}
__global__ void testpk(float* out, float* in) {
    int i=threadIdx.x;
    f2 a={in[2*i],in[2*i+1]}, b={2.0f,3.0f}, c={1.0f,1.0f};
    f2 d=pkfma(a,b,c);
    f2 e=pkmul(a,b);
    out[4*i+0]=d[0]; out[4*i+1]=d[1]; out[4*i+2]=e[0]; out[4*i+3]=e[1];
}
int main(){
    float* d; hipMalloc(&d,8192);
    hipEvent_t e0,e1;hipEventCreate(&e0);hipEventCreate(&e1);
    auto run=[&](const char* name, auto fn, double ops){
        fn(240); hipDeviceSynchronize();
        float tot=0; for(int r=0;r<3;r++){hipEventRecord(e0);fn(240);hipEventRecord(e1);hipEventSynchronize(e1);float ms;hipEventElapsedTime(&ms,e0,e1);tot+=ms;}
        float ms=tot/3; printf("%-20s %8.3f ms %7.2f TFLOPS\n",name,ms,ops/(ms*1e9));
    };
    int iters=20000;
    run("scalar fma 8x", [&](int b){bench_scalar<<<b,256>>>(d,1.000001f,1.000002f,iters);}, (double)240*256*iters*8*2);
    run("packed fma 4x", [&](int b){bench_pk<<<b,256>>>(d,1.000001f,1.000002f,iters);}, (double)240*256*iters*4*2*2);
    // correctness test
    float h_in[8], h_out[16];
    for(int i=0;i<8;i++) h_in[i]=i+1;
    hipMemcpy(d,h_in,sizeof(h_in),hipMemcpyHostToDevice);
    testpk<<<1,4>>>(d+1024,(float*)d);
    hipDeviceSynchronize();
    hipMemcpy(h_out,d+1024,sizeof(h_out),hipMemcpyDeviceToHost);
    printf("pkfma: %g %g (expect 3 7), %g %g (expect7 15)\n",h_out[0],h_out[1],h_out[2],h_out[3]);
    printf("pkmul: %g %g (expect2 3), %g %g (expect8 12)\n",h_out[4],h_out[5],h_out[6],h_out[7]);
    return 0;
}
