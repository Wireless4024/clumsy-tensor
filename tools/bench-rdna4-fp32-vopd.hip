// Reproducible FP32 ALU/VOPD throughput probe for AMD gfx1201 wave32.
// Not a GEMM benchmark: all timed FMAs operate on register-resident values.
// Usage: bench-rdna4-fp32-vopd [blocks=512] [threads=256] [fmas_per_chain=32768] [trials=5]
// Build: hipcc --offload-arch=gfx1201 -O3 -std=c++17 -ffp-contract=fast \
//            tools/bench-rdna4-fp32-vopd.hip -o target/bench-rdna4-fp32-vopd
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define HIP_OK(x) do { auto e=(x);if(e!=hipSuccess){std::fprintf(stderr,"HIP error: %s\n",hipGetErrorString(e));std::exit(2);} }while(0)

enum : int { DifferentVGPR=0, SharedVGPR=1, Literal=2, WaveSGPR=3 };
static const char* const names[]={"different-vgprs","shared-vgpr","literal-operand","wave-sgpr"};

// Inactive lanes must never source the first lane in the real GEMM version.
// Here all threads participate in a complete wave32.
template<int CHAINS,int KIND>
__global__ void alu_probe(float* __restrict__ out,const float* __restrict__ seeds,int n){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    const float p=seeds[id&4095],q=seeds[(id+37)&4095];
    const float waveq=__int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(q)));
    float acc[CHAINS],x[CHAINS],y[CHAINS];
#pragma unroll
    for(int j=0;j<CHAINS;j++){
        acc[j]=p+float(j+1)*.005f;
        if constexpr(KIND==DifferentVGPR) {x[j]=p+float(j+1)*.00001f;y[j]=q-float(j+1)*.00001f;}
        if constexpr(KIND==SharedVGPR)   {x[j]=p;y[j]=.03125f;}
        if constexpr(KIND==Literal)      {x[j]=p+float(j+1)*.00001f;y[j]=.03125f;}
        if constexpr(KIND==WaveSGPR)     {x[j]=p+float(j+1)*.00001f;y[j]=waveq;}
    }
    for(int k=0;k<n;k++){
#pragma unroll
        for(int j=0;j<CHAINS;j++) acc[j]=fmaf(x[j],y[j],acc[j]);
    }
    float sum=0.f;
#pragma unroll
    for(int j=0;j<CHAINS;j++)sum+=acc[j];
    out[id]=sum;
}

template<int CHAINS,int KIND>
static float cpu_oracle(int n,float p,float q){
    float acc[CHAINS],x[CHAINS],y[CHAINS];
    const float waveq=q; // lane zero of the first wave
    for(int j=0;j<CHAINS;j++){
        acc[j]=p+float(j+1)*.005f;
        if constexpr(KIND==DifferentVGPR) {x[j]=p+float(j+1)*.00001f;y[j]=q-float(j+1)*.00001f;}
        if constexpr(KIND==SharedVGPR)   {x[j]=p;y[j]=.03125f;}
        if constexpr(KIND==Literal)      {x[j]=p+float(j+1)*.00001f;y[j]=.03125f;}
        if constexpr(KIND==WaveSGPR)     {x[j]=p+float(j+1)*.00001f;y[j]=waveq;}
    }
    for(int k=0;k<n;k++)for(int j=0;j<CHAINS;j++)acc[j]=std::fma(x[j],y[j],acc[j]);
    float sum=0.f;for(int j=0;j<CHAINS;j++)sum+=acc[j];
    return sum;
}

template<int CHAINS,int KIND>
static void benchmark(int blocks,int threads,int n,int trials,float* out,float* seeds,const std::vector<float>& input){
    hipEvent_t start,end;HIP_OK(hipEventCreate(&start));HIP_OK(hipEventCreate(&end));
    std::vector<float> samples;
    for(int i=-2;i<trials;i++){
        HIP_OK(hipEventRecord(start));
        hipLaunchKernelGGL((alu_probe<CHAINS,KIND>),dim3(blocks),dim3(threads),0,0,out,seeds,n);
        HIP_OK(hipGetLastError());HIP_OK(hipEventRecord(end));HIP_OK(hipEventSynchronize(end));
        float ms;HIP_OK(hipEventElapsedTime(&ms,start,end));if(i>=0)samples.push_back(ms);
    }
    std::sort(samples.begin(),samples.end());
    const double ms=samples[samples.size()/2];
    const double flops=2.0*CHAINS*n*blocks*threads;
    float measured;HIP_OK(hipMemcpy(&measured,out,sizeof(measured),hipMemcpyDeviceToHost));
    const float expected=cpu_oracle<CHAINS,KIND>(n,input[0],input[37]);
    const float tolerance=1e-4f+std::abs(expected)*2.e-6f;
    if(!std::isfinite(measured)||std::abs(expected-measured)>tolerance){
        std::fprintf(stderr,"oracle mismatch mode=%s chains=%d expected=%.9g actual=%.9g\n",
            names[KIND],CHAINS,expected,measured);std::exit(3);
    }
    std::printf("%-17s chains=%2d block=%d grid=%d time_ms=%9.5f TFLOPS=%8.3f oracle=%s\n",
        names[KIND],CHAINS,threads,blocks,ms,flops/(ms*1e9),"PASS");
    HIP_OK(hipEventDestroy(start));HIP_OK(hipEventDestroy(end));
}
int main(int argc,char**argv){
    if(argc>5) return 2;
    const int blocks=argc>1?std::atoi(argv[1]):512;
    const int threads=argc>2?std::atoi(argv[2]):256;
    const int n=argc>3?std::atoi(argv[3]):32768;
    const int trials=argc>4?std::atoi(argv[4]):5;
    if(blocks<1||threads<32||threads>1024||threads%32||n<1||trials<3)return 2;
    HIP_OK(hipSetDevice(0));hipDeviceProp_t prop{};HIP_OK(hipGetDeviceProperties(&prop,0));
    if(prop.warpSize!=32 || prop.gcnArchName[0]!='g'){
        std::fprintf(stderr,"This benchmark requires AMD wave32, got %s with warp=%d\n",prop.name,prop.warpSize);return 2;
    }
    std::printf("GPU=%s arch=%s reported_processor_count=%d wave=%d reported_clock_MHz=%d\n",
        prop.name,prop.gcnArchName,prop.multiProcessorCount,prop.warpSize,prop.clockRate/1000);
    float *out,*seeds;HIP_OK(hipMalloc(&out,blocks*threads*4));HIP_OK(hipMalloc(&seeds,4096*4));
    std::vector<float> input(4096);
    for(int i=0;i<4096;i++)input[i]=.002f+float((i*17+37)%511)*.00001f;
    HIP_OK(hipMemcpy(seeds,input.data(),4096*4,hipMemcpyHostToDevice));
#define B(C,M) benchmark<C,M>(blocks,threads,n,trials,out,seeds,input)
    B(16,DifferentVGPR);B(16,SharedVGPR);B(16,Literal);B(16,WaveSGPR);
    B(24,DifferentVGPR);B(24,SharedVGPR);B(24,Literal);B(24,WaveSGPR);
    B(32,DifferentVGPR);B(32,SharedVGPR);B(32,Literal);B(32,WaveSGPR);
#undef B
    HIP_OK(hipFree(out));HIP_OK(hipFree(seeds));return 0;
}
