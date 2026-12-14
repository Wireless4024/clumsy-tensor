// External-artifact smoke fixture, compiled separately from the host harness.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
extern "C" __global__ void bench_axpby(const float* a,const float* b,float* out,unsigned n) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) out[i]=2.f*a[i]+b[i];
}
