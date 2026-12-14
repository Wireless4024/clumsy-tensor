// Explicit test fixture. Volatile input is read after bounded integer work so
// a missing compute-to-upload dependency changes the exact checked result.
#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
extern "C" __global__ void handoff_read(const volatile unsigned* input, unsigned* output, unsigned iterations, unsigned seed) {
    unsigned value=seed;
    for (unsigned i=0;i<iterations;++i) {
        value^=value<<13;value^=value>>17;value^=value<<5;
    }
    output[0]=input[0]^value;
}
