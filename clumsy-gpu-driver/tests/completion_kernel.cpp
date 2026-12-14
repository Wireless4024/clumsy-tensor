// Explicit native completion fixture, compiled only by documented qualification
// commands. Bounded integer work needs no clock calibration or host callback.
// CUDA fixtures need nvcc -x cu -cubin for this .cpp source;
// raw PTX passed to Module::load needs a trailing NUL.
#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
extern "C" __global__ void completion_work(unsigned* output, unsigned iterations, unsigned seed) {
    unsigned value=seed;
    for (unsigned i=0;i<iterations;++i) {
        value^=value<<13;value^=value>>17;value^=value<<5;
    }
    output[0]=value;
}
