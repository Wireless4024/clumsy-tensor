// Optional kernels for tools/hip-idle-repro.cpp: the same grid-stride f32 binary ops
// with pointer arguments (ab_*_f32_params) and with the whole 112-byte packet passed
// by value like the clumsy code objects (ab_*_f32_struct), plus the spin kernel that
// --busy-co runs on a second stream. Build with
// hipcc --genco --offload-arch=gfx1036 -O2 tools/hip-idle-repro-kernels.hip -o target/hip-idle-repro/kernels.gfx1036.co
#include <hip/hip_runtime.h>
struct Packet { const float* lhs; const float* rhs; float* out; unsigned long long len; unsigned long long layout; unsigned axes[3][6]; };
static_assert(sizeof(Packet) == 112, "kernarg packet must be 112 bytes");
#define OP(name, op) \
extern "C" __global__ void ab_##name##_f32_params(const float* lhs, const float* rhs, float* out, unsigned long long len) { \
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < len; i += (unsigned long long)gridDim.x * blockDim.x) out[i] = lhs[i] op rhs[i]; } \
extern "C" __global__ void ab_##name##_f32_struct(Packet p) { \
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < p.len; i += (unsigned long long)gridDim.x * blockDim.x) p.out[i] = p.lhs[i] op p.rhs[i]; }
OP(add, +)
OP(sub, -)
OP(mul, *)
// Keeps the GPU busy on a second stream: one thread spins until `ticks` of the
// device's constant-rate wall clock (hipDeviceAttributeWallClockRate) have passed,
// then stores the trip count so the loop cannot be optimised away.
extern "C" __global__ void ab_spin(unsigned long long ticks, unsigned long long* sink) {
    const unsigned long long start = wall_clock64();
    unsigned long long acc = 0;
    while (wall_clock64() - start < ticks) ++acc;
    *sink = acc;
}
