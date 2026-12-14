// CUDA driver runner for tools/atomics-kernels.rs; expectations live in check-atomics.h.
// https://docs.nvidia.com/cuda/cuda-driver-api/
#include <cuda.h>
#include <iostream>
#include "check-atomics.h"

static void check(CUresult r) {
    if (r != CUDA_SUCCESS) { const char* s = nullptr; cuGetErrorString(r, &s); throw std::runtime_error(s ? s : "CUDA failure"); }
}
static CUmodule module_handle;

namespace atomics_check {
bool launch(const Launch& l) {
    CUfunction kernel;
    if (cuModuleGetFunction(&kernel, module_handle, l.name.c_str()) != CUDA_SUCCESS) return false;
    std::vector<CUdeviceptr> device(l.buffers.size());
    std::vector<void*> args;
    for (size_t i = 0; i < l.buffers.size(); i++) {
        check(cuMemAlloc(&device[i], l.buffers[i]->bytes.size()));
        check(cuMemcpyHtoD(device[i], l.buffers[i]->bytes.data(), l.buffers[i]->bytes.size()));
        args.push_back(&device[i]);
    }
    std::vector<uint32_t> scalars = l.scalars;
    for (auto& s : scalars) args.push_back(&s);
    check(cuLaunchKernel(kernel, 1, 1, 1, WORKGROUP_SIZE, 1, 1, 0, nullptr, args.data(), nullptr));
    check(cuCtxSynchronize());
    for (size_t i = 0; i < l.buffers.size(); i++) {
        check(cuMemcpyDtoH(l.buffers[i]->bytes.data(), device[i], l.buffers[i]->bytes.size()));
        check(cuMemFree(device[i]));
    }
    return true;
}
}  // namespace atomics_check

int main(int argc, char** argv) { try {
    if (argc != 2) throw std::runtime_error("usage: check-atomics-cuda CUBIN");
    check(cuInit(0)); CUdevice d; check(cuDeviceGet(&d, 0)); CUcontext c; check(cuDevicePrimaryCtxRetain(&c, d)); check(cuCtxSetCurrent(c));
    check(cuModuleLoad(&module_handle, argv[1]));
    bool shared = false;
    uint64_t checks = atomics_check::run_all(shared, /*flushes_global_f32_subnormals=*/true);
    if (!shared) throw std::runtime_error("CUDA image must contain the shared-memory entries");
    std::cout << "ATOMICS_CUDA_PASS checks=" << checks << " shared_entries=yes\n";
    return 0;
} catch (const std::exception& e) { std::cerr << "ATOMICS_CUDA_FAIL " << e.what() << "\n"; return 1; } }
