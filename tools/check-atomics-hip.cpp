// HIP module runner for the AMD build of tools/atomics-kernels.rs.
// Arguments travel as one packed kernarg record, as HIP's module API expects.
// https://rocm.docs.amd.com/projects/HIP/en/latest/doxygen/html/group___module.html
#include <hip/hip_runtime.h>
#include <iostream>
#include "check-atomics.h"

static void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
static hipModule_t module_handle;

namespace atomics_check {
bool launch(const Launch& l) {
    hipFunction_t kernel;
    if (hipModuleGetFunction(&kernel, module_handle, l.name.c_str()) != hipSuccess) return false;
    std::vector<void*> device(l.buffers.size());
    std::vector<uint8_t> record;
    for (size_t i = 0; i < l.buffers.size(); i++) {
        check(hipMalloc(&device[i], l.buffers[i]->bytes.size()));
        check(hipMemcpy(device[i], l.buffers[i]->bytes.data(), l.buffers[i]->bytes.size(), hipMemcpyHostToDevice));
        record.resize(record.size() + 8); std::memcpy(&record[record.size() - 8], &device[i], 8);
    }
    for (uint32_t s : l.scalars) { record.resize(record.size() + 4); std::memcpy(&record[record.size() - 4], &s, 4); }
    size_t size = record.size();
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, record.data(), HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
    check(hipModuleLaunchKernel(kernel, 1, 1, 1, WORKGROUP_SIZE, 1, 1, 0, nullptr, nullptr, extra));
    check(hipDeviceSynchronize());
    for (size_t i = 0; i < l.buffers.size(); i++) {
        check(hipMemcpy(l.buffers[i]->bytes.data(), device[i], l.buffers[i]->bytes.size(), hipMemcpyDeviceToHost));
        check(hipFree(device[i]));
    }
    return true;
}
}  // namespace atomics_check

int main(int argc, char** argv) { try {
    if (argc != 2) throw std::runtime_error("usage: check-atomics-hip CODE_OBJECT");
    hipDeviceProp_t p; check(hipGetDeviceProperties(&p, 0));
    check(hipModuleLoad(&module_handle, argv[1]));
    bool shared = true;
    uint64_t checks = atomics_check::run_all(shared, /*flushes_global_f32_subnormals=*/false);
    std::cout << "ATOMICS_HIP_PASS device=" << p.gcnArchName << " checks=" << checks << " shared_entries=" << (shared ? "yes" : "no") << "\n";
    return 0;
} catch (const std::exception& e) { std::cerr << "ATOMICS_HIP_FAIL " << e.what() << "\n"; return 1; } }
