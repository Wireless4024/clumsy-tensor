// Verify both LLVM half-vector lanes against unmodified CUDA headers.
// Build: c++ -O2 -std=c++17 -I"$CUDA_HOME/include" tools/check-nvvm-packed.cpp -lcuda -o OUTPUT
// Run: OUTPUT target/nvvm-integration/checks-sm_89/conversions.cubin
// No benchmark or device-setting changes. CUDA Driver API:
// https://docs.nvidia.com/cuda/cuda-driver-api/
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

void check(CUresult code) {
    if (code != CUDA_SUCCESS) {
        const char* text = nullptr; cuGetErrorString(code, &text);
        throw std::runtime_error(text ? text : "CUDA failure");
    }
}
struct Context {
    CUdevice device;
    Context() { check(cuInit(0)); check(cuDeviceGet(&device, 0)); CUcontext context;
        check(cuDevicePrimaryCtxRetain(&context, device)); check(cuCtxSetCurrent(context)); }
    ~Context() { cuDevicePrimaryCtxRelease(device); }
};
struct Module {
    CUmodule value;
    explicit Module(const char* file) { check(cuModuleLoad(&value, file)); }
    ~Module() { cuModuleUnload(value); }
};
struct Allocation {
    CUdeviceptr value;
    explicit Allocation(size_t bytes) { check(cuMemAlloc(&value, bytes)); }
    ~Allocation() { cuMemFree(value); }
};

bool scalar_equal(uint32_t got, uint32_t want, unsigned format) {
    if (got == want) return true;
    if (format == 0) return (got & 0x7fff) > 0x7c00 && (want & 0x7fff) > 0x7c00;
    if (format == 1) return (got & 0x7f) == 0x7f && (want & 0x7f) == 0x7f;
    return (got & 0x7f) > 0x7c && (want & 0x7f) > 0x7c;
}
bool equal(size_t column, uint32_t got, uint32_t want) {
    if (column == 0) return got == want; // Untouched input word, including NaN encodings.
    const bool half = column == 3 || column == 4;
    const unsigned width = half ? 16 : 8;
    if (!half && (got >> 16) != 0) return false;
    const uint32_t mask = (1u << width) - 1;
    const unsigned format = half ? 0 : (column == 1 || column == 5 ? 1 : 2);
    return scalar_equal(got & mask, want & mask, format)
        && scalar_equal((got >> width) & mask, (want >> width) & mask, format);
}
std::array<uint32_t, 7> oracle(uint32_t bits) {
    __half2_raw half; half.x = static_cast<unsigned short>(bits); half.y = static_cast<unsigned short>(bits >> 16);
    __half_raw low; low.x = half.x; __half_raw high; high.x = half.y;
    float lo = __half2float(__half(low)), hi = __half2float(__half(high));
    auto decode = [bits](__nv_fp8_interpretation_t format) -> uint32_t {
        auto lo = __nv_cvt_fp8_to_halfraw(static_cast<unsigned char>(bits), format);
        auto hi = __nv_cvt_fp8_to_halfraw(static_cast<unsigned char>(bits >> 8), format);
        return uint32_t(lo.x) | (uint32_t(hi.x) << 16);
    };
    auto encode = [lo, hi](__nv_fp8_interpretation_t format) -> uint32_t {
        return uint32_t(__nv_cvt_float_to_fp8(lo, __NV_SATFINITE, format))
            | (uint32_t(__nv_cvt_float_to_fp8(hi, __NV_SATFINITE, format)) << 8);
    };
    return {bits, __nv_cvt_halfraw2_to_fp8x2(half, __NV_SATFINITE, __NV_E4M3),
        __nv_cvt_halfraw2_to_fp8x2(half, __NV_SATFINITE, __NV_E5M2),
        decode(__NV_E4M3), decode(__NV_E5M2), encode(__NV_E4M3), encode(__NV_E5M2)};
}
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected conversion cubin");
        std::vector<uint32_t> input;
        for (uint32_t i = 0; i < 65536; ++i)
            input.push_back(i | (((i * 40503u + 7u) & 65535u) << 16));
        uint32_t state = 0x4e56564d;
        for (unsigned i = 0; i < 65536; ++i) {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5; input.push_back(state);
        }
        const size_t values = input.size() * 7;
        std::vector<uint32_t> output(values + 8, 0xa5a5a5a5);
        Context context; Module module(argv[1]);
        Allocation a(input.size() * sizeof(uint32_t)), b(output.size() * sizeof(uint32_t));
        check(cuMemcpyHtoD(a.value, input.data(), input.size() * sizeof(uint32_t)));
        check(cuMemcpyHtoD(b.value, output.data(), output.size() * sizeof(uint32_t)));
        CUfunction function; check(cuModuleGetFunction(&function, module.value, "nvvm_packed"));
        CUdeviceptr op = b.value + 4 * sizeof(uint32_t); uint32_t count = uint32_t(input.size());
        void* args[] = {&a.value, &op, &count};
        check(cuLaunchKernel(function, (count + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        check(cuCtxSynchronize());
        check(cuMemcpyDtoH(output.data(), b.value, output.size() * sizeof(uint32_t)));
        std::vector<uint32_t> unchanged(input.size());
        check(cuMemcpyDtoH(unchanged.data(), a.value, input.size() * sizeof(uint32_t)));
        if (unchanged != input) throw std::runtime_error("input modified");
        for (size_t i = 0; i < 4; ++i)
            if (output[i] != 0xa5a5a5a5 || output[values + 4 + i] != 0xa5a5a5a5)
                throw std::runtime_error("guard modified");
        for (size_t i = 0; i < input.size(); ++i) {
            auto expected = oracle(input[i]);
            for (size_t j = 0; j < 7; ++j) if (!equal(j, output[4 + 7 * i + j], expected[j])) {
                std::cerr << "input=" << std::hex << input[i] << " column=" << j
                    << " got=" << output[4 + 7 * i + j] << " expected=" << expected[j] << '\n';
                throw std::runtime_error("packed intrinsic mismatch");
            }
        }
        std::cout << "NVVM_PACKED_PASS inputs=" << input.size() << " comparisons=" << values
            << " both_lanes=true guards=true input_unchanged=true\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
