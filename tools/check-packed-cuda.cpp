// Packed conversion oracle: scalar CUDA headers define each expected lane.
// Build: c++ -O2 -std=c++17 -I"$CUDA_HOME/include" tools/check-packed-cuda.cpp -lcuda -o OUTPUT
// Run: OUTPUT path/to/packed.cubin
// https://docs.nvidia.com/cuda/cuda-driver-api/
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

void check(CUresult code) {
    if (code != CUDA_SUCCESS) {
        const char* text = nullptr; cuGetErrorString(code, &text);
        throw std::runtime_error(text ? text : "CUDA failure");
    }
}
template<class To, class From> To bit_copy(From x) {
    static_assert(sizeof(To) == sizeof(From));
    To result; std::memcpy(&result, &x, sizeof(x)); return result;
}
enum Format { RAW, H, B, E4, E5, F4 };
unsigned width(Format f) { return f == RAW ? 32 : f == H || f == B ? 16 : f == F4 ? 4 : 8; }
bool is_nan(Format f, uint32_t bits) {
    switch (f) {
        case H: return (bits & 0x7fff) > 0x7c00;
        case B: return (bits & 0x7fff) > 0x7f80;
        case E4: return (bits & 0x7f) == 0x7f;
        case E5: return (bits & 0x7f) > 0x7c;
        default: return false;
    }
}
float decode(Format f, uint32_t bits) {
    switch (f) {
        case H: { __half_raw r; r.x = static_cast<unsigned short>(bits); return __half2float(__half(r)); }
        case B: { __nv_bfloat16_raw r; r.x = static_cast<unsigned short>(bits); return __bfloat162float(__nv_bfloat16(r)); }
        case E4: return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<unsigned char>(bits), __NV_E4M3)));
        case E5: return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<unsigned char>(bits), __NV_E5M2)));
        case F4: return __half2float(__half(__nv_cvt_fp4_to_halfraw(static_cast<unsigned char>(bits & 15), __NV_E2M1)));
        default: throw std::runtime_error("not a numeric format");
    }
}
uint32_t encode(Format f, float x) {
    switch (f) {
        case H: return static_cast<__half_raw>(__float2half_rn(x)).x;
        case B: return static_cast<__nv_bfloat16_raw>(__float2bfloat16_rn(x)).x;
        case E4: return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
        case E5: return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2);
        case F4: return __nv_cvt_float_to_fp4(x, __NV_E2M1, cudaRoundNearest);
        default: throw std::runtime_error("not a numeric format");
    }
}
uint32_t encode(Format f, double x) {
    switch (f) {
        case H: return static_cast<__half_raw>(__double2half(x)).x;
        case B: return static_cast<__nv_bfloat16_raw>(__double2bfloat16(x)).x;
        case E4: return __nv_cvt_double_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
        case E5: return __nv_cvt_double_to_fp8(x, __NV_SATFINITE, __NV_E5M2);
        case F4: return __nv_cvt_double_to_fp4(x, __NV_E2M1, cudaRoundNearest);
        default: throw std::runtime_error("not a numeric format");
    }
}
uint32_t convert(uint32_t bits, Format source, Format target, unsigned lanes) {
    uint32_t result = 0;
    const auto mask = (1u << width(source)) - 1;
    for (unsigned i = 0; i < lanes; ++i)
        result |= encode(target, decode(source, (bits >> (i * width(source))) & mask)) << (i * width(target));
    return result;
}
template<class T> uint32_t pack(const std::array<T, 4>& values, Format f, unsigned lanes) {
    uint32_t result = 0;
    for (unsigned i = 0; i < lanes; ++i) result |= encode(f, values[i]) << (i * width(f));
    return result;
}
struct Column { Format format; unsigned lanes; };
bool equal(Column c, uint32_t got, uint32_t want) {
    if (c.format == RAW) return got == want;
    const unsigned w = width(c.format), occupied = w * c.lanes;
    if (occupied < 32 && (got >> occupied) != 0) return false;
    const uint32_t mask = (1u << w) - 1;
    for (unsigned lane = 0; lane < c.lanes; ++lane) {
        uint32_t a = (got >> (w * lane)) & mask, b = (want >> (w * lane)) & mask;
        if (a != b && !(is_nan(c.format, a) && is_nan(c.format, b))) return false;
    }
    return true;
}
struct Context {
    CUdevice device;
    Context() { check(cuInit(0)); check(cuDeviceGet(&device, 0)); CUcontext c;
        check(cuDevicePrimaryCtxRetain(&c, device)); check(cuCtxSetCurrent(c)); }
    ~Context() { cuDevicePrimaryCtxRelease(device); }
};
struct Module {
    CUmodule value;
    explicit Module(const char* path) { check(cuModuleLoad(&value, path)); }
    ~Module() { cuModuleUnload(value); }
};
struct Allocation {
    CUdeviceptr value;
    explicit Allocation(size_t size) { check(cuMemAlloc(&value, size)); }
    ~Allocation() { cuMemFree(value); }
};
template<class T, size_t N, class Oracle>
size_t run(CUmodule module, const char* name, const std::vector<T>& input, const std::array<Column, N>& columns, Oracle oracle) {
    if (input.size() > UINT32_MAX) throw std::runtime_error("invalid count");
    size_t values = input.size() * N;
    std::vector<uint32_t> output(values + 8, 0xa5a5a5a5);
    Allocation a(std::max(sizeof(T), input.size() * sizeof(T))), b(output.size() * sizeof(uint32_t));
    if (!input.empty()) check(cuMemcpyHtoD(a.value, input.data(), input.size() * sizeof(T)));
    check(cuMemcpyHtoD(b.value, output.data(), output.size() * sizeof(uint32_t)));
    CUfunction function; check(cuModuleGetFunction(&function, module, name));
    CUdeviceptr op = b.value + 4 * sizeof(uint32_t); uint32_t count = uint32_t(input.size());
    void* args[] = {&a.value, &op, &count};
    check(cuLaunchKernel(function, std::max(1u, (count + 255) / 256), 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
    check(cuCtxSynchronize());
    check(cuMemcpyDtoH(output.data(), b.value, output.size() * sizeof(uint32_t)));
    std::vector<T> unchanged(input.size());
    if (!input.empty()) check(cuMemcpyDtoH(unchanged.data(), a.value, input.size() * sizeof(T)));
    if (unchanged != input) throw std::runtime_error("input modified");
    for (size_t i = 0; i < 4; ++i)
        if (output[i] != 0xa5a5a5a5 || output[values + 4 + i] != 0xa5a5a5a5) throw std::runtime_error("guard modified");
    for (size_t i = 0; i < input.size(); ++i) {
        auto expected = oracle(input[i]);
        for (size_t j = 0; j < N; ++j) if (!equal(columns[j], output[4 + i * N + j], expected[j])) {
            std::cerr << name << " row=" << i << " column=" << j << " got=" << std::hex
                      << output[4 + i * N + j] << " want=" << expected[j] << std::dec << '\n';
            throw std::runtime_error("packed conversion mismatch");
        }
    }
    std::cout << "PASS " << name << " inputs=" << input.size() << " words=" << values << " guards/input unchanged\n";
    return values;
}

const std::array<Column, 35> WORD_COLUMNS = {{
    {RAW,1},{RAW,1},{RAW,1},{RAW,1},{RAW,1},{RAW,1},{RAW,1},{RAW,1},
    {E4,2},{E5,2},{F4,2},{B,2},{H,2},{E4,2},{E5,2},{F4,2},
    {H,2},{H,2},{H,2},{H,2},{H,2},{H,2},{H,2},{H,2},{H,2},
    {E5,2},{E4,2},{E4,2},{F4,2},{E5,4},{E4,4},{F4,4},{F4,4},{E4,4},{E5,4}
}};
std::array<uint32_t, 35> words(uint32_t x) {
    return {x,x,x & 65535,x & 65535,x,x,x & 255,x & 65535,
        convert(x,H,E4,2),convert(x,H,E5,2),convert(x,H,F4,2),convert(x,H,B,2),
        convert(x,B,H,2),convert(x,B,E4,2),convert(x,B,E5,2),convert(x,B,F4,2),
        convert(x,E4,H,2),convert(x,E5,H,2),convert(x,F4,H,2),
        convert(x,E4,H,2),convert(x >> 16,E4,H,2),convert(x,E5,H,2),convert(x >> 16,E5,H,2),
        convert(x,F4,H,2),convert(x >> 8,F4,H,2),convert(x,E4,E5,2),convert(x,E5,E4,2),
        convert(x,F4,E4,2),convert(x,E4,F4,2),convert(x,E4,E5,4),convert(x,E5,E4,4),
        convert(x,E4,F4,4),convert(x,E5,F4,4),convert(x,F4,E4,4),convert(x,F4,E5,4)};
}
const std::array<Column, 11> F32_COLUMNS = {{{H,2},{B,2},{E4,2},{E5,2},{F4,2},{E4,4},{E5,4},{F4,4},{E4,4},{E5,4},{F4,4}}};
const std::array<Column, 8> F64_COLUMNS = {{{H,2},{B,2},{E4,2},{E5,2},{F4,2},{E4,4},{E5,4},{F4,4}}};
std::array<uint32_t, 11> floats(std::array<uint32_t, 4> input) {
    std::array<float, 4> v, h;
    for (unsigned i = 0; i < 4; ++i) { v[i] = bit_copy<float>(input[i]); h[i] = decode(H, encode(H, v[i])); }
    return {pack(v,H,2),pack(v,B,2),pack(v,E4,2),pack(v,E5,2),pack(v,F4,2),
        pack(v,E4,4),pack(v,E5,4),pack(v,F4,4),pack(h,E4,4),pack(h,E5,4),pack(h,F4,4)};
}
std::array<uint32_t, 8> doubles(std::array<uint64_t, 4> input) {
    std::array<double, 4> v;
    for (unsigned i = 0; i < 4; ++i) v[i] = bit_copy<double>(input[i]);
    return {pack(v,H,2),pack(v,B,2),pack(v,E4,2),pack(v,E5,2),pack(v,F4,2),pack(v,E4,4),pack(v,E5,4),pack(v,F4,4)};
}
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected packed cubin/PTX path");
        std::vector<uint32_t> encoded;
        std::vector<std::array<uint32_t, 4>> f32s;
        std::vector<std::array<uint64_t, 4>> f64s;
        auto boundary = [&](double mid) {
            for (double sign : {-1.0,1.0}) {
                double m = sign * mid;
                std::array<double, 4> ds = {m,std::nextafter(m,-INFINITY),std::nextafter(m,INFINITY),-m};
                float f = float(m);
                std::array<float, 4> fs = {f,std::nextafter(f,-INFINITY),std::nextafter(f,INFINITY),-f};
                std::array<uint32_t, 4> a; std::array<uint64_t, 4> b;
                for (unsigned j = 0; j < 4; ++j) { a[j] = bit_copy<uint32_t>(fs[j]); b[j] = bit_copy<uint64_t>(ds[j]); }
                f32s.push_back(a); f64s.push_back(b);
            }
        };
        for (uint32_t code = 0; code < 65536; ++code) {
            uint32_t high = (code * 40503u + 7u) & 65535;
            encoded.push_back(code | (high << 16));
            f32s.push_back({bit_copy<uint32_t>(decode(H, code)),bit_copy<uint32_t>(decode(H, high)),
                           bit_copy<uint32_t>(decode(B, code)),bit_copy<uint32_t>(decode(B, high))});
            for (auto kind : {H,B}) {
                double lo = decode(kind, code), hi = decode(kind, code + 1);
                if (lo >= 0 && std::isfinite(lo) && std::isfinite(hi)) boundary((lo + hi) * 0.5);
            }
        }
        for (auto kind : {E4,E5}) for (unsigned code = 0; code < 127; ++code) {
            double lo = decode(kind, code), hi = decode(kind, code + 1);
            if (std::isfinite(lo) && std::isfinite(hi)) boundary((lo + hi) * 0.5);
        }
        for (double mid : {0.25,0.75,1.25,1.75,2.5,3.5,5.0,464.0,61440.0}) boundary(mid);
        uint64_t state = 0x3141592653589793ULL;
        for (unsigned i = 0; i < 65536; ++i) {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            encoded.push_back(uint32_t(state));
            f32s.push_back({uint32_t(state),uint32_t(state >> 32),~uint32_t(state),~uint32_t(state >> 32)});
            f64s.push_back({state,~state,(state << 17) | (state >> 47),(state >> 9) | (state << 55)});
        }
        for (uint32_t x : {0u,1u,0x80000000u,0x7f800000u,0xff800000u,0x7fc01234u,0xffffffffu}) {
            encoded.push_back(x); f32s.push_back({x,x ^ 0x80000000u,~x,x + 1});
        }
        for (uint64_t x : {0ULL,1ULL,0x8000000000000000ULL,0x7ff0000000000000ULL,0xfff0000000000000ULL,0x7ff8000000001234ULL})
            f64s.push_back({x,x ^ 0x8000000000000000ULL,~x,x + 1});
        Context context; Module module(argv[1]); size_t total = 0;
        total += run(module.value,"packed_words",encoded,WORD_COLUMNS,words);
        total += run(module.value,"packed_f32",f32s,F32_COLUMNS,floats);
        total += run(module.value,"packed_f64",f64s,F64_COLUMNS,doubles);
        for (size_t n : {0u,1u,2u,3u,31u,32u,33u,255u,256u,257u}) {
            total += run(module.value,"packed_words",std::vector<uint32_t>(encoded.begin(),encoded.begin()+n),WORD_COLUMNS,words);
            total += run(module.value,"packed_f32",std::vector<std::array<uint32_t,4>>(f32s.begin(),f32s.begin()+n),F32_COLUMNS,floats);
            total += run(module.value,"packed_f64",std::vector<std::array<uint64_t,4>>(f64s.begin(),f64s.begin()+n),F64_COLUMNS,doubles);
        }
        std::cout << "PACKED_CUDA_PASS word_comparisons=" << total << " all_lanes=true guards=true input_unchanged=true\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
