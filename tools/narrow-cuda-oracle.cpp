// Independent host-side oracle using unmodified installed NVIDIA CUDA headers.
// Build: c++ -O2 -std=c++17 -I"$CUDA_HOME/include" tools/narrow-cuda-oracle.cpp -o <output>
// Run: <output> > <oracle.tsv>
// No CUDA context, driver call, GPU kernel, or device setting is used.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>

template<class To, class From> To bits(From x) {
    static_assert(sizeof(To) == sizeof(From));
    To result;
    std::memcpy(&result, &x, sizeof(result));
    return result;
}
float half_value(unsigned code) { __half_raw r; r.x = static_cast<unsigned short>(code); return __half2float(__half(r)); }
float bf_value(unsigned code) { __nv_bfloat16_raw r; r.x = static_cast<unsigned short>(code); return __bfloat162float(__nv_bfloat16(r)); }
void encode32(float x) {
    const auto h = static_cast<__half_raw>(__float2half_rn(x));
    const auto b = static_cast<__nv_bfloat16_raw>(__float2bfloat16_rn(x));
    std::cout << "F " << bits<uint32_t>(x) << ' ' << h.x << ' ' << b.x << ' '
        << unsigned(__nv_cvt_float_to_fp8(x, __NV_NOSAT, __NV_E4M3)) << ' '
        << unsigned(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)) << ' '
        << unsigned(__nv_cvt_float_to_fp8(x, __NV_NOSAT, __NV_E5M2)) << ' '
        << unsigned(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2)) << ' '
        << unsigned(__nv_cvt_float_to_fp4(x, __NV_E2M1, cudaRoundNearest)) << ' '
        << (std::isfinite(x) && x > 0 ? unsigned(__nv_cvt_float_to_e8m0(x, __NV_SATFINITE, cudaRoundPosInf)) : 256u) << '\n';
}
void encode64(double x) {
    const auto h = static_cast<__half_raw>(__double2half(x));
    const auto b = static_cast<__nv_bfloat16_raw>(__double2bfloat16(x));
    std::cout << "G " << bits<uint64_t>(x) << ' ' << h.x << ' ' << b.x << ' '
        << unsigned(__nv_cvt_double_to_fp8(x, __NV_NOSAT, __NV_E4M3)) << ' '
        << unsigned(__nv_cvt_double_to_fp8(x, __NV_SATFINITE, __NV_E4M3)) << ' '
        << unsigned(__nv_cvt_double_to_fp8(x, __NV_NOSAT, __NV_E5M2)) << ' '
        << unsigned(__nv_cvt_double_to_fp8(x, __NV_SATFINITE, __NV_E5M2)) << ' '
        << unsigned(__nv_cvt_double_to_fp4(x, __NV_E2M1, cudaRoundNearest)) << '\n';
}
int main() {
    std::ios::sync_with_stdio(false);
    std::cout << std::hex;
    for (unsigned code = 0; code <= 65535; ++code) {
        const float h = half_value(code), b = bf_value(code);
        std::cout << "D 0 " << code << ' ' << bits<uint32_t>(h) << '\n';
        std::cout << "D 1 " << code << ' ' << bits<uint32_t>(b) << '\n';
        encode32(h); encode32(b);
        if (code < 0x7bff) {
            const double mid = (double(h) + double(half_value(code + 1))) / 2;
            encode32(float(mid));
            encode64(mid); encode64(std::nextafter(mid, 0.0)); encode64(std::nextafter(mid, INFINITY));
        }
        if (code < 0x7f7f) {
            const double mid = (double(b) + double(bf_value(code + 1))) / 2;
            encode32(float(mid));
            encode64(mid); encode64(std::nextafter(mid, 0.0)); encode64(std::nextafter(mid, INFINITY));
        }
    }
    for (unsigned code = 0; code < 256; ++code) {
        auto h4 = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
        auto h5 = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E5M2);
        std::cout << "D 2 " << code << ' ' << bits<uint32_t>(__half2float(__half(h4))) << '\n';
        std::cout << "D 3 " << code << ' ' << bits<uint32_t>(__half2float(__half(h5))) << '\n';
        auto be = __nv_cvt_e8m0_to_bf16raw(static_cast<__nv_fp8_storage_t>(code));
        std::cout << "D 4 " << code << ' ' << bits<uint32_t>(__bfloat162float(__nv_bfloat16(be))) << '\n';
    }
    for (double x : {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 240.0, 248.0, 448.0, 464.0, 57344.0, 61440.0}) {
        for (double sign : {-1.0, 1.0}) {
            encode64(sign * x);
            encode64(std::nextafter(sign * x, -INFINITY));
            encode64(std::nextafter(sign * x, INFINITY));
            encode32(float(sign * x));
            encode32(std::nextafter(float(sign * x), -INFINITY));
            encode32(std::nextafter(float(sign * x), INFINITY));
        }
    }
    uint64_t state = 0x4e4152524f575459ULL;
    for (unsigned i = 0; i < 131072; ++i) {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        encode32(bits<float>(uint32_t(state)));
        encode64(bits<double>(state));
    }
    for (uint64_t b : {0ULL, 0x8000000000000000ULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL,
         0x7ff0000000000001ULL, 0xfff8000000000001ULL, 0x7fefffffffffffffULL}) encode64(bits<double>(b));
    return std::cout.good() ? 0 : 1;
}
