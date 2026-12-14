// Conversion-only device verification against unmodified installed CUDA headers.
// Build: c++ -O2 -std=c++17 -I"$CUDA_HOME/include" tools/check-conversions-cuda.cpp -lcuda -o OUTPUT
// Run: OUTPUT path/to/conversions.cubin (or PTX, for an older-target fallback).
// CUDA Driver API: https://docs.nvidia.com/cuda/cuda-driver-api/
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

void check(CUresult r) {
    if (r != CUDA_SUCCESS) {
        const char* message=nullptr; cuGetErrorString(r, &message);
        throw std::runtime_error(message ? message : "CUDA error");
    }
}
template<class To, class From> To bits(From x) {
    static_assert(sizeof(To)==sizeof(From)); To result; std::memcpy(&result,&x,sizeof(x)); return result;
}
uint32_t half_bits(__half h) { return static_cast<__half_raw>(h).x; }
uint32_t bf_bits(__nv_bfloat16 b) { return static_cast<__nv_bfloat16_raw>(b).x; }
float half_value(unsigned x) { __half_raw r; r.x=static_cast<unsigned short>(x); return __half2float(__half(r)); }
float bf_value(unsigned x) { __nv_bfloat16_raw r; r.x=static_cast<unsigned short>(x); return __bfloat162float(__nv_bfloat16(r)); }
float e4_value(unsigned x) { return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<unsigned char>(x), __NV_E4M3))); }
float e5_value(unsigned x) { return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<unsigned char>(x), __NV_E5M2))); }
float f4_value(unsigned x) { return __half2float(__half(__nv_cvt_fp4_to_halfraw(static_cast<unsigned char>(x & 15), __NV_E2M1))); }
float scale_value(unsigned x) { return __bfloat162float(__nv_bfloat16(__nv_cvt_e8m0_to_bf16raw(static_cast<unsigned char>(x)))); }

enum Format { H, B, E4, E5, F4, SCALE, F32 };
bool nan(Format f,uint32_t x) {
    switch(f) {
        case H: return (x&0x7fff)>0x7c00;
        case B: return (x&0x7fff)>0x7f80;
        case E4: return (x&0x7f)==0x7f;
        case E5: return (x&0x7f)>0x7c;
        case SCALE: return x==255;
        case F32: return (x&0x7fffffff)>0x7f800000;
        default: return false;
    }
}
struct Context {
    CUdevice d;
    Context() { check(cuInit(0));check(cuDeviceGet(&d,0));CUcontext c;check(cuDevicePrimaryCtxRetain(&c,d));check(cuCtxSetCurrent(c)); }
    ~Context() { cuDevicePrimaryCtxRelease(d); }
};
struct Module {
    CUmodule value;
    explicit Module(const char* path) { check(cuModuleLoad(&value,path)); }
    ~Module() { cuModuleUnload(value); }
};
struct Allocation {
    CUdeviceptr value;
    explicit Allocation(size_t size) { check(cuMemAlloc(&value,size)); }
    ~Allocation() { cuMemFree(value); }
};

template<class T,size_t N,class Oracle>
size_t run(CUmodule module,const char* name,const std::vector<T>& input,const std::array<Format,N>& formats,Oracle oracle) {
    if(input.empty() || input.size()>UINT32_MAX) throw std::runtime_error("bad test size");
    const size_t values=input.size()*N;
    std::vector<uint32_t> output(values+8,0xa5a5a5a5);
    Allocation a(input.size()*sizeof(T)),b(output.size()*sizeof(uint32_t));
    check(cuMemcpyHtoD(a.value,input.data(),input.size()*sizeof(T)));
    check(cuMemcpyHtoD(b.value,output.data(),output.size()*sizeof(uint32_t)));
    CUfunction function;check(cuModuleGetFunction(&function,module,name));
    CUdeviceptr op=b.value+4*sizeof(uint32_t);uint32_t count=static_cast<uint32_t>(input.size());
    void* args[]={&a.value,&op,&count};
    check(cuLaunchKernel(function,(count+255)/256,1,1,256,1,1,0,nullptr,args,nullptr));
    check(cuCtxSynchronize());
    check(cuMemcpyDtoH(output.data(),b.value,output.size()*sizeof(uint32_t)));
    std::vector<T> unchanged(input.size());
    check(cuMemcpyDtoH(unchanged.data(),a.value,input.size()*sizeof(T)));
    if(unchanged!=input) throw std::runtime_error("input modified");
    for(size_t i=0;i<4;i++) if(output[i]!=0xa5a5a5a5 || output[values+4+i]!=0xa5a5a5a5) throw std::runtime_error("guard modified");
    for(size_t i=0;i<input.size();i++) {
        const auto expected=oracle(input[i]);
        for(size_t j=0;j<N;j++) {
            uint32_t got=output[4+i*N+j],want=expected[j];
            if(got!=want && !(nan(formats[j],got)&&nan(formats[j],want))) {
                std::cerr<<name<<" input="<<std::hex<<input[i]<<" col="<<j<<" got="<<got<<" expected="<<want<<std::dec<<'\n';
                throw std::runtime_error("conversion mismatch");
            }
        }
    }
    std::cout<<"PASS "<<name<<" inputs="<<input.size()<<" compared="<<values<<" guards/input unchanged\n";
    return values;
}

std::array<uint32_t,8> encode32(uint32_t v) {
    float x=bits<float>(v);
    return {half_bits(__float2half_rn(x)),bf_bits(__float2bfloat16_rn(x)),
        __nv_cvt_float_to_fp8(x,__NV_NOSAT,__NV_E4M3),__nv_cvt_float_to_fp8(x,__NV_SATFINITE,__NV_E4M3),
        __nv_cvt_float_to_fp8(x,__NV_NOSAT,__NV_E5M2),__nv_cvt_float_to_fp8(x,__NV_SATFINITE,__NV_E5M2),
        __nv_cvt_float_to_fp4(x,__NV_E2M1,cudaRoundNearest),__nv_cvt_float_to_e8m0(x,__NV_SATFINITE,cudaRoundPosInf)};
}
std::array<uint32_t,8> encode64(uint64_t v) {
    double x=bits<double>(v);
    return {half_bits(__double2half(x)),bf_bits(__double2bfloat16(x)),
        __nv_cvt_double_to_fp8(x,__NV_NOSAT,__NV_E4M3),__nv_cvt_double_to_fp8(x,__NV_SATFINITE,__NV_E4M3),
        __nv_cvt_double_to_fp8(x,__NV_NOSAT,__NV_E5M2),__nv_cvt_double_to_fp8(x,__NV_SATFINITE,__NV_E5M2),
        __nv_cvt_double_to_fp4(x,__NV_E2M1,cudaRoundNearest),__nv_cvt_double_to_e8m0(x,__NV_SATFINITE,cudaRoundPosInf)};
}
int main(int argc,char** argv) {
    try {
        if(argc!=2) throw std::runtime_error("expected cubin/PTX path");
        std::vector<uint32_t> codes,f32s;std::vector<uint64_t> f64s,integers;
        for(uint32_t code=0;code<65536;code++) {
            codes.push_back(code);integers.push_back(code);integers.push_back(uint64_t(-int64_t(code)));
            for(auto decode:{half_value,bf_value}) {
                const float v=decode(code);f32s.push_back(bits<uint32_t>(v));
                if(v>=0 && std::isfinite(v) && std::isfinite(decode(code+1))) {
                    const double mid=(double(v)+double(decode(code+1)))*0.5;
                    for(double x:{mid,std::nextafter(mid,-INFINITY),std::nextafter(mid,INFINITY)}) {
                        f64s.push_back(bits<uint64_t>(x));f64s.push_back(bits<uint64_t>(-x));
                    }
                    float m=float(mid);
                    for(float x:{m,std::nextafter(m,-INFINITY),std::nextafter(m,INFINITY)}) f32s.push_back(bits<uint32_t>(x));
                }
            }
        }
        for(double mid:{0.25,0.75,1.25,1.75,2.5,3.5,5.0,464.0,61440.0})
            for(double sign:{-1.0,1.0}) for(double x:{sign*mid,std::nextafter(sign*mid,-INFINITY),std::nextafter(sign*mid,INFINITY)}) f64s.push_back(bits<uint64_t>(x));
        uint64_t state=0x434f4e564552534eULL;
        for(unsigned i=0;i<65536;i++) {
            state^=state<<13;state^=state>>7;state^=state<<17;
            f32s.push_back(uint32_t(state));f64s.push_back(state);integers.push_back(state);
        }
        for(uint32_t x:{0u,0x80000000u,0x7f800000u,0xff800000u,0x7fc00000u,0xffc00000u,1u}) f32s.push_back(x);
        for(uint64_t x:{0ULL,0x8000000000000000ULL,0x7ff0000000000000ULL,0xfff0000000000000ULL,0x7ff8000000000000ULL,1ULL}) f64s.push_back(x);
        integers.push_back(UINT64_MAX);integers.push_back(uint64_t(INT64_MIN));
        Context context;Module module(argv[1]);size_t total=0;
        total+=run(module.value,"encode_f32",f32s,std::array<Format,8>{H,B,E4,E4,E5,E5,F4,SCALE},encode32);
        total+=run(module.value,"encode_f64",f64s,std::array<Format,8>{H,B,E4,E4,E5,E5,F4,SCALE},encode64);
        total+=run(module.value,"decode_bits",codes,std::array<Format,6>{F32,F32,F32,F32,F32,F32},[](uint32_t x) {
            return std::array<uint32_t,6>{bits<uint32_t>(half_value(x)),bits<uint32_t>(bf_value(x)),bits<uint32_t>(e4_value(x)),
                bits<uint32_t>(e5_value(x)),bits<uint32_t>(f4_value(x)),bits<uint32_t>(scale_value(x))};
        });
        total+=run(module.value,"cross_narrow",codes,std::array<Format,12>{B,E4,E5,F4,H,E4,E5,F4,H,H,H,SCALE},[](uint32_t x) {
            float h=half_value(x),b=bf_value(x);
            return std::array<uint32_t,12>{bf_bits(__float2bfloat16_rn(h)),__nv_cvt_float_to_fp8(h,__NV_SATFINITE,__NV_E4M3),
                __nv_cvt_float_to_fp8(h,__NV_SATFINITE,__NV_E5M2),__nv_cvt_float_to_fp4(h,__NV_E2M1,cudaRoundNearest),
                half_bits(__float2half_rn(b)),__nv_cvt_float_to_fp8(b,__NV_SATFINITE,__NV_E4M3),
                __nv_cvt_float_to_fp8(b,__NV_SATFINITE,__NV_E5M2),__nv_cvt_float_to_fp4(b,__NV_E2M1,cudaRoundNearest),
                half_bits(__float2half_rn(e4_value(x))),half_bits(__float2half_rn(e5_value(x))),half_bits(__float2half_rn(f4_value(x))),
                __nv_cvt_float_to_e8m0(b,__NV_SATFINITE,cudaRoundPosInf)};
        });
        total+=run(module.value,"integer_narrow",integers,std::array<Format,10>{H,B,E4,E5,F4,H,B,E4,E5,F4},[](uint64_t x) {
            int64_t y=bits<int64_t>(x);
            return std::array<uint32_t,10>{half_bits(__ull2half_rn(x)),bf_bits(__ull2bfloat16_rn(x)),
                __nv_cvt_double_to_fp8(double(x),__NV_SATFINITE,__NV_E4M3),__nv_cvt_double_to_fp8(double(x),__NV_SATFINITE,__NV_E5M2),
                __nv_cvt_double_to_fp4(double(x),__NV_E2M1,cudaRoundNearest),half_bits(__ll2half_rn(y)),bf_bits(__ll2bfloat16_rn(y)),
                __nv_cvt_double_to_fp8(double(y),__NV_SATFINITE,__NV_E4M3),__nv_cvt_double_to_fp8(double(y),__NV_SATFINITE,__NV_E5M2),
                __nv_cvt_double_to_fp4(double(y),__NV_E2M1,cudaRoundNearest)};
        });
        std::cout<<"CUDA_CONVERSIONS_PASS comparisons="<<total<<"; exact non-NaN bits, NaN class\n";
        return 0;
    } catch(const std::exception& error) { std::cerr<<error.what()<<'\n';return 1; }
}
