#pragma once
// Native-artifact ALU GEMM validation and event timing on CUDA or HIP.
// Uses independent host indexing and explicit storage/accumulator rounding.
#include "gpu-bench.hpp"
#if !defined(GPU_BENCH_HIP)
#include <cuda_profiler_api.h>
#endif
#include <array>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
namespace bench=gpu_bench;

enum class Storage { F64,F32,F16,BF16,E4M3,E5M2 };
struct Mode {const char* name;Storage storage;unsigned acc,bytes;const char* symbol;unsigned tile_n=128;bool launch_shared=true;};
struct WideMatmulArgs {
    std::uint64_t lhs,rhs,output,len,m,n,k,lhs_strides[2],rhs_strides[2],axes,batch_rank;
};
static_assert(sizeof(WideMatmulArgs)==104);
void require(bool ok,const std::string& what) {if(!ok)throw std::runtime_error(what);}

template<class T> T get(const unsigned char* p) {T x;std::memcpy(&x,p,sizeof x);return x;}
template<class T> void put(unsigned char* p,T x) {std::memcpy(p,&x,sizeof x);}
std::uint64_t even(double x) {
    const double floor=std::floor(x),fraction=x-floor;const auto i=static_cast<std::uint64_t>(floor);
    return i+(fraction>0.5 || (fraction==0.5 && (i&1)));
}
double half_value(std::uint16_t bits) {
    const unsigned exponent=(bits>>10)&31,mantissa=bits&1023;
    const double value=exponent==31?(mantissa?NAN:INFINITY):exponent?
        std::ldexp(1.+mantissa/1024.,int(exponent)-15):std::ldexp(double(mantissa),-24);
    return bits&0x8000?-value:value;
}
std::uint16_t half_bits(double x) {
    const auto sign=std::signbit(x)?0x8000u:0u;x=std::abs(x);
    if(std::isnan(x))return 0x7e00;
    if(x>=65520. || std::isinf(x))return sign|0x7c00;
    if(x<std::ldexp(1.,-14))return sign|even(std::ldexp(x,24));
    int exponent=std::ilogb(x);auto mantissa=even(std::ldexp(x,10-exponent));
    if(mantissa==2048){++exponent;mantissa=1024;}
    return sign|((exponent+15)<<10)|(mantissa-1024);
}
double fp8_value(unsigned bits,bool e4) {
    const unsigned mb=e4?3:2,mask=(1u<<mb)-1,exponent=(bits&127)>>mb,mantissa=bits&mask;
    double value;
    if((e4 && exponent==15 && mantissa==7)||(!e4 && exponent==31))value=(!e4 && !mantissa)?INFINITY:NAN;
    else value=exponent?std::ldexp(1.+double(mantissa)/(1u<<mb),int(exponent)-(e4?7:15)):
        std::ldexp(double(mantissa),1-(e4?7:15)-int(mb));
    return bits&128?-value:value;
}
unsigned fp8_bits(double x,bool e4) {
    if(std::isnan(x))return e4?127:126;
    const unsigned sign=std::signbit(x)?128:0,last=e4?126:123;x=std::abs(x);
    unsigned low=0,high=last;
    while(low<high){const unsigned mid=(low+high)/2;if(fp8_value(mid,e4)<x)low=mid+1;else high=mid;}
    if(low==0)return sign;
    if(x>=fp8_value(last,e4))return sign|last;
    const double left=x-fp8_value(low-1,e4),right=fp8_value(low,e4)-x;
    const unsigned code=left<right?low-1:right<left?low:((low&1)?low-1:low);
    return sign|code;
}
double decode(const Mode& mode,const unsigned char* p) {
    switch(mode.storage){
        case Storage::F64:return get<double>(p);
        case Storage::F32:return get<float>(p);
        case Storage::F16:return half_value(get<std::uint16_t>(p));
        case Storage::BF16:{const std::uint32_t b=std::uint32_t(get<std::uint16_t>(p))<<16;float x;std::memcpy(&x,&b,4);return x;}
        case Storage::E4M3:return fp8_value(*p,true);
        case Storage::E5M2:return fp8_value(*p,false);
    }throw std::runtime_error("storage");
}
void encode(const Mode& mode,double x,unsigned char* p) {
    switch(mode.storage){
        case Storage::F64:put(p,x);break;
        case Storage::F32:put(p,float(x));break;
        case Storage::F16:put(p,half_bits(x));break;
        case Storage::BF16:{const float f=float(x);std::uint32_t b;std::memcpy(&b,&f,4);
            put(p,std::uint16_t(std::isnan(f)?0x7fc0:(b+0x7fff+((b>>16)&1))>>16));break;}
        case Storage::E4M3:*p=fp8_bits(x,true);break;
        case Storage::E5M2:*p=fp8_bits(x,false);break;
    }
}
double madd(const Mode& mode,double a,double b,double c) {
    if(mode.acc==64)return std::fma(a,b,c);
    if(mode.acc==32)return std::fma(float(a),float(b),float(c));
    return half_value(half_bits(std::fma(a,b,c)));
}
