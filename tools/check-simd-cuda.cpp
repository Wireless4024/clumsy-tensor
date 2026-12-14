// Device verification of common SIMD packets against unmodified CUDA headers.
// Build: c++ -O2 -std=c++17 -I/usr/local/cuda/include tools/check-simd-cuda.cpp -lcuda -o OUTPUT
// Run: OUTPUT target/simd-foundation/sm_89/simd.cubin
// https://docs.nvidia.com/cuda/cuda-driver-api/
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <array>
#include <vector>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <algorithm>
void check(CUresult r) { if(r!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(r,&s);throw std::runtime_error(s?s:"CUDA error");} }
struct Allocation {CUdeviceptr p;explicit Allocation(size_t n){check(cuMemAlloc(&p,n));}~Allocation(){cuMemFree(p);}};
struct Context {CUdevice d;Context(){check(cuInit(0));check(cuDeviceGet(&d,0));CUcontext c;check(cuDevicePrimaryCtxRetain(&c,d));check(cuCtxSetCurrent(c));}~Context(){cuDevicePrimaryCtxRelease(d);}};
struct Module {CUmodule m;explicit Module(const char* path){check(cuModuleLoad(&m,path));}~Module(){cuModuleUnload(m);}};
template<class T>T read(const uint8_t* p){T v;std::memcpy(&v,p,sizeof(v));return v;}
template<class T>void write(uint8_t* p,T v){std::memcpy(p,&v,sizeof(v));}
bool half_nan(uint16_t v){return (v&32767)>31744;}
bool float_nan(uint32_t v){return (v&0x7fffffff)>0x7f800000;}
bool double_nan(uint64_t v){return (v&0x7fffffffffffffffULL)>0x7ff0000000000000ULL;}
uint16_t narrow(uint16_t v){__half_raw h;h.x=v;return __nv_cvt_fp8_to_halfraw(__nv_cvt_halfraw_to_fp8(h,__NV_SATFINITE,__NV_E4M3),__NV_E4M3).x;}
template<class F,class U>U twice(U v){F f;std::memcpy(&f,&v,sizeof(v));f=f+f;std::memcpy(&v,&f,sizeof(v));return v;}
void policy(CUmodule m){
    Allocation a(16);CUfunction f;check(cuModuleGetFunction(&f,m,"simd_policy"));void* args[]={&a.p};
    check(cuLaunchKernel(f,1,1,1,1,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());
    std::array<uint32_t,4> out;check(cuMemcpyDtoH(out.data(),a.p,16));
    if(out!=std::array<uint32_t,4>{16,16,4,8})throw std::runtime_error("GPU packet policy mismatch");
    std::cout<<"GPU_POLICY bytes=16 auto_alignment=16 stored_values=4 logical_elements=8\n";
}
size_t run(CUmodule m,uint32_t count,size_t offset){
    std::vector<uint8_t> input(offset+size_t(count)*16+64,87);
    std::vector<uint8_t> output(offset+size_t(count)*80+64,165);
    for(uint32_t i=0;i<count;i++)for(size_t lane=0;lane<8;lane++){
        uint16_t v=uint16_t(i+lane*997);if(lane&1)v=uint16_t((v<<7)|(v>>9));
        write(input.data()+offset+size_t(i)*16+2*lane,v);
    }
    Allocation a(input.size()),b(output.size());check(cuMemcpyHtoD(a.p,input.data(),input.size()));check(cuMemcpyHtoD(b.p,output.data(),output.size()));
    CUdeviceptr src=a.p+offset,dst=b.p+offset;
    if(src%16||dst%16)throw std::runtime_error("test failed to supply aligned pointers");
    CUfunction f;check(cuModuleGetFunction(&f,m,"simd_packets"));void* args[]={&src,&dst,&count};
    check(cuLaunchKernel(f,std::max(1u,(count+127)/128),1,1,128,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());
    check(cuMemcpyDtoH(output.data(),b.p,output.size()));std::vector<uint8_t> unchanged(input.size());check(cuMemcpyDtoH(unchanged.data(),a.p,unchanged.size()));
    if(unchanged!=input)throw std::runtime_error("input changed");
    for(size_t i=0;i<output.size();i++)if((i<offset||i>=offset+size_t(count)*80)&&output[i]!=165)throw std::runtime_error("guard changed");
    size_t comparisons=0;
    for(size_t i=0;i<count;i++){
        const uint8_t* src=input.data()+offset+i*16;const uint8_t* dst=output.data()+offset+i*80;
        for(size_t lane=0;lane<8;lane++){
            auto v=read<uint16_t>(src+lane*2);auto q=read<uint16_t>(dst+32+lane*2);auto want=narrow(v);
            if(read<uint16_t>(dst+lane*2)!=v||read<uint16_t>(dst+16+lane*2)!=read<uint16_t>(src+(lane^1)*2)||
                (q!=want&&!(half_nan(q)&&half_nan(want))))throw std::runtime_error("packed mismatch item="+std::to_string(i)+" lane="+std::to_string(lane));
            comparisons+=3;
        }
        for(size_t lane=0;lane<4;lane++){
            uint32_t got=read<uint32_t>(dst+48+lane*4),want=twice<float>(read<uint32_t>(src+lane*4));
            if(got!=want&&!(float_nan(got)&&float_nan(want)))throw std::runtime_error("F32 Add mismatch");comparisons++;
        }
        for(size_t lane=0;lane<2;lane++){
            uint64_t got=read<uint64_t>(dst+64+lane*8),want=twice<double>(read<uint64_t>(src+lane*8));
            if(got!=want&&!(double_nan(got)&&double_nan(want)))throw std::runtime_error("F64 Add mismatch");comparisons++;
        }
    }
    std::cout<<"PASS count="<<count<<" offset="<<offset<<" comparisons="<<comparisons<<" guards=true input_unchanged=true\n";
    return comparisons;
}
void standalone_adds(CUmodule m){
    std::array<float,4>a{1.0f,-2.0f,0.0f,3.5f},b{2.0f,7.0f,-0.0f,-1.25f},out{};
    Allocation x(16),y(16),z(16);check(cuMemcpyHtoD(x.p,a.data(),16));check(cuMemcpyHtoD(y.p,b.data(),16));
    for(const char* name:{"simd_auto128","simd_aligned128"}){
        CUfunction f;check(cuModuleGetFunction(&f,m,name));void* args[]={&x.p,&y.p,&z.p};
        check(cuLaunchKernel(f,1,1,1,1,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());check(cuMemcpyDtoH(out.data(),z.p,16));
        for(size_t i=0;i<4;i++)if(out[i]!=a[i]+b[i])throw std::runtime_error("standalone add mismatch");
    }
}
int main(int argc,char**argv){try{
    if(argc!=2)throw std::runtime_error("usage: check-simd-cuda CUBIN");
    Context c;Module m(argv[1]);policy(m.m);standalone_adds(m.m);size_t total=0;
    for(size_t offset:{16u,32u,64u})for(uint32_t count:{0u,1u,3u,31u,32u,33u,127u,128u,129u,65536u})total+=run(m.m,count,offset);
    std::cout<<"SIMD_CUDA_PASS comparisons="<<total<<" all_lanes=true standalone_adds=2\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
