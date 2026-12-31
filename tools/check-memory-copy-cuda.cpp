// CPU byte oracle for the production memory copy/commit/wait API.
// Driver API: https://docs.nvidia.com/cuda/cuda-driver-api/
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
void check(CUresult r){if(r!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(r,&s);throw std::runtime_error(s?s:"CUDA failure");}}
struct Context{CUcontext p{};Context(){check(cuInit(0));CUdevice d;check(cuDeviceGet(&d,0));check(cuCtxCreate(&p,nullptr,0,d));}~Context(){if(p)cuCtxDestroy(p);}};
struct Module{CUmodule p{};explicit Module(const char* path){check(cuModuleLoad(&p,path));}~Module(){if(p)cuModuleUnload(p);}};
struct Buffer{CUdeviceptr p{};explicit Buffer(size_t bytes){check(cuMemAlloc(&p,bytes));}~Buffer(){if(p)cuMemFree(p);}Buffer(const Buffer&)=delete;};
int main(int argc,char**argv){try{
    if(argc!=2)throw std::runtime_error("usage: check-memory-copy-cuda CUBIN");
    Context context;Module module(argv[1]);CUfunction prefix,stages;
    check(cuModuleGetFunction(&prefix,module.p,"copy_prefix"));check(cuModuleGetFunction(&stages,module.p,"copy_stages"));
    uint64_t comparisons=0,launches=0;
    Buffer dst(224);std::vector<uint8_t> out(224);
    auto check_prefix=[&](uint32_t bytes,uint32_t valid,CUdeviceptr empty=0){
        // Readable allocation ends EXACTLY at valid bytes, not rounded or padded.
        Buffer src(std::max(valid,1u));std::vector<uint8_t> input(std::max(valid,1u)),after(input.size());
        for(size_t i=0;i<input.size();i++)input[i]=static_cast<uint8_t>(i*37+11);
        check(cuMemcpyHtoD(src.p,input.data(),input.size()));check(cuMemsetD8(dst.p,0xcd,out.size()));
        CUdeviceptr a=valid?src.p:empty,b=dst.p+64;void* args[]={&a,&b,&bytes,&valid};
        check(cuLaunchKernel(prefix,1,1,1,1,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());
        check(cuMemcpyDtoH(out.data(),dst.p,out.size()));check(cuMemcpyDtoH(after.data(),src.p,after.size()));
        if(after!=input)throw std::runtime_error("source changed");
        for(size_t i=0;i<out.size();i++){
            uint8_t expected=0xcd;
            if(i>=64&&i<160){size_t j=i-64;expected=0xa5;
                if(j>=16&&j<16+valid)expected=input[j-16];else if(j>=16+valid&&j<16+bytes)expected=0;}
            if(out[i]!=expected)throw std::runtime_error("prefix mismatch bytes="+std::to_string(bytes)+" valid="+std::to_string(valid));
            comparisons++;
        }launches++;
    };
    for(uint32_t bytes:{0u,4u,8u,12u,16u,20u,28u,32u,48u,64u}){
        for(uint32_t valid=0;valid<=bytes;valid++)check_prefix(bytes,valid);
        // An empty prefix also accepts misaligned and aligned non-null placeholders.
        check_prefix(bytes,0,1);
        check_prefix(bytes,0,16);
    }
    constexpr size_t payload=12288,guard=64;
    Buffer a(payload+guard*2),b(payload+guard*2);
    std::vector<uint8_t> input(payload+guard*2),output(input.size()),after(input.size());
    for(uint32_t seed=0;seed<16;seed++){
        for(size_t i=0;i<input.size();i++)input[i]=static_cast<uint8_t>((i*53+seed*17)^(i>>8));
        check(cuMemcpyHtoD(a.p,input.data(),input.size()));check(cuMemsetD8(b.p,0xcd,output.size()));
        CUdeviceptr x=a.p+guard,y=b.p+guard;void* args[]={&x,&y};
        check(cuLaunchKernel(stages,1,1,1,128,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());
        check(cuMemcpyDtoH(output.data(),b.p,output.size()));check(cuMemcpyDtoH(after.data(),a.p,after.size()));
        if(after!=input)throw std::runtime_error("staged input changed");
        for(size_t i=0;i<output.size();i++){
            uint8_t expected=0xcd;
            if(i>=guard&&i<guard+payload){size_t j=i-guard,stage=j/4096,t=(j%4096)/32,k=j%32;expected=input[guard+stage*4096+((t+1)%128)*32+k];}
            if(output[i]!=expected)throw std::runtime_error("staged peer mismatch");
            comparisons++;
        }launches++;
    }
    std::cout<<"MEMORY_COPY_PASS comparisons="<<comparisons<<" launches="<<launches<<" exact_source_ends=true peer_reads=true partial_waits=2,1,0 guards=true\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
