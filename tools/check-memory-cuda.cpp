// Independent byte oracle: peer handoff, scratch reuse and narrow-store guards.
// https://docs.nvidia.com/cuda/cuda-driver-api/
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void check(CUresult r) {
    if(r!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(r,&s);throw std::runtime_error(s?s:"CUDA failure");}
}
struct Context {
    CUcontext p{};
    Context(){check(cuInit(0));CUdevice d;check(cuDeviceGet(&d,0));check(cuCtxCreate(&p,nullptr,0,d));}
    ~Context(){if(p)cuCtxDestroy(p);}
};
struct Module {
    CUmodule p{};
    explicit Module(const char* file){check(cuModuleLoad(&p,file));}
    ~Module(){if(p)cuModuleUnload(p);}
};
struct Buffer {
    CUdeviceptr p{};
    explicit Buffer(size_t n){check(cuMemAlloc(&p,n));}
    ~Buffer(){if(p)cuMemFree(p);}
    Buffer(const Buffer&)=delete;
};
int main(int argc,char**argv){try{
    if(argc!=2)throw std::runtime_error("usage: check-widths CUBIN");
    Context context;Module module(argv[1]);
    constexpr size_t edge=64,input_bytes=4096,output_bytes=8192;
    Buffer src(input_bytes+2*edge),dst(output_bytes+2*edge);
    std::vector<uint8_t> input(input_bytes+2*edge),output(output_bytes+2*edge),after(input.size());
    struct Case{const char* name;size_t width;};
    const Case cases[]={{"u8",1},{"u16",2},{"u32",4},{"u64",8},{"u128",16},
        {"f16",2},{"bf16",2},{"f32",4},{"f64",8},{"pair",4},{"array",16},{"packet",16}};
    uint64_t comparisons=0,launches=0;
    for(const auto& c:cases)for(bool guards:{false,true}){
        std::string name=std::string(guards?"guard_":"width_")+c.name;
        CUfunction kernel;check(cuModuleGetFunction(&kernel,module.p,name.c_str()));
        for(uint32_t seed=0;seed<64;seed++){
            uint32_t skew=(seed%(16/c.width))*c.width;
            std::fill(input.begin(),input.end(),0x6d);
            for(size_t item=0;item<256;item++)for(size_t byte=0;byte<c.width;byte++){
                uint16_t word=static_cast<uint16_t>(seed*1021+item*17+(byte/2)*257);
                uint8_t value=static_cast<uint8_t>(word>>((byte%2)*8));
                if(seed==0)value=0;
                if(seed==1)value=255;
                input[edge+item*16+skew+byte]=value;
            }
            check(cuMemcpyHtoD(src.p,input.data(),input.size()));
            check(cuMemsetD8(dst.p,0xa5,output.size()));
            CUdeviceptr a=src.p+edge,b=dst.p+edge;void* args[]={&a,&b,&skew};
            check(cuLaunchKernel(kernel,1,1,1,128,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());
            check(cuMemcpyDtoH(output.data(),dst.p,output.size()));
            check(cuMemcpyDtoH(after.data(),src.p,after.size()));
            if(after!=input)throw std::runtime_error(name+" modified input");
            for(size_t i=0;i<output.size();i++){
                uint8_t expected=0xa5;
                if(i>=edge&&i<edge+output_bytes){
                    size_t position=i-edge,section=position/4096,slot=(position%4096)/16,byte=position%16;
                    size_t phase=slot/128,peer=((slot%128)+1)&127;
                    if(section==0&&byte<c.width)expected=input[edge+(phase*128+peer)*16+skew+byte];
                    if(section==1&&guards&&byte>=skew&&byte<skew+c.width)
                        expected=input[edge+(phase*128+peer)*16+byte];
                }
                if(output[i]!=expected)throw std::runtime_error(name+" byte mismatch at "+std::to_string(i)+" seed "+std::to_string(seed));
                comparisons++;
            }
            launches++;
        }
        std::cout<<"PASS "<<name<<" width="<<c.width<<" shared_guards="<<guards<<"\n";
    }
    std::cout<<"SHARED_WIDTHS_PASS comparisons="<<comparisons<<" launches="<<launches<<" representations=12 peer_reads=true scratch_reuse=true inputs_unchanged=true\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
