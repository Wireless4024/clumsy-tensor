// Independent byte oracle. CUDA driver API: https://docs.nvidia.com/cuda/cuda-driver-api/
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
void check(CUresult r){if(r!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(r,&s);throw std::runtime_error(s?s:"CUDA error");}}
struct Context{CUcontext p{};Context(){check(cuInit(0));CUdevice d;check(cuDeviceGet(&d,0));check(cuCtxCreate(&p,nullptr,0,d));}~Context(){if(p)cuCtxDestroy(p);}};
struct Module{CUmodule p{};explicit Module(const char* s){check(cuModuleLoad(&p,s));}~Module(){if(p)cuModuleUnload(p);}};
struct Buffer{CUdeviceptr p{};explicit Buffer(size_t n){check(cuMemAlloc(&p,n));}~Buffer(){if(p)cuMemFree(p);}Buffer(const Buffer&)=delete;};
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("usage: check CUBIN");Context context;Module module(argv[1]);
 uint64_t comparisons=0,launches=0;
 auto run=[&](const char* name,uint32_t n,size_t skew,uint32_t seed,bool shared){
    const size_t edge=64+skew,payload=shared?4096:static_cast<size_t>(n)*4;
    // Source allocation ends exactly at payload, not a padded SIMD extent.
    Buffer src(edge+payload),dst(edge+payload+64);
    std::vector<uint8_t> in(edge+payload,0x5c),after(in.size()),out(edge+payload+64,0xa5);
    for(size_t i=0;i<payload;i++)in[edge+i]=static_cast<uint8_t>((i*37+seed*13)^(i>>7));
    check(cuMemcpyHtoD(src.p,in.data(),in.size()));check(cuMemcpyHtoD(dst.p,out.data(),out.size()));
    CUfunction fn;check(cuModuleGetFunction(&fn,module.p,name));CUdeviceptr a=src.p+edge,b=dst.p+edge;
    void* args[]={&a,&b,&n};const uint32_t grid=shared?1:std::max(1u,(n/4+31)/32);
    check(cuLaunchKernel(fn,grid,1,1,shared?128:32,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());
    check(cuMemcpyDtoH(out.data(),dst.p,out.size()));check(cuMemcpyDtoH(after.data(),src.p,after.size()));
    if(in!=after)throw std::runtime_error(std::string(name)+" modified input");
    for(size_t i=0;i<out.size();i++){
        uint8_t expected=0xa5;
        if(i>=edge && i<edge+payload){size_t k=i-edge;
            if(shared){const size_t phase=k/2048,lane=(k%2048)/16,within=k%16;k=phase*2048+((lane+1)&127)*16+within;}
            expected=in[edge+k];
        }
        if(out[i]!=expected)throw std::runtime_error(std::string(name)+" mismatch n="+std::to_string(n)+" byte="+std::to_string(i));
        comparisons++;
    }launches++;
 };
 std::vector<uint32_t> lengths;for(uint32_t n=0;n<36;n++)lengths.push_back(n);
 for(uint32_t n:{63,64,65,127,128,129,131,255,256,257,511,512,513,1023,1024,1025,4097})lengths.push_back(n);
 for(const char* name:{"global_direct","global_view"})for(size_t skew:{0,16,32,48})for(uint32_t n:lengths)run(name,n,skew,n,false);
 for(const char* name:{"shared_direct","shared_view"})for(size_t skew:{0,16,32,48})for(uint32_t seed=0;seed<8;seed++)run(name,0,skew,seed,true);
 std::cout<<"BODY_GPU_PASS comparisons="<<comparisons<<" launches="<<launches<<" exact_source_ends=true block_partitions=true scalar_tail=true shared_peer_reads=true guards=true\n";
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
