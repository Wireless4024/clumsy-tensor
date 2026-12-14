// CUDA Driver API correctness tests for tools/execution-kernels.rs.
// https://docs.nvidia.com/cuda/cuda-driver-api/
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void check(CUresult result) {
    if(result != CUDA_SUCCESS) {
        const char* text = nullptr;
        cuGetErrorString(result, &text);
        throw std::runtime_error(text ? text : "CUDA failure");
    }
}
struct Context {
    CUcontext value{};
    Context() { check(cuInit(0)); CUdevice device; check(cuDeviceGet(&device, 0)); check(cuCtxCreate(&value, nullptr, 0, device)); }
    ~Context() { if(value) cuCtxDestroy(value); }
};
struct Module {
    CUmodule value{};
    explicit Module(const char* file) { check(cuModuleLoad(&value, file)); }
    ~Module() { if(value) cuModuleUnload(value); }
};
struct Buffer {
    CUdeviceptr pointer{};
    size_t bytes;
    explicit Buffer(size_t n): bytes(n) { check(cuMemAlloc(&pointer, n)); }
    ~Buffer() { if(pointer) cuMemFree(pointer); }
    Buffer(const Buffer&) = delete;
    void put(const std::vector<uint8_t>& data) { if(data.size()!=bytes) throw std::runtime_error("upload extent"); check(cuMemcpyHtoD(pointer, data.data(), bytes)); }
    std::vector<uint8_t> get() const { std::vector<uint8_t> data(bytes); check(cuMemcpyDtoH(data.data(), pointer, bytes)); return data; }
};
struct Dim { unsigned x, y, z; };
uint64_t comparisons = 0, launches = 0;
void launch(Module& m, const char* name, Dim grid, Dim block, void** args) {
    CUfunction f;
    check(cuModuleGetFunction(&f, m.value, name));
    check(cuLaunchKernel(f, grid.x, grid.y, grid.z, block.x, block.y, block.z, 0, nullptr, args, nullptr));
    check(cuCtxSynchronize());
    ++launches;
}
size_t volume(Dim d) { return size_t(d.x)*d.y*d.z; }
void require(bool good, const std::string& message) { if(!good) throw std::runtime_error(message); }
void equal_bytes(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, const char* label) {
    require(a==b, label);
}
void query_tests(Module& m) {
    const std::array<std::array<Dim,2>,5> shapes = {{
        {{{1,1,1},{1,1,1}}}, {{{7,1,1},{32,1,1}}}, {{{3,2,2},{8,3,2}}},
        {{{2,3,2},{16,2,2}}}, {{{5,1,1},{1024,1,1}}}
    }};
    for(const auto& shape: shapes) {
        const Dim grid=shape[0], block=shape[1];
        const size_t threads=volume(grid)*volume(block);
        std::vector<uint8_t> expected(64+threads*14*8+64, 0xa5);
        Buffer output(expected.size()); output.put(expected);
        CUdeviceptr p=output.pointer+64;
        void* args[]={&p};
        launch(m, "coordinates", grid, block, args);
        for(unsigned bz=0;bz<grid.z;++bz) for(unsigned by=0;by<grid.y;++by) for(unsigned bx=0;bx<grid.x;++bx)
        for(unsigned tz=0;tz<block.z;++tz) for(unsigned ty=0;ty<block.y;++ty) for(unsigned tx=0;tx<block.x;++tx) {
            const size_t local=tx+size_t(block.x)*(ty+size_t(block.y)*tz);
            const size_t ordinal=(bx+size_t(grid.x)*(by+size_t(grid.y)*bz))*volume(block)+local;
            const std::array<uint64_t,14> row={tx,ty,tz,bx,by,bz,block.x,block.y,block.z,grid.x,grid.y,grid.z,
                uint64_t(bx)*block.x+tx,uint64_t(grid.x)*block.x};
            std::memcpy(expected.data()+64+ordinal*14*8,row.data(),row.size()*8);
            comparisons+=row.size();
        }
        equal_bytes(output.get(),expected,"coordinate/guard mismatch");
        if(grid.y==1 && grid.z==1 && block.y==1 && block.z==1) {
            for(const char* name: {"index_port","index_direct"}) {
                std::vector<uint8_t> reference(64+threads*2*8+64,0xa5);
                Buffer result(reference.size()); result.put(reference);
                CUdeviceptr q=result.pointer+64; void* pairargs[]={&q};
                launch(m,name,grid,block,pairargs);
                for(size_t i=0;i<threads;++i) {
                    const std::array<uint64_t,2> pair={i,threads};
                    std::memcpy(reference.data()+64+i*16,pair.data(),16);
                    comparisons+=2;
                }
                equal_bytes(result.get(),reference,"index/stride mismatch");
            }
        }
    }
}
void loop_tests(Module& m) {
    const std::array<std::array<unsigned,2>,5> shapes={{{1,1},{1,32},{3,7},{5,128},{2,512}}};
    std::vector<size_t> lengths;
    for(size_t n=0;n<34;++n) lengths.push_back(n);
    for(size_t n: {63u,64u,65u,127u,128u,129u,255u,256u,257u,4099u,65539u}) lengths.push_back(n);
    for(const char* name: {"scalar_add","scalar_direct","packet_add"}) for(const auto& shape:shapes)
    for(size_t n:lengths) for(size_t skew:{0u,16u}) {
        const size_t prefix=64+skew;
        std::vector<uint8_t> a(prefix+n*4,0x5c), b(prefix+n*4,0x6d), expected(prefix+n*4+64,0xa5);
        for(size_t i=0;i<n;++i) {
            const float x=float(int(i%127)-63)*0.25f, y=float(int(i%59)-29)*0.5f, z=x+y;
            std::memcpy(a.data()+prefix+i*4,&x,4); std::memcpy(b.data()+prefix+i*4,&y,4);
            std::memcpy(expected.data()+prefix+i*4,&z,4);
        }
        Buffer aa(a.size()),bb(b.size()),dd(expected.size()); aa.put(a); bb.put(b);
        dd.put(std::vector<uint8_t>(expected.size(),0xa5));
        CUdeviceptr ap=aa.pointer+prefix,bp=bb.pointer+prefix,dp=dd.pointer+prefix;
        void* args[]={&ap,&bp,&dp,&n};
        launch(m,name,{shape[0],1,1},{shape[1],1,1},args);
        equal_bytes(dd.get(),expected,(std::string(name)+" data/guard mismatch, n="+std::to_string(n)).c_str());
        equal_bytes(aa.get(),a,"modified input A"); equal_bytes(bb.get(),b,"modified input B");
        comparisons+=n;
    }
}
int main(int argc,char** argv) {
    try {
        static_assert(sizeof(size_t)==8);
        require(argc==2,"usage: check-execution-cuda CUBIN");
        Context context; Module module(argv[1]); query_tests(module); loop_tests(module);
        std::cout<<"EXECUTION_GPU_PASS comparisons="<<comparisons<<" launches="<<launches
            <<" xyz_queries=true x_only_linear=true multi_block=true serial_launch=true packet_tails=true exact_input_ends=true guards=true\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
