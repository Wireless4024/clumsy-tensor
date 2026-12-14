// Execute real selected arity images against the existing independent fixtures.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef CLUMSY_HIP
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime_api.h>
using Module=hipModule_t;using Function=hipFunction_t;using Event=hipEvent_t;
static void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
#else
#include <cuda.h>
using Module=CUmodule;using Function=CUfunction;using Event=CUevent;
static void check(CUresult e){if(e!=CUDA_SUCCESS){const char*s=nullptr;cuGetErrorString(e,&s);throw std::runtime_error(s?s:"CUDA error");}}
#endif
using U64=std::uint64_t;using U32=std::uint32_t;using Bytes=std::vector<std::uint8_t>;
struct Buffer {
    U64 p=0;std::size_t size;
    explicit Buffer(std::size_t bytes):size(std::max(bytes,std::size_t(1))){
#ifdef CLUMSY_HIP
        void*value=nullptr;check(hipMalloc(&value,size));p=reinterpret_cast<U64>(value);
#else
        CUdeviceptr value=0;check(cuMemAlloc(&value,size));p=value;
#endif
    }
    ~Buffer(){
#ifdef CLUMSY_HIP
        hipFree(reinterpret_cast<void*>(p));
#else
        cuMemFree(p);
#endif
    }
    void upload(const void*value,std::size_t bytes){
#ifdef CLUMSY_HIP
        check(hipMemcpy(reinterpret_cast<void*>(p),value,bytes,hipMemcpyHostToDevice));
#else
        check(cuMemcpyHtoD(p,value,bytes));
#endif
    }
    Bytes fetch(){Bytes value(size);
#ifdef CLUMSY_HIP
        check(hipMemcpy(value.data(),reinterpret_cast<void*>(p),size,hipMemcpyDeviceToHost));
#else
        check(cuMemcpyDtoH(value.data(),p,size));
#endif
        return value;
    }
};
struct Binary {U64 lhs,rhs,output,len,layout;U32 axes[5][6];};
static_assert(sizeof(Binary)==160);
Function function(Module module,const std::string&name){Function f;
#ifdef CLUMSY_HIP
    check(hipModuleGetFunction(&f,module,name.c_str()));
#else
    check(cuModuleGetFunction(&f,module,name.c_str()));
#endif
    return f;
}
void launch(Function f,Binary&args){void*parameters[]={&args};
#ifdef CLUMSY_HIP
    check(hipModuleLaunchKernel(f,1,1,1,128,1,1,0,nullptr,parameters,nullptr));
#else
    check(cuLaunchKernel(f,1,1,1,128,1,1,0,nullptr,parameters,nullptr));
#endif
}
void sync(){
#ifdef CLUMSY_HIP
    check(hipDeviceSynchronize());
#else
    check(cuCtxSynchronize());
#endif
}
float benchmark(Function f,Binary&args){Event start,end;
#ifdef CLUMSY_HIP
    check(hipEventCreate(&start));check(hipEventCreate(&end));
#else
    check(cuEventCreate(&start,0));check(cuEventCreate(&end,0));
#endif
    for(unsigned i=0;i<3;++i)launch(f,args);sync();std::vector<float> samples;
    for(unsigned sample=0;sample<5;++sample){float elapsed;
#ifdef CLUMSY_HIP
        check(hipEventRecord(start,nullptr));
#else
        check(cuEventRecord(start,nullptr));
#endif
        for(unsigned i=0;i<20;++i)launch(f,args);
#ifdef CLUMSY_HIP
        check(hipEventRecord(end,nullptr));check(hipEventSynchronize(end));check(hipEventElapsedTime(&elapsed,start,end));
#else
        check(cuEventRecord(end,nullptr));check(cuEventSynchronize(end));check(cuEventElapsedTime(&elapsed,start,end));
#endif
        samples.push_back(elapsed/20);
    }
#ifdef CLUMSY_HIP
    check(hipEventDestroy(start));check(hipEventDestroy(end));
#else
    check(cuEventDestroy(start));check(cuEventDestroy(end));
#endif
    std::sort(samples.begin(),samples.end());return samples[2];
}
struct Fixture {U32 limbs,count;std::vector<Bytes> a,b,expected[3];};
Fixture read(const char*path){std::ifstream file(path,std::ios::binary);if(!file)throw std::runtime_error("fixture open");
    char magic[4];Fixture f;file.read(magic,4);file.read(reinterpret_cast<char*>(&f.limbs),4);file.read(reinterpret_cast<char*>(&f.count),4);
    if(std::memcmp(magic,"CDA1",4)||!(f.limbs==3||f.limbs==15)||f.count!=96)throw std::runtime_error("fixture header");
    const std::size_t bytes=4*(f.limbs+1);
    for(U32 i=0;i<f.count;++i)for(auto*column:{&f.a,&f.b,&f.expected[0],&f.expected[1],&f.expected[2]}){
        Bytes value(bytes);file.read(reinterpret_cast<char*>(value.data()),bytes);column->push_back(value);}
    if(!file)throw std::runtime_error("fixture truncated");return f;
}
std::size_t comparisons=0,checks=0;
void equal(const Bytes&actual,const Bytes&expected,const std::string&label){if(actual.size()!=expected.size())throw std::runtime_error(label+" size");
    for(std::size_t i=0;i<actual.size();++i){++comparisons;if(actual[i]!=expected[i])throw std::runtime_error(label+" byte "+std::to_string(i));}}
void run(Module module,const Fixture&f,bool timing,const char*backend,const std::string&filter){
    const std::size_t bytes=4*(f.limbs+1);const std::string tag=f.limbs==3?"decimal128":"decimal512";
    for(unsigned layout=0;layout<2;++layout){const std::size_t span=layout?7*17+12:f.count;
        Buffer a(128+span*bytes),b(128+span*bytes),out(128+f.count*bytes);
        Bytes av(a.size,0xa5),bv(b.size,0xa5),want(out.size,0x5a);
        for(std::size_t i=0;i<f.count;++i){std::size_t at=layout?(i/12)*17+i%12:i;
            std::memcpy(av.data()+64+at*bytes,f.a[i].data(),bytes);std::memcpy(bv.data()+64+at*bytes,f.b[i].data(),bytes);}
        a.upload(av.data(),av.size());b.upload(bv.data(),bv.size());
        const U64 axes[]={8,12,17,1,17,1};Buffer metadata(sizeof(axes));metadata.upload(axes,sizeof(axes));
        Binary args{a.p+64,b.p+64,out.p+64,f.count,layout?((U64(1)<<63)|2):0,{}};
        if(layout)std::memcpy(&args.axes[0][0],&metadata.p,8);
        const char*ops[]={"add","sub","mul"};
        for(unsigned op=0;op<3;++op){const std::string name="clumsy_"+std::string(ops[op])+"_"+tag+(layout?"_strided":"_contiguous");
            if(!filter.empty()&&filter!=name)continue;
            std::fill(want.begin(),want.end(),0x5a);out.upload(want.data(),want.size());const auto fn=function(module,name);
            launch(fn,args);sync();++checks;
            for(std::size_t i=0;i<f.count;++i)std::memcpy(want.data()+64+i*bytes,f.expected[op][i].data(),bytes);
            equal(out.fetch(),want,name);equal(a.fetch(),av,name+" lhs");equal(b.fetch(),bv,name+" rhs");
            if(timing){const auto milliseconds=benchmark(fn,args);equal(out.fetch(),want,name+" timed");
                std::cout<<"{\"backend\":\""<<backend<<"\",\"kernel\":\""<<name<<"\",\"count\":"<<f.count<<",\"milliseconds\":"<<milliseconds<<"}\n";}
        }
    }
}
int main(int argc,char**argv){try{if(argc<4)throw std::runtime_error("image cases128 cases512 [--benchmark] [kernel]");
    bool timing=false;std::string filter;for(int i=4;i<argc;++i){if(std::string(argv[i])=="--benchmark")timing=true;else filter=argv[i];}
#ifdef CLUMSY_HIP
    check(hipInit(0));check(hipSetDevice(0));Module module;check(hipModuleLoad(&module,argv[1]));const char*backend="hip";
#else
    check(cuInit(0));CUdevice device;check(cuDeviceGet(&device,0));CUcontext context;check(cuCtxCreate(&context,nullptr,0,device));
    Module module;check(cuModuleLoad(&module,argv[1]));const char*backend="cuda";
#endif
    run(module,read(argv[2]),timing,backend,filter);run(module,read(argv[3]),timing,backend,filter);
    if(checks!=(filter.empty()?12:1))throw std::runtime_error("unexpected execution coverage");
    std::cout<<"{\"backend\":\""<<backend<<"\",\"correctness_launches\":"<<checks<<",\"byte_comparisons\":"<<comparisons<<",\"passed\":true}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
