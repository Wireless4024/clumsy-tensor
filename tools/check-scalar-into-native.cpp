// Focused execution of the actual selected production arity images.
#include <stdexcept>
#ifdef CLUMSY_HIP
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime_api.h>
using Module=hipModule_t;
static void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
#else
#include <cuda.h>
using Module=CUmodule;
static void check(CUresult e){if(e!=CUDA_SUCCESS){const char*s=nullptr;cuGetErrorString(e,&s);throw std::runtime_error(s?s:"CUDA error");}}
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using U64=std::uint64_t;using U32=std::uint32_t;
static std::size_t launches=0,comparisons=0;
struct Buffer {
    U64 p=0;std::size_t size;
    explicit Buffer(std::size_t n):size(std::max(n,std::size_t(1))){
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
    void upload(const void*data,std::size_t n){
#ifdef CLUMSY_HIP
        check(hipMemcpy(reinterpret_cast<void*>(p),data,n,hipMemcpyHostToDevice));
#else
        check(cuMemcpyHtoD(p,data,n));
#endif
    }
    std::vector<std::uint8_t> fetch(){std::vector<std::uint8_t> data(size);
#ifdef CLUMSY_HIP
        check(hipMemcpy(data.data(),reinterpret_cast<void*>(p),size,hipMemcpyDeviceToHost));
#else
        check(cuMemcpyDtoH(data.data(),p,size));
#endif
        return data;
    }
};
struct Unary {U64 input,output,len,layout;U32 axes[4][6];};
struct Binary {U64 lhs,rhs,output,len,layout;U32 axes[5][6];};
struct Fma {U64 a,b,c,output,len,tag;U32 axes[6][6];U32 policy,padding;};
static_assert(sizeof(Unary)==128&&sizeof(Binary)==160&&sizeof(Fma)==200);
void launch(Module module,const std::string&name,void*packet){void*params[]={packet};
#ifdef CLUMSY_HIP
    hipFunction_t fn;check(hipModuleGetFunction(&fn,module,name.c_str()));
    check(hipModuleLaunchKernel(fn,1,1,1,128,1,1,0,nullptr,params,nullptr));check(hipDeviceSynchronize());
#else
    CUfunction fn;check(cuModuleGetFunction(&fn,module,name.c_str()));
    check(cuLaunchKernel(fn,1,1,1,128,1,1,0,nullptr,params,nullptr));check(cuCtxSynchronize());
#endif
    ++launches;
}
void equal(const std::vector<std::uint8_t>&got,const std::vector<std::uint8_t>&want,const std::string&label){
    if(got.size()!=want.size())throw std::runtime_error(label+" size");
    for(std::size_t i=0;i<got.size();++i){++comparisons;if(got[i]!=want[i])throw std::runtime_error(label+" byte "+std::to_string(i));}
}
template<class T> void put(std::vector<std::uint8_t>&data,std::size_t offset,T value){std::memcpy(data.data()+offset,&value,sizeof(T));}
void metadata(U32*words,U64 pointer){std::memcpy(words,&pointer,8);}
struct Shape {U64 rows,cols,row,col;bool strided;};
const Shape shapes[]={{0,1,1,1,false},{1,1,1,1,false},{1,17,17,1,false},{1,257,257,1,false},
    {3,17,19,1,true},{17,3,1,19,true},{3,17,0,1,true}};
void decimals(Module module,unsigned words,const std::string&tag){
    const std::size_t bytes=words*4;
    for(const auto&s:shapes){std::size_t n=s.rows*s.cols,span=s.rows?((s.rows-1)*s.row+(s.cols-1)*s.col+1):0;
        std::vector<U64> axes={s.rows,s.cols,s.row,s.col};Buffer metadata_buffer(axes.size()*8);metadata_buffer.upload(axes.data(),axes.size()*8);
        Buffer input(64+(span+1)*bytes+64),other(64+(span+1)*bytes+64),output(64+n*bytes+64);
        std::vector<std::uint8_t> a(input.size,0xa5),b(other.size,0xa5),want(output.size,0x5a);
        for(unsigned op=0;op<3;++op){
            for(std::size_t i=0;i<span;++i)for(unsigned w=0;w<words;++w){
                U32 av=op==0?U32((i+1)*0x81234567u+w*0x10203u):(w==0?U32(i*10+1):0);
                U32 bv=w==0?2:0;put(a,64+i*bytes+w*4,av);put(b,64+i*bytes+w*4,bv);
            }
            input.upload(a.data(),a.size());other.upload(b.data(),b.size());std::fill(want.begin(),want.end(),0x5a);output.upload(want.data(),want.size());
            std::string name="clumsy_"+std::string(op==0?"identity_":op==1?"add_":"udiv_")+tag+(s.strided?"_strided":"_contiguous");
            if(op==1){
                std::vector<U64> ab={s.rows,s.cols,s.row,s.col,s.row,s.col};Buffer ab_axes(ab.size()*8);ab_axes.upload(ab.data(),ab.size()*8);
                Binary args{input.p+64,other.p+64,output.p+64,n,s.strided?((U64(1)<<63)|2):0,{}};
                if(s.strided)metadata(&args.axes[0][0],ab_axes.p);launch(module,name,&args);
            }else{
                Unary args{input.p+64,output.p+64,n,s.strided?((U64(1)<<63)|2):0,{}};
                if(s.strided)metadata(&args.axes[0][0],metadata_buffer.p);
                if(op==0)launch(module,name,&args);
                else{std::vector<std::uint8_t> packet(sizeof(Unary)+bytes,0);std::memcpy(packet.data(),&args,sizeof(args));put(packet,sizeof(Unary),U32(2));launch(module,name,packet.data());}
            }
            for(std::size_t i=0;i<n;++i){std::size_t at=(i/s.cols)*s.row+(i%s.cols)*s.col;
                if(op==0)std::memcpy(want.data()+64+i*bytes,a.data()+64+at*bytes,bytes);
                else{for(unsigned w=0;w<words;++w)put(want,64+i*bytes+w*4,U32(0));
                    put(want,64+i*bytes,U32(op==1?at*10+3:(at*10+1)*5));if(op==2)put(want,64+i*bytes+(words-1)*4,U32(1));}
            }
            equal(output.fetch(),want,name);equal(input.fetch(),a,name+" input");equal(other.fetch(),b,name+" rhs");
        }
    }
}
template<class T> void floats(Module module,const std::string&tag){
    for(std::size_t n:{0u,1u,17u,257u}){
        Buffer a(64+(n+1)*sizeof(T)+64),b(a.size),c(a.size),out(64+n*sizeof(T)+64);
        std::vector<std::uint8_t> av(a.size,0xa5),bv(b.size,0xa5),cv(c.size,0xa5),want(out.size,0x5a);
        for(std::size_t i=0;i<n;++i){put(av,64+i*sizeof(T),T(i)/T(4));put(bv,64+i*sizeof(T),T(0.5));put(cv,64+i*sizeof(T),T(0.25));}
        a.upload(av.data(),av.size());b.upload(bv.data(),bv.size());c.upload(cv.data(),cv.size());
        for(unsigned op=0;op<3;++op){std::fill(want.begin(),want.end(),0x5a);out.upload(want.data(),want.size());std::string name;
            if(op==0){name="clumsy_add_"+tag+"_contiguous";Binary args{a.p+64,b.p+64,out.p+64,n,0,{}};launch(module,name,&args);}
            else if(op==1){name="clumsy_fma_"+tag;Fma args{a.p+64,b.p+64,c.p+64,out.p+64,n,0,{},0,0};launch(module,name,&args);}
            else{name="clumsy_udiv_"+tag+"_contiguous";Unary args{a.p+64,out.p+64,n,0,{}};std::vector<std::uint8_t> packet(136,0);std::memcpy(packet.data(),&args,128);put(packet,128,T(2));launch(module,name,packet.data());}
            for(std::size_t i=0;i<n;++i){T x=T(i)/T(4);T value=op==0?x+T(0.5):op==1?std::fma(x,T(0.5),T(0.25)):x/T(2);put(want,64+i*sizeof(T),value);}
            equal(out.fetch(),want,name);
        }
        equal(a.fetch(),av,tag+" input");equal(b.fetch(),bv,tag+" multiplier");equal(c.fetch(),cv,tag+" addend");
    }
}
template<class T> void strided_fma(Module module,const std::string&tag){
    const std::size_t n=51,span=55;
    Buffer a(128+span*sizeof(T)),b(128+17*sizeof(T)),c(128+3*sizeof(T)),out(128+n*sizeof(T));
    std::vector<std::uint8_t> av(a.size,0xa5),bv(b.size,0xa5),cv(c.size,0xa5),want(out.size,0x5a);
    for(std::size_t i=0;i<span;++i)put(av,64+i*sizeof(T),T(i+1)/T(4));
    for(std::size_t i=0;i<17;++i)put(bv,64+i*sizeof(T),T(i+1)/T(8));
    for(std::size_t i=0;i<3;++i)put(cv,64+i*sizeof(T),T(i+1)/T(4));
    a.upload(av.data(),av.size());b.upload(bv.data(),bv.size());c.upload(cv.data(),cv.size());out.upload(want.data(),want.size());
    const U64 axes[]={3,17,19,1,0,1,1,0};Buffer metadata_buffer(sizeof(axes));metadata_buffer.upload(axes,sizeof(axes));
    Fma args{a.p+64,b.p+64,c.p+64,out.p+64,n,(U64(1)<<63)|2,{},0,0};
    metadata(&args.axes[0][0],metadata_buffer.p);
    const std::string name="clumsy_fma_"+tag;launch(module,name,&args);
    for(std::size_t i=0;i<n;++i){std::size_t row=i/17,col=i%17;
        put(want,64+i*sizeof(T),std::fma(T(row*19+col+1)/T(4),T(col+1)/T(8),T(row+1)/T(4)));}
    equal(out.fetch(),want,name+" strided");equal(a.fetch(),av,name+" input");
    equal(b.fetch(),bv,name+" multiplier");equal(c.fetch(),cv,name+" addend");
}
int main(int argc,char**argv){try{if(argc!=2)throw std::runtime_error("expected image path");
#ifdef CLUMSY_HIP
    check(hipInit(0));check(hipSetDevice(0));hipDeviceProp_t property;check(hipGetDeviceProperties(&property,0));const char*device_name=property.name;
    Module module;check(hipModuleLoad(&module,argv[1]));const char*backend="hip";
#else
    check(cuInit(0));CUdevice device;check(cuDeviceGet(&device,0));char device_name[256];check(cuDeviceGetName(device_name,sizeof(device_name),device));
    CUcontext context;check(cuCtxCreate(&context,nullptr,0,device));Module module;check(cuModuleLoad(&module,argv[1]));const char*backend="cuda";
#endif
    decimals(module,4,"decimal128");decimals(module,16,"decimal512");floats<float>(module,"f32");floats<double>(module,"f64");
    strided_fma<float>(module,"f32");strided_fma<double>(module,"f64");
    std::cout<<"{\"backend\":\""<<backend<<"\",\"device\":\""<<device_name<<"\",\"launches\":"<<launches<<",\"byte_comparisons\":"<<comparisons<<",\"passed\":true}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
