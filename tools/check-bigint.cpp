// Exact native bigint checks and scalar/cooperative multiply-word measurements.
// Compile with -DUSE_HIP for HIP; otherwise use the CUDA Driver API.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef USE_HIP
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime_api.h>
using Module=hipModule_t;using Function=hipFunction_t;using Event=hipEvent_t;
void check(hipError_t r){if(r!=hipSuccess)throw std::runtime_error(hipGetErrorString(r));}
void init(){check(hipInit(0));check(hipSetDevice(0));char name[256];check(hipDeviceGetName(name,sizeof(name),0));std::cout<<"DEVICE HIP "<<name<<'\n';}
void load(Module* m,const char* file){check(hipModuleLoad(m,file));}
void unload(Module m){check(hipModuleUnload(m));}
uintptr_t alloc(size_t bytes){void* p;check(hipMalloc(&p,bytes));return reinterpret_cast<uintptr_t>(p);}
void release(uintptr_t p){check(hipFree(reinterpret_cast<void*>(p)));}
void upload(uintptr_t p,const void* v,size_t bytes){check(hipMemcpy(reinterpret_cast<void*>(p),v,bytes,hipMemcpyHostToDevice));}
void download(void* v,uintptr_t p,size_t bytes){check(hipMemcpy(v,reinterpret_cast<void*>(p),bytes,hipMemcpyDeviceToHost));}
void sync(){check(hipDeviceSynchronize());}
Function function(Module m,const char* name){Function f;check(hipModuleGetFunction(&f,m,name));return f;}
void launch(Function f,unsigned blocks,unsigned threads,void** args){check(hipModuleLaunchKernel(f,blocks,1,1,threads,1,1,0,nullptr,args,nullptr));}
void event_create(Event* e){check(hipEventCreate(e));}
void event_record(Event e){check(hipEventRecord(e,nullptr));}
float event_elapsed(Event a,Event b){check(hipEventSynchronize(b));float ms;check(hipEventElapsedTime(&ms,a,b));return ms;}
void event_destroy(Event e){check(hipEventDestroy(e));}
#else
#include <cuda.h>
using Module=CUmodule;using Function=CUfunction;using Event=CUevent;
CUcontext context;
void check(CUresult r){if(r!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(r,&s);throw std::runtime_error(s?s:"CUDA error");}}
void init(){check(cuInit(0));CUdevice d;check(cuDeviceGet(&d,0));check(cuCtxCreate(&context,nullptr,0,d));char name[256];check(cuDeviceGetName(name,sizeof(name),d));std::cout<<"DEVICE CUDA "<<name<<'\n';}
void load(Module* m,const char* file){check(cuModuleLoad(m,file));}
void unload(Module m){check(cuModuleUnload(m));check(cuCtxDestroy(context));}
uintptr_t alloc(size_t bytes){CUdeviceptr p;check(cuMemAlloc(&p,bytes));return p;}
void release(uintptr_t p){check(cuMemFree(p));}
void upload(uintptr_t p,const void* v,size_t bytes){check(cuMemcpyHtoD(p,v,bytes));}
void download(void* v,uintptr_t p,size_t bytes){check(cuMemcpyDtoH(v,p,bytes));}
void sync(){check(cuCtxSynchronize());}
Function function(Module m,const char* name){Function f;check(cuModuleGetFunction(&f,m,name));return f;}
void launch(Function f,unsigned blocks,unsigned threads,void** args){check(cuLaunchKernel(f,blocks,1,1,threads,1,1,0,nullptr,args,nullptr));}
void event_create(Event* e){check(cuEventCreate(e,0));}
void event_record(Event e){check(cuEventRecord(e,nullptr));}
float event_elapsed(Event a,Event b){check(cuEventSynchronize(b));float ms;check(cuEventElapsedTime(&ms,a,b));return ms;}
void event_destroy(Event e){check(cuEventDestroy(e));}
#endif
using Words=std::vector<uint32_t>;
constexpr uint32_t guard=0xdeadbeef;
size_t comparisons=0,launches=0;
struct Buffer {
    uintptr_t p;size_t words;
    explicit Buffer(size_t n):p(alloc(n*4)),words(n){}
    ~Buffer(){release(p);}
    Buffer(const Buffer&)=delete;
    void put(const Words& v){if(v.size()!=words)throw std::runtime_error("upload extent");upload(p,v.data(),words*4);}
    Words get(){Words v(words);download(v.data(),p,words*4);return v;}
};
void equal(const Words& got,const Words& expected,const std::string& label){
    if(got.size()!=expected.size())throw std::runtime_error(label+" extent");
    for(size_t i=0;i<got.size();i++){comparisons++;if(got[i]!=expected[i])throw std::runtime_error(label+" slot="+std::to_string(i)+" got="+std::to_string(got[i])+" want="+std::to_string(expected[i]));}
}
uint32_t random_word(uint32_t& s){s^=s<<13;s^=s>>17;s^=s<<5;return s;}
void run(Module m,const char* name,unsigned lanes,void** args){launch(function(m,name),1,lanes,args);sync();launches++;}

void basic_tests(Module module,unsigned lanes){
    uint32_t seed=0x13bca459;
    for(size_t n:{1u,3u,4u,5u,127u,128u,129u,132u,255u,256u,257u,2051u})for(unsigned pattern=0;pattern<4;pattern++){
        Words a(n+2,guard),b(n+2,guard);
        for(size_t i=0;i<n;i++){a[i+1]=pattern==0?UINT32_MAX:pattern==1?0:random_word(seed);b[i+1]=pattern<2?uint32_t(i==0):pattern==2?a[i+1]:random_word(seed);}
        Buffer lhs(n+2),rhs(n+2),out(n+2),flag(3);lhs.put(a);rhs.put(b);
        uintptr_t ap=lhs.p+4,bp=rhs.p+4,op=out.p+4,hp=flag.p+4;
        for(bool subtract:{false,true}){
            Words want(n+2,guard);uint64_t bit=0;
            for(size_t i=0;i<n;i++){
                uint64_t right=uint64_t(b[i+1])+bit;
                if(subtract){want[i+1]=uint32_t(uint64_t(a[i+1])-right);bit=uint64_t(a[i+1])<right;}
                else {uint64_t sum=uint64_t(a[i+1])+right;want[i+1]=uint32_t(sum);bit=sum>>32;}
            }
            out.put(Words(n+2,guard));flag.put(Words(3,guard));void* args[]={&ap,&bp,&op,&hp,&n};
            const char* name=subtract?"bigint_sub":"bigint_add";run(module,name,lanes,args);
            ::equal(out.get(),want,name);::equal(flag.get(),Words{guard,uint32_t(bit),guard},name);
        }
        int32_t order=0;for(size_t i=n;i>0;i--)if(a[i]!=b[i]){order=a[i]<b[i]?-1:1;break;}
        flag.put(Words(3,guard));void* args[]={&ap,&bp,&hp,&n};run(module,"bigint_compare",lanes,args);
        ::equal(flag.get(),Words{guard,uint32_t(order),guard},"compare");::equal(lhs.get(),a,"add/sub input");::equal(rhs.get(),b,"add/sub input");
    }
}

void product_tests(Module module,unsigned lanes){
    uint32_t seed=0x39a6b7cd;
    for(size_t n:{1u,2u,3u,4u,5u,31u,32u,33u,127u,128u,129u,132u,255u,256u,257u,2048u,2051u})for(unsigned pattern=0;pattern<7;pattern++){
        size_t stored=pattern==5?1:pattern==6?std::max(size_t(1),n-1):n,stride=(n+127)/128*128;
        Words a(stored+2,guard);
        for(size_t i=0;i<stored;i++)a[i+1]=pattern==0?0:pattern==1?UINT32_MAX:pattern==2?(i?0xaaaaaaaa:UINT32_MAX):
            pattern==3?(i==126?UINT32_MAX:i==127?0xaaaaaaaa:0):pattern==4?(i==254?UINT32_MAX:i==255?0xaaaaaaaa:0):random_word(seed);
        Buffer lhs(stored+2),out(stride+2),flag(lanes+2);lhs.put(a);
        for(uint32_t multiplier:{0u,1u,2u,3u,10u,1000000000u,0x80000000u,UINT32_MAX}){
            Words want(stride+2,guard);uint64_t carry=0;
            for(size_t i=0;i<n;i++){uint64_t product=uint64_t(i<stored?a[i+1]:0)*multiplier+carry;want[i+1]=uint32_t(product);carry=product>>32;}
            Words highs(lanes+2,uint32_t(carry));highs.front()=highs.back()=guard;
            out.put(Words(stride+2,guard));flag.put(Words(lanes+2,guard));
            uintptr_t ap=lhs.p+4,op=out.p+4,hp=flag.p+4;void* args[]={&ap,&op,&hp,&n,&stored,&multiplier};
            run(module,"bigint_mul_word",lanes,args);
            std::string label="mul n="+std::to_string(n)+" stored="+std::to_string(stored)+" m="+std::to_string(multiplier)+" pattern="+std::to_string(pattern);
            ::equal(out.get(),want,label);::equal(flag.get(),highs,label+" all-lane high");::equal(lhs.get(),a,label+" input");
        }
    }
}

void measure(Module module,unsigned lanes,size_t n,size_t count,uint32_t steps,bool profile){
    size_t stride=(n+127)/128*128;uint32_t multiplier=3,seed=0x741b392d;
    Words input(count*stride+2,guard),empty(count*stride+2,guard),want_high(count+2,guard);
    for(size_t j=0;j<count;j++)for(size_t i=0;i<n;i++)input[1+j*stride+i]=random_word(seed);
    Words want_a=input,want_b=empty;
    for(uint32_t step=0;step<steps;step++){
        Words& src=step%2?want_b:want_a;Words& dst=step%2?want_a:want_b;
        for(size_t j=0;j<count;j++){
            uint64_t carry=0;
            for(size_t i=0;i<n;i++){uint64_t product=uint64_t(src[1+j*stride+i])*multiplier+carry;dst[1+j*stride+i]=uint32_t(product);carry=product>>32;}
            want_high[j+1]=uint32_t(carry);
        }
    }
    Buffer a(input.size()),b(empty.size()),high(count+2);uintptr_t ap=a.p+4,bp=b.p+4,hp=high.p+4;
    void* args[]={&ap,&bp,&hp,&n,&stride,&count,&steps,&multiplier};
    Event start,end;event_create(&start);event_create(&end);
    Function scalar=function(module,"bigint_mul_word_scalar_chain"),cooperative=function(module,"bigint_mul_word_chain");
    std::vector<float> scalar_ms,cooperative_ms;
    const unsigned threads=count==1?lanes:128;
    // Alternate paired samples; every invocation restarts from the same input.
    for(unsigned sample=0;sample<(profile?1u:9u);sample++)for(unsigned turn=0;turn<2;turn++){
        bool coop=(turn+sample)%2;unsigned blocks=unsigned((count*(coop?lanes:1)+threads-1)/threads);
        a.put(input);b.put(empty);high.put(Words(count+2,guard));
        event_record(start);launch(coop?cooperative:scalar,blocks,threads,args);event_record(end);
        float ms=event_elapsed(start,end);launches++;
        ::equal(a.get(),want_a,"chain A");::equal(b.get(),want_b,"chain B");::equal(high.get(),want_high,"chain high");
        if(sample>1||profile)(coop?cooperative_ms:scalar_ms).push_back(ms);
    }
    auto median=[](std::vector<float> v){std::sort(v.begin(),v.end());return v[v.size()/2];};
    float scalar_time=median(scalar_ms),coop_time=median(cooperative_ms);
    std::cout<<std::setprecision(9)<<"MUL_WORD_TIMING width="<<n<<" stride="<<stride<<" lanes="<<lanes<<" count="<<count<<" steps="<<steps<<" threads="<<threads
        <<" scalar_ms="<<scalar_time<<" cooperative_ms="<<coop_time<<" ratio="<<coop_time/scalar_time<<" samples="<<scalar_ms.size();
    std::cout<<" scalar_samples_ms=";for(size_t i=0;i<scalar_ms.size();i++)std::cout<<(i?",":"")<<scalar_ms[i];
    std::cout<<" cooperative_samples_ms=";for(size_t i=0;i<cooperative_ms.size();i++)std::cout<<(i?",":"")<<cooperative_ms[i];std::cout<<'\n';
    event_destroy(start);event_destroy(end);
}

int main(int argc,char** argv){try{
    if(argc<3||argc>4)throw std::runtime_error("usage: check-bigint IMAGE 32|64 [--profile]");
    unsigned lanes=std::stoul(argv[2]);if(lanes!=32&&lanes!=64)throw std::runtime_error("native width");
#ifndef USE_HIP
    if(lanes!=32)throw std::runtime_error("CUDA fixture requires native width 32");
#endif
    bool profile=argc==4&&std::string(argv[3])=="--profile";if(argc==4&&!profile)throw std::runtime_error("unknown option");
    init();Module module;load(&module,argv[1]);
    {
        Buffer actual(1);actual.put(Words(1,guard));void* args[]={&actual.p};
        run(module,"bigint_native_width",1,args);
        if(actual.get()[0]!=lanes)throw std::runtime_error("requested width does not match the native artifact");
    }
    if(!profile){basic_tests(module,lanes);product_tests(module,lanes);}
    for(size_t n:profile?std::vector<size_t>{132}:std::vector<size_t>{128,132,256,257}){
        measure(module,lanes,n,1,1024,profile);
        measure(module,lanes,n,8192,1,profile);
    }
    if(!profile)measure(module,lanes,132,65536,1,false);
    std::cout<<"BIGINT_NATIVE_PASS lanes="<<lanes<<" comparisons="<<comparisons<<" launches="<<launches<<" profile="<<profile<<'\n';
    unload(module);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
