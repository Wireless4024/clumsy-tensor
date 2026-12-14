// Independent CUDA-driver oracle. Build with -std=c++20 -ffp-contract=off.
// https://docs.nvidia.com/cuda/cuda-driver-api/
// Host std::fma is the single-rounding oracle; ordinary operators remain separate.
#include <cuda.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static void check(CUresult status) {
    if(status!=CUDA_SUCCESS) {const char* text=nullptr;cuGetErrorString(status,&text);throw std::runtime_error(text?text:"CUDA error");}
}
struct Buffer {
    CUdeviceptr p=0;size_t size;
    explicit Buffer(const std::vector<uint8_t>& data):size(data.size()) {
        check(cuMemAlloc(&p,std::max(size,size_t(1))));
        if(size)check(cuMemcpyHtoD(p,data.data(),size));
    }
    ~Buffer(){if(p)cuMemFree(p);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    std::vector<uint8_t> read() const {std::vector<uint8_t> data(size);if(size)check(cuMemcpyDtoH(data.data(),p,size));return data;}
};
static uint64_t comparisons=0,launches=0;
static uint64_t state=0x123456789abcdef0ULL;
static uint64_t next(){state^=state<<13;state^=state>>7;state^=state<<17;return state;}
template<class T> static T random_float() {
    if constexpr(sizeof(T)==4)return std::bit_cast<float>(uint32_t(next()));
    else return std::bit_cast<double>(next());
}
template<class T> static T expected(const std::string& op,T a,T b,T c) {
    if(op=="add"){return a+b;} if(op=="sub"){return a-b;} if(op=="mul"){return a*b;} if(op=="div"){return a/b;}
    if constexpr(std::is_floating_point_v<T>){if(op=="fma")return std::fma(a,b,c);if(op=="neg")return -a;}
    else {if(op=="and")return a&b;if(op=="or")return a|b;if(op=="xor")return a^b;if(op=="not")return ~a;if(op=="shl")return a<<b;if(op=="shr")return a>>b;}
    throw std::runtime_error("unknown op");
}
template<class T> static bool same(T a,T b) {
    if constexpr(std::is_floating_point_v<T>)if(std::isnan(a)&&std::isnan(b))return true;
    return std::memcmp(&a,&b,sizeof(T))==0;
}
template<class T> static std::vector<uint8_t> encode(const std::vector<T>& values,size_t prefix) {
    std::vector<uint8_t> data(prefix+values.size()*sizeof(T),0x5c);
    if(!values.empty()){std::memcpy(data.data()+prefix,values.data(),values.size()*sizeof(T));} return data;
}
template<class T> static void run(CUmodule module,const char* type,const std::vector<std::string>& ops) {
    std::vector<unsigned> lengths;for(unsigned n=0;n<=33;n++)lengths.push_back(n);
    for(unsigned n:{63,64,65,127,128,129,255,257,1023,1025,8193})lengths.push_back(n);
    for(const auto& op:ops){
        std::string name=op+"_"+type;CUfunction f;check(cuModuleGetFunction(&f,module,name.c_str()));
        for(unsigned n:lengths)for(size_t skew:{size_t(0),size_t(16)}){
            std::vector<T>a(n),b(n),c(n),want(n);
            for(unsigned i=0;i<n;i++) {
                if constexpr(std::is_floating_point_v<T>){a[i]=random_float<T>();b[i]=random_float<T>();c[i]=random_float<T>();}
                else {a[i]=T(next());b[i]=T(next());c[i]=T(next());if(op=="div")b[i]|=1;if(op=="shl"||op=="shr")b[i]&=31;}
            }
            if constexpr(std::is_floating_point_v<T>){
                const T zero=0,negzero=-T(0),inf=std::numeric_limits<T>::infinity(),tiny=std::numeric_limits<T>::denorm_min(),max=std::numeric_limits<T>::max(),eps=std::numeric_limits<T>::epsilon();
                const T aa[]={1+eps,max,zero,negzero,tiny,-tiny,inf,-inf,zero,negzero};
                const T bb[]={1-eps,2,inf,zero,T(0.5),T(0.5),zero,inf,zero,-T(1)};
                const T cc[]={-1,-max,1,negzero,tiny,-tiny,zero,inf,negzero,negzero};
                for(size_t i=0;i<std::min<size_t>(n,10);i++){a[i]=aa[i];b[i]=bb[i];c[i]=cc[i];}
            }
            for(unsigned i=0;i<n;i++)want[i]=expected(op,a[i],b[i],c[i]);
            size_t start=64+skew;auto ab=encode(a,start),bb=encode(b,start+16),cb=encode(c,start+32);
            std::vector<uint8_t> initial(start+n*sizeof(T)+64,0xa5);
            Buffer da(ab),db(bb),dc(cb),out(initial);
            CUdeviceptr pa=da.p+start,pb=db.p+start+16,pc=dc.p+start+32,pd=out.p+start;
            void* args[]={&pa,&pb,&pc,&pd,&n};unsigned lanes=16/sizeof(T),work=std::max({n/lanes,n%lanes,1u});
            check(cuLaunchKernel(f,(work+127)/128,1,1,128,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());launches++;
            auto got=out.read();
            for(unsigned i=0;i<n;i++) {T v;std::memcpy(&v,got.data()+start+i*sizeof(T),sizeof(T));
                if(!same(v,want[i])){throw std::runtime_error(name+" mismatch n="+std::to_string(n)+" i="+std::to_string(i));} comparisons++;
            }
            if(!std::equal(got.begin(),got.begin()+start,initial.begin())||!std::equal(got.begin()+start+n*sizeof(T),got.end(),initial.begin()+start+n*sizeof(T)))throw std::runtime_error(name+" guard corruption");
            if(da.read()!=ab||db.read()!=bb||dc.read()!=cb)throw std::runtime_error(name+" input changed");
        }
    }
}
static void half_override(CUmodule module) {
    CUfunction f;check(cuModuleGetFunction(&f,module,"half_override"));
    for(unsigned n:{0u,1u,7u,8u,9u,65543u}) {
        std::vector<uint16_t>a(n),b(n),want(n);
        for(unsigned i=0;i<n;i++) {
            a[i]=uint16_t(i);b[i]=uint16_t(i*7919+1234);
            __half_raw ar,br;ar.x=a[i];br.x=b[i];
            __half_raw result=__float2half_rn(__half2float(__half(ar))+__half2float(__half(br)));want[i]=result.x;
        }
        auto ab=encode(a,64),bb=encode(b,80);std::vector<uint8_t> initial(64+n*2+64,0xa5);
        Buffer da(ab),db(bb),out(initial);CUdeviceptr pa=da.p+64,pb=db.p+80,pc=0,pd=out.p+64;
        void*args[]={&pa,&pb,&pc,&pd,&n};unsigned work=std::max({n/8,n%8,1u});
        check(cuLaunchKernel(f,(work+127)/128,1,1,128,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());launches++;
        auto got=out.read();
        auto nan=[](uint16_t x){return (x&0x7c00)==0x7c00 && (x&0x3ff)!=0;};
        for(unsigned i=0;i<n;i++){uint16_t v;std::memcpy(&v,got.data()+64+i*2,2);if(v!=want[i]&&!(nan(v)&&nan(want[i])))throw std::runtime_error("half override mismatch");comparisons++;}
        if(!std::equal(got.begin(),got.begin()+64,initial.begin())||!std::equal(got.begin()+64+n*2,got.end(),initial.begin()+64+n*2))throw std::runtime_error("half guards");
        if(da.read()!=ab||db.read()!=bb)throw std::runtime_error("half source changed");
    }
}
int main(int argc,char**argv){
    if(argc!=2){std::cerr<<"usage: check-operators-cuda kernels.cubin\n";return 2;}
    CUcontext context=nullptr;CUmodule module=nullptr;
    try {
        check(cuInit(0));CUdevice device;check(cuDeviceGet(&device,0));check(cuCtxCreate(&context,nullptr,0,device));check(cuModuleLoad(&module,argv[1]));
        run<float>(module,"f32",{"add","sub","mul","div","neg","fma"});
        run<double>(module,"f64",{"add","sub","mul","div","neg","fma"});
        run<uint32_t>(module,"u32",{"add","sub","mul","div","and","or","xor","not","shl","shr"});
        half_override(module);
        check(cuModuleUnload(module));module=nullptr;check(cuCtxDestroy(context));context=nullptr;
        std::cout<<"OPERATORS_GPU_PASS comparisons="<<comparisons<<" launches="<<launches<<" fused_rounding=true edge_values=true guards=true inputs_preserved=true exact_ends=true\n";
        return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';if(module)cuModuleUnload(module);if(context)cuCtxDestroy(context);return 1;}
}
