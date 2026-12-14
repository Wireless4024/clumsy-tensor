// Standalone compute fixture verifier; no Tensor/NN dependency.
// c++ -O2 -std=c++17 -I/usr/local/cuda/include THIS.cpp -lcuda -o OUTPUT
// OUTPUT activation.cubin path/to/math-oracles [nvidia.cubin]
// Driver API: https://docs.nvidia.com/cuda/cuda-driver-api/
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

void check(CUresult code) {
    if (code!=CUDA_SUCCESS) {const char* text=nullptr;cuGetErrorString(code,&text);throw std::runtime_error(text?text:"CUDA failure");}
}
struct Context {
    CUdevice device;
    Context() {check(cuInit(0));check(cuDeviceGet(&device,0));CUcontext ctx;
        check(cuDevicePrimaryCtxRetain(&ctx,device));check(cuCtxSetCurrent(ctx));}
    ~Context() {cuDevicePrimaryCtxRelease(device);}
};
struct Module {
    CUmodule value;
    explicit Module(const char* path) {check(cuModuleLoad(&value,path));}
    ~Module() {cuModuleUnload(value);}
    CUfunction function(const std::string& name) {CUfunction f;check(cuModuleGetFunction(&f,value,name.c_str()));return f;}
};
struct Allocation {
    CUdeviceptr value;
    explicit Allocation(size_t n) {check(cuMemAlloc(&value,std::max(size_t(1),n)));}
    ~Allocation() {cuMemFree(value);}
};
template<class T,class U>T bits(U x) {static_assert(sizeof(T)==sizeof(U));T y;std::memcpy(&y,&x,sizeof(y));return y;}
enum class Format {F32,F64,BF16,F16};
size_t width(Format f) {return f==Format::F32?4:f==Format::F64?8:2;}
const char* suffix(Format f) {return f==Format::F32?"f32":f==Format::F64?"f64":f==Format::BF16?"bf16":"f16";}
double decode(uint64_t x,Format f) {
    if (f==Format::F32)return bits<float>(uint32_t(x));
    if (f==Format::F64)return bits<double>(x);
    if (f==Format::BF16)return __bfloat162float(bits<__nv_bfloat16>(uint16_t(x)));
    return __half2float(bits<__half>(uint16_t(x)));
}
uint64_t encode(double x,Format f) {
    if (f==Format::F32)return bits<uint32_t>(float(x));
    if (f==Format::F64)return bits<uint64_t>(x);
    if (f==Format::BF16)return bits<uint16_t>(__double2bfloat16(x));
    return bits<uint16_t>(__double2half(x));
}
uint64_t distance(uint64_t a,uint64_t b) {return a>b?a-b:b-a;}
double reference(double x,const std::string& name) {
    if (std::isnan(x))return x;
    if (name=="tanh")return std::tanh(x);
    double z=x;
    if (name=="gelu_full")return x==-INFINITY?-0.0:(0.5*x)*std::erfc(-x/std::sqrt(2.));
    if (name=="gelu_tanh")z=2*std::sqrt(2/std::acos(-1.))*(x+0.044715*x*x*x);
    if (name=="gelu_quick")z=1.702*x;
    double t=std::exp(-std::abs(z));
    if (name=="sigmoid")return (x>=0?1:t)/(1+t);
    return x==-INFINITY?-0.0:(x>=0?x:x*t)/(1+t);
}
std::vector<uint64_t> run(Module& m,const std::string& name,Format format,const std::vector<uint64_t>& input,size_t offset=0) {
    const size_t w=width(format),n=input.size(),prefix=64+offset*w;
    std::vector<uint8_t> in(64+n*w,0x6b),out(prefix+n*w+64,0x5a);
    for (size_t i=0;i<n;++i)std::memcpy(in.data()+32+i*w,&input[i],w);
    Allocation a(in.size()),b(out.size());check(cuMemcpyHtoD(a.value,in.data(),in.size()));check(cuMemcpyHtoD(b.value,out.data(),out.size()));
    CUdeviceptr src=a.value+32,dst=b.value+prefix;size_t count=n;void* args[]={&src,&dst,&count};
    check(cuLaunchKernel(m.function(name),(unsigned)std::max(size_t(1),std::min(size_t(304),(n+255)/256)),1,1,256,1,1,0,nullptr,args,nullptr));
    check(cuCtxSynchronize());check(cuMemcpyDtoH(out.data(),b.value,out.size()));
    for (size_t i=0;i<prefix;++i)if(out[i]!=0x5a)throw std::runtime_error("prefix guard: "+name);
    for (size_t i=prefix+n*w;i<out.size();++i)if(out[i]!=0x5a)throw std::runtime_error("suffix guard: "+name);
    std::vector<uint8_t> unchanged(in.size());check(cuMemcpyDtoH(unchanged.data(),a.value,in.size()));
    if(in!=unchanged)throw std::runtime_error("input modified: "+name);
    std::vector<uint64_t> result(n,0);for(size_t i=0;i<n;++i)std::memcpy(&result[i],out.data()+prefix+i*w,w);
    return result;
}
void verify_native(Module& m,Format f,const std::vector<uint64_t>& input) {
    for (const std::string name:{"gelu_full","gelu_tanh","gelu_quick","sigmoid","silu","tanh"}) {
        auto result=run(m,name+"_"+suffix(f),f,input);uint64_t max_steps=0;double max_abs=0;
        for(size_t i=0;i<input.size();++i) {
            double x=decode(input[i],f),y=decode(result[i],f),r=reference(x,name);
            bool pass;
            if(std::isnan(r))pass=std::isnan(y);
            else if(std::isinf(r)||r==0)pass=y==r&&std::signbit(y)==std::signbit(r);
            else if(f==Format::BF16||f==Format::F16) {
                uint64_t steps=distance(result[i],encode(r,f));
                if(std::abs(r)<std::ldexp(1.,-20))pass=std::isfinite(y)&&std::abs(y-r)<=std::ldexp(1.,-20);
                else {pass=std::isfinite(y)&&steps<=2;max_steps=std::max(max_steps,steps);}
            } else {
                double budget=std::ldexp(1.,-10)*(name=="sigmoid"||name=="tanh"?1:std::max(1.,std::abs(x)));
                pass=std::isfinite(y)&&std::abs(y-r)<=budget;max_abs=std::max(max_abs,std::abs(y-r));
            }
            if(name=="sigmoid"&&!std::isnan(x))pass=pass&&y>=0&&y<=1;
            if(name=="tanh"&&!std::isnan(x))pass=pass&&y>=-1&&y<=1;
            if(!pass)throw std::runtime_error(name+" "+suffix(f)+" input="+std::to_string(x)+" bits="+std::to_string(input[i])+" actual="+std::to_string(y)+" reference="+std::to_string(r));
        }
        std::cout<<"NATIVE_PASS "<<name<<" "<<suffix(f)<<" n="<<input.size()<<" max_normal_steps="<<max_steps<<" max_abs="<<max_abs<<'\n';
    }
}
void oracle(Module& m,const std::string& directory,const std::string& op,unsigned budget,bool bounded=false) {
    std::ifstream file(directory+"/"+op+"-f32.bin",std::ios::binary);std::vector<uint8_t> raw((std::istreambuf_iterator<char>(file)),{});
    if(raw.size()<8||std::memcmp(raw.data(),"ACTV\x20\0\0\0",8)||(raw.size()-8)%17)throw std::runtime_error("invalid oracle "+op);
    std::vector<uint64_t> in;std::vector<size_t> rows;
    for(size_t p=8;p<raw.size();p+=17){uint32_t b;std::memcpy(&b,raw.data()+p,4);
        if(bounded&&!(std::abs(bits<float>(b))<=87.f))continue;
        in.push_back(b);rows.push_back(p);}
    auto out=run(m,op+(bounded?"_bounded_accurate_f32":"_accurate_f32"),Format::F32,in);uint64_t maximum=0;
    for(size_t i=0;i<in.size();++i){uint32_t expected;std::memcpy(&expected,raw.data()+rows[i]+8,4);auto kind=raw[rows[i]+16];
        double y=decode(out[i],Format::F32),r=decode(expected,Format::F32);auto error=distance(out[i],expected);
        bool ok=kind==0?std::isnan(y):kind==1?out[i]==expected:std::isfinite(y)&&y!=0&&std::signbit(y)==std::signbit(r)&&error<=budget;
        if(!ok)throw std::runtime_error("accurate oracle "+op+" input bits="+std::to_string(in[i])+" error="+std::to_string(error));
        if(kind==2)maximum=std::max(maximum,error);
    }
    std::cout<<"ACCURATE_ORACLE_PASS "<<op<<" bounded="<<bounded<<" n="<<in.size()<<" max_ulp="<<maximum<<'\n';
    if(bounded){auto direct=run(m,op+"_bounded_f32",Format::F32,in);
        auto general=run(m,op+"_f32",Format::F32,in);
        if(direct!=general)throw std::runtime_error("native bounded mismatch: "+op);}
}
void timing(Module& m,Module& nvidia) {
    const size_t n=4194304;std::vector<float> input(n);uint32_t state=0x6914835;
    for(auto& v:input){state^=state<<13;state^=state>>17;state^=state<<5;v=-8+16*float(state>>8)/16777216.f;}
    Allocation a(n*4),b(n*4);check(cuMemcpyHtoD(a.value,input.data(),n*4));CUstream stream;check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    auto measure=[&](Module& mod,const std::string& symbol,bool reference) {
        CUfunction f=mod.function(symbol);size_t count=n,dims=0;CUdeviceptr info=0;
        void* ours[]={&a.value,&b.value,&count};void* theirs[]={&count,&dims,&info,&a.value,&b.value};
        auto launch=[&](){check(cuLaunchKernel(f,304,1,1,256,1,1,0,stream,reference?theirs:ours,nullptr));};
        for(int i=0;i<100;++i)launch();check(cuStreamSynchronize(stream));
        check(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_GLOBAL));for(int i=0;i<256;++i)launch();
        CUgraph graph;check(cuStreamEndCapture(stream,&graph));CUgraphExec exec;check(cuGraphInstantiateWithFlags(&exec,graph,0));
        CUevent start,end;check(cuEventCreate(&start,0));check(cuEventCreate(&end,0));std::vector<float> samples;
        for(int i=0;i<9;++i){check(cuEventRecord(start,stream));check(cuGraphLaunch(exec,stream));check(cuEventRecord(end,stream));check(cuEventSynchronize(end));float ms;check(cuEventElapsedTime(&ms,start,end));samples.push_back(ms*1000/256);}
        std::sort(samples.begin(),samples.end());std::cout<<"TIME_US "<<symbol<<" n="<<n<<" median="<<samples[4]<<'\n';
        cuEventDestroy(start);cuEventDestroy(end);cuGraphExecDestroy(exec);cuGraphDestroy(graph);
    };
    for(const std::string op:{"gelu","silu","tanh"}) {
        measure(m,op=="gelu"?"gelu_tanh_f32":op+"_f32",false);
        if(op!="gelu")measure(m,op+"_accurate_f32",false);
        measure(nvidia,"nvidia_"+op,true);
    }
    cuStreamDestroy(stream);
}
int main(int argc,char** argv) {
    try {
        if(argc<3||argc>4)throw std::runtime_error("expected activation.cubin oracle-directory [nvidia.cubin]");
        Context context;Module module(argv[1]);
        for(Format f:{Format::BF16,Format::F16}){std::vector<uint64_t> input(65536);for(size_t i=0;i<input.size();++i)input[i]=i;verify_native(module,f,input);}
        for(Format f:{Format::F32,Format::F64}){
            std::vector<uint64_t> input;for(int i=-16384;i<=16384;++i)input.push_back(encode(double(i)/512,f));
            for(double v:{-0.,0.,double(INFINITY),double(-INFINITY),std::numeric_limits<double>::quiet_NaN(),1e100,-1e100})input.push_back(encode(v,f));
            uint64_t state=0x734214e;for(int i=0;i<8192;++i){state^=state<<13;state^=state>>7;state^=state<<17;input.push_back(f==Format::F32?uint32_t(state):state);}
            verify_native(module,f,input);
        }
        for(const std::string op:{"sigmoid","silu","tanh"})oracle(module,argv[2],op,op=="silu"?3:2);
        for(const std::string op:{"sigmoid","silu"})oracle(module,argv[2],op,op=="silu"?3:2,true);
        for(Format f:{Format::F32})for(size_t n:{0,1,3,4,5,17,257})for(size_t off:{0,1,3}) {
            std::vector<uint64_t> input(n);for(size_t i=0;i<n;++i)input[i]=encode(-8+16*double(i)/std::max(size_t(1),n),f);
            for(const std::string op:{"gelu_bounded"}) {
                auto output=run(module,op+"_"+suffix(f),f,input,off);
                for(size_t i=0;i<n;++i)if(!std::isfinite(decode(output[i],f)))throw std::runtime_error("bounded nonfinite");
            }
        }
        std::cout<<"BOUNDED_MATH_GUARDS_PASS formats=1 lengths=7 offsets=3 variants=1\n";
        for(Format f:{Format::F32,Format::F64}) {
            const uint64_t sign=uint64_t(1)<<(width(f)*8-1),inf=encode(INFINITY,f),quiet=f==Format::F32?1ull<<22:1ull<<51;
            std::vector<uint64_t> input={0,1,sign,sign|1,encode(1.5,f),encode(-1.5,f),inf,sign|inf};
            for(uint64_t i=1;i<4096;++i)for(auto flags:{uint64_t(0),sign,quiet,sign|quiet})input.push_back(inf|flags|i);
            auto neg=run(module,"neg_bits_"+std::string(suffix(f)),f,input),abs=run(module,"abs_bits_"+std::string(suffix(f)),f,input);
            for(size_t i=0;i<input.size();++i){
                const auto magnitude=input[i]&~sign;
                if(magnitude>inf ? (neg[i]&~sign)<=inf : neg[i]!=(input[i]^sign))throw std::runtime_error("wide neg: "+std::string(suffix(f)));
                if(abs[i]!=magnitude)throw std::runtime_error("abs bit-preservation: "+std::string(suffix(f)));
            }
        }
        std::cout<<"BIT_CONTRACT_PASS\n";
        std::vector<uint64_t> roots={0,0x80000000,1,0x7fffff,0x800000,0x3f800000,0xbf800000,0x7f7fffff,0x7f800000,0xff800000,0x7f800001};
        uint32_t state=0x153abacf;for(int i=0;i<8192;++i){state^=state<<13;state^=state>>17;state^=state<<5;roots.push_back(state);}
        for(const std::string name:{"sqrt","rsqrt"}){
            auto out=run(module,name+"_approx_f32",Format::F32,roots);uint64_t maximum=0;
            for(size_t i=0;i<roots.size();++i){double x=decode(roots[i],Format::F32);
                double r=name=="sqrt"?std::sqrt(x):1/std::sqrt(x),y=decode(out[i],Format::F32);
                bool ok;if(std::isnan(r))ok=std::isnan(y);
                else if(r==0||std::isinf(r))ok=y==r&&std::signbit(y)==std::signbit(r);
                else{uint64_t d=distance(out[i],encode(r,Format::F32));maximum=std::max(maximum,d);ok=std::isfinite(y)&&d<=3;}
                if(!ok)throw std::runtime_error("approx root contract: "+name);
            }
            std::cout<<"NVVM_ROOT_PASS "<<name<<" n="<<roots.size()<<" max_ulp="<<maximum<<'\n';
        }
        if(argc==4){Module reference(argv[3]);timing(module,reference);}
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
