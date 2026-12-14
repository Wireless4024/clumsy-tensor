// Independent integer-half and F32-working BF16 references for production kernels.
// CUDA driver API: https://docs.nvidia.com/cuda/cuda-driver-api/
// Build: g++ -std=c++20 -O2 -ffp-contract=off -I/usr/local/cuda/include tools/check-narrow-fma-cuda.cpp -lcuda -o target/narrow-fma-foundation/check-cuda
#include <cuda.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
void check(CUresult r){if(r!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(r,&s);throw std::runtime_error(s?s:"CUDA error");}}
struct Context{CUcontext p{};Context(){check(cuInit(0));CUdevice d;check(cuDeviceGet(&d,0));check(cuCtxCreate(&p,nullptr,0,d));}~Context(){if(p)cuCtxDestroy(p);}};
struct Module{CUmodule p{};explicit Module(const char* path){check(cuModuleLoad(&p,path));}~Module(){if(p)cuModuleUnload(p);}};
struct Buffer{CUdeviceptr p{};explicit Buffer(const std::vector<uint8_t>& v){check(cuMemAlloc(&p,v.size()));check(cuMemcpyHtoD(p,v.data(),v.size()));}~Buffer(){if(p)cuMemFree(p);}Buffer(const Buffer&)=delete;};
using I=__int128;using U=unsigned __int128;
bool nanh(uint16_t x){return (x&0x7fff)>0x7c00;}
I units(uint16_t x){unsigned e=(x>>10)&31;I m=x&1023;I u=e?((1024+m)<<(e-1)):m;return (x&0x8000)?-u:u;}
U rounded(U x,unsigned shift){U q=x>>shift,r=x&((U(1)<<shift)-1),h=U(1)<<(shift-1);return q+(r>h||(r==h&&(q&1)));}
uint16_t hfma(uint16_t a,uint16_t b,uint16_t c){
    auto inf=[](uint16_t x){return (x&0x7fff)==0x7c00;};auto zero=[](uint16_t x){return (x&0x7fff)==0;};uint16_t sign=(a^b)&0x8000;
    if(nanh(a)||nanh(b)||nanh(c)||(inf(a)&&zero(b))||(inf(b)&&zero(a)))return 0x7e00;
    if(inf(a)||inf(b))return inf(c)&&((c^sign)&0x8000)?0x7e00:uint16_t(sign|0x7c00);
    if(inf(c))return c;
    I x=units(a)*units(b)+units(c)*I(U(1)<<24);if(!x)return (a^b)&c&0x8000;
    sign=x<0?0x8000:0;U v=x<0?-x:x;unsigned top=0;for(U t=v;t>>=1;)top++;
    int e=int(top)-48;if(e < -14)return sign|uint16_t(rounded(v,24));
    U m=rounded(v,top-10);if(m==2048){m=1024;e++;}if(e>15)return sign|0x7c00;
    return sign|uint16_t((e+15)<<10)|uint16_t(m-1024);
}
float half_value(uint16_t x){__half_raw h;h.x=x;return __half2float(__half(h));}
uint16_t half_round(float x){return static_cast<__half_raw>(__float2half_rn(x)).x;}
float bf(uint16_t x){return std::bit_cast<float>(uint32_t(x)<<16);}
uint16_t bf_round(float x){uint32_t b=std::bit_cast<uint32_t>(x);return std::isnan(x)?0x7fc0:uint16_t((b+0x7fff+((b>>16)&1))>>16);}
uint16_t fp8_half(uint8_t x,bool e4){
    uint16_t sign=uint16_t(x&128)<<8;unsigned v=x&127;if(!e4)return sign|(v<<8);if(v==127)return 0x7e00;
    unsigned e=v>>3,m=v&7;if(e)return sign|((e+8)<<10)|(m<<7);if(!m)return sign;
    unsigned top=31-std::countl_zero(m);return sign|((top+6)<<10)|((m<<(10-top))&1023);
}
uint8_t fp8_round(uint16_t h,bool e4){
    if(nanh(h))return 127;
    uint8_t sign=(h>>8)&128,max=e4?126:123;double v=std::abs(double(half_value(h)));
    if(v>=half_value(fp8_half(max,e4)))return sign|max;
    unsigned lo=0,hi=max;while(hi-lo>1){unsigned m=(lo+hi)/2;if(half_value(fp8_half(m,e4))<=v)lo=m;else hi=m;}
    double a=v-half_value(fp8_half(lo,e4)),b=half_value(fp8_half(hi,e4))-v;return sign|((a<b||(a==b&&!(lo&1)))?lo:hi);
}
struct Format{const char* name;unsigned kind,bytes,lanes;}; // 0 half, 1 BF16, 2 E4M3, 3 E5M2
bool nan(unsigned x,unsigned kind){return kind==0?nanh(x):kind==1?(x&32767)>32640:kind==2?(x&127)==127:(x&127)>124;}
unsigned expected(const Format& f,unsigned op,unsigned a,unsigned b,unsigned c){
    unsigned sign=f.bytes==2?32768:128;if(op==5)return a^sign;if(op==6)return a&~sign;
    if(f.kind==1){float x=bf(a),y=bf(b),z=bf(c),r;
        switch(op){case 1:r=std::fma(x,1.0f,y);break;case 2:r=std::fma(y,-1.0f,x);break;case 3:r=std::fma(x,y,-0.0f);break;case 4:r=x/y;break;default:r=std::fma(x,y,z);break;}return bf_round(r);}
    bool e4=f.kind==2;uint16_t x=f.kind==0?a:fp8_half(a,e4),y=f.kind==0?b:fp8_half(b,e4),z=f.kind==0?c:fp8_half(c,e4),r;
    switch(op){case 1:r=hfma(x,0x3c00,y);break;case 2:r=hfma(y,0xbc00,x);break;case 3:r=hfma(x,y,0x8000);break;case 4:r=half_round(half_value(x)/half_value(y));break;default:r=hfma(x,y,z);break;}
    return f.kind==0?r:fp8_round(r,e4);
}
uint64_t comparisons=0,launches=0;
uint16_t random16(uint64_t& x){x^=x<<13;x^=x>>7;x^=x<<17;return x;}
std::vector<uint8_t> download(const Buffer& b,size_t n){std::vector<uint8_t> v(n);check(cuMemcpyDtoH(v.data(),b.p,n));return v;}
unsigned get(const std::vector<uint8_t>& v,size_t i,unsigned bytes){return v[i]|(bytes==2?unsigned(v[i+1])<<8:0);}
void put(std::vector<uint8_t>& v,size_t i,unsigned x,unsigned bytes){v[i]=x;if(bytes==2)v[i+1]=x>>8;}
void run(Module& module,const Format& f,const std::string& prefix_name=""){
    const std::string name=prefix_name+f.name;const unsigned operations=prefix_name.empty()?8:1;
    CUfunction kernel;check(cuModuleGetFunction(&kernel,module.p,name.c_str()));
    for(unsigned n:{0u,1u,2u,3u,7u,8u,15u,16u,17u,31u,32u,33u,129u,1025u,65537u})for(unsigned prefix:{16u,32u}){
        unsigned stored=f.bytes*f.lanes,stridebytes=((n*stored+15)/16+1)*16,stride=stridebytes/stored;
        std::vector<uint8_t> a(prefix+size_t(n)*stored,0x5c),b(a.size(),0x6d),c(a.size(),0x7e);
        uint64_t seed=0x9e3779b97f4a7c15ULL;
        for(size_t i=0;i<size_t(n)*f.lanes;i++){
            unsigned aa=i&65535,bb=random16(seed),cc=random16(seed);
            if(i<16){static const uint16_t ah[16]={0,0x8000,1,0x8001,0x3ff,0x400,0x3c01,0x7bff,0x7c00,0xfc00,0x7c01,0x7e00,0x3c00,0x3bff,0x3555,0xfbff};
                aa=ah[i];bb=ah[(i+5)%16];cc=ah[(i+9)%16];
                if(i==6){aa=f.kind==1?0x7f20:0x3c01;bb=f.kind==1?0x3f82:0x3e00;cc=f.kind==1?1:0x8001;}
                if(f.bytes==1){static const uint8_t e[16]={0,128,1,129,7,8,56,60,123,124,125,126,127,251,252,255};aa=e[i];bb=e[(i+5)%16];cc=e[(i+9)%16];}}
            put(a,prefix+i*f.bytes,aa,f.bytes);put(b,prefix+i*f.bytes,bb,f.bytes);put(c,prefix+i*f.bytes,cc,f.bytes);
        }
        std::vector<uint8_t> init(prefix+size_t(stridebytes)*operations+32,0xa5);Buffer da(a),db(b),dc(c),dd(init);
        CUdeviceptr ap=da.p+prefix,bp=db.p+prefix,cp=dc.p+prefix,dp=dd.p+prefix;
        void* args[]={&ap,&bp,&cp,&dp,&n,&stride};unsigned width=16/stored,work=std::max({n/width,n%width,1u});
        check(cuLaunchKernel(kernel,(work+127)/128,1,1,128,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());launches++;
        auto actual=download(dd,init.size());auto want=init;
        for(unsigned op=0;op<operations;op++)for(size_t i=0;i<size_t(n)*f.lanes;i++){
            unsigned x=get(a,prefix+i*f.bytes,f.bytes),y=get(b,prefix+i*f.bytes,f.bytes),z=get(c,prefix+i*f.bytes,f.bytes),e=expected(f,op,x,y,z);
            size_t at=prefix+size_t(op)*stridebytes+i*f.bytes;unsigned got=get(actual,at,f.bytes);
            if(got!=e && !(op!=5&&op!=6&&nan(got,f.kind)&&nan(e,f.kind)))throw std::runtime_error(std::string(f.name)+" op="+std::to_string(op)+" n="+std::to_string(n)+" lane="+std::to_string(i)+" got="+std::to_string(got)+" expected="+std::to_string(e)+" a="+std::to_string(x)+" b="+std::to_string(y)+" c="+std::to_string(z));
            put(want,at,got,f.bytes);comparisons++;
        }
        if(actual!=want||download(da,a.size())!=a||download(db,b.size())!=b||download(dc,c.size())!=c)throw std::runtime_error("guard/source mutation");
    }
}
int main(int argc,char** argv){
    try{if(argc!=2)throw std::runtime_error("usage: check-narrow-fma-cuda kernels.cubin");Context context;Module module(argv[1]);
        for(const Format& f:std::vector<Format>{{"half",0,2,1},{"bfloat",1,2,1},{"e4",2,1,1},{"e5",3,1,1},{"half2",0,2,2},{"bfloat2",1,2,2},{"e4x2",2,1,2},{"e5x2",3,1,2},{"e4x4",2,1,4},{"e5x4",3,1,4}}){run(module,f);run(module,f,"fma_");run(module,f,"packet_");}
        std::cout<<"NARROW_FMA_GPU_PASS comparisons="<<comparisons<<" launches="<<launches<<" exact_half_oracle=true bf16_f32_working=true tails=true guards=true sources_preserved=true\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
