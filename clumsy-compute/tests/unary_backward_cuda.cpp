// Compute-only VJP validation against independent long-double analytic rules.
// Build: c++ -O2 -std=c++17 -I/usr/local/cuda/include THIS.cpp -lcuda -o OUTPUT
// Run: OUTPUT target/unary-backward/device/activation.cubin
// CUDA Driver API: https://docs.nvidia.com/cuda/cuda-driver-api/
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

void check(CUresult r){if(r!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(r,&s);throw std::runtime_error(s?s:"CUDA error");}}
struct Context {CUdevice d;Context(){check(cuInit(0));check(cuDeviceGet(&d,0));CUcontext c;check(cuDevicePrimaryCtxRetain(&c,d));check(cuCtxSetCurrent(c));}~Context(){cuDevicePrimaryCtxRelease(d);}};
struct Buffer {CUdeviceptr p;explicit Buffer(size_t n){check(cuMemAlloc(&p,std::max(n,size_t(1))));}~Buffer(){cuMemFree(p);}Buffer(const Buffer&)=delete;};
struct Module {CUmodule p;explicit Module(const char* path){check(cuModuleLoad(&p,path));}~Module(){cuModuleUnload(p);}};
template<class T,class U>T bits(U x){static_assert(sizeof(T)==sizeof(U));T y;std::memcpy(&y,&x,sizeof(y));return y;}
enum Format {F32,F64,F16,BF16,E4M3,E5M2};
size_t width(Format f){return f==F64?8:f==F32?4:f==F16||f==BF16?2:1;}
const char* name(Format f){return f==F32?"f32":f==F64?"f64":f==F16?"f16":f==BF16?"bf16":f==E4M3?"e4m3":"e5m2";}
long double decode(uint64_t b,Format f){
 if(f==F64)return bits<double>(b);if(f==F32)return bits<float>(uint32_t(b));
 if(f==F16)return __half2float(bits<__half>(uint16_t(b)));
 if(f==BF16)return __bfloat162float(bits<__nv_bfloat16>(uint16_t(b)));
 unsigned m=f==E4M3?b&7:b&3,e=f==E4M3?(b>>3)&15:(b>>2)&31;
 long double x;
 if((f==E4M3&&e==15&&m==7)||(f==E5M2&&e==31&&m!=0))x=NAN;
 else if(f==E5M2&&e==31)x=INFINITY;
 else if(e==0)x=std::ldexp((long double)m,f==E4M3?-9:-16);
 else x=std::ldexp(1.L+(long double)m/(f==E4M3?8:4),int(e)-(f==E4M3?7:15));
 return std::copysign(x,(b&128)?-1.L:1.L);
}
uint64_t encode(long double x,Format f){
 if(f==F64)return bits<uint64_t>(double(x));if(f==F32)return bits<uint32_t>(float(x));
 if(f==F16)return bits<uint16_t>(__double2half(double(x)));
 if(f==BF16)return bits<uint16_t>(__double2bfloat16(double(x)));
 throw std::runtime_error("FP8 inputs use exhaustive raw encodings");
}
long double slope(unsigned op,unsigned variant,long double x){
 if(op==0||op==23||op==24)return 1;if(op==1)return -1;if(op==25)return 0.75L;if(op==26)return 1.L/0.75L;
 if(std::isnan(x))return x;
 if(op==2)return x>0?1:x<0?-1:0;
 if(op==3)return 2*x;if(op==4)return 3*x*x;if(op==5)return x>0?1:0;
 if(op>=6&&op<=9)return 0;
 if(op==10)return 1.L/(2*std::sqrt(x));
 if(op==11)return -0.5L/(x*std::sqrt(x));
 if(op==12)return -(1.L/x)/x;
 if(op==13)return std::exp(x);
 if(op==14)return x<0?NAN:1.L/x;
 if(op==19)return std::cos(x);if(op==20)return -std::sin(x);
 // Bound Powf's existing real-domain rule rejects negative fractional powers,
 // including -infinity (libm pow itself has a different infinity convention).
 if(op==21)return x<0?NAN:2.5L*std::pow(x,1.5L);if(op==22)return 3*x*x;
 if(std::isinf(x))return op==15||op==17?0:(x>0?1:-0.L);
 if(op==17){long double h=std::exp(-std::abs(x)),a=2*h/(1+h*h);return a*a;}
 if(op==18&&variant==0){long double c=1/std::sqrt(2*std::acos(-1.L));return 0.5L*std::erfc(-x/std::sqrt(2.L))+x*std::exp(-x*x/2)*c;}
 long double z=x,k=1;
 if(op==18&&variant==2){z=1.702L*x;k=1.702L;}
 else if(op==18){long double c=2*std::sqrt(2/std::acos(-1.L));z=c*(x+0.044715L*x*x*x);k=c*(1+3*0.044715L*x*x);}
 long double t=std::exp(-std::abs(z)),r=1/(1+t),s=(x>=0?1:t)*r;
 return op==15?t*r*r:s+x*k*t*r*r;
}

uint64_t comparisons=0,launches=0;
void run(Module& module,Format f,unsigned op,unsigned variant,const std::vector<uint64_t>& source,size_t offset=0){
 Format gf=f==F64?F64:F32;size_t w=width(f),gw=width(gf),n=source.size(),prefix=64+offset*gw;
 std::vector<uint8_t> input(64+n*w,0x6b),seeds(64+n*gw,0x3c),initial(prefix+n*gw+64,0x5a);
 std::vector<long double> gs(n);
 for(size_t i=0;i<n;i++){
  std::memcpy(input.data()+32+i*w,&source[i],w);
  // Nonlinear activation seeds include sign, zero and tiny values. Remaining
  // rules use one, keeping IEEE operation-order exceptions separately tested.
  const long double choices[]={-2,0,1e-12L,1,4};gs[i]=decode(encode(op>=15&&op<=18?choices[i%5]:1,gf),gf);
  uint64_t g=encode(gs[i],gf);std::memcpy(seeds.data()+32+i*gw,&g,gw);
 }
 Buffer a(input.size()),g(seeds.size()),b(initial.size());
 check(cuMemcpyHtoD(a.p,input.data(),input.size()));check(cuMemcpyHtoD(g.p,seeds.data(),seeds.size()));check(cuMemcpyHtoD(b.p,initial.data(),initial.size()));
 CUdeviceptr ap=a.p+32,gp=g.p+32,bp=b.p+prefix;uint8_t v=variant;
 void* args[]={&ap,&gp,&bp,&n,&op,&v};CUfunction fn;
 check(cuModuleGetFunction(&fn,module.p,(std::string("vjp_")+name(f)).c_str()));
 check(cuLaunchKernel(fn,37,1,1,128,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());launches++;
  std::vector<uint8_t> actual(initial.size()),unchanged(input.size()),unchanged_seeds(seeds.size());
  check(cuMemcpyDtoH(actual.data(),b.p,actual.size()));check(cuMemcpyDtoH(unchanged.data(),a.p,input.size()));
  if(input!=unchanged)throw std::runtime_error("input modified");
  check(cuMemcpyDtoH(unchanged_seeds.data(),g.p,seeds.size()));
  if(seeds!=unchanged_seeds)throw std::runtime_error("cotangent modified");
 if(!std::equal(initial.begin(),initial.begin()+prefix,actual.begin())||!std::equal(initial.end()-64,initial.end(),actual.end()-64))throw std::runtime_error("output canary");
 for(size_t i=0;i<n;i++){
  auto x=decode(source[i],f);auto factor=slope(op,variant,x);
  long double r=decode(encode(factor,gf),gf)*gs[i];r=decode(encode(r,gf),gf);
  uint64_t ab=0;std::memcpy(&ab,actual.data()+prefix+i*gw,gw);long double y=decode(ab,gf);
  bool ok=std::isnan(r)?std::isnan(y):std::isinf(r)?y==r:std::isfinite(y);
  if(ok&&std::isfinite(r)){
   long double tol=gf==F64?5e-13L:(op>=15&&op<=18?(variant==0&&op!=18?std::ldexp(1.L,-10):5e-6L):3e-6L);
   if(op==18&&(variant==1||variant==2))tol=std::ldexp(1.L,-10);
   ok=std::abs(y-r)<=tol*std::max(1.L,std::abs(r));
   bool accurate=(op==18?variant==0:variant==1);
   // Do not let an absolute tolerance hide erased representable tails.
   if(accurate&&op>=15&&op<=18&&std::abs(r)>=2*decode(1,gf)&&std::abs(r)<1e-8L)
    ok=ok&&y!=0&&std::signbit(y)==std::signbit(r)&&std::abs(y-r)<=std::abs(r)*5e-4L+4*decode(1,gf);
  }
  if(!ok){std::cerr<<name(f)<<" op="<<op<<" variant="<<variant<<" x="<<double(x)<<" g="<<double(gs[i])<<" actual="<<double(y)<<" expected="<<double(r)<<"\n";throw std::runtime_error("VJP mismatch");}
  comparisons++;
 }
}
int main(int argc,char** argv){try{
 if(argc!=2)throw std::runtime_error("usage: unary_backward_cuda CUBIN");
 Context context;Module module(argv[1]);
 for(Format f:{F32,F64,F16,BF16,E4M3,E5M2}){
  std::vector<uint64_t> source;
  if(f>=F16){for(uint64_t i=0;i<(width(f)==2?65536:256);i++)source.push_back(i);}
  else {
   for(int i=0;i<8193;i++)source.push_back(encode(-16.L+32.L*i/8192,f));
   for(long double x:{-100.L,-88.L,-87.L,-52.L,-32.L,-20.L,-11.L,-10.7L,-10.5L,-8.L,-0.L,0.L,8.L,20.L,32.L,52.L,87.L,88.L,100.L})source.push_back(encode(x,f));
    for(long double x:{(long double)NAN,(long double)INFINITY,-(long double)INFINITY})source.push_back(encode(x,f));
    // Cover raw exponents, subnormals and extreme finite values, not only the
    // ordinary activation interval. Narrow formats already exhaust all encodings.
    uint64_t state=0xa0c4e71f93825b6dULL;
    for(unsigned i=0;i<4096;i++){state^=state<<13;state^=state>>7;state^=state<<17;source.push_back(f==F32?uint32_t(state):state);}
    const uint64_t sign=f==F32?0x80000000ULL:0x8000000000000000ULL;
    const uint64_t largest=f==F32?0x7f7fffffULL:0x7fefffffffffffffULL;
    const uint64_t edges[]={1,2,3,sign|1,sign|2,sign|3,largest,sign|largest};
    for(uint64_t b:edges)source.push_back(b);
  }
  for(unsigned op=0;op<=26;op++){
   if((op==19||op==20)&&f!=F32&&f!=F64)continue;
   unsigned variants=op==18?3:op>=15&&op<=17?2:1;
   for(unsigned v=0;v<variants;v++){
    run(module,f,op,v,source);
    if(op>=15&&op<=18)for(size_t n:{size_t(0),size_t(1),size_t(3),size_t(17)})
     run(module,f,op,v,std::vector<uint64_t>(source.begin(),source.begin()+std::min(n,source.size())),1);
   }
  }
  std::cout<<"VJP_FORMAT_PASS "<<name(f)<<" inputs="<<source.size()<<'\n';
 }
 std::cout<<"COMPUTE_CUDA_VJP_PASS comparisons="<<comparisons<<" launches="<<launches<<" configured_unswitch=true guards=true\n";
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
