// Independent CPU expectations for the ported warp, tile and ring kernels.
// CUDA Driver API usage follows tools/check-memory-copy-cuda.cpp.
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
void check(CUresult r){if(r!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(r,&s);throw std::runtime_error(s?s:"CUDA failure");}}
struct Context{CUcontext p{};Context(){check(cuInit(0));CUdevice d;check(cuDeviceGet(&d,0));check(cuCtxCreate(&p,nullptr,0,d));}~Context(){if(p)cuCtxDestroy(p);}};
struct Module{CUmodule p{};explicit Module(const char* file){check(cuModuleLoad(&p,file));}~Module(){if(p)cuModuleUnload(p);}};
struct Buffer{CUdeviceptr p{};size_t bytes;explicit Buffer(size_t n):bytes(std::max(size_t(1),n)){check(cuMemAlloc(&p,bytes));}~Buffer(){if(p)cuMemFree(p);}Buffer(const Buffer&)=delete;};
uint64_t comparisons=0,launches=0;
template<class T> void upload(Buffer& b,const std::vector<T>& v){if(!v.empty())check(cuMemcpyHtoD(b.p,v.data(),v.size()*sizeof(T)));}
template<class T> std::vector<T> download(const Buffer& b,size_t n){std::vector<T> v(n);if(n)check(cuMemcpyDtoH(v.data(),b.p,n*sizeof(T)));return v;}
template<class T> void equal(const std::vector<T>& got,const std::vector<T>& expected,const std::string& label){
 if(got.size()!=expected.size())throw std::runtime_error(label+" extent");
 for(size_t i=0;i<got.size();i++){if(got[i]!=expected[i])throw std::runtime_error(label+" mismatch at "+std::to_string(i)+" got="+std::to_string(got[i])+" expected="+std::to_string(expected[i]));comparisons++;}
}
void launch(Module& m,const char* name,void** args,unsigned x=32,unsigned y=1,unsigned z=1){CUfunction f;check(cuModuleGetFunction(&f,m.p,name));check(cuLaunchKernel(f,1,1,1,x,y,z,0,nullptr,args,nullptr));check(cuCtxSynchronize());launches++;}

void bigint_tests(Module& m){
 uint32_t seed=0x13bca459;
 auto random=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
 for(size_t n:{1u,3u,4u,5u,127u,128u,129u,255u,256u,257u,2048u,2051u})for(unsigned pattern=0;pattern<4;pattern++){
  std::vector<uint32_t> a(n),b(n);
  for(size_t i=0;i<n;i++){a[i]=pattern==0?UINT32_MAX:pattern==1?0:random();b[i]=pattern<2?uint32_t(i==0):pattern==2?a[i]:random();}
  Buffer lhs(n*4),rhs(n*4),out((n+2)*4),flag(4);upload(lhs,a);upload(rhs,b);
  for(bool sub:{false,true})for(bool fixed:{false,true}){
   if(fixed&&n!=128)continue;
   std::vector<uint32_t> expected(n+2,0xdeadbeef);uint64_t bit=0;
   for(size_t i=0;i<n;i++){
    uint64_t r=uint64_t(b[i])+bit;
    if(sub){expected[i+1]=uint32_t(uint64_t(a[i])-r);bit=uint64_t(a[i])<r;}
    else{uint64_t sum=uint64_t(a[i])+r;expected[i+1]=uint32_t(sum);bit=sum>>32;}
   }
   for(unsigned backing=0;backing<(fixed&&!sub?2u:1u);backing++){
    upload(out,std::vector<uint32_t>(n+2,0xdeadbeef));check(cuMemsetD8(flag.p,0xa5,4));
    CUdeviceptr destination=out.p+4;void* args[]={&lhs.p,&rhs.p,&destination,&flag.p,&n};
    const char* name=backing?"bigint_add_shared_4096":fixed?(sub?"bigint_sub_4096":"bigint_add_4096"):(sub?"bigint_sub":"bigint_add");
    launch(m,name,args);
    ::equal(download<uint32_t>(out,n+2),expected,name);
    ::equal(download<uint32_t>(flag,1),std::vector<uint32_t>{uint32_t(bit)},std::string(name)+" carry/borrow");
   }
  }
  int32_t order=0;for(size_t i=n;i-->0;)if(a[i]!=b[i]){order=a[i]<b[i]?-1:1;break;}
  check(cuMemsetD8(flag.p,0xa5,4));void* args[]={&lhs.p,&rhs.p,&flag.p,&n};
  launch(m,"bigint_compare",args);::equal(download<int32_t>(flag,1),std::vector<int32_t>{order},"bigint_compare");
 }
}

void exchange_tests(Module& m){
 struct Type{const char* name;unsigned bits;};
 const Type types[]={{"u8",8},{"u16",16},{"u32",32},{"u64",64},{"half",16},{"pair",32},{"fp8x4",32},{"fp4x4",16},{"scale",8}};
 std::vector<uint64_t> input(32);for(size_t i=0;i<32;i++)input[i]=std::array<uint64_t,6>{0,UINT64_MAX,0x8000000000000000ULL,0x7ff0000000000001ULL,0x7fc0123480007c01ULL,0xfeeddeadbeef1234ULL}[i%6]^(uint64_t(i)<<17);
 Buffer a(256),masks(128),operands(128),controls(128),out(256),flags(128);upload(a,input);
 for(auto type:types){std::string name="exchange_"+std::string(type.name);uint64_t bitmask=type.bits==64?UINT64_MAX:((uint64_t(1)<<type.bits)-1);
  for(unsigned w:{1u,2u,4u,8u,16u,32u})for(uint32_t mode=0;mode<4;mode++)for(uint32_t b:{0u,1u,w-1,w,31u}){
   uint32_t active=UINT32_MAX,c=((32-w)<<8)|(mode==1?0:31);
   upload(masks,std::vector<uint32_t>(32,active));upload(operands,std::vector<uint32_t>(32,b));upload(controls,std::vector<uint32_t>(32,c));
   void* args[]={&a.p,&masks.p,&operands.p,&controls.p,&out.p,&flags.p,&active,&mode};launch(m,name.c_str(),args);
   std::vector<uint64_t> expected(32);std::vector<uint32_t> pred(32);
   // PTX uses b[4:0], including the deliberately tested raw operand 32.
   for(unsigned lane=0;lane<32;lane++){unsigned base=lane/w*w,peer=lane,operand=b&31;bool valid=true;
    switch(mode){case 0:peer=base+operand%w;break;case 1:valid=operand<=lane-base;if(valid)peer=lane-operand;break;case 2:valid=operand<base+w-lane;if(valid)peer=lane+operand;break;default:valid=(lane^operand)<base+w;if(valid)peer=lane^operand;break;}
    expected[lane]=input[peer]&bitmask;pred[lane]=valid;
   }
   const auto label=name+" width="+std::to_string(w)+" mode="+std::to_string(mode)+" operand="+std::to_string(b);
   ::equal(download<uint64_t>(out,32),expected,label);::equal(download<uint32_t>(flags,32),pred,label+" predicates");
  }
  // Sparse physical masks; indexed sources explicitly select a participating peer.
  for(uint32_t active:{0u,1u,0x7fu,0x80000001u,0x55555555u,0xaaaaaaaau}){
   std::vector<uint32_t> src(32),mask(32,active),control(32,31);std::vector<unsigned> peers;
   for(unsigned l=0;l<32;l++)if(active&(1u<<l))peers.push_back(l);
   for(size_t k=0;k<peers.size();k++)src[peers[k]]=peers[(k+1)%peers.size()];
   upload(masks,mask);upload(operands,src);upload(controls,control);check(cuMemsetD8(out.p,0xa5,256));check(cuMemsetD8(flags.p,0xa5,128));
   uint32_t mode=0;void* args[]={&a.p,&masks.p,&operands.p,&controls.p,&out.p,&flags.p,&active,&mode};launch(m,name.c_str(),args);
   std::vector<uint64_t> expected(32,0xa5a5a5a5a5a5a5a5ULL);std::vector<uint32_t> pred(32,0xa5a5a5a5);
   for(unsigned l:peers){expected[l]=input[src[l]]&bitmask;pred[l]=1;}
   ::equal(download<uint64_t>(out,32),expected,name+" sparse");::equal(download<uint32_t>(flags,32),pred,name+" sparse predicates");
  }
 }
 ::equal(download<uint64_t>(a,32),input,"shuffle input unchanged");
}
void group_tests(Module& m){
 Buffer keys(256),values(128),masks(128),out(32*18*8),filtered(128);
 std::vector<int32_t> data(32);for(size_t i=0;i<32;i++)data[i]=std::array<int32_t,6>{INT32_MIN,INT32_MAX,-7,0,1,9}[i%6];upload(values,data);
 for(uint32_t active:{0u,1u,0x7fu,0x80000001u,0x55555555u,0xaaaaaaaau,UINT32_MAX})for(unsigned kind=0;kind<4;kind++)for(uint32_t predicates:{0u,1u,0xf0f0f0f0u,UINT32_MAX}){
  std::vector<uint64_t> key(32);for(size_t i=0;i<32;i++)key[i]=kind==0?7:kind==1?i%3:kind==2?((uint64_t(i%3)<<40)|7):std::array<uint64_t,4>{0,1ULL<<63,0x7ff8000000000001ULL,0x7ff8000000000002ULL}[i%4];
  upload(keys,key);check(cuMemsetD8(out.p,0xff,32*18*8));void* args[]={&keys.p,&values.p,&predicates,&out.p,&active};launch(m,"groups",args);
  std::vector<uint64_t> expected(32*18,UINT64_MAX);
  for(unsigned lane=0;lane<32;lane++)if(active&(1u<<lane)){
   uint32_t members=0;std::vector<unsigned> peers;bool same=true;
   for(unsigned j=0;j<32;j++)if(active&(1u<<j)){if(key[j]==key[lane]){members|=1u<<j;peers.push_back(j);}else same=false;}
   uint32_t vote=members&predicates,sum=0,andv=UINT32_MAX,orv=0,xorv=0;int32_t low=INT32_MAX,high=INT32_MIN;
   for(unsigned j:peers){sum+=uint32_t(data[j]);low=std::min(low,data[j]);high=std::max(high,data[j]);andv&=uint32_t(data[j]);orv|=uint32_t(data[j]);xorv^=uint32_t(data[j]);}
   std::array<uint64_t,18> row={members,vote,uint64_t(vote!=0),uint64_t(vote==members),uint64_t(vote==0||vote==members),same?active:0,uint64_t(same),members,1,peers[0],uint64_t(lane==peers[0]),sum,uint32_t(low),uint32_t(high),andv,orv,xorv,uint32_t(data[peers[0]])};
   std::copy(row.begin(),row.end(),expected.begin()+lane*18);
  }
  ::equal(download<uint64_t>(out,32*18),expected,"groups");
  check(cuMemsetD8(filtered.p,0xff,128));void* fargs[]={&filtered.p,&active,&predicates};launch(m,"filtered",fargs);
  uint32_t members=active&predicates,sum=0;for(unsigned j=0;j<32;j++)if(members&(1u<<j))sum+=j+1;
  std::vector<uint32_t> fexpected(32,UINT32_MAX);for(unsigned j=0;j<32;j++)if(members&(1u<<j))fexpected[j]=sum;
  ::equal(download<uint32_t>(filtered,32),fexpected,"filtered");
 }
 std::vector<uint32_t> u(32);for(size_t i=0;i<32;i++)u[i]=std::array<uint32_t,5>{0,UINT32_MAX,1,0x80000000u,17}[i%5];upload(values,u);
 for(uint32_t active:{0u,1u,0x7fu,0x80000001u,0x55555555u,UINT32_MAX}){
  std::vector<uint32_t> groups(32);for(unsigned i=0;i<32;i++)groups[i]=active&(i%2?0xaaaaaaaau:0x55555555u);upload(masks,groups);
  check(cuMemsetD8(out.p,0xa5,32*6*4));void* args[]={&values.p,&masks.p,&out.p,&active};launch(m,"unsigned",args);
  std::vector<uint32_t> expected(32*6,0xa5a5a5a5);
  for(unsigned i=0;i<32;i++)if(active&(1u<<i)){uint32_t sum=0,lo=UINT32_MAX,hi=0,a=UINT32_MAX,o=0,x=0;for(unsigned j=0;j<32;j++)if(groups[i]&(1u<<j)){sum+=u[j];lo=std::min(lo,u[j]);hi=std::max(hi,u[j]);a&=u[j];o|=u[j];x^=u[j];}std::array<uint32_t,6> row={sum,lo,hi,a,o,x};std::copy(row.begin(),row.end(),expected.begin()+i*6);}
  ::equal(download<uint32_t>(out,32*6),expected,"unsigned");
 }
}
void matching32_test(Module& m){
 // Even lanes agree in their low word; odd lanes disagree. All high words differ.
 uint32_t active=UINT32_MAX;
 std::vector<uint64_t> keys(32),expected;
 std::vector<uint32_t> masks(32);
 for(unsigned lane=0;lane<32;lane++){
  masks[lane]=lane%2?0xaaaaaaaau:0x55555555u;
  keys[lane]=(uint64_t(lane)<<32)|(lane%2?lane:7u);
  expected.insert(expected.end(),{lane%2?(1u<<lane):masks[lane],lane%2?0u:masks[lane],lane%2?0u:1u});
 }
 Buffer k(256),g(128),out(32*3*8);upload(k,keys);upload(g,masks);
 void* args[]={&k.p,&g.p,&out.p,&active};launch(m,"matching32",args);
 ::equal(download<uint64_t>(out,32*3),expected,"matching32 disjoint groups");
}
void phase_tests(Module& m){
 for(size_t n:{0u,1u,7u,31u,32u,33u,63u,129u,1027u}){
  std::vector<float> input(n);float sum=0;for(size_t i=0;i<n;i++){input[i]=float(int(i%7)-3);sum+=input[i];}
  Buffer a(n*4),b(12);upload(a,input);std::vector<float> initial={-999,-999,-999};upload(b,initial);CUdeviceptr dst=b.p+4;void* args[]={&a.p,&n,&dst};launch(m,"row_sum",args);::equal(download<float>(b,3),std::vector<float>{-999,sum,-999},"row sum");
 }
 std::vector<uint32_t> input(32),expected(32);uint32_t sum=0;for(unsigned i=0;i<32;i++){input[i]=i%3?i:UINT32_MAX;sum+=input[i];expected[i]=sum;}
 Buffer a(128),b(128);upload(a,input);void* scanargs[]={&a.p,&b.p};launch(m,"scan",scanargs);::equal(download<uint32_t>(b,32),expected,"scan");
 for(uint32_t active:{0u,1u,0x7fu,0x80000001u,0x55555555u,UINT32_MAX}){
  check(cuMemsetD8(b.p,0xa5,128));void* args[]={&b.p,&active};launch(m,"handoff",args);
  std::vector<unsigned> peers;for(unsigned i=0;i<32;i++)if(active&(1u<<i))peers.push_back(i);
  std::vector<uint32_t> expected(32,0xa5a5a5a5);for(size_t i=0;i<peers.size();i++){uint32_t peer=peers[(i+1)%peers.size()],v=0;for(uint32_t r=0;r<17;r++)v+=peer^(r*0x12345);expected[peers[i]]=v;}
  ::equal(download<uint32_t>(b,32),expected,"shared handoff");
 }
 for(unsigned w:{1u,3u,4u,8u,32u})for(bool multidim:{false,true}){
  Buffer out((w*32+16)*4);check(cuMemsetD8(out.p,0xa5,out.bytes));CUdeviceptr ptr=out.p+32;void* args[]={&ptr};std::string name="phase"+std::to_string(w);
  launch(m,name.c_str(),args,multidim?16:w*32,multidim?w:1,multidim?2:1);
  std::vector<uint32_t> expected(w*32+16,0xa5a5a5a5);for(unsigned warp=0;warp<w;warp++)for(unsigned l=0;l<32;l++)expected[8+warp*32+l]=100*((warp+3)%w)+l+3;
  ::equal(download<uint32_t>(out,expected.size()),expected,"CTA phases");
 }
 for(const char* name:{"shuffle_direct","shuffle_port"}){void* args[]={&a.p,&b.p};launch(m,name,args);std::vector<uint32_t> e(32);for(unsigned i=0;i<32;i++)e[i]=input[i^1];::equal(download<uint32_t>(b,32),e,name);}
}
void copy_tests(Module& m){
 struct Case{const char* name;unsigned w,b;};const Case cases[]={{"stage1w1b4",1,4},{"stage2w3b8",3,8},{"stage3w4b16",4,16},{"stage1w4b16",4,16},{"stage2w4b16",4,16},{"stage3w1b16",1,16}};
 for(auto c:cases)for(uint32_t steps:{0u,1u,2u,3u,5u,17u})for(uint32_t rows:{0u,1u,3u,33u})for(uint32_t cols:{0u,c.b,64u})for(uint32_t sw:{0u,1u}){
  size_t nrows=size_t(steps)*rows,payload=(nrows&&cols)?(nrows-1)*80+cols:0,output_size=nrows*112;
  Buffer a(64+payload),b(128+output_size);std::vector<uint8_t> input(a.bytes),expected(b.bytes,0xa5);for(size_t i=0;i<input.size();i++)input[i]=uint8_t((i*37+11)^(i>>7));upload(a,input);check(cuMemsetD8(b.p,0xa5,b.bytes));
  CUdeviceptr src=a.p+64,dst=b.p+64;void* args[]={&src,&dst,&steps,&rows,&cols,&sw};launch(m,c.name,args,16,c.w,2);
  for(size_t r=0;r<nrows;r++)for(size_t col=0;col<cols;col++)expected[64+r*112+col]=input[64+r*80+col];
  ::equal(download<uint8_t>(b,b.bytes),expected,c.name);::equal(download<uint8_t>(a,a.bytes),input,"copy source unchanged");
 }
 for(const char* name:{"copy_fixed_tile","copy_fixed_direct","copy_runtime_tile","copy_runtime_direct"})for(uint32_t rows:{0u,1u,8u,31u,33u,64u}){
  bool fixed=std::string(name).find("fixed")!=std::string::npos;if(fixed&&rows!=8)continue;
  size_t bytes=rows*64;Buffer a(64+bytes),b(128+bytes);std::vector<uint8_t> input(a.bytes),expected(b.bytes,0xa5);for(size_t i=0;i<input.size();i++)input[i]=uint8_t(i*17+3);upload(a,input);check(cuMemsetD8(b.p,0xa5,b.bytes));
  CUdeviceptr src=a.p+64,dst=b.p+64;void* args[]={&src,&dst,&rows};launch(m,name,args,128);
  std::copy(input.begin()+64,input.end(),expected.begin()+64);::equal(download<uint8_t>(b,b.bytes),expected,name);
 }
}
void splat_tests(Module& m){
 for(uint32_t count:{0u,1u,15u,16u,17u,255u,256u,257u}){
  Buffer a(count+32),b(count*16+32);std::vector<uint8_t> input(a.bytes),expected(b.bytes,0xa5);
  for(size_t i=0;i<input.size();i++)input[i]=uint8_t(i);
  upload(a,input);check(cuMemsetD8(b.p,0xa5,b.bytes));
  CUdeviceptr src=a.p+16,dst=b.p+16;void* args[]={&src,&dst,&count};launch(m,"splat_bytes",args,128);
  for(size_t i=0;i<count;i++)std::fill_n(expected.begin()+16+i*16,16,input[16+i]);
  ::equal(download<uint8_t>(b,b.bytes),expected,"byte splat");::equal(download<uint8_t>(a,a.bytes),input,"splat source unchanged");
 }
}
int main(int argc,char** argv){try{
 if(argc<2||argc>3)throw std::runtime_error("usage: check-cooperative-cuda CUBIN [--no-redux|--bigint-only]");
 bool redux=argc==2;Context context;Module module(argv[1]);bigint_tests(module);
 if(argc==3&&std::string(argv[2])=="--bigint-only"){
  std::cout<<"BIGINT_GPU_PASS comparisons="<<comparisons<<" launches="<<launches<<" guards=true carry_borrow=true\n";return 0;
 }
 exchange_tests(module);matching32_test(module);if(redux)group_tests(module);phase_tests(module);copy_tests(module);splat_tests(module);
 std::cout<<"COOPERATIVE_GPU_PASS comparisons="<<comparisons<<" launches="<<launches<<" redux="<<redux<<" masks=true lane_controls=true phases=true ring_reuse=true exact_source_ends=true guards=true\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
