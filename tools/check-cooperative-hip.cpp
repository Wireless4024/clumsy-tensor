// Independent physical-lane references for tools/cooperative-amdgpu.rs.
// Usage: check-cooperative-hip <cooperative.hsaco> <32|64> <static-shared.hsaco>
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using U64=std::uint64_t;using U32=std::uint32_t;using I32=std::int32_t;
static constexpr U64 guard64=0xfeedfacecafebeefull;static constexpr U32 guard32=0xdeadbeefu;
static std::size_t comparisons=0,launches=0;static unsigned errors=0;
static void check(hipError_t e,const char*what){if(e!=hipSuccess){std::fprintf(stderr,"%s: %s\n",what,hipGetErrorString(e));std::exit(2);}}
template<class T> struct Buffer {
    std::vector<T> host;T*device=nullptr;
    explicit Buffer(std::size_t n):host(n){check(hipMalloc(reinterpret_cast<void**>(&device),n*sizeof(T)),"allocate");}
    ~Buffer(){check(hipFree(device),"free");}
    void upload(){check(hipMemcpy(device,host.data(),host.size()*sizeof(T),hipMemcpyHostToDevice),"upload");}
    void fill(T x){std::fill(host.begin(),host.end(),x);upload();}
    void fetch(){check(hipMemcpy(host.data(),device,host.size()*sizeof(T),hipMemcpyDeviceToHost),"readback");}
    void verify(std::vector<T> want,const std::string&label){fetch();for(std::size_t i=0;i<want.size();i++){
        comparisons++;if(host[i]!=want[i]){if(errors++<8)std::fprintf(stderr,"%s slot%zu got0x%llx want0x%llx\n",label.c_str(),i,(unsigned long long)host[i],(unsigned long long)want[i]);}}
        if(errors)std::exit(4);
    }
};
struct Shape {unsigned x,y,z;};
static void launch(hipModule_t module,const char*name,Shape shape,unsigned shared,void**args,unsigned blocks=1){
    hipFunction_t fn;check(hipModuleGetFunction(&fn,module,name),name);
    check(hipModuleLaunchKernel(fn,blocks,1,1,shape.x,shape.y,shape.z,shared,nullptr,args,nullptr),"launch");
    check(hipDeviceSynchronize(),"completion");launches++;
}
static I32 signed_bits(U32 v){I32 s;std::memcpy(&s,&v,4);return s;}
static void splat_tests(hipModule_t module){
    for(U32 count:{0u,1u,15u,16u,17u,255u,256u,257u}){
        Buffer<std::uint8_t> input(count+32),output(count*16+32);
        for(std::size_t i=0;i<input.host.size();i++)input.host[i]=std::uint8_t(i);
        input.upload();output.fill(0xa5);
        auto*src=input.device+16;auto*dst=output.device+16;void*args[]={&src,&dst,&count};
        launch(module,"splat_bytes",{128,1,1},0,args);
        auto want=std::vector<std::uint8_t>(output.host.size(),0xa5);
        for(std::size_t i=0;i<count;i++)std::fill_n(want.begin()+16+i*16,16,input.host[16+i]);
        output.verify(want,"byte splat");input.verify(input.host,"splat source unchanged");
    }
}
static void static_shared_tests(hipModule_t module){
    for(bool dynamic:{false,true})for(unsigned blocks:{1u,7u,73u}){
        const char*name=dynamic?"static_dynamic_shared":"static_shared";
        hipFunction_t fn;check(hipModuleGetFunction(&fn,module,name),name);
        int bytes=0;check(hipFuncGetAttribute(&bytes,HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,fn),"static LDS metadata");
        if(bytes<2056){std::fprintf(stderr,"%s missing static LDS allocation: %d\n",name,bytes);std::exit(4);}
        Buffer<U32> output(blocks*2*128*8+32);output.fill(guard32);
        U32*p=output.device+16;void*args[]={&p};
        launch(module,name,{128,1,1},dynamic?512:0,args,blocks);
        auto want=std::vector<U32>(output.host.size(),guard32);
        for(unsigned b=0;b<blocks;b++)for(unsigned phase=0;phase<2;phase++)for(unsigned t=0;t<128;t++){
            auto offset=16+((b*2+phase)*128+t)*8;U32 base=1+b*100000+phase*10000,peer=(t+1)%128;
            want[offset]=base+peer+1000;want[offset+1]=base+peer+2000;
            want[offset+2]=base+peer+3000;want[offset+3]=base+peer+4000;
            want[offset+4]=128;want[offset+5]=dynamic?base+peer+5000:0;
            want[offset+6]=1;want[offset+7]=base+6000;
        }
        output.verify(want,std::string(name)+" blocks"+std::to_string(blocks));
    }
}
static void shared_tests(hipModule_t module,unsigned n){
    using U8=std::uint8_t;
    // Exact source ends, all prefixes, ignored/null sources and destination guards.
    Buffer<U8> copied(224);
    for(U32 bytes:{0u,4u,8u,12u,16u,20u,28u,32u,48u,64u})for(U32 valid=0;valid<=bytes;valid++){
        Buffer<U8> input(std::max(valid,1u));
        for(std::size_t i=0;i<input.host.size();i++)input.host[i]=U8(i*37+11);
        input.upload();copied.fill(0xcd);
        U8*a=valid?input.device:nullptr;U8*b=copied.device+64;void*args[]={&a,&b,&bytes,&valid};
        launch(module,"copy_prefix",{1,1,1},96,args);
        auto want=std::vector<U8>(224,0xcd);
        std::fill(want.begin()+64,want.begin()+160,0xa5);
        std::copy_n(input.host.begin(),valid,want.begin()+80);
        std::fill(want.begin()+80+valid,want.begin()+80+bytes,0);
        copied.verify(want,"copy prefix "+std::to_string(bytes)+"/"+std::to_string(valid));
        input.verify(input.host,"copy source preservation");
    }
    // Separate MIR handle users, all transfer widths, unaligned IO, odd/wide
    // arrays, pointer escape, peer publication and two rounds of slot reuse.
    constexpr std::size_t payload=2*128*128,guard=64;
    Buffer<U8> input(payload+2*guard),output(payload+2*guard);
    for(std::size_t i=0;i<input.host.size();i++)input.host[i]=U8((i*53+17)^(i>>8));
    input.upload();output.fill(0xcd);
    U8*a=input.device+guard;U8*b=output.device+guard;void*ioargs[]={&a,&b};
    launch(module,"shared_io",{128,1,1},16+128*128,ioargs);
    auto want=std::vector<U8>(output.host.size(),0xcd);
    for(std::size_t i=0;i<payload;i++){
        auto row=i/128,byte=i%128,peer=row/128*128+(row+1)%128;
        bool written=byte==0||(byte>=2&&byte<32)||(byte>=33&&byte<41)||(byte>=44&&byte<47)||(byte>=48&&byte<84);
        want[guard+i]=written?input.host[guard+peer*128+byte]:0xa5;
        if(byte>=124)want[guard+i]=byte==124?1:0;
    }
    output.verify(want,"shared widths/unaligned/escape/peer reuse");input.verify(input.host,"shared IO source preservation");
    Buffer<U64> atomic(263);atomic.fill(guard64);U64*ap=atomic.device+1;void*atomicargs[]={&ap};
    launch(module,"shared_atomics",{128,1,1},544,atomicargs);atomic.fetch();
    auto tickets=std::vector<U64>(atomic.host.begin()+129,atomic.host.begin()+257);std::sort(tickets.begin(),tickets.end());
    for(unsigned t=0;t<128;t++){if(tickets[t]!=t){std::fprintf(stderr,"shared CAS claims are not a permutation\n");std::exit(4);}comparisons++;}
    auto expected=std::vector<U64>(263,guard64);
    for(unsigned t=0;t<128;t++){expected[t+1]=t*7+1;expected[129+t]=atomic.host[129+t];}
    expected[257]=128;expected[258]=128;expected[259]=0x40c0000000000000ull;
    expected[260]=0x46000000;expected[261]=U32(I32(-63));
    atomic.verify(expected,"shared u32/u64/CAS/f32/f64/signed atomics");
    struct Stage{const char*name;unsigned subgroups;};
    for(auto stage:std::vector<Stage>{{"stage1w1b4",1},{"stage2w3b8",3},{"stage3w4b16",4}})
        for(U32 steps:{0u,1u,2u,3u,5u,17u})for(U32 rows:{0u,1u,7u,32u})for(U32 swizzle:{0u,1u}){
            U32 cols=64;Buffer<U8> source(steps*rows*80+128),target(steps*rows*112+128);
            for(std::size_t i=0;i<source.host.size();i++)source.host[i]=U8(i*37+11);
            source.upload();target.fill(0xcd);
            U8*x=steps&&rows?source.device+64:nullptr;U8*y=target.device+64;
            void*args[]={&x,&y,&steps,&rows,&cols,&swizzle};
            launch(module,stage.name,{stage.subgroups*n,1,1},12288,args);
            auto want=std::vector<U8>(target.host.size(),0xcd);
            for(unsigned row=0;row<steps*rows;row++)for(unsigned c=0;c<cols;c++)want[64+row*112+c]=source.host[64+row*80+c];
            target.verify(want,std::string(stage.name)+" steps"+std::to_string(steps)+" rows"+std::to_string(rows)+" swizzle"+std::to_string(swizzle));
            source.verify(source.host,"staged source preservation");
        }
}
int main(int argc,char**argv){
    if(argc!=4){std::fprintf(stderr,"usage: %s artifact.hsaco 32|64 static-shared.hsaco\n",argv[0]);return 3;}
    unsigned n=std::strtoul(argv[2],nullptr,10);if(n!=32 && n!=64)return 3;
    check(hipInit(0),"hipInit");check(hipSetDevice(0),"hipSetDevice");
    int default_width=0;char device_name[256]={};check(hipDeviceGetAttribute(&default_width,hipDeviceAttributeWarpSize,0),"default wave");
    check(hipDeviceGetName(device_name,sizeof(device_name),0),"device name");
    hipModule_t module;check(hipModuleLoad(&module,argv[1]),"module load");
    hipModule_t static_module;check(hipModuleLoad(&static_module,argv[3]),"static module load");
    const U64 full=n==64?~U64(0):U64(0xffffffffu);
    std::vector<U64> domains={0,full,1,U64(1)<<(n-1),1|(U64(1)<<(n-1)),full&(~U64(0)<<(n/2)),full&0xaaaaaaaaaaaaaaaaull,full&0x8000000180000001ull};
    Buffer<U64> keys(n),masks(n),out64(n*18+2);Buffer<U32> values(n),operands(n),out32(n*12+2),scratch(n*3+2);
    U64*kp=keys.device;U64*mp=masks.device;U64*op64=out64.device+1;
    U32*vp=values.device;U32*bp=operands.device;U32*op32=out32.device+1;U32*memory=scratch.device+1;
    const char*types[] = {"i8","u64","f32","f64"};const unsigned sizes[]={8,64,32,64};
    for(unsigned t=0;t<4;t++){
        U64 bits=~U64(0)>>(64-sizes[t]);std::string entry="exchange_"+std::string(types[t]);
        for(unsigned l=0;l<n;l++){U64 v=U64(0x9e3779b9)*(l+1);keys.host[l]=(v<<19)|(v>>(64-19));}keys.upload();
        for(U32 subgroup=1;subgroup<=n;subgroup*=2)for(U32 mode=0;mode<4;mode++)for(unsigned c=0;c<7;c++){
            for(unsigned l=0;l<n;l++)operands.host[l]=c==0?0:c==1?1:c==2?n/2:c==3?n-1:c==4?n:c==5?~U32(0):l^(n/2);
            operands.upload();out64.fill(guard64);U64 executing=full;
            void*args[]={&kp,&bp,&op64,&executing,&mode,&subgroup};launch(module,entry.c_str(),{n,1,1},0,args);
            auto want=std::vector<U64>(out64.host.size(),guard64);
            for(unsigned l=0;l<n;l++){
                unsigned b=operands.host[l]%n,base=l/subgroup*subgroup,end=base+subgroup,peer;
                if(mode==0)peer=base+b%subgroup;else if(mode==1)peer=b<=l-base?l-b:l;
                else if(mode==2)peer=l+b<end?l+b:l;else peer=(l^b)<end?(l^b):l;
                want[l+1]=keys.host[peer]&bits;
            }
            out64.verify(want,entry+" subgroup"+std::to_string(subgroup)+" mode"+std::to_string(mode)+" case"+std::to_string(c));
        }
        keys.verify(keys.host,entry+" input preservation");
        entry="groups_"+std::string(types[t]);
        for(unsigned l=0;l<n;l++)values.host[l]=l%5==0?0x80000000u:l%5==1?0x7fffffffu:U32(I32(l)*1234567-45000000);values.upload();
        for(U64 executing:domains)for(unsigned family=0;family<5;family++){
            const U64 special[]={0,0x80000000,0x7fc00001,0x7fc00002,0x8000000000000000ull,0x7ff8000000000001ull,0x7ff8000000000002ull};
            for(unsigned l=0;l<n;l++)keys.host[l]=(family==0?7:family==1?l:family==2?l%3:family==3?U64(l%3)<<32:special[l%7])&bits;
            keys.upload();out64.fill(guard64);U64 predicates=full&0xa5a5a5a5a5a5a5a5ull;
            void*args[]={&kp,&vp,&predicates,&op64,&executing};launch(module,entry.c_str(),{n,1,1},0,args);
            auto want=std::vector<U64>(out64.host.size(),guard64);
            for(unsigned l=0;l<n;l++)if(executing&(U64(1)<<l)){
                U64 m=0;std::vector<unsigned> peers;
                for(unsigned p=0;p<n;p++)if((executing&(U64(1)<<p)) && keys.host[p]==keys.host[l]){peers.push_back(p);m|=U64(1)<<p;}
                U64 votes=m&predicates;U32 sum=0,anded=~U32(0),ored=0,xored=0;I32 lo=0x7fffffff,hi=(-0x7fffffff-1);
                for(unsigned p:peers){U32 v=values.host[p];sum+=v;anded&=v;ored|=v;xored^=v;lo=std::min(lo,signed_bits(v));hi=std::max(hi,signed_bits(v));}
                U64 row[]={m,votes,U64(votes!=0),U64(votes==m),U64(votes==0||votes==m),m==executing?executing:0,U64(m==executing),m,1,peers[0],U64(l==peers[0]),sum,U32(lo),U32(hi),anded,ored,xored,values.host[peers[0]]};
                std::copy(row,row+18,want.begin()+1+l*18);
            }
            out64.verify(want,entry+" family"+std::to_string(family)+" mask"+std::to_string(executing));
        }
        keys.verify(keys.host,entry+" input preservation");values.verify(values.host,entry+" input preservation");
    }
    for(unsigned l=0;l<n;l++)values.host[l]=l%2==0?~U32(0)-l:l;values.upload();
    for(U64 executing:domains){
        for(unsigned l=0;l<n;l++){masks.host[l]=0;for(unsigned p=0;p<n;p++)if(p%3==l%3)masks.host[l]|=U64(1)<<p;masks.host[l]&=executing;}masks.upload();
        out32.fill(guard32);void*args[]={&vp,&mp,&op32,&executing};launch(module,"unsigned",{n,1,1},0,args);
        auto want=std::vector<U32>(out32.host.size(),guard32);
        for(unsigned l=0;l<n;l++)if(executing&(U64(1)<<l)){
            U32 sum=0,lo=~U32(0),hi=0,anded=~U32(0),ored=0,xored=0;
            for(unsigned p=0;p<n;p++)if(masks.host[l]&(U64(1)<<p)){U32 v=values.host[p];sum+=v;lo=std::min(lo,v);hi=std::max(hi,v);anded&=v;ored|=v;xored^=v;}
            U32 row[]={sum,lo,hi,anded,ored,xored};std::copy(row,row+6,want.begin()+1+l*6);
        }
        out32.verify(want,"unsigned mask"+std::to_string(executing));
        for(bool lds:{false,true}){
            const char*entry=lds?"handoff_lds":"handoff_global";scratch.fill(guard32);out32.fill(guard32);
            void*args[]={&memory,&mp,&op32,&executing};launch(module,entry,{n,1,1},lds?n*4:0,args);
            want.assign(out32.host.size(),guard32);auto written=std::vector<U32>(scratch.host.size(),guard32);
            for(unsigned l=0;l<n;l++)if(executing&(U64(1)<<l)){
                unsigned peer=(l+1)%n;while(!(masks.host[l]&(U64(1)<<peer)))peer=(peer+1)%n;
                U32 sum=0;for(U32 r=0;r<17;r++)sum+=peer^(r*0x12345);want[l+1]=sum;written[l+1]=l^(16*0x12345);
            }
            out32.verify(want,std::string(entry)+" mask"+std::to_string(executing));
            if(!lds)scratch.verify(written,"handoff publication/guards");
        }
        U64 predicates=0xa5a5a5a5a5a5a5a5ull;out32.fill(guard32);void*fargs[]={&op32,&executing,&predicates};launch(module,"filtered",{n,1,1},0,fargs);
        U64 selected=executing&predicates;U32 sum=0;for(unsigned l=0;l<n;l++)if(selected&(U64(1)<<l))sum+=l+1;
        want.assign(out32.host.size(),guard32);for(unsigned l=0;l<n;l++)if(selected&(U64(1)<<l))want[l+1]=sum;
        out32.verify(want,"filtered mask"+std::to_string(executing));
    }
    for(Shape shape:std::vector<Shape>{{3*n,1,1},{8,3,n/8}}){
        out32.fill(guard32);void*args[]={&op32};launch(module,"geometry",shape,0,args);
        auto want=std::vector<U32>(out32.host.size(),guard32);
        for(unsigned i=0;i<3*n;i++){want[1+i*4]=i;want[2+i*4]=i/n;want[3+i*4]=i%n;want[4+i*4]=n;}
        out32.verify(want,"geometry "+std::to_string(shape.x)+"x"+std::to_string(shape.y)+"x"+std::to_string(shape.z));
        for(bool lds:{false,true}){
            const char*entry=lds?"phases_lds":"phases_global";scratch.fill(guard32);out32.fill(guard32);
            void*args[]={&memory,&op32};launch(module,entry,shape,lds?3*n*4:0,args);want.assign(out32.host.size(),guard32);
            for(unsigned w=0;w<3;w++)for(unsigned l=0;l<n;l++)want[1+w*n+l]=100*((w+17)%3)+l+17;
            out32.verify(want,std::string(entry)+" shape"+std::to_string(shape.x));
            if(!lds){scratch.fetch();if(scratch.host.front()!=guard32||scratch.host.back()!=guard32){std::fprintf(stderr,"workgroup scratch guard changed\n");return 4;}}
        }
    }
    {
        out64.fill(guard64);void*args[]={&op64};launch(module,"default_width",{2*n,1,1},0,args);
        auto want=std::vector<U64>(out64.host.size(),guard64);
        for(unsigned w=0;w<2;w++)for(unsigned l=0;l<n;l++){
            auto i=1+(w*n+l)*4;want[i]=w;want[i+1]=l;want[i+2]=1|(U64(1)<<(n-1));
            want[i+3]=l^(n/2);
        }
        out64.verify(want,"default subgroup width in workgroup values");
    }
    static_shared_tests(static_module);shared_tests(module,n);splat_tests(module);
    check(hipModuleUnload(static_module),"static module unload");
    check(hipModuleUnload(module),"module unload");
    std::printf("{\"result\":\"COOPERATIVE_HIP_PASS\",\"device\":\"%s\",\"device_default_wave\":%d,\"artifact_wave\":%u,\"launches\":%zu,\"comparisons\":%zu,\"errors\":%u}\n",device_name,default_width,n,launches,comparisons,errors);
}
