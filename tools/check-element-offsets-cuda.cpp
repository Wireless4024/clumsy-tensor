// CUDA Driver API usage follows check-execution-cuda.cpp and NVIDIA's driver API.
// Independent host coordinate formula; no device implementation reused as oracle.
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
void check(CUresult r) {if(r!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(r,&s);throw std::runtime_error(s?s:"CUDA error");}}
struct Context {CUcontext p{};Context(){check(cuInit(0));CUdevice d;check(cuDeviceGet(&d,0));check(cuCtxCreate(&p,nullptr,0,d));}~Context(){if(p)cuCtxDestroy(p);}};
struct Module {CUmodule p{};explicit Module(const char* path){check(cuModuleLoad(&p,path));}~Module(){if(p)cuModuleUnload(p);}};
struct Buffer {CUdeviceptr p{};explicit Buffer(size_t n){check(cuMemAlloc(&p,std::max(size_t(1),n)));}~Buffer(){if(p)cuMemFree(p);}Buffer(const Buffer&)=delete;};
uint64_t comparisons=0,launches=0;
template<class T>void upload(Buffer& b,const std::vector<T>& v){if(!v.empty())check(cuMemcpyHtoD(b.p,v.data(),v.size()*sizeof(T)));}
template<class T>std::vector<T> read(Buffer& b,size_t n){std::vector<T> v(n);if(n)check(cuMemcpyDtoH(v.data(),b.p,n*sizeof(T)));return v;}
template<class T>void equal(const std::vector<T>& actual,const std::vector<T>& expected,const std::string& label){
    if(actual.size()!=expected.size())throw std::runtime_error(label+" size");
    for(size_t i=0;i<actual.size();i++){if(actual[i]!=expected[i])throw std::runtime_error(label+" at "+std::to_string(i));comparisons++;}
}
void launch(Module& m,const char* name,void** args,unsigned blocks=1,unsigned threads=1){
    CUfunction f;check(cuModuleGetFunction(&f,m.p,name));check(cuLaunchKernel(f,blocks,1,1,threads,1,1,0,nullptr,args,nullptr));check(cuCtxSynchronize());launches++;
}
size_t product(const std::vector<size_t>& dims){size_t n=1;for(auto d:dims)n*=d;return n;}
std::array<size_t,3> expected(size_t index,const std::vector<size_t>& dims,const std::vector<size_t>& strides){
    std::array<size_t,3> out{};
    // Leading-to-trailing, with an independent suffix-product formula.
    for(size_t axis=0;axis<dims.size();axis++){
        size_t suffix=1;for(size_t next=axis+1;next<dims.size();next++)suffix*=dims[next];
        size_t c=(index/suffix)%dims[axis];
        for(size_t operand=0;operand<3;operand++)out[operand]+=c*strides[operand*dims.size()+axis];
    }
    return out;
}
template<class Meta>void mappings(Module& m,const std::vector<size_t>& dims,const std::vector<size_t>& strides,const char* name,bool fixed){
    const size_t guard=std::numeric_limits<size_t>::max()-17;
    std::vector<Meta> d(dims.begin(),dims.end()),s(strides.begin(),strides.end());
    Buffer dd(d.size()*sizeof(Meta)),ss(s.size()*sizeof(Meta)),out(5*sizeof(size_t));upload(dd,d);upload(ss,s);
    size_t rank=d.size(),len=product(dims);CUdeviceptr result=out.p+sizeof(size_t);
    std::vector<size_t> indices={0,len/2,len-1};for(size_t j=1;j<=19;j++)indices.push_back((j*7919)%len);
    for(size_t index:indices){
        std::vector<size_t> answer(5,guard);upload(out,answer);
        void* fixed_args[]={&index,&dd.p,&ss.p,&result};void* runtime_args[]={&index,&dd.p,&ss.p,&rank,&len,&result};
        launch(m,name,fixed?fixed_args:runtime_args);
        auto e=expected(index,dims,strides);std::copy(e.begin(),e.end(),answer.begin()+1);
        ::equal(read<size_t>(out,5),answer,name);
    }
    ::equal(read<Meta>(dd,d.size()),d,"dimensions preserved");::equal(read<Meta>(ss,s.size()),s,"strides preserved");
}
void mapping_tests(Module& m){
    for(const auto& dims:std::vector<std::vector<size_t>>{{1,1,1},{2,3,5},{7,1,9},{5,3,7},{2,65537,65539},{size_t(UINT32_MAX)+5,1,1}}){
        std::vector<size_t> s={dims[1]*dims[2]+17,dims[2]+3,1,1,dims[0]+5,0,0,3,2};
        mappings<size_t>(m,dims,s,"fixed_offsets",true);mappings<size_t>(m,dims,s,"fixed_direct",true);
        mappings<uint64_t>(m,dims,s,"runtime_offsets64",false);
        if(*std::max_element(dims.begin(),dims.end())<=UINT32_MAX && *std::max_element(s.begin(),s.end())<=UINT32_MAX)
            mappings<uint32_t>(m,dims,s,"runtime_offsets32",false);
    }
    mappings<uint64_t>(m,{2,3,5},{size_t(1)<<40,13,1,0,size_t(1)<<35,1,3,2,1},"runtime_offsets64",false);
    for(size_t rank:{0u,1u,2u,3u,5u,17u,129u}){
        std::vector<size_t>d(rank,1),s(rank*3,0);if(rank)d[0]=2;if(rank>1)d.back()=3;
        for(size_t i=0;i<s.size();i++)s[i]=i*7+1;
        mappings<uint32_t>(m,d,s,"runtime_offsets32",false);mappings<uint64_t>(m,d,s,"runtime_offsets64",false);
    }
    Buffer out(3*sizeof(size_t));
    for(size_t index:std::vector<size_t>{0,17,size_t(1)<<32,(size_t(1)<<40)+13}){
        size_t len=index+1;std::vector<size_t> e={999,index,999};upload(out,std::vector<size_t>(3,999));
        CUdeviceptr p=out.p+sizeof(size_t);void* args[]={&index,&len,&p};launch(m,"contiguous_offsets",args);::equal(read<size_t>(out,3),e,"contiguous");
    }
}
size_t span(const std::vector<uint32_t>& dims,const std::vector<uint32_t>& strides){
    if(std::find(dims.begin(),dims.end(),0)!=dims.end())return 0;
    size_t n=1;for(size_t i=0;i<dims.size();i++)n+=(size_t(dims[i])-1)*strides[i];return n;
}
void add_case(Module& m,const std::vector<uint32_t>& dims,const std::vector<uint32_t>& sa,const std::vector<uint32_t>& sb){
    size_t len=1;for(auto d:dims)len*=d;size_t rank=dims.size();
    std::vector<float>a(span(dims,sa)),b(span(dims,sb)),initial(len+2,-9999.0f),want=initial;
    for(size_t i=0;i<a.size();i++)a[i]=float(i%97)*0.25f;
    for(size_t i=0;i<b.size();i++)b[i]=float(i%59)*-0.5f;
    std::vector<uint32_t>s=sa;s.insert(s.end(),sb.begin(),sb.end());
    Buffer aa(a.size()*4),bb(b.size()*4),dd(initial.size()*4),meta(rank*4),st(s.size()*4);upload(aa,a);upload(bb,b);upload(meta,dims);upload(st,s);
    std::vector<size_t>dwide(dims.begin(),dims.end()),swide(s.begin(),s.end());swide.resize(3*rank,0);
    for(size_t i=0;i<len;i++){auto e=expected(i,dwide,swide);want[1+i]=a[e[0]]+b[e[1]];}
    for(auto geometry:std::vector<std::pair<unsigned,unsigned>>{{1,1},{2,31},{3,128}}){
        upload(dd,initial);CUdeviceptr out=dd.p+4;void* args[]={&aa.p,&bb.p,&out,&meta.p,&st.p,&rank,&len};
        launch(m,"runtime_add",args,geometry.first,geometry.second);::equal(read<float>(dd,initial.size()),want,"strided Add");
    }
    ::equal(read<float>(aa,a.size()),a,"lhs preserved");::equal(read<float>(bb,b.size()),b,"rhs preserved");
}
void add_tests(Module& m){
    for(uint32_t rows:{0u,1u,3u,17u})for(uint32_t cols:{0u,1u,3u,4u,5u,31u,65u}){
        add_case(m,{rows,cols},{cols+3,1},{1,rows+1});
        add_case(m,{rows,cols},{cols+3,1},{0,1});
        add_case(m,{rows,cols},{cols+3,1},{0,0});
    }
    add_case(m,{}, {}, {});add_case(m,{2,3,5},{31,7,1},{0,1,4});
    for(size_t rows:{0u,1u,3u,31u,129u})for(size_t pa:{4u,8u,20u})for(size_t pb:{0u,12u,64u}){
        std::vector<float>a(rows?(rows-1)*pa+4:0),b(rows?(rows-1)*pb+4:0),want(rows*4+8,-999.0f);
        for(size_t i=0;i<a.size();i++)a[i]=float(i%127);
        for(size_t i=0;i<b.size();i++)b[i]=-float(i%73);
        for(size_t r=0;r<rows;r++)for(size_t c=0;c<4;c++)want[4+r*4+c]=a[r*pa+c]+b[r*pb+c];
        Buffer aa(a.size()*4),bb(b.size()*4),dd(want.size()*4);upload(aa,a);upload(bb,b);
        for(const char* name:{"packet_rows","packet_rows_direct"}){
            upload(dd,std::vector<float>(want.size(),-999.0f));CUdeviceptr out=dd.p+16;void* args[]={&aa.p,&bb.p,&out,&rows,&pa,&pb};
            launch(m,name,args,3,64);::equal(read<float>(dd,want.size()),want,name);
        }
    }
}
void dtype_test(Module& m){
    std::vector<uint32_t>want(35,999);want[1]=16;
    std::array<uint32_t,16>sizes={1,1,2,2,4,4,8,8,4,8,2,2,1,1,1,1};
    for(size_t i=0;i<16;i++){want[2+2*i]=uint32_t(i);want[3+2*i]=sizes[i];}
    Buffer out(want.size()*4);upload(out,std::vector<uint32_t>(want.size(),999));CUdeviceptr p=out.p+4;void* args[]={&p};
    launch(m,"dtype_table",args);::equal(read<uint32_t>(out,want.size()),want,"dtype table");
}
int main(int argc,char** argv){try{
    if(argc!=2)throw std::runtime_error("usage: check-element-offsets-cuda CUBIN");
    static_assert(sizeof(size_t)==8);Context context;Module module(argv[1]);mapping_tests(module);add_tests(module);dtype_test(module);
    std::cout<<"ELEMENT_OFFSETS_GPU_PASS comparisons="<<comparisons<<" launches="<<launches<<" wide_offsets=true runtime_rank=true broadcasts=true packet_rows=true guards=true exact_input_ends=true\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
