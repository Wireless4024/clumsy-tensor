// Usage: check-gpu-bench <external PTX/cubin/HSACO> <Clumsy NN PTX/cubin/HSACO>
#include "gpu-bench.hpp"
#include <cstdint>
#include <iostream>

namespace bench=gpu_bench;
void require(bool condition,const char* message) { if(!condition) throw std::runtime_error(message); }
void report(const char* name,const bench::Timing& timing,double flops) {
    require(timing.q25_us<=timing.median_us && timing.median_us<=timing.q75_us,"invalid timing quantiles");
    std::cout<<bench::backend<<" "<<name<<" median_us="<<timing.median_us
        <<" q25_us="<<timing.q25_us<<" q75_us="<<timing.q75_us
        <<" tflops="<<timing.tflops(flops)<<"\n";
}

void external(bench::Stream& stream,const char* path) {
    bench::Module module(stream,path);
    const auto function=module.function("bench_axpby");
    unsigned n=4099;
    std::vector<float> a(n),b(n),out(n);
    for(unsigned i=0;i<n;++i) { a[i]=float(int(i%31)-15);b[i]=float(i%7); }
    bench::Buffer<float> da(stream,n),db(stream,n),dc(stream,n);
    da.upload(a.data());db.upload(b.data());
    auto pa=da.get(),pb=db.get(),pc=dc.get();
    void* args[]={&pa,&pb,&pc,&n};
    const bench::Launch config{{(n+255)/256,1,1},{256,1,1}};
    unsigned launches=0;
    auto enqueue=[&] { module.launch(function,config,args);++launches; };
    enqueue();dc.download(out.data());
    for(unsigned i=0;i<n;++i) require(out[i]==2*a[i]+b[i],"external output mismatch");
    const bench::Options options{3,7,20};
    const auto timing=bench::measure(stream,enqueue,options);
    require(launches==1+options.warmup+options.samples*options.launches,"incorrect benchmark launch count");
    dc.download(out.data());
    for(unsigned i=0;i<n;++i) require(out[i]==2*a[i]+b[i],"timed output mismatch");
    report("external_axpby",timing,2.*n);
    bool rejected=false;
    try { bench::measure(stream,enqueue,{0,0,1}); } catch(const std::invalid_argument&) { rejected=true; }
    require(rejected && launches==1+options.warmup+options.samples*options.launches,"invalid options submitted work");
}

// Mirrors clumsy-kernels/nn/src/arguments.rs::WideMatmulArgs<f32>, not a C++ GEMM.
// One aggregate parameter: keep this test aligned with the owning Rust ABI.
struct WideMatmulArgs {
    const float* lhs;
    const float* rhs;
    float* output;
    std::uint64_t len,m,n,k;
    std::uint64_t lhs_strides[2],rhs_strides[2];
    const std::uint64_t* axes;
    std::uint64_t batch_rank;
};
static_assert(sizeof(WideMatmulArgs)==104 && alignof(WideMatmulArgs)==8,"Clumsy native GEMM ABI");

void clumsy(bench::Stream& stream,const char* path) {
    bench::Module module(stream,path);
    const auto function=module.function("clumsy_matmul_f32");
    constexpr unsigned m=17,n=19,k=23;
    std::vector<float> a(m*k),b(k*n),out(m*n),expected(m*n,0);
    for(unsigned i=0;i<a.size();++i) a[i]=float(int(i%13)-6)/16;
    for(unsigned i=0;i<b.size();++i) b[i]=float(int(i%11)-5)/32;
    for(unsigned row=0;row<m;++row) for(unsigned col=0;col<n;++col)
        for(unsigned inner=0;inner<k;++inner)
            expected[row*n+col]=std::fma(a[row*k+inner],b[inner*n+col],expected[row*n+col]);
    bench::Buffer<float> da(stream,a.size()),db(stream,b.size()),dc(stream,out.size());
    da.upload(a.data());db.upload(b.data());
    WideMatmulArgs value{da.get(),db.get(),dc.get(),m*n,m,n,k,{k,1},{n,1},nullptr,0};
    void* args[]={&value};
    auto enqueue=[&] { module.launch(function,{{(m*n+255)/256,1,1},{256,1,1}},args); };
    enqueue();dc.download(out.data());
    require(out==expected,"Clumsy GEMM output mismatch");
    const auto timing=bench::measure(stream,enqueue,{3,7,20});
    dc.download(out.data());require(out==expected,"timed Clumsy GEMM output mismatch");
    report("clumsy_matmul_f32",timing,2.*m*n*k);
}

int main(int argc,char** argv) {
    try {
        require(argc==3,"usage: check-gpu-bench <external image> <Clumsy NN image>");
        bench::Stream stream;
        external(stream,argv[1]);clumsy(stream,argv[2]);
        std::cout<<"GPU_BENCH_PASS backend="<<bench::backend<<" external=true clumsy=true\n";
    } catch(const std::exception& error) {
        std::cerr<<"GPU_BENCH_FAILED: "<<error.what()<<"\n";return 1;
    }
}
