// Actual artifact comparison for the optimizer policy change. Original Clumsy
// harness code; baseline images are supplied externally, not embedded here.
// CUDA only: nvcc -std=c++17 -O2 tools/optim-policy-bench.cpp -lcuda -o <output>
#include "gpu-bench.hpp"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <numeric>
namespace b=gpu_bench;
struct Coeff {float beta1,beta2,epsilon,decay,step,reciprocal;uint32_t nesterov;float momentum;};
struct OldCoeff {float beta1,beta2,epsilon,decay,step,correction,reciprocal;};
struct Dense {float *p,*m,*v,*g;uint64_t n;Coeff c;};
struct OldDense {float *p,*m,*v,*g;uint64_t n;OldCoeff c;};
struct Bnb {uint16_t *p;float *master;uint16_t *g;uint8_t *m,*v;float *ms,*vs;uint8_t *status;uint64_t n;uint32_t use_master,gradient_bf16;Coeff c;};
static_assert(sizeof(Dense)==72 && sizeof(OldDense)==72 && sizeof(Bnb)==112);
static uint16_t bf16(float x) {uint32_t v;std::memcpy(&v,&x,4);v+=0x7fff+((v>>16)&1);return uint16_t(v>>16);}
static b::Timing summarize(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    auto q=[&](double p) {double x=p*(values.size()-1);size_t i=size_t(x);return values[i]+(values[std::min(i+1,values.size()-1)]-values[i])*(x-i);};
    return {q(.5),q(.25),q(.75)};
}
template<class T> static void fill(const b::Buffer<T>& buffer,T value) {std::vector<T> data(buffer.size(),value);buffer.upload(data.data());}
template<class Enqueue> static double checked_us(const b::Stream& stream,Enqueue enqueue) {
    for(unsigned i=0;i<5;++i) enqueue();
    const auto start=std::chrono::steady_clock::now();
    for(unsigned i=0;i<50;++i) enqueue();
    stream.synchronize();
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/50.;
}
int main(int argc,char** argv) {try {
    if(argc<5) throw std::invalid_argument("usage: bench dense|bnb old-image new-image N [profile-old|profile-new]");
    const bool encoded=std::string(argv[1])=="bnb";const size_t n=std::stoull(argv[4]);
    if(!n) throw std::invalid_argument("nonempty benchmark required");
    const bool profile=argc>5,profile_old=profile && std::string(argv[5])=="profile-old";
    b::Stream stream;cudaDeviceProp device{};b::check(cudaGetDeviceProperties(&device,0));
    b::Module old(stream,argv[2]),current(stream,argv[3]);
    const auto old_fn=old.function(encoded?"nadamw_step_bf16_f32master_bnb8":"clumsy_adamw_f32");
    const auto new_fn=current.function(encoded?"clumsy_adamw_bnb8_bf16":"clumsy_adamw_f32");
    const size_t blocks=(n+255)/256;const unsigned grid=unsigned(std::min(blocks,size_t(4*device.multiProcessorCount)));
    const b::Launch launch{{grid,1,1},{256,1,1}};
    float lr=0.0001f,beta1=0.5f,beta2=0.25f,eps=1.f;
    float sm=float(1./(1.-std::pow(double(beta1),7))),sv=float(1./(1.-std::pow(double(beta2),7)));
    float decay=float(1.-double(lr)*0.2);int nesterov=0;
    Coeff c{beta1,beta2,eps,decay,float(double(lr)/(1.-std::pow(double(beta1),7))),
        float(1./std::sqrt(1.-std::pow(double(beta2),7))),0,1.f};
    b::Buffer<float> op(stream,n),np(stream,n),om(stream,n),nm(stream,n),ov(stream,n),nv(stream,n),g(stream,n);
    b::Buffer<uint16_t> os(stream,encoded?n:0),ns(stream,encoded?n:0),bg(stream,encoded?n:0);
    b::Buffer<uint8_t> oc1(stream,encoded?n:0),nc1(stream,encoded?n:0),oc2(stream,encoded?n:0),nc2(stream,encoded?n:0),status(stream,encoded?blocks:0);
    b::Buffer<float> oa1(stream,encoded?blocks:0),na1(stream,encoded?blocks:0),oa2(stream,encoded?blocks:0),na2(stream,encoded?blocks:0);
    std::vector<float> gh(n);for(size_t i=0;i<n;++i) gh[i]=float(int(i%17)-8)/32.f;g.upload(gh.data());
    if(encoded) {std::vector<uint16_t> bh(n);for(size_t i=0;i<n;++i) bh[i]=bf16(gh[i]);bg.upload(bh.data());}
    auto reset=[&] {
        fill(op,1.f);fill(np,1.f);fill(om,0.f);fill(nm,0.f);fill(ov,0.f);fill(nv,0.f);
        if(encoded) {fill(os,bf16(1.f));fill(ns,bf16(1.f));fill(oc1,uint8_t(127));fill(nc1,uint8_t(127));fill(oc2,uint8_t(0));fill(nc2,uint8_t(0));fill(oa1,0.f);fill(na1,0.f);fill(oa2,0.f);fill(na2,0.f);fill(status,uint8_t(255));}
    };reset();
    Dense dn{np.get(),nm.get(),nv.get(),g.get(),n,c};
    OldDense od{op.get(),om.get(),ov.get(),g.get(),n,{c.beta1,c.beta2,c.epsilon,c.decay,c.step,float(std::sqrt(1.-std::pow(double(beta2),7))),c.reciprocal}};
    Bnb bn{ns.get(),np.get(),bg.get(),nc1.get(),nc2.get(),na1.get(),na2.get(),status.get(),n,1,1,c};
    auto old_shadow=os.get();auto old_master=op.get();auto old_m=oc1.get();auto old_v=oc2.get();auto old_ms=oa1.get();auto old_vs=oa2.get();auto old_g=bg.get();
    void* old_bnb[]={&old_shadow,&old_master,&old_m,&old_v,&old_ms,&old_vs,&old_g,&lr,&beta1,&beta2,&eps,&sm,&sv,&decay,&nesterov,const_cast<size_t*>(&n)};
    void* old_dense[]={&od};void* new_dense[]={&dn};void* new_bnb[]={&bn};
    auto old_launch=[&]{old.launch(old_fn,launch,encoded?old_bnb:old_dense);};
    auto new_launch=[&]{current.launch(new_fn,launch,encoded?new_bnb:new_dense);};
    std::vector<uint8_t> statuses(encoded?blocks:0);
    auto check_status=[&] {if(encoded) {status.download(statuses.data());for(auto v:statuses) if(v) throw std::runtime_error("nonfinite BNB block");}};
    if(profile) {if(profile_old) old_launch();else new_launch();stream.synchronize();if(!profile_old) check_status();return 0;}
    old_launch();new_launch();stream.synchronize();check_status();
    std::vector<float> oh(n),nh(n);op.download(oh.data());np.download(nh.data());
    double error=0;for(size_t i=0;i<n;++i) {if(!std::isfinite(oh[i]) || !std::isfinite(nh[i])) throw std::runtime_error("nonfinite result");error=std::max(error,double(std::abs(oh[i]-nh[i])));}
    if(error>2e-6) throw std::runtime_error("first-update artifact mismatch");
    for(unsigned i=0;i<10;++i) {old_launch();new_launch();}stream.synchronize();
    // Paired 100-update trajectories start from identical saved input bits.
    // Reset is outside each measured interval; order alternates by sample.
    std::vector<double> old_samples,new_samples;
    for(unsigned sample=0;sample<15;++sample) {
        auto sample_old=[&] {reset();old_samples.push_back(b::measure(stream,old_launch,{0,1,100}).median_us);};
        auto sample_new=[&] {reset();new_samples.push_back(b::measure(stream,new_launch,{0,1,100}).median_us);check_status();};
        if(sample%2) {sample_new();sample_old();}else{sample_old();sample_new();}
    }
    const auto before=summarize(old_samples),after=summarize(new_samples);
    // Checked native update boundary, including the mandatory new status read.
    // This is not the higher-level NN metadata/allocation/gradient pipeline.
    reset();const double checked_old=checked_us(stream,[&]{old_launch();stream.synchronize();});
    reset();const double checked_new=checked_us(stream,[&]{new_launch();if(encoded)check_status();else stream.synchronize();});
    std::cout<<std::setprecision(9)<<"{\"kind\":\""<<argv[1]<<"\",\"n\":"<<n<<",\"device\":\""<<device.name<<"\",\"compute_unit_count\":"<<device.multiProcessorCount
        <<",\"workgroup_count\":"<<grid<<",\"workgroup_size\":256,\"first_update_max_abs\":"<<error
        <<",\"old_kernel_us\":"<<before.median_us<<",\"new_kernel_us\":"<<after.median_us<<",\"ratio\":"<<after.median_us/before.median_us
        <<",\"old_q25_us\":"<<before.q25_us<<",\"old_q75_us\":"<<before.q75_us<<",\"new_q25_us\":"<<after.q25_us<<",\"new_q75_us\":"<<after.q75_us
        <<",\"old_checked_native_us\":"<<checked_old<<",\"new_checked_native_us\":"<<checked_new<<"}\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}}
