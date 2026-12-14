// Standalone C++17 native-artifact and vendor-call timing; not part of the Rust driver.
// Define GPU_BENCH_HIP for HIP, otherwise CUDA. See gpu-bench.md for contracts.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(GPU_BENCH_HIP)
#include <hip/hip_runtime_api.h>
#define CLUMSY_BENCH_RUNTIME(name) hip##name
#else
#include <cuda.h>
#include <cuda_runtime_api.h>
#define CLUMSY_BENCH_RUNTIME(name) cuda##name
#endif

namespace gpu_bench {
#if defined(GPU_BENCH_HIP)
using StreamHandle=hipStream_t;
using EventHandle=hipEvent_t;
using ModuleHandle=hipModule_t;
using Function=hipFunction_t;
using Status=hipError_t;
inline constexpr const char* backend="HIP";
inline constexpr auto success=hipSuccess;
inline constexpr auto nonblocking=hipStreamNonBlocking;
inline constexpr auto host_to_device=hipMemcpyHostToDevice;
inline constexpr auto device_to_host=hipMemcpyDeviceToHost;
#else
using StreamHandle=cudaStream_t;
using EventHandle=cudaEvent_t;
using ModuleHandle=CUmodule;
using Function=CUfunction;
using Status=cudaError_t;
inline constexpr const char* backend="CUDA";
inline constexpr auto success=cudaSuccess;
inline constexpr auto nonblocking=cudaStreamNonBlocking;
inline constexpr auto host_to_device=cudaMemcpyHostToDevice;
inline constexpr auto device_to_host=cudaMemcpyDeviceToHost;
#endif
inline void check(Status status) {
    if(status!=success) throw std::runtime_error(std::string(backend)+": "+CLUMSY_BENCH_RUNTIME(GetErrorString)(status));
}
#if !defined(GPU_BENCH_HIP)
inline void check(CUresult status) {
    if(status!=CUDA_SUCCESS) {
        const char* text=nullptr;
        (void)cuGetErrorString(status,&text);
        throw std::runtime_error(std::string("CUDA driver: ")+(text?text:"unknown error"));
    }
}
#endif

// Selects the runtime's device/current primary context, also used by vendor SDKs.
// Keep this device current and this stream alive until its modules/buffers die.
class Stream {
    StreamHandle value_{};
public:
    explicit Stream(int ordinal=0) {
        check(CLUMSY_BENCH_RUNTIME(SetDevice)(ordinal));
        check(CLUMSY_BENCH_RUNTIME(Free)(nullptr));
        check(CLUMSY_BENCH_RUNTIME(StreamCreateWithFlags)(&value_,nonblocking));
    }
    ~Stream() { drain();(void)CLUMSY_BENCH_RUNTIME(StreamDestroy)(value_); }
    Stream(const Stream&)=delete;
    Stream& operator=(const Stream&)=delete;
    StreamHandle get() const { return value_; }
    void synchronize() const { check(CLUMSY_BENCH_RUNTIME(StreamSynchronize)(value_)); }
    // Destructors cannot report errors. synchronize()/measure() are checked fences.
    void drain() const noexcept { (void)CLUMSY_BENCH_RUNTIME(StreamSynchronize)(value_); }
};

template<class T> class Buffer {
    const Stream& stream_;
    T* value_=nullptr;
    std::size_t count_;
public:
    Buffer(const Stream& stream,std::size_t count):stream_(stream),count_(count) {
        if(count>std::numeric_limits<std::size_t>::max()/sizeof(T)) throw std::overflow_error("GPU buffer extent");
        if(count) check(CLUMSY_BENCH_RUNTIME(Malloc)(reinterpret_cast<void**>(&value_),count*sizeof(T)));
    }
    ~Buffer() { if(value_) { stream_.drain();(void)CLUMSY_BENCH_RUNTIME(Free)(value_); } }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    T* get() const { return value_; }
    std::size_t size() const { return count_; }
    // Host pointers must cover size() elements. Transfers complete before return.
    void upload(const T* host) const {
        if(count_) check(CLUMSY_BENCH_RUNTIME(MemcpyAsync)(value_,host,count_*sizeof(T),host_to_device,stream_.get()));
        stream_.synchronize();
    }
    void download(T* host) const {
        if(count_) check(CLUMSY_BENCH_RUNTIME(MemcpyAsync)(host,value_,count_*sizeof(T),device_to_host,stream_.get()));
        stream_.synchronize();
    }
};

struct Dim3 { unsigned x=1,y=1,z=1; };
struct Launch { Dim3 grid,block;unsigned shared_bytes=0; };

// Trusted native code only. CUDA accepts PTX/cubin paths; HIP accepts HSACO paths.
// function() resolves once outside timing; launch() is enqueue-only.
class Module {
    const Stream& stream_;
    ModuleHandle value_{};
public:
    Module(const Stream& stream,const char* path):stream_(stream) {
#if defined(GPU_BENCH_HIP)
        check(hipModuleLoad(&value_,path));
#else
        check(cuModuleLoad(&value_,path));
#endif
    }
    ~Module() {
        stream_.drain();
#if defined(GPU_BENCH_HIP)
        (void)hipModuleUnload(value_);
#else
        (void)cuModuleUnload(value_);
#endif
    }
    Module(const Module&)=delete;
    Module& operator=(const Module&)=delete;
    Function function(const char* name) const {
        Function result{};
#if defined(GPU_BENCH_HIP)
        check(hipModuleGetFunction(&result,value_,name));
#else
        check(cuModuleGetFunction(&result,value_,name));
#endif
        return result;
    }
    // Function must belong to this module. args points to host argument values,
    // not device data; the caller owns ABI, extents, geometry and pointee lifetimes.
    void launch(Function function,Launch config,void** args) const {
        const auto g=config.grid,b=config.block;
        if(!g.x || !g.y || !g.z || !b.x || !b.y || !b.z) throw std::invalid_argument("zero launch dimension");
#if defined(GPU_BENCH_HIP)
        check(hipModuleLaunchKernel(function,g.x,g.y,g.z,b.x,b.y,b.z,config.shared_bytes,stream_.get(),args,nullptr));
#else
        check(cuLaunchKernel(function,g.x,g.y,g.z,b.x,b.y,b.z,config.shared_bytes,stream_.get(),args,nullptr));
#endif
    }
};

struct Options { unsigned warmup=5,samples=21,launches=100; };
struct Timing {
    double median_us,q25_us,q75_us;
    double tflops(double flops_per_launch) const {
        if(!std::isfinite(flops_per_launch) || flops_per_launch<0) throw std::invalid_argument("invalid FLOP count");
        return flops_per_launch/(median_us*1e6);
    }
};
namespace detail {
class Event {
public:
    EventHandle value{};
    Event() { check(CLUMSY_BENCH_RUNTIME(EventCreate)(&value)); }
    ~Event() { (void)CLUMSY_BENCH_RUNTIME(EventDestroy)(value); }
    Event(const Event&)=delete;
    Event& operator=(const Event&)=delete;
};
}

// enqueue must submit the complete operation to stream, without a per-launch wait.
// Vendor handles must use stream.get(). Setup, validation and transfers stay outside.
// Each sample fences once; returned times are event interval / launches, not host time.
template<class Enqueue> Timing measure(const Stream& stream,Enqueue&& enqueue,Options options={}) {
    if(!options.samples || !options.launches) throw std::invalid_argument("samples and launches must be positive");
    detail::Event start,end;
    std::vector<double> samples;
    samples.reserve(options.samples);
    for(unsigned i=0;i<options.warmup;++i) enqueue();
    stream.synchronize();
    for(unsigned sample=0;sample<options.samples;++sample) {
        check(CLUMSY_BENCH_RUNTIME(EventRecord)(start.value,stream.get()));
        for(unsigned i=0;i<options.launches;++i) enqueue();
        check(CLUMSY_BENCH_RUNTIME(EventRecord)(end.value,stream.get()));
        check(CLUMSY_BENCH_RUNTIME(EventSynchronize)(end.value));
        float ms=0;
        check(CLUMSY_BENCH_RUNTIME(EventElapsedTime)(&ms,start.value,end.value));
        if(!std::isfinite(ms) || ms<=0) throw std::runtime_error("nonpositive event interval; increase launches per sample");
        samples.push_back(double(ms)*1000/options.launches);
    }
    std::sort(samples.begin(),samples.end());
    auto quantile=[&](double q) {
        const double index=q*(samples.size()-1);
        const auto lo=static_cast<std::size_t>(index),hi=std::min(lo+1,samples.size()-1);
        return samples[lo]+(samples[hi]-samples[lo])*(index-lo);
    };
    return {quantile(.5),quantile(.25),quantile(.75)};
}
} // namespace gpu_bench
#undef CLUMSY_BENCH_RUNTIME
