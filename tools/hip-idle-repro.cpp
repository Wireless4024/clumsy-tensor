// Host-only HIP module-API diagnostic: load a code object, launch add/sub/mul over
// f32 inputs, leave the GPU idle after each dispatch, read back through the stream
// and compare. No Rust and no device code of its own; the optional kernels file
// supplies hipcc variants and the spin kernel for --busy-co. See docs/src/development/troubleshooting.md,
// "AMD idle-write workaround".
// Linked: g++ -O2 -std=c++17 -I/opt/rocm/include tools/hip-idle-repro.cpp -o target/hip-idle-repro/repro -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib
// dlopen: add -DHIP_DLOPEN and replace the -L/-l/-rpath flags with -ldl.
// Exit status: 0 all outputs intact, 3 some output lost writes, 2 a HIP call failed,
// 5 dlopen/dlsym failed, 64 usage, 66 code object not readable. Manual diagnostic only,
// not a cargo/xtask gate.
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>
#ifdef HIP_DLOPEN
#include <dlfcn.h>
#endif

#define HIP_FUNCS(X) X(hipInit) X(hipGetDeviceCount) X(hipSetDevice) X(hipDeviceGetName) X(hipDeviceGetAttribute) \
    X(hipStreamCreateWithFlags) X(hipStreamSynchronize) X(hipStreamDestroy) X(hipStreamIsCapturing) \
    X(hipFree) X(hipHostFree) X(hipMemcpyHtoDAsync) X(hipMemcpyDtoHAsync) X(hipMemcpy) \
    X(hipModuleLoadData) X(hipModuleUnload) X(hipModuleGetFunction) X(hipFuncGetAttribute) X(hipModuleLaunchKernel) \
    X(hipEventCreateWithFlags) X(hipEventRecord) X(hipEventDestroy) X(hipGetErrorName) X(hipDeviceSynchronize)
// The C++ header overloads these two with templates, so name their C signatures explicitly.
using hipMalloc_t = hipError_t (*)(void**, size_t);
using hipHostMalloc_t = hipError_t (*)(void**, size_t, unsigned int);
#define HIP_OVERLOADED(Y) Y(hipMalloc, hipMalloc_t) Y(hipHostMalloc, hipHostMalloc_t)
#ifdef HIP_DLOPEN
#define DECLARE(name) static decltype(&name) p_##name = nullptr;
#define DECLARE2(name, type) static type p_##name = nullptr;
HIP_FUNCS(DECLARE)
HIP_OVERLOADED(DECLARE2)
#define F(name) p_##name
static void load_runtime() {
    void* lib = dlopen("libamdhip64.so.7", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); std::_Exit(5); }
#define RESOLVE(name) p_##name = reinterpret_cast<decltype(&name)>(dlsym(lib, #name)); if (!p_##name) { std::fprintf(stderr, "dlsym %s failed\n", #name); std::_Exit(5); }
#define RESOLVE2(name, type) p_##name = reinterpret_cast<type>(dlsym(lib, #name)); if (!p_##name) { std::fprintf(stderr, "dlsym %s failed\n", #name); std::_Exit(5); }
    HIP_FUNCS(RESOLVE)
    HIP_OVERLOADED(RESOLVE2)
}
#else
#define F(name) name
static void load_runtime() {}
#endif

static const auto start = std::chrono::steady_clock::now();
static bool verbose = false;
static void check(hipError_t e, const char* call) {
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (verbose || e != hipSuccess) { std::printf("%.6f %s -> %d %s\n", seconds, call, int(e), F(hipGetErrorName)(e)); std::fflush(stdout); }
    if (e != hipSuccess) std::_Exit(2);
}
#define CHECK(call) check((call), #call)

// Mirrors clumsy_kernels::binary BinaryArgs<f32,f32,()>: three pointers, len, layout, axes[5][6].
struct Packet { const void* lhs; const void* rhs; void* out; uint64_t len; uint64_t layout; uint32_t axes[5][6]; };
static_assert(sizeof(Packet) == 160, "kernarg packet must be 160 bytes");

struct Options {
    std::string co = "target/kernels/images/binary.gfx1036.hsaco";
    std::string prefix = "clumsy_", suffix = "_f32_contiguous", busy_co;
    int busy_ms = 500;
    bool params_abi = false, marker = false, pinned = false, sync_copy = false, thread = false, device_sync = false;
    int sleep_us = 2000, rounds = 3; size_t n = 65536;
};
static void usage() {
    std::puts("repro [--co path] [--prefix p] [--suffix s] [--abi struct|params] [--marker] [--pinned] [--sync-copy]\n"
              "      [--device-sync] [--thread] [--sleep-ms N | --sleep-us N] [--rounds N] [--n N] [--verbose]\n"
              "      [--busy-co path [--busy-ms N]]   spin kernel on a second stream during each round (default 500 ms)");
    std::_Exit(64);
}

static int run(const Options& o) {
    load_runtime();
    CHECK(F(hipInit)(0));
    int count = 0; CHECK(F(hipGetDeviceCount)(&count));
    char name[256] = {}; CHECK(F(hipDeviceGetName)(name, sizeof(name), 0));
    CHECK(F(hipSetDevice)(0));
    int sm = 0, warp = 0, max_threads = 0, l2 = 0;
    CHECK(F(hipDeviceGetAttribute)(&sm, hipDeviceAttributeMultiprocessorCount, 0));
    CHECK(F(hipDeviceGetAttribute)(&l2, hipDeviceAttributeL2CacheSize, 0));
    CHECK(F(hipDeviceGetAttribute)(&warp, hipDeviceAttributeWarpSize, 0));
    CHECK(F(hipDeviceGetAttribute)(&max_threads, hipDeviceAttributeMaxThreadsPerBlock, 0));
    hipStream_t stream = nullptr; CHECK(F(hipStreamCreateWithFlags)(&stream, hipStreamNonBlocking));
    hipEvent_t marker = nullptr; CHECK(F(hipEventCreateWithFlags)(&marker, hipEventBlockingSync | hipEventDisableTiming));
    hipStream_t busy_stream = nullptr; hipModule_t busy_module = nullptr; hipFunction_t busy_function = nullptr; unsigned long long* busy_sink = nullptr; std::vector<char> busy_image;
    unsigned long long busy_ticks = 0;
    if (!o.busy_co.empty()) {
        std::ifstream busy_file(o.busy_co, std::ios::binary); if (!busy_file) { std::printf("cannot open %s\n", o.busy_co.c_str()); return 66; }
        busy_image.assign((std::istreambuf_iterator<char>(busy_file)), std::istreambuf_iterator<char>());
        CHECK(F(hipModuleLoadData)(&busy_module, busy_image.data()));
        CHECK(F(hipModuleGetFunction)(&busy_function, busy_module, "ab_spin"));
        CHECK(F(hipStreamCreateWithFlags)(&busy_stream, hipStreamNonBlocking));
        CHECK(F(hipMalloc)(reinterpret_cast<void**>(&busy_sink), sizeof(unsigned long long)));
        int wall_clock_khz = 0; CHECK(F(hipDeviceGetAttribute)(&wall_clock_khz, hipDeviceAttributeWallClockRate, 0));
        busy_ticks = static_cast<unsigned long long>(wall_clock_khz) * static_cast<unsigned long long>(o.busy_ms);
    }

    std::ifstream file(o.co, std::ios::binary); if (!file) { std::printf("cannot open %s\n", o.co.c_str()); return 66; }
    std::vector<char> image((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    hipModule_t module = nullptr; CHECK(F(hipModuleLoadData)(&module, image.data()));
    const char* ops[3] = {"add", "sub", "mul"};
    hipFunction_t functions[3] = {};
    int function_limit = max_threads;
    for (int k = 0; k < 3; ++k) {
        const std::string symbol = o.prefix + ops[k] + o.suffix;
        CHECK(F(hipModuleGetFunction)(&functions[k], module, symbol.c_str()));
        int value = 0; CHECK(F(hipFuncGetAttribute)(&value, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, functions[k]));
        function_limit = std::min(function_limit, value);
    }
    // Same geometry as clumsy_kernels::binary::plan_contiguous + LaunchPlan::linear
    // for f32 whenever n is at least one block; smaller n would shrink to a warp multiple there.
    const unsigned threads = unsigned(std::min(256, std::min(max_threads, function_limit)));
    const uint64_t waves = (o.n > uint64_t(sm) * 1024) ? 32 : 4;
    const uint64_t cap = uint64_t(sm) * waves;
    const unsigned grid = unsigned(std::min<uint64_t>((o.n + threads - 1) / threads, cap));
    const size_t bytes = o.n * sizeof(float);
    std::printf("GPU=%s devices=%d sm=%d warp=%d max_threads=%d l2=%d co=%s abi=%s marker=%d pinned=%d sync_copy=%d device_sync=%d thread=%d sleep_us=%d n=%zu grid=%u block=%u\n",
        name, count, sm, warp, max_threads, l2, o.co.c_str(), o.params_abi ? "params" : "struct", o.marker, o.pinned, o.sync_copy, o.device_sync, o.thread, o.sleep_us, o.n, grid, threads);
    std::fflush(stdout);

    float* host_out = nullptr; std::vector<float> fallback;
    if (o.pinned) CHECK(F(hipHostMalloc)(reinterpret_cast<void**>(&host_out), bytes, hipHostMallocDefault));
    else { fallback.resize(o.n); host_out = fallback.data(); }
    int failures = 0;
    for (int round = 0; round < o.rounds; ++round) {
        const float k = float(round) * 100.f;
        std::vector<float> a(o.n), b(o.n);
        for (size_t i = 0; i < o.n; ++i) { a[i] = k + float(i % 13 + 1) * 0.25f; b[i] = float(1u << (i % 3)); }
        auto upload = [&](const std::vector<float>& values) {
            hipStreamCaptureStatus capturing = hipStreamCaptureStatusNone; CHECK(F(hipStreamIsCapturing)(stream, &capturing));
            void* device = nullptr; CHECK(F(hipMalloc)(&device, bytes));
            CHECK(F(hipMemcpyHtoDAsync)(device, values.data(), bytes, stream));
            CHECK(F(hipStreamSynchronize)(stream));
            return device;
        };
        void* da = upload(a); void* db = upload(b);
        const auto busy_start = std::chrono::steady_clock::now();
        if (busy_function) {
            unsigned long long ticks = busy_ticks; void* busy_params[2] = {&ticks, &busy_sink};
            CHECK(F(hipModuleLaunchKernel)(busy_function, 1, 1, 1, 1, 1, 1, 0, busy_stream, busy_params, nullptr));
        }
        void* outputs[3] = {};
        for (int op = 0; op < 3; ++op) {
            hipStreamCaptureStatus capturing = hipStreamCaptureStatusNone; CHECK(F(hipStreamIsCapturing)(stream, &capturing));
            CHECK(F(hipMalloc)(&outputs[op], bytes));
            CHECK(F(hipSetDevice)(0));
            Packet packet = {da, db, outputs[op], uint64_t(o.n), 0, {}};
            uint64_t len = o.n;
            void* struct_params[1] = {&packet};
            void* pointer_params[4] = {&packet.lhs, &packet.rhs, &packet.out, &len};
            CHECK(F(hipModuleLaunchKernel)(functions[op], grid, 1, 1, threads, 1, 1, 0, stream, o.params_abi ? pointer_params : struct_params, nullptr));
            if (o.marker) CHECK(F(hipEventRecord)(marker, stream));
            if (o.device_sync) CHECK(F(hipDeviceSynchronize)());
            if (o.sleep_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(o.sleep_us));
        }
        for (int op = 0; op < 3; ++op) {
            std::memset(host_out, 0x7f, bytes);
            if (o.sync_copy) CHECK(F(hipMemcpy)(host_out, outputs[op], bytes, hipMemcpyDeviceToHost));
            else { CHECK(F(hipMemcpyDtoHAsync)(host_out, outputs[op], bytes, stream)); CHECK(F(hipStreamSynchronize)(stream)); }
            size_t bad = 0, first = o.n, last = 0, zeros = 0;
            for (size_t i = 0; i < o.n; ++i) {
                const float expected = op == 0 ? a[i] + b[i] : op == 1 ? a[i] - b[i] : a[i] * b[i];
                if (std::memcmp(&host_out[i], &expected, sizeof(float)) != 0) { ++bad; if (i < first) first = i; last = i; if (host_out[i] == 0.f) ++zeros; }
            }
            if (bad) { ++failures; std::printf("round=%d %s BAD count=%zu first=%zu last=%zu zeros=%zu\n", round, ops[op], bad, first, last, zeros); }
            else std::printf("round=%d %s ok\n", round, ops[op]);
            std::fflush(stdout);
        }
        if (busy_function) {
            const double before = std::chrono::duration<double>(std::chrono::steady_clock::now() - busy_start).count();
            CHECK(F(hipStreamSynchronize)(busy_stream));
            const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - busy_start).count();
            std::printf("round=%d busy kernel still running after the sequence: %s (sequence %.1f ms, spin %.1f ms)\n", round, total > before + 0.0005 ? "yes" : "NO", before * 1e3, total * 1e3); std::fflush(stdout);
        }
        for (void* p : outputs) CHECK(F(hipFree)(p));
        CHECK(F(hipFree)(da)); CHECK(F(hipFree)(db));
    }
    if (o.pinned) CHECK(F(hipHostFree)(host_out));
    if (busy_function) { CHECK(F(hipFree)(busy_sink)); CHECK(F(hipModuleUnload)(busy_module)); CHECK(F(hipStreamDestroy)(busy_stream)); }
    CHECK(F(hipEventDestroy)(marker));
    CHECK(F(hipModuleUnload)(module));
    CHECK(F(hipStreamDestroy)(stream));
    std::printf(failures ? "RESULT FAIL %d of %d outputs lost writes\n" : "RESULT PASS %d outputs intact\n", failures ? failures : o.rounds * 3, o.rounds * 3);
    return failures ? 3 : 0;
}

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> const char* { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (arg == "--co") o.co = value(); else if (arg == "--prefix") o.prefix = value(); else if (arg == "--suffix") o.suffix = value();
        else if (arg == "--abi") { const std::string v = value(); if (v == "params") o.params_abi = true; else if (v == "struct") o.params_abi = false; else usage(); }
        else if (arg == "--marker") o.marker = true; else if (arg == "--pinned") o.pinned = true; else if (arg == "--sync-copy") o.sync_copy = true;
        else if (arg == "--device-sync") o.device_sync = true; else if (arg == "--thread") o.thread = true; else if (arg == "--verbose") verbose = true;
        else if (arg == "--sleep-ms") o.sleep_us = std::atoi(value()) * 1000; else if (arg == "--sleep-us") o.sleep_us = std::atoi(value());
        else if (arg == "--rounds") o.rounds = std::atoi(value());
        else if (arg == "--busy-co") o.busy_co = value(); else if (arg == "--busy-ms") { o.busy_ms = std::atoi(value()); if (o.busy_ms <= 0) usage(); }
        else if (arg == "--n") o.n = std::strtoull(value(), nullptr, 10); else usage();
    }
    if (!o.thread) return run(o);
    int code = 0; std::thread worker([&] { code = run(o); }); worker.join(); return code;
}
