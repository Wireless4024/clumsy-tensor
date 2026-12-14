# Native GPU benchmark header

`gpu-bench.hpp` is a standalone C++17 helper, outside the Cargo build. It loads
trusted external PTX/cubin (CUDA) or HSACO (HIP), launches raw entries and measures
callbacks with native timing events. The same callback can call a vendor library:
no Rust bindings, kernel registry, compilation service or vendor-library dependency
is added to the driver.

Define `GPU_BENCH_HIP` for HIP; CUDA is the default. Build a separate executable
for each backend. Include the header from an ordinary `.cpp` file.

## Use

```cpp
#include "gpu-bench.hpp"
namespace bench=gpu_bench;

// Inside your benchmark:
bench::Stream stream(0);
bench::Module module(stream,"external.cubin");
auto function=module.function("my_kernel"); // resolve before timing
bench::Buffer<float> output(stream,4096);
auto pointer=output.get();
unsigned count=4096;
void* args[]={&pointer,&count}; // addresses of host argument values
auto enqueue=[&] { module.launch(function,{{16,1,1},{256,1,1}},args); };
enqueue();
std::vector<float> host(count);
output.download(host.data());
// Validate host against a reference before interpreting performance.
auto timing=bench::measure(stream,enqueue,{5,21,100});
double useful_tflops=timing.tflops(2.0*count); // only if this kernel does 2*count FLOPs
```

For cuBLAS/cuDNN/other native libraries, attach the library's handle to
`stream.get()`, prepare its operation/workspace outside timing, and pass a callback
that invokes the operation and checks its native status. `measure` does not
require a `Module`. No vendor SDK other than the selected CUDA/HIP runtime is
required by the header itself.

## Measurement and ownership contract

- `Options` is `{warmup, samples, launches}` (launches per sample).
  Samples and launches must be positive; warmup may be zero.
- The callback enqueues the complete operation on the supplied stream. Do not
  synchronize per launch. Repeated calls must be valid: use stable inputs, or
  include required resets in the callback and count the complete operation.
- Warmup and preceding work finish before measurement. Each sample records start
  and end events around a batch and waits once. Quantiles describe per-launch
  batch averages, **not individual-launch latency**. Short kernels can be
  host-submission-limited even with event timing; this is not instruction profiling.
- Loading/PTX JIT, allocation, transfers, validation and library algorithm/plan
  selection are excluded unless deliberately put in the callback.
- FLOPs are caller-supplied useful operations, not inferred machine instructions.
  GEMM conventionally uses `2*M*N*K`. Compare the same dtype, precision mode,
  layout, workspace budget and timing scope.
- Native artifacts are trusted executable code. The caller must match the symbol's
  exact ABI, pointer extents, launch geometry and shared-memory requirements.
  For Clumsy, one by-value argument struct is one entry in `void* args[]`; it is
  not an array containing each struct field. This bypasses Rust's ABI/plan checks.
- Keep the selected device/current context unchanged and the stream alive longer
  than its buffers/modules. These owners are noncopyable and drain their stream
  before release. Destructors are best-effort; use checked `synchronize`, transfers
  or `measure` to observe execution errors. Raw function handles cannot outlive
  their module. This helper does not manage multi-device contexts or graph capture.
- This measures native kernels/library calls, not Tensor dispatch, Rust autotuning
  or async executor overhead. Existing Rust tests/benchmarks cover those paths.

## Native smoke test

`check-gpu-bench.cpp` validates an external AXPBY kernel with separate arguments
and Clumsy's reference FMA GEMM with its 104-byte aggregate argument. It checks
outputs before/after timing, callback counts and invalid measurement options.
The tiny shapes qualify the harness; their TFLOP/s are not tuned GEMM benchmarks.

Build in an ignored output directory. Replace the example architectures and NN
paths with artifacts for your devices, built using the existing kernel workflow
in `docs/src/development/cuda-debugging.md` and `clumsy-kernels/README.md`.

```sh
mkdir -p target/gpu-bench
nvcc -O2 -x cu -ptx -arch=sm_89 tools/gpu-bench-kernel.cpp -o target/gpu-bench/external.ptx
nvcc -O2 -x cu -cubin -arch=sm_89 tools/gpu-bench-kernel.cpp -o target/gpu-bench/external.cubin
nvcc -std=c++17 -O2 tools/check-gpu-bench.cpp -lcuda -o target/gpu-bench/check-cuda
target/gpu-bench/check-cuda target/gpu-bench/external.ptx target/kernels/nn/sm_89-ptx88/release-line-info/nn.ptx
target/gpu-bench/check-cuda target/gpu-bench/external.cubin target/kernels/nn/sm_89-ptx88/release-line-info/nn.cubin

hipcc -O2 --genco --offload-arch=gfx1201 tools/gpu-bench-kernel.cpp -o target/gpu-bench/external.hsaco
hipcc -std=c++17 -O2 -DGPU_BENCH_HIP tools/check-gpu-bench.cpp -o target/gpu-bench/check-hip
target/gpu-bench/check-hip target/gpu-bench/external.hsaco target/kernels/images/nn.gfx1201.hsaco
```

The host harness contains no device-language code; a configured host C++ compiler
can also build it with the selected SDK's headers/libraries (`cuda` + `cudart`, or
`amdhip64`). `nvcc`/`hipcc` above simply supply those include/link settings.
