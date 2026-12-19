# HIP

The `hip` feature uses native AMDGPU code objects through the HIP runtime. It does
not compile kernels through HIPRTC at execution time. Use the repository's nightly
Rust toolchain, LLVM tools, and a compatible ROCm SDK/runtime.

## Non-text model checks

Vision, image generation/editing, Whisper, Qwen3-ASR and Qwen3-TTS expose native
HIP checks. The [transformer manual tests](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#native-hip-non-text-checks)
describe the required image bundle, reference assets and explicit test filters.
Functional trained image and speech execution has bounded coverage; strict
reference differences remain. Diagnostic runs and successful output generation
do not establish numerical parity with the saved PyTorch CUDA references.

## FP8 matrix adapter

The shared FP8 matrix interface selects native WMMA for standard E4M3FN and E5M2
operands with F32 accumulators when the code object is compiled for gfx1200 or
gfx1201, wave32, with WMMA enabled. The capability comes from the device compiler
flags and the matrix lane width. Other AMD processors, wave64 code objects and
FP8 atoms with non-F32 accumulators retain the software implementation.

The adapter maps the logical `m16n8k32` fragments to two native K16 WMMA
operations. Shared kernels use the same matrix interface and
`Memory::get`/`Memory::set` IO; register adaptation and instruction selection
belong to the backend adapter. This covers the explicit
[scaled-FP8 weight computation](../tensors/scaled-fp8.md#fp8-weight-computation)
and the E4M3FN matrix operations used by
[paged FP8 attention](../tensors/paged-attention.md#scaled-fp8-attention).
F16/BF16 Tensor outputs still accumulate in F32 and convert in the epilogue.
Standard FP8 encodings are not interchangeable with the gfx942 FNUZ formats.

## Optional hipBLASLt GEMM

The `hipblaslt` feature includes `hip` and prefers hipBLASLt for supported dense
GEMMs. The gfx1201 path has native validation for FP32, FP16/BF16 with FP32
accumulation, and standard E4M3/E5M2 with FP32 accumulation. Exact FP16
accumulation and FP64 currently retain the custom implementations. A TF32
permission retains full FP32 on this AMD route.

The explicit [scaled-FP8 matrix API](../tensors/scaled-fp8.md#fp8-weight-computation)
also uses hipBLASLt for eligible tensorwide E4M3FN/E5M2 inputs with F32/F16/BF16
output. Payload pointers exclude the fixed scale headers; separate device scale
pointers are rebound for every enqueue. Unsupported views and block-scaled FP8
use the shared kernel.

The build needs no hipBLASLt headers; install the matching hipBLASLt library
where the program runs. Runtime loading is lazy and supports
`CLUMSY_HIPBLASLT_LIBRARY`. Each execution stream
owns its handle, plan cache and workspace; the ordinary conservative HIP
allocation policy is preserved. See [vendor GEMM](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/vendor-gemm.md).

## FP8 matrix benchmark

Use the bounded benchmark with matching NN/DATA/REDUCE/UNARY images. The final
backend argument is `hip`; omitting it preserves the default CUDA invocation.
`hipblaslt` includes the HIP host feature and enables the matched vendor reference.

```sh
CLUMSY_TEST_KERNEL_IMAGES=/path/to/gfx1201-images \
cargo run --locked --release -p clumsy-tensor --no-default-features \
  --features hipblaslt,clumsy-kernels/kernel-nn,clumsy-kernels/kernel-data,clumsy-kernels/kernel-reduce,clumsy-kernels/kernel-abs,clumsy-kernels/dtype-f32 \
  --example fp8_matmul_bench -- 64 256 256 10 e4m3fn hip
```

Source: [fp8_matmul_bench.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/fp8_matmul_bench.rs).

Arguments are `M N K REPEATS FORMAT BACKEND`; the other format is `e5m2`.
The benchmark prints the selected device architecture, loaded NN image information
and supplied image directory. It uses the supplied image as-is, so the same host
runner can compare software and native matrix images on the same GPU.

Prepared custom and hipBLASLt timings use hardware events on the same execution
stream, identical raw FP8 payloads and device decode-scale headers. Preparation,
allocation and transfers are outside those event intervals. The weight-only
comparison retains dense F32 activation precision. The public-API timing includes
AbsMax preparation, allocation, dispatch and synchronization; it follows enabled
vendor routing and reports its vendor enqueue statistics. The prepared custom
timing launches the NN entry directly even when `hipblaslt` is enabled.

## Build images for your GPU

The processor below is an example; choose the processor reported by your device.

```sh
cargo xtask amdgpu --gfx gfx1201 --all-families
CLUMSY_DEVICE='hip(0)' cargo run --locked -p clumsy-tensor --features hip --example device
```

Source: [device.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/device.rs).

Use `--family nn,ggml --ggml` to build the nn and packed GGML images together.
`--all-families` includes the GGML family only with `--ggml`. The families
share one Cargo build and dependency cache, but publish separate code objects.
The reduction family retains its own workgroup limit. Set `CARGO_BUILD_JOBS`
to cap Cargo's parallelism. `--clean` removes the shared Cargo cache
only after all requested images are published.
Select a single family to also emit its named LLVM IR for inspection.
`--package <crate> --name <module>` supports another device family. Build required
images before tests or applications that need them.

Images are published to `target/kernels/images/<family>.<gfx>.hsaco`; vendor
math uses `target/kernels/vendor-math/images/`. Multiple processors coexist in
one store. These paths are relative to the workspace, not the host Cargo target
directory. `--out-dir <dir>` publishes directly to another image store, including
selected images. Compiler outputs and logs remain in per-processor working
directories. The next host build embeds the chosen published files.

Each published image has its receipt beside it, for example
`optim.gfx1201.receipt.json`. A
host build that embeds the built-in images stops when a family's image or receipt is
missing or malformed, when the receipt names another image, compiler or math
selection than the host's, or when the image manifest's resolved package
features do not cover the host's required exports. The full built-in catalogue
requires unrestricted pointwise operations and dtypes; a host built with `ggml`
also requires it in the `nn` and `ggml` images. Missing package-feature metadata
requires rebuilding older images. Each of those messages names the command that
rebuilds the images; when a `CLUMSY_AMDGPU_<FAMILY>` override supplied a missing
or malformed image, the message names that variable instead. A host built
without `ggml` accepts an image built with it. The receipt does not record
device sources: rebuild the images after editing a kernel.

The built-in HIP images are all or nothing. With none supplied for a family the
build embeds, by a store, an archive or a `CLUMSY_AMDGPU_<FAMILY>` override, the
build embeds none; a
workspace build prints one warning. Every family then takes its image at run
time, and a missing one is an error at first use. Once any is supplied, the
rules above apply to every family.

`CLUMSY_AMDGPU_<FAMILY>` explicitly overrides a code object at build time; the
override needs its receipt beside it too. It replaces the store entry for that
processor and preserves the other processors. `CLUMSY_KERNEL_BUNDLE` selects the
whole store instead of the default. HIP collection does not require `bundle`.
`CLUMSY_KERNEL_IMAGES` can supply prebuilt runtime images. The loader checks target,
entry names, and argument sizes/alignment. Do not suppress those checks to load an
image from different operation sources.

## Rust allocation inside kernels

A kernel crate that needs allocation enables `alloc` on its own
`clumsy-compute` dependency. The ordinary `cargo xtask amdgpu` or `amdgpu`
command carries that dependency requirement into the image; downstream users
keep selecting `hip` with no allocation-specific feature or build flag.
The device builder links OCKL with Rust through LTO so HIP receives the native
heap/hostcall metadata. Rebuild the image after changing a kernel dependency;
host features do not retrofit an already-built HSACO.

`Box`, `Vec`, and `DynLayout` use the HIP device heap, with no Clumsy allocation
size or alignment cap. Native memory exhaustion and platform/runtime support
still apply. Device allocations must be freed through their device allocator,
not the host `hipFree` buffer path. Host allocation behavior and allocator-free
device defaults are unchanged.

## Allocation and completion

Ordinary HIP allocations use `hipMalloc` / `hipFree`. Advertising memory-pool
support does not automatically enable stream-ordered allocation. The diagnostic
`CLUMSY_HIP_FORCE_STREAM_ORDERED=1` override is read at owner creation; invalid
values and forcing without pool support fail. See
[troubleshooting](../development/troubleshooting.md#hip-allocation-policy).

Device setup enables best-effort default-pool retention even while allocation
remains synchronous. `CLUMSY_MEMPOOL_RETAIN=0` opts out; see
[memory-pool retention](../getting-started/environment.md#memory-pool-retention).
Retention does not qualify or enable the unsafe stream-ordered allocator.

Host-side asynchronous completion, file workers, and owned transfers are separate
from native allocation policy. They do not require enabling `hipMallocAsync`.
The `gfx1036` idle-write workaround addresses a different issue.

## Prepared graph timing

`operation::kernel::Prepared::time(repetitions)` captures the ordinary HIP kernel
launch path and retains an executable graph for that repetition count. Inputs,
outputs, metadata and scratch are prepared before capture and retained through
replay; graph teardown precedes releasing the buffers. Synchronous allocation
remains the default. Do not enable `CLUMSY_HIP_FORCE_STREAM_ORDERED` to use graphs.

Native timing events bracket each graph replay. The result is a device batch
duration, not a host timer or isolated kernel latency: graph scheduling and
queue gaps remain included. Callers own warmup, sampling and exclusive GPU use.
The benchmark primes capture/first replay outside its samples. Capture cannot
nest. `fastrace` remains compatible: this explicit timing path suppresses its
extra GPU event pairs across capture/replay, while ordinary execution remains
traceable. See [event tracing](../development/profiling.md#fastrace-host-spans-and-gpu-durations).

Captured launches omit the ordinary HIP dispatch marker. The timing-end event
records the post-replay release instead; ordinary dispatch keeps its marker.
Raw graph callers must preserve that release requirement and all captured
buffer/module lifetimes.

The replay path is currently scoped to gfx1201. Cooperative kernels and other
AMD processors remain unqualified for this path.

## Known code-generation issues

- [Scalar loads before aliasing stores](../development/hip-debugging.md#scalar-loads-before-aliasing-stores):
  a missing completion wait can make an ordinary read observe a later write
  through another pointer. Reproduced with LLVM 23.1.5 on gfx1201 wave32;
  [LLVM issue #203610](https://github.com/llvm/llvm-project/issues/203610) tracks
  the backend defect. Disabling NoAlias lowering does not avoid it.
- [Wave64 frame-index compilation failure](../development/hip-debugging.md#wave64-frame-index-compilation-failure):
  LLVM 23.1.5 can fail register scavenging when lowering the decimal guard helper.
  The production catalogues do not export those decimal entries.

## Toolchain details

SDK selection follows [environment variables](../getting-started/environment.md).
The LLVM plugin supports static `shared_memory!` declarations and documented
global-pointer/atomic/workgroup annotations when its LLVM version matches the compiler.
Static declarations need `--plugin require`, the default for `cargo xtask amdgpu`;
`LaunchShared` does not need the plugin. The external `amdgpu` CLI defaults to
`--plugin off` so its atomic-memory promise remains opt-in. An unlowered static
declaration fails linking with the plugin off.

For `Global` memory handles, the enabled plugin lowers the pointer annotation to
LLVM global address space 1, allowing global-only loads, stores and atomics.
LLVM still owns access widths, completion waits and scheduling. Native raw
pointers remain generic. With `--plugin off`, the annotation is an identity and
the same Rust IO remains valid, using ordinary flat addressing.

Enabled-plugin builds reject missing/unknown LLVM versions, a major-version
mismatch, or a failed plugin build before compiling device code. Both rustc's
LLVM and the development tools selected by `LLVM_CONFIG` must use LLVM 23,
the plugin's supported ABI; patch versions need not match.

The enabled plugin marks atomic read-modify-write and compare-exchange operations
as accessing **device-local memory**, with neither fine-grained coherent-host nor
remote/peer memory. Kernels using these annotated atomics must honor that memory
restriction. A mapped host allocation or peer pointer does not satisfy it merely
because the GPU can address it. This is a correctness contract, not just a tuning
hint. Source: `clumsy-kernels/artifact/src/hsa/amdgpu.cpp`.

Compute's `Memory` atomics honor their `Scope` through linked LLVM IR leaves.
The leaves join the module after the pass has run, so they carry the same
marking only under `--cfg clumsy_amdgpu_plugin`. `amdgpu` and
`cargo xtask amdgpu` set it whenever the plugin is enabled. A hand-assembled
build that loads the plugin must pass it as well. Without it, LLVM expands
unmarked min/max and bitwise atomics into compare-swap loops wherever
fine-grained or remote memory would break the native instruction: at system
scope on gfx12, at every scope on gfx10.3. That is slower but still correct.
Floating-point add always uses a compare-swap loop; the
[leaf generator](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/build/atomic_ir.rs)
records the gfx1201 measurement behind that choice.

For register budgets, private-array unrolling, device-call inspection, and native
fault diagnosis see [HIP debugging](../development/hip-debugging.md) and
[AMDGPU kernel optimization](../development/amdgpu-optimization.md). Backend feature support is separate
from [file I/O policy](../runtime/providers.md).
