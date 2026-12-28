# Clumsy's GPU Driver

Local CUDA/HIP resources over selected native ABIs. Both backends share
allocation, stream, buffer/view, event, module, and completion ownership.
`context.gpu()` exposes the context's immutable [launch facts](../docs/src/kernels/launch.md#hardware-facts-versus-compiled-function-resources) without loading any kernel.

Building this crate needs nightly Rust; the [installation guide](../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

The [driver design](../docs/src/design/native-driver.md) explains the common
CUDA/HIP surface, minimal execution dependencies and optional vendor GEMM.

| Task | Guide |
| --- | --- |
| See what each backend supports, CUDA against HIP | [Capability table](../docs/src/features/clumsy-gpu-driver.md) |
| Retain buffers and native modules safely | [Resources and ownership](../docs/src/runtime/resources.md) |
| Wait for a recorded stream point | [Completion](../docs/src/runtime/completion.md) |
| Measure elapsed device time on a stream | [GPU timing events](../docs/src/development/profiling.md#time-a-kernel-with-gpu-events) |
| Read into reusable host slots and upload them | [File I/O](../docs/src/runtime/file-io.md) |
| Select file I/O policy and read reports | [File I/O policy](../docs/src/runtime/providers.md) |
| Configure SDKs and runtime visibility | [Environment](../docs/src/getting-started/environment.md) |
| Compile and probe DLLs on Windows | [Windows setup and verified scope](../docs/src/getting-started/windows.md) |
| Add profiling annotations | [Profiling](../docs/src/development/profiling.md) |

## Features

No features exposes common types, file I/O policy and reports, and host
completion wakeups without a GPU SDK or native loader; `clumsy-runtime` owns
file keys and reusable byte regions. `cuda` and `hip` enable their respective
native bindings and registered transfer slots; the default path on Linux and
Windows x86-64 uses checked-in declarations without SDK headers or bindgen.
`vendor-header` replaces these declarations with bindings generated from the
selected SDK. On Windows, host builds and DLL loading are checked separately
from the unfinished GPU execution path.
The owned local runtime supplies the default file path: Linux io_uring when
available, otherwise bounded workers and staging copies with local buffer owners.
Default files require an active owned runtime; see the
[runtime guide](../docs/src/runtime/index.md) for application entry points and
executor integration.
`profiling` adds NVTX3 (`cuda`) or ROCTx (`hip`) host range annotations and is
enabled directly on this crate by the application (`clumsy-gpu-driver/profiling`);
Tensor and NN do not forward it, and without it the same calls are no-ops.
See the [feature guide](../docs/src/getting-started/features.md).

`DeviceReservation` provides optional coordination for development jobs sharing
GPUs on one machine. It defaults to off; normal workloads leave it off. See
[development device locks](../docs/src/getting-started/environment.md#queue-gpu-jobs-across-checkouts)
for configuration and multi-card limits.

Independently registered GPU providers can use this public type without enabling
a native backend feature. Acquire it before driver initialization and retain it
until queued work and device shutdown finish. The bundled WGPU provider uses
this ownership contract.

GPU completion behavior is selected when an execution owner is created.
`Device::new` reads `CLUMSY_GPU_COMPLETION=cooperative|blocking` once; unset means
`cooperative`, and invalid values are errors. `Device::with_options` accepts
`DeviceOptions { completion: CompletionMode::Blocking }` (or `Cooperative`)
without reading that variable. `DeviceOptions::default()` is always cooperative.
The chosen mode is immutable and available through `device.completion_mode()`.
Streams on the same `Device` share a [pool of idle completion events](../docs/src/runtime/completion.md#cudahip-event-completion) on both backends. To measure host event and completion costs, run `cargo run --release -p clumsy-gpu-driver --features cuda --example event_pool_cost -- cuda` (replace both `cuda` arguments with `hip` for ROCm).

Both modes expose the same completion and transfer APIs. Cooperative completion
lets the executor run other work while pending; Clumsy can optionally
[space out native event queries](../docs/src/runtime/completion.md#cudahip-event-completion).
Blocking completion waits on the calling
thread. Blocking owned transfers finish during submission and return an
already-completed ticket without creating an event. Resource retention, stream
ordering and pending-drop cleanup are the same in both modes. `clone_htod_async`,
`memcpy_dtoh_async`, `clone_dtoh_async`, and `download_raw_async` use owned staging
with that policy. Their synchronous counterparts remain explicit blocking calls.
Use `stream.clone_dtoh(&buffer)?` for a blocking read into a new `Vec<T>`;
the native driver fills that vector and may stage pageable memory internally.
`read_into` instead registers the spare capacity of a caller-supplied `Vec<u8>`
for an asynchronous read.
The policy does not select a file I/O backend or change native context flags or
allocation behavior. See [borrowed transfers](../docs/src/runtime/completion.md#borrowed-transfers)
for destination lifetime and native setup/cleanup limits.

For repeated transfers, retain a `TransferPool` and use its `clone_htod_async`,
`download_raw_async`, or owned-slot `upload`/`download` methods. Completed slots
can be reused without another registration; the pool's fixed capacity bounds
the retained pinned memory. For [byte transfers](../docs/src/runtime/file-io.md#file-to-gpu),
`clumsy_runtime::transfer(source, pool.destination(buffer))` accepts embedded
bytes or a file region and can select native DMA-BUF reads before staging.
For [tagged messages](../docs/src/runtime/index.md#tagged-device-messages),
use `endpoint.recv_into(tag, len, pool.destination(buffer))` to receive and
`pool.send_device(&endpoint, tag, buffer, options)` to send. By default one
slot must fit the whole message and only an exact receive is uploaded. Opting
into fabric registration allows a receive to modify device bytes even on error.

On Linux, [`hip::Buffer<u8>::export_dma_buf`](src/hip/dma_buf.rs) synchronizes
the stream once and returns an owned, exclusive DMA-BUF range. It loads
`libhsa-runtime64.so.1` on demand. Use `export.mapped(&slots)` as an explicit
destination for `transfer` or `recv_into` to stage in `ReadBuffers` and then
copy through the CPU mapping. An unsupported mapping is an error, not a
request to fall back to a HIP upload.

```rust
let mut export = buffer.export_dma_buf()?;
export.write_from_host(bytes)?; // Can repeat with the same byte count.
export.close()?;               // Release before GPU use; Drop also closes.
```

`cublaslt` includes `cuda`; `hipblaslt` includes `hip`. They add lazy, stream-bound
math-library handles. `CLUMSY_CUBLASLT_LIBRARY` and `CLUMSY_HIPBLASLT_LIBRARY`
select exact library paths. hipBLASLt bindings use the same selected/header
switch as the driver; cuBLASLt bindings are
[always generated from the SDK header](#native-setup). Tensor, NN and
Transformer forward these features and `vendor-header`.
They also forward `vendor-library`, which optionally acquires matching SDK
headers and runtime libraries without enabling bindgen.
The Tensor route preserves the requested precision, reuses vendor plans and
workspaces, and retains custom GEMM for unsupported variants/layouts. See the
[vendor GEMM qualification](../tools/vendor-gemm.md) for the current type matrix.
Vendor TF32 uses its native conversion without a separate rounding/packing pass.

## Managed vendor libraries

The managed acquisition profiles currently target Linux. On Windows, install
SDKs directly; see the Windows guide above.

`vendor-library` acquires matching vendor-owned headers, libraries, dependencies
and resources for the selected backends. It keeps their original licenses/EULAs
and notice files beside the payload. Clumsy's own code remains `MIT OR Apache-2.0`.
`cublaslt` generates its bindings from the acquired `cublasLt.h` without another
feature. Use `vendor-header` as well to generate the other bindings from the
acquired headers.

```sh
# Review the vendor terms and explicitly permit downloads.
CLUMSY_VENDOR_ACCEPT_LICENSES=1 \
  cargo build -p clumsy-tensor --no-default-features \
  --features cublaslt,vendor-library

# RX 9070/XT deployment family; complete ROCm 7.14.1 bundle.
CLUMSY_VENDOR_ACCEPT_LICENSES=1 CLUMSY_ROCM_ARCH=gfx120X-all \
  cargo build -p clumsy-tensor --no-default-features \
  --features hipblaslt,vendor-library
```

Explicit SDK roots bypass acquisition. Unset those roots when choosing a managed
version/manifest; conflicting selections fail clearly. `CLUMSY_CUDA_VERSION`,
`CLUMSY_ROCM_VERSION` and a JSON `CLUMSY_VENDOR_MANIFEST` provide version and
packaging overrides. `CLUMSY_VENDOR_OFFLINE=1` reuses verified cached payloads;
`CLUMSY_VENDOR_ROOT` relocates a complete bundle at runtime. Exact library
overrides still take precedence. See [managed acquisition](../clumsy-vendor/README.md)
for the full interface, prefetch command, AMD digest override and cache behavior.
The [acquisition guide](../tools/vendor-library.md) describes cache integrity
and package boundaries.

## Native setup

The selected ABI covers **Linux and Windows x86-64**. Its reference declarations
come from CUDA 13.3 and ROCm 7.2.4 / hipBLASLt 1.2.2 on Linux, where
it is qualified on devices. On Windows it agrees with the declarations generated
from the CUDA 13.5 and ROCm 10.1.0 headers, apart from the SDK version constants
and MSVC's signed enum aliases, and every selected HIP and hipBLASLt
symbol resolves in those SDKs' libraries; the CUDA driver library and device
execution are unqualified there.
These are qualification baselines, not claims that every older or newer runtime
is compatible. The loader requires every selected symbol and keeps the loaded
library alive for the lifetime of its API table. The selected CUDA table makes
two exceptions for older NVIDIA drivers: it resolves `cuEventElapsedTime_v2`
under the original name `cuEventElapsedTime`, which has the same prototype,
when the driver lacks the new one, and it loads without `cuFuncGetParamInfo`,
in which case a kernel's parameter list is not checked against the host
signature when the kernel is resolved. NVIDIA driver 580 (CUDA 13.0) exports
both newer symbols and driver 535 (CUDA 12.2) exports neither. A
`vendor-header` build requires both, like every symbol it generates. What lends
device memory to another process is built on Linux alone, so only the Linux
tables select its calls. Only the subset used by Clumsy is exposed; this is
not a complete SDK binding crate.

```sh
# Runtime libraries are needed when used, but this build needs no SDK headers.
cargo check --locked -p clumsy-gpu-driver --features cuda,hip,hipblaslt

# cuBLASLt bindings are generated from cublasLt.h, so this one needs the header.
# Set CUDA_HOME when the SDK is somewhere the header search does not look.
cargo check --locked -p clumsy-gpu-driver --features cuda,cublaslt

# Rebuild the whole native API from installed development headers instead.
CUDA_HOME=/usr/local/cuda ROCM_HOME=/opt/rocm \
  cargo check --locked -p clumsy-gpu-driver \
  --features cuda,hip,cublaslt,hipblaslt,vendor-header
```

**cuBLASLt has no checked-in declarations.** Whether NVIDIA's terms allow
publishing declarations derived from `cublasLt.h` is unclear, and only NVIDIA's
lawyers can settle it, so this crate does not ship them. A build with `cublaslt`
runs bindgen over the `cublasLt.h` of your CUDA SDK, taken from the managed
`vendor-library` bundle or found by the header search, and needs libclang. The
built-in GEMM needs none of this and is what a build without `cublaslt` uses.
See the [notices](THIRD_PARTY_NOTICES.md#nvidia).

**SDK headers are searched for.** A root variable such as `CUDA_HOME` or
`ROCM_HOME` is strict: only that root is used. With none set, the build tries
the usual install locations in a fixed order, warns when it settles on one that
is not the installer's default, and lists every path it tried when it finds
nothing. The [environment guide](../docs/src/getting-started/environment.md#visibility-and-sdk-roots)
has the order, and says how long a detected root is kept. Tools and runtime
libraries are not found this way.

Select only the backends you need. `vendor-header` does not enable a backend or
download anything. It requires libclang plus the selected SDK's complete include
tree; hipBLASLt headers also require C++17 parsing. `LIBCLANG_PATH` can select
libclang.
The feature is forwarded by Tensor, kernels, NN and Transformer.
Cargo unifies it across the driver's consumers. It replaces the selected
declarations at build time, rather than retrying a failed native call with a
different ABI. Use a matching SDK/runtime combination; regenerating declarations
cannot add an absent runtime symbol or unsupported GPU operation.

| Enabled component | Runtime library / exact override | Installation |
| --- | --- | --- |
| `cuda` | `libcuda.so.1` or `.so`; `CLUMSY_CUDA_LIBRARY` | [NVIDIA driver](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/latest/index.html) |
| `hip` | `libamdhip64.so.7`, `.so.6` or `.so`; `CLUMSY_HIP_LIBRARY` | [ROCm 7.2.4 packages](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/install/install-methods/package-manager-index.html); the `rocm-hip-runtime` package supplies the runtime, development packages supply headers |
| `cublaslt` | `libcublasLt.so`, `.so.13` or `.so.12`; `CLUMSY_CUBLASLT_LIBRARY` | [NVIDIA component archives](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#tarball-and-zip-archive-deliverables) |
| `hipblaslt` | `libhipblaslt.so.1` or `.so`; `CLUMSY_HIPBLASLT_LIBRARY` | [hipBLASLt installation](https://rocm.docs.amd.com/projects/hipBLASLt/en/docs-7.2.4/install/building-installing-hipblaslt.html) |

An exact library override is strict and should name the real runtime, never an
SDK linker stub. The runtime's dependent libraries must also be discoverable by
the platform loader. A missing-library error reports the attempted paths, exact
override, binding source and installation link. A missing-symbol error preserves
the symbol name and asks for a compatible runtime. CUDA/HIP native error displays
include their runtime description when the API is already loaded; BLASLt errors
include status names. Formatting an error does not initialize a driver.

Two features need SDK headers without `vendor-header`. `cublaslt` is described
above. `profiling,cuda` compiles the NVTX3 C bridge and needs
[NVTX3 headers](https://github.com/NVIDIA/NVTX), taken from `NVTX_INCLUDE_DIR`,
the managed bundle or the same header search. Building GPU artifacts can require separate
assembler/LLVM tools even when the host driver uses selected declarations.

Maintainers can compare the selected declarations with freshly generated headers:

```sh
cargo test --locked -p clumsy-gpu-driver \
  --features cuda,hip,cublaslt,hipblaslt,vendor-header \
  --test vendor_abi
```

This checks function signatures, constants, sizes, alignments and field offsets.
Only this conformance fixture compiles both declaration sets; normal
`vendor-header` builds bypass the selected tables. The fixture compiles for Linux
and for Windows GNU targets; its header explains why MSVC targets are excluded.
On `windows-gnullvm`, where libclang supplies libc++ headers, bindgen currently
fails on the C++ hipBLASLt header, so leave `hipblaslt` out of the fixture's
features there. Native execution still needs
separate qualification against the target runtime and hardware.

Clumsy's own code remains `MIT OR Apache-2.0`. The crate includes
[source provenance and vendor notices](THIRD_PARTY_NOTICES.md) for its selected
declarations. Acquiring vendor headers or shared
libraries does not relicense them. See the [dependency/license audit](../tools/vendor-dependencies.md)
for component terms. `vendor-header` alone performs no downloads; optional
`vendor-library` acquisition never installs a system driver.

GPU resources stay on their owning thread. File workers receive `Send` staging;
host-slot ownership and copy-back remain local. Transfer pools allocate anonymous
host mappings and register them with `cuMemHostRegister_v2` or `hipHostRegister`.
They do not allocate through `cudaMallocHost`. Native io_uring can read directly
into a leased slot. `RegisteredBuffers::new(pool.allocations())` registers the pool's mappings with the ring once for [fixed-buffer reads and writes](../docs/src/runtime/file-io.md#optional-registered-file-io).
HIP uses `hipMalloc`/`hipFree` for device allocations by default; asynchronous
host waiting does not require stream-ordered allocation.

Runnable consumers are [`completion`](examples/completion.rs),
[`owned_pipeline`](examples/owned_pipeline.rs) and
[`profiling`](examples/profiling.rs). Each explains the backend features it
needs. For example:

```sh
cargo run --locked -p clumsy-gpu-driver --features cuda --example completion -- cuda
cargo test --locked -p clumsy-gpu-driver --no-default-features --doc
```

These APIs do not make Tensor/NN execution or model acquisition asynchronous.
