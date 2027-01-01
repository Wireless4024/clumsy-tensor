# Clumsy's GPU Driver

What `clumsy-gpu-driver` does on each native backend, and where CUDA and HIP
behave differently behind the same types. Everything on this page is
available since **0.1**. The page is written by hand.

## Scope

A host crate. `Device`, `Stream`, `Buffer`, `Event`, `Module` and the graph
types are generic over a sealed backend trait with two implementations, `Cuda`
and `Hip`. There is no CPU or WGPU backend here. Other providers can share the
device lock (`DeviceReservation`), discovery types (`DeviceInfo`, `DeviceListing`)
and [`fastrace` sampling and completion records](../development/profiling.md#wgpu-passes)
(`GpuTraceQueue`, `GpuSample`) without using native driver events.

The crate binds the vendors' C interfaces and owns the resources created
through them. Handles are reference-counted and stay on the host thread that
created them.

## Cargo features

All off by default, and listed in the
[feature guide](../getting-started/features.md#driver). `cuda` and `hip` each
bring a backend with its transfers and completion. Without either, the
common types, the file I/O policy and the completion wake-ups remain, and no
native library is loaded.

The CUDA, HIP and hipBLASLt bindings are checked in, so those builds need no
SDK headers. The cuBLASLt bindings are not: `cublaslt` generates them from the
`cublasLt.h` of your CUDA SDK in every build and needs libclang. The
[driver README](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/README.md#native-setup)
says why.

With `CLUMSY_CUDA_PORTABLE=1`, enabling `cuda` together with `cublaslt`,
`vendor-header` or `vendor-library` is a build error. The CUDA
driver path still loads the host's `libcuda` at run time.

## CUDA and HIP

| Capability | CUDA | HIP |
| --- | --- | --- |
| Library lookup | `CLUMSY_CUDA_LIBRARY`, else the platform loader: `libcuda.so.1`, `libcuda.so` or `nvcuda.dll`. No SDK root is searched | `CLUMSY_HIP_LIBRARY`, else the SDK roots `ROCM_HOME`, `ROCM_PATH`, `HIP_PATH` and, on Unix, `/opt/rocm`, then the loader: `libamdhip64.so.7`, `.so.6`, `.so`, or `amdhip64_7.dll`, `amdhip64.dll`. With `vendor-library` the runtime of the SDK selected at build time, a managed bundle or an explicit SDK root, comes right after the override and nothing else is searched |
| Symbols | Every bound symbol must resolve, or loading fails | The same |
| Version check | None. A missing symbol is the only signal | None at load. `Context::runtime_version` reports the runtime's version, and `Device::keeps_borrowed` is decided by it |
| Device listing | Name, `sm_XY` target and total device-memory capacity, without creating a context. `integrated` is always false | Name, processor (`gcnArchName`), total device-memory capacity and `integrated` from ordinal properties, without creating an execution owner |
| `DeviceInfo::sensor` on Linux | Device-wide utilization and memory via optional NVML, matched by PCI address | Device-wide busy percentage and VRAM via AMDGPU sysfs at the discovered PCI address |
| Open and close | Retains the primary context and makes it current. Close releases it | `hipSetDevice`. Close does nothing: the context belongs to the process |
| Opened card information | `Context::pci_bus_id` returns domain:bus:device.function. `Context::driver_version` reports the supported CUDA API version | `Context::pci_bus_id` on Linux |
| Device allocation | Stream-ordered where the device reports memory pools, synchronous otherwise | Synchronous even where pools are reported. `CLUMSY_HIP_FORCE_STREAM_ORDERED=1` opts in, and fails without pools |
| `Device::take_allocation_peak` | Peak live allocation bytes across the owner's streams. Counts lent slabs, not borrowed mappings. A successful stream-ordered free stops counting at submission, not completion | The same |
| Pool retention | The default pool keeps its memory unless `CLUMSY_MEMPOOL_RETAIN=0` | The same |
| Pinned host memory | Registers the host mapping | The same |
| Host to device, device to host | Asynchronous copies on a stream or blocking transfers. `clone_dtoh` and unsafe `download_vec` return a filled `Vec<T>` without a second host copy by Clumsy | The same |
| [`TransferPool::destination`](../runtime/file-io.md#file-to-gpu) | Embedded bytes or files through one [leased host region](../runtime/file-io.md#stable-buffers-and-disjoint-regions) at a time | The same, with automatic native DMA-BUF reads on eligible Linux targets |
| [Tagged send and receive](../runtime/index.md#tagged-device-messages) | One pooled slot per message, or opt-in CUDA `FI_HMEM` registration on 64-bit Linux | The same staging, ROCr `FI_HMEM` or `FI_MR_DMABUF` registration on 64-bit Linux, or explicit staged receive through a writable DMA-BUF mapping |
| `Buffer<u8>::export_dma_buf` | No | Linux only. Owned, exclusive ROCr export via `libhsa-runtime64.so.1`. Host writes require a writable CPU mapping |
| Device to device | Linux only: `Stream::copy` between two extents one device addresses. `TransferPool::copy_to` goes through one registered host slot, across devices and across backends alike | The same |
| Memory lent to another process | Linux only. `Stream::lend` makes a slab with a file descriptor; `Stream::borrow` maps it in the other process. Run with two processes on one card | Linux only. The slab is exported as a DMA-BUF through ROCr and imported as external memory, and is larger than 2 MiB whatever was asked for. With ROCm older than 7.12.0 a borrower that lets go holds the memory until its process ends, and from 7.12.0 the lender has it back; `Device::keeps_borrowed` tells which the loaded runtime does. Run with two processes on one card, with ROCm 7.2.4 and with the runtimes of 7.10.0 to 7.14.1 |
| Fill | 8-bit and 32-bit asynchronous memset | The same |
| Events | Completion events from a per-device idle pool, with timing on request | The same |
| Completion mode | Cooperative by default, or blocking, from `CLUMSY_GPU_COMPLETION` or `DeviceOptions` | The same |
| Graph capture and replay | Capture, instantiate, upload and launch | The same calls. The [HIP backend](../backends/hip.md) page states where replay is qualified |
| Module load | From caller bytes: a complete native image, such as a cubin or NUL-terminated PTX | From caller bytes |
| Kernel launch | The launch symbols are bound here; the launch itself belongs to `clumsy-kernels` | The same |
| Device facts | `Device::gpu()` fills the [launch facts](../kernels/launch.md#hardware-facts-versus-compiled-function-resources) from device attributes | The same fields. `compute_unit_count` counts physical CUs, from ROCr on Linux |
| Several devices | Each `Device` owns one ordinal. Opening the same ordinal twice gives two independent owners | The same |
| Device lock | Optional [single-machine development coordination](../getting-started/environment.md#queue-gpu-jobs-across-checkouts), off by default | The same |
| [Profiling](../development/profiling.md#record-gpu-activity) | `profiling` enables `fastrace` host spans and GPU event durations without SDK headers; opt-in CUPTI kernel and copy timelines and device GR cycle samples on Linux x86-64 | The same, with ROCprofiler-SDK and device GRBM cycle samples |
| Vendor GEMM | cuBLASLt | hipBLASLt |

The [environment variables](../getting-started/environment.md) chapter owns
the full list of variables and their defaults.
[Resources](../runtime/resources.md), [transfers](../runtime/transfers.md) and
[completion](../runtime/completion.md) explain the mechanisms, and the
[native driver design](../design/native-driver.md) the reasons.

## Errors

`Error::kind()` classifies a native code without loading a library.

| `ErrorKind` | CUDA code | HIP code |
| --- | --- | --- |
| `OutOfMemory` | 2 | 2 |
| `NoDevice` | 100 | 100 |
| `NotFound` | 500 | 500 |
| `NoBinaryForGpu` | 209 | Not classified: it reports as `Other` |
| `Other` | Every other code, and every cuBLASLt code | Every other code, and every hipBLASLt and ROCr code |

## Platforms

The `cuda` and `hip` features build on Linux and Windows hosts. The checked-in
ABI covers x86-64. Any other architecture needs `vendor-header` and a matching
SDK. The crate [README](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/README.md)
records which of those combinations have been run.
