# A shared native GPU driver

Clumsy owns its CUDA/HIP driver layer to give both backends one resource,
ownership and completion surface. The project needed control over those
contracts and over the native dependencies required to execute a kernel.
A small owned driver layer made it possible to support both vendors without
making a runtime compiler part of the core execution interface.

The common `GpuBackend` abstraction covers devices, allocations, streams,
events, modules and supported native graphs. Backend implementations supply
the native calls. Resources retain their local owners, so CUDA and HIP can
participate in the same local execution model described in the
[async chapter](async-execution.md).

This shared API still exposes capabilities and errors. It does not make
different hardware, allocation policies or supported signatures identical.
See the [backend interface](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/backend.rs)
and [resource ownership](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/resource.rs).

## Keep execution dependencies small

The core driver dynamically loads the execution libraries it needs:

| Surface | Native dependency |
| --- | --- |
| CUDA execution | CUDA driver API, such as `libcuda` or `nvcuda`. |
| HIP execution | HIP runtime, such as `libamdhip64`, and its platform dependencies. |
| Optional vendor GEMM | Separate cuBLASLt or hipBLASLt libraries when selected. |

The CUDA/HIP core does not require NVRTC or HIPRTC. Applications can load
prebuilt kernel images without carrying a source-compilation API through
every deployment. Kernel-image generation has its own compiler, assembler and
device-library requirements.

Building the host driver is also distinct from running it. The ordinary Linux
or Windows x86-64 build uses checked-in ABI declarations without SDK header
generation. Other targets require `vendor-header` and matching headers;
optional integrations can have additional build requirements. The aim is to
minimize the dependencies of a chosen path, not to claim every platform can
build or run with no vendor components.

The [dynamic loader](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/sys.rs),
[driver build](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/build.rs)
and [installation guide](../getting-started/installation.md) spell out those
boundaries.

## Why optional vendor GEMM exists

The project develops its own shared ALU and MMA kernels, but tuning every
matrix shape and GPU family requires substantial time and hardware access.
Optional cuBLASLt and hipBLASLt integrations provide a practical performance
path while that work continues.

They fit behind the same local device/stream ownership. Common plan and
workspace contracts are shared; native ABI calls remain vendor-specific.
The selection preserves the requested precision contract and retains custom
kernels for cases outside the supported vendor path.

These are vendor BLAS implementations, dynamically loaded when requested.
Optional managed library acquisition is a separate packaging/build choice;
enabling a BLAS interface does not mean every application bundles those
binaries or installs a system GPU driver.

See the [BLASLt integration](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/blaslt.rs),
[vendor GEMM guide](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/vendor-gemm.md)
and [dense GEMM architecture](../kernels/alu-gemm.md).

[All design chapters](index.md).
