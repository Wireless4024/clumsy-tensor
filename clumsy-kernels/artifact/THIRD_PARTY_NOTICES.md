# Third-party notices

Original Clumsy artifact parsing, build orchestration and integration code uses
MIT OR Apache-2.0; the complete texts are [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE). No adapted third-party source is recorded for
this package, so its source-package expression is the workspace's.

## LLVM interfaces and patterns

The AMDGPU lowering plugin in [src/hsa/amdgpu.cpp](src/hsa/amdgpu.cpp) and the
SPIR-V lowering plugin in [src/spirv/lowering.cpp](src/spirv/lowering.cpp)
include LLVM's headers, `llvm/Plugins/PassPlugin.h` among them, from the LLVM
development files the builder selects; this package carries no copy of their
declarations. The C++ sources are embedded in the optional author-side CLI and
emitted when building the plugins.

The workgroup release/acquire fences and LDS-only MMRA metadata follow
the synchronization pattern documented by `LDSBarrierOpLowering` in
[`mlir/lib/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.cpp` at `llvmorg-23.1.3`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.3/mlir/lib/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.cpp).
Clumsy uses LLVM IRBuilder calls on its own markers rather than an MLIR rewrite;
this credit does not describe the Clumsy lowering pass as an upstream LLVM
implementation.

## Packaged device images

This tool can package images supplied or compiled by its caller. Those images
retain the terms of the kernel source, linked compute code and device libraries
actually included. The artifact helper's source license does not relicense
them or assemble a complete binary-distribution notice bundle. The workspace
[distribution guidance](https://github.com/Wireless4024/clumsy-tensor/blob/main/NOTICE.md#source-packages-and-linked-distributions)
describes that separate check.
