# GPU intrinsics

`clumsy-gpu-intrinsics` exposes primitive-typed backend leaves generated from LLVM
TableGen definitions. Value wrappers, numerical policy, layouts, and Tensor
ownership remain in their respective layers.

## Delivered boundary

`clumsy-gpu-intrinsics/build.rs` calls `tblgen::TableGenParser` directly. LLVM's .td
records supply return/parameter types, names and intrinsic properties. The
selection list contains only record identifiers and project target gates.
`OUT_DIR/generated-nvvm.rs` is the generated NVVM Rust output; Cargo also
generates `OUT_DIR/generated-amdgpu.rs` from the separately pinned AMDGPU
TableGen file. Cargo watches the five `.td` inputs and the generator. No
separate regeneration command exists for the bindings; the
[capability table](../features/clumsy-gpu-intrinsics.md#regenerating-the-tables)
has its own.

There is no intermediate signature table, standalone generator, Python step or
handwritten type module.

The conversion bindings in `clumsy_gpu_intrinsics::nvvm` are primitive-only: `f2h_rn`, `f2bf16_rn`, `f2tf32_rna`, `f2i_rn` and nine FP8, FP4 and E8M0 pack and unpack forms;
two half-FMA bindings are also available (see [Narrow arithmetic](narrow-arithmetic.md)):
inputs are f32/u16/u32 and all results are u16/u32. Neither standard SIMD nor
CudaPacked nor public half/packed datatypes are introduced. LLVM's required
vector signatures are represented by a private generated repr(simd) type with
inline bitcasts. These are ABI adapters, not arithmetic or a packed-math API.
The nvvm module and generated instruction gates use cfg_if!.

The F16/BF16/FP8/FP4 wrappers, conversion policies, lane handling and CPU
fallbacks live in `clumsy-compute`. FP4 is one byte per scalar, and E8M0 is a
scale outside Float. The conversion bindings perform no tensor packing or arithmetic.

## Build requirements

Follow [Installation — LLVM 23 build host](../getting-started/installation.md#llvm-23-build-host)
for the complete setup, missing-library fixes, verification commands and optional
downstream Git override. Setup instructions are maintained there, not in separate
kernel or package guides.

Cargo build dependencies execute on the host even when the library targets NVPTX
or AMDGPU. The device library uses only cfg-if macros, with no LLVM/C++ runtime or
CUDA driver. CPU-only compute and Tensor use still excludes NVVM; workspace-wide
checks include the generation build script.

The bundled LLVM 23.1.3 input snapshot retains its provenance and license in
`clumsy-gpu-intrinsics/tablegen/manifest.json` and
`clumsy-gpu-intrinsics/LICENSE-LLVM`. The build-host SDK is separate from rustc's
bundled LLVM; nightly intrinsic linkage remains a version-sensitive compiler
interface.


## Backend boundaries

Use target-specific leaves only behind their target contracts. CPU fallback code
must not receive GPU address-space types or link a host CUDA/ROCm loader into a
device image. Common execution and subgroup interfaces provide the shared entry
points for kernel code.

Generation requires the matching LLVM development files at build time. Runtime
applications consume compiled images and do not need TableGen to load them.
Inspect `clumsy-gpu-intrinsics/build.rs` and its README for the generator and
available modules. [Conversions](conversions.md), [memory](memory.md), and
[subgroup primitives](subgroup.md) document the higher-level contracts.
