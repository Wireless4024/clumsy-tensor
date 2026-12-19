# Kernel architecture

Kernel authors can use the compute and driver layers without depending on NN model
names or Tensor persistence. Keep numerical code, launch binding, resource ownership,
and model policy separate.

For the reasoning behind these boundaries, read the
[design chapters](../design/index.md), especially
[shared CPU/GPU compute](../design/compute.md) and
[memory and Tensor](../design/memory-and-tensors.md).

| Component | Responsibility |
| --- | --- |
| `clumsy-compute` | Datatypes, element/byte layouts, memory handles, SIMD, scalar operations, and traversal. |
| `clumsy-compute-macros` | Generated kernel entry conventions and descriptors. |
| `clumsy-kernels` and family crates | Exported operations, images, validation, and native submission. |
| `clumsy-gpu-driver` | Local CUDA/HIP resources, native APIs, completion, and physical byte I/O. |
| `clumsy-tensor` | Initialized storage, checked views, dtype dispatch, autograd and forward capture. |
| `clumsy-nn` | Named state, constructors, modules, placement, persistence, and optimizer orchestration. |

`DynLayout` describes element-indexed runtime shapes/strides. Compute's byte-layout
objects serve physical buffer/shared-memory composition. Do not interchange their
units silently. `RawTensor` combines a memory handle with layout for shared
traversal; it does not create a second high-level tensor allocator.

GPU owners are concrete and local. Raw addresses require retained owners and the
correct stream; a pointer does not authorize cross-thread or cross-stream use.

The `built-in` feature packages supplied family images. Custom consumers can
disable it and provide external images while retaining the ordinary driver and
source validation. Keep host loaders and archive parsers out of device artifacts.

## Select kernels by instruction capability

Keep one shared kernel body. Select its backend adapter by the instructions,
wave size, and operand layout it needs, not by the GPU used to test it. If two
generations implement the same operation with different register layouts, put
the difference in the fragment loads and instruction adapter, not in a copy
of the kernel.

Use compiler or device features to express the requirement. When the toolchain
expresses an instruction through an architecture level, use the oldest level
that provides the required instruction and ABI. A test on SM89 does not make
SM89 the minimum for an SM80 instruction. Keep the existing fallback for targets
that lack a required capability; do not use a list of tested SM or gfx targets
as a dispatch gate.

A PTX level is a requirement of its own: a processor accepts levels older than
some of its instructions, as `sm_89` does for the FP8
[conversions](conversions.md#compile-time-native-leaves) and
[matrix atoms](alu-gemm.md#native-mma-policy-and-launch-tuning). In
`clumsy-compute`, `#[cfg(clumsy_min_ptx = "84")]` holds when the NVPTX flags name
level 8.4 or later. Flags that leave no level enabled
[stop the device build](../backends/cuda.md#toolchain-and-images), as flags
without a processor do. Use the combined instruction predicates emitted by
[`TargetProfile`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-rustflags/src/profile.rs), such as
`#[cfg(clumsy_cuda_cap = "ocp_fp8_conversion")]`, to pair the PTX requirement
with the actual compiler processor feature. A crate has these predicates only
when its build script prints them with `TargetProfile::emit_cfgs`; anywhere else
the name is an undeclared `cfg`. Keep the
fallback, software for the FP8 paths, for everything else: every level then has
the same operations and entries, and the level decides only how one is carried
out. The processor sets the lowest level that compiles, 7.8 for `sm_89`.

A processor without the instruction is the one exception to equal entries. A
software matrix atom is many times the code of the instruction, at every site
that would use it, and the driver compiles a whole module on its
[first load](../backends/cuda.md#first-load-of-a-ptx-image). An image for such a
processor therefore exports
[only the smallest dense matrix tile and no FP8 attention](alu-gemm.md#native-mma-policy-and-launch-tuning).
The host never selects a software dense matrix tile automatically, so dense
matrix products are unchanged there. FP8 attention has no other CUDA route:
it is [unavailable](../tensors/paged-attention.md#scaled-fp8-attention) on such
an image.

Report compilation, native correctness, and measured performance separately.
For example, a compatible target whose image builds but has not run on hardware
is **compiled; runtime untested**. Missing hardware is not evidence of failure
and is not a reason to disable that target.

Continue with [memory](memory.md), [raw tensors](raw-tensors.md),
[launch policies](launch.md), and [subgroup primitives](subgroup.md).
