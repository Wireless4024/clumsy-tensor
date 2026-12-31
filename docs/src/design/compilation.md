# Compilation and kernel dispatch

Kernel algorithms, their exported entry points and their launch policies are
kept close together. Rust's type and const machinery describe specialized
implementations; the export carries the host policy that plans a legal launch
for the actual work and device.

## Why the project permanently uses nightly

Nightly is a deliberate part of the design. The project uses language and
compiler features that let the same Rust stack describe native GPU entries,
structured compile-time choices, numerical capabilities and low-level
representations.

| Feature family | What it is used for |
| --- | --- |
| `abi_ptx`, `abi_gpu_kernel` | Native CUDA and AMDGPU kernel entry ABIs. |
| `adt_const_params` | Structured compile-time choices such as GEMM tile-shape variants. |
| Specialization and associated-type defaults | Selecting supported arithmetic and operation implementations. |
| `repr_simd`, target-gated `f16` | Packet representations and native half-precision arithmetic. |
| Const traits, target intrinsics and experimental assembly | Compile-time computation and the native instructions required by supported backends. |

The feature gates are visible in
[Compute](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/lib.rs)
and the [kernel families](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/binary/src/lib.rs).
This is a permanent nightly policy, rather than a temporary plan to remove a
single feature gate.

The checked-in nightly is the last known working baseline. Releases update it
after validating a newer nightly, and newer stock nightlies beyond the pin are
expected to work, on a best-effort basis. Target tooling still has compatibility
requirements: the current AMDGPU path needs LLVM 23 and a compatible lowering
plugin. See the [toolchain policy](../getting-started/installation.md#rust-toolchain)
for the current versions and exact build requirements.

## Compiler hints follow the execution target

CPU adapters can hold arrays of logical workers, lanes and matrix fragments where
a native GPU thread holds only its own state. Expanding the same loops and helper
functions into every host specialization can make LLVM optimize much larger
bodies. Keep explicit inlining and loop-unrolling policy separate from the shared
algorithm, and measure both compilation and execution when changing those hints.

The shared [FP8 attention forward](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/nn/src/paged/flash/fp8.rs)
and [backward](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/nn/src/paged/flash/fp8_backward.rs)
matrix helpers apply their explicit `inline(always)` hints only on `nvptx64`
and `amdgpu`. The separate delta row reduction retains explicit callback inlining
on CPU.
[Matrix traversal](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/matrix.rs)
uses its `UNROLL` parameter to request full or disabled unrolling on those native
targets. CPU builds leave FP8 matrix helper inlining and matrix traversal
unrolling to the compiler, which can still choose either optimization through
its heuristics.

These policies keep the same exported variants, numerical operations, indexing
and cooperative phases. Normal builds retain each kernel owner's compiler hints;
changing them needs separate measurements. For example, the
[extrema accumulator helpers](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/reduce/src/extremes/aten.rs)
keep explicit inlining so constant min/max choices can propagate through
per-element updates.

The opt-in `fast-cpu-compile` Cargo feature applies `#[optimize(none)]` to
selected expensive CPU kernel workers and removes their explicit `inline(always)` hint.
This limits compiler optimization at the worker boundary while reusing the same
kernel algorithms and exports. Worker closures inherit this policy; separately
declared helper functions keep their own attributes. Normal builds and native GPU
targets retain their existing policies. CPU execution can be substantially slower, so omit this
feature for normal runtime benchmarks. See the [feature contract](../getting-started/features.md#fast-cpu-compilation)
and [build commands](../getting-started/devcontainers.md#faster-cpu-compilation).

The two GGML quantized product workers, the vector
[`mmvq`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/nn/quantized/ggml.rs)
and the tiled matrix
[`product`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/nn/quantized/ggml/tiled.rs),
take that policy without the feature in every CPU build that has debug
assertions, which the `dev` and `test` profiles do. Each is compiled once per
weight format and tile shape, and optimizing those copies otherwise dominates a
debug build. Quantized CPU products are slower there; release builds and native
GPU targets keep the workers inlined.

See the
[CPU execution model](compute.md) and the native
[CUDA](../development/cuda-optimization.md) and
[AMDGPU](../development/amdgpu-optimization.md) optimization guides.

## Launch policy belongs to the export

An exported kernel can attach a launch policy with the conceptual signature:

```rust
fn(&Argument, &Work, &LaunchContext<'_>) -> PlanResult
```

The common launcher provides work metadata and a borrowed context containing
the loaded function's device facts and current cached resources. The export's
policy owns the geometry and algorithm-specific requirements. Applications and generic runtime code do not
need another scattered set of per-kernel block-size decisions.

This separates three stages:

| Stage | What is selected or learned |
| --- | --- |
| Compilation | Algorithm and tile variants, entry ABI and the attached launch policy. |
| Device/module setup | GPU facts and resource usage of the actual compiled kernel. |
| Submission | The host evaluates the export-owned policy for the requested work and validates the resulting launch. |

For example, [dense GEMM](../kernels/alu-gemm.md#tiled-products) specializes tile dimensions
and shared-memory requirements at compilation. Export wrappers fix that shape;
it is not a device-side runtime argument. The host launch policy is a separate
calculation and can still use the workload and actual GPU resources.

Keeping this policy with the kernel contains the algorithm knowledge. It gives
each implementation a place to choose suitable geometry without claiming that
every plan is a measured optimum for every GPU.

See the [kernel export interface](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute-macros/src/lib.rs),
[typed launch planning](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/kernel.rs),
[GPU and resource facts](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/launch.rs)
and [GEMM specialization](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/nn/gemm/dispatch.rs).
[Launch policies](../kernels/launch.md) gives the detailed authoring contract;
[configuration](configuration.md) explains how supported build choices can
change without editing their call sites.

[All design chapters](index.md).
