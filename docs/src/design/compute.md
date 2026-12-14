# Shared CPU and GPU compute

`clumsy-compute` is the core abstraction layer. Besides scalar math, it provides
the pieces needed to express GPU-oriented algorithms: memory spaces, layouts,
per-item state, subgroup collectives, shared scratch, cooperative traversal and
staged copies. CPU implementations of these abstractions let a kernel author
exercise the algorithm directly with `cargo test`, without a GPU or a second
implementation written just for the test.

For example, `SubgroupValue` represents lane-local values on a GPU and a collection
of logical lane values on CPU. `Workgroup` keeps one work-item's state on
the device and visits active items on the host. Algorithms can preserve their
phases, per-item accumulators and exchanges while the adapter supplies the
execution mechanics. CPU scratch and synchronous forms of staged copies make
the memory phases executable too.

The shared
[reduction and scan bodies](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/tests/common/subgroup_value.rs)
are a small example. The
[CPU test](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/tests/subgroup_value.rs)
calls them as normal functions; the
[CUDA entry wrappers](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/cooperative-kernels.rs)
compile that same source. From the repository root:

```sh
cargo test --locked -p clumsy-compute --test subgroup_value \
  same_reduction_and_scan_bodies_run_as_ordinary_cpu_calls
```

This is useful when changing a reduction, a tile schedule or an indexing rule:
the CPU test executes the shared algorithm, alongside any independent reference.
Native tests still establish GPU synchronization, target lowering and performance.
The host adapters execute logical phases; they do not simulate every possible
interleaving of GPU threads. A CPU pass cannot prove that a native barrier is in
the right place or that an instruction is available on a particular GPU.

CPU execution is primarily an unoptimized correctness oracle. CUDA is the main
optimization target; HIP shares the supported algorithms with its own lowering.
Coverage depends on the primitive, dtype and target. Adding a new operation can
require a missing execution adapter as well as the arithmetic itself.

See [subgroup and cooperative primitives](../kernels/subgroup.md),
[raw tensors](../kernels/raw-tensors.md) and
[dense GEMM](../kernels/alu-gemm.md) for larger uses of this foundation.

## Why the low-level path exposes unsafe contracts

Kernel entries, memory/traversal operations and intrinsic boundaries expose
unsafe interfaces where the caller must establish memory and execution
invariants. Pointee lifetime, initialized extent, aliasing, alignment and
cooperative participation can be established at their owning boundary, allowing
the inner algorithm to use direct accesses and explicit work phases.

The project also keeps traversal such as `RawTensor::map2` under its own control.
Some kernel iterations found that iterator/zip formulations did not optimize
into the desired loop. The mapping implementation can retain flat fast paths,
preselected alignment, packet I/O, scalar tails and a deliberate register-state
layout instead of asking an arbitrary iterator expression to communicate all
of that structure.

`unsafe` is not itself an optimization switch. It exposes obligations that
permit the low-level implementation; the generated code and measured workload
decide whether a particular formulation is faster. Other uses of iterators can
optimize well.

See [kernel entry contracts](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/kernel.rs),
[RawTensor mapping](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/raw_tensor/mapping.rs)
and the [memory design](memory-and-tensors.md).

## SIMD shares scalar arithmetic

For simple packet operations such as addition and multiplication, Compute
forwards to the element's `core::ops` implementation. The packet representation
and visible lane operations give LLVM the opportunity to form native vector
instructions while keeping the scalar arithmetic semantics in one place.
Division keeps its scalar numerical-policy path.

Complex functions can still use packet loads and stores even when arithmetic
remains lane by lane. A packet wrapper alone is not a claim that GELU or every
other complex operation vectorizes; that needs generated-code inspection for
the selected type and target.

The [SIMD implementation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/simd.rs)
and [packet guide](../kernels/simd.md) describe those interfaces.
[Compilation and dispatch](compilation.md) explains how specialized algorithms
and their launch policies reach the device.

## The foundation can serve other workloads

`clumsy-misc` demonstrates another use of these layers: compression, BPE
tokenization, sorting and related algorithms reuse devices, buffers, launches
and shared compute primitives. They do not need to express their work as
numerical Tensor operations. The crate still uses Tensor's device surface; this
is reuse of the existing infrastructure, not a claim that all dependencies
disappear.

For a first extension, choose the layer that owns the decision you want to
change. Follow the shared algorithm into its access and launch adapters, then
use the relevant [development checks](../development/testing.md).
The [kernel architecture](../kernels/architecture.md),
[module guide](../models/modules.md) and
[project skills](../development/ai-skills.md) provide more focused starting points.

[All design chapters](index.md).
