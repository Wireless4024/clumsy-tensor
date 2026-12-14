# Kernel integration and optimization backlog

This page records remaining implementation and performance work. Current usage,
numerical contracts and build instructions belong in the
[kernel guide](../docs/src/kernels/architecture.md).

## Acceptance and scope

Performance work follows the repository's
[ATen-first optimization and performance targets](../AGENTS.md#aten-first-optimization-and-performance-targets).

Use the version-matched reference's actual primitives, dtype and operation
sequence. Preserve correctness tolerances and compare identical inputs on the
same backend. Reuse shared compute, row and memory owners; share an algorithm
when another backend benefits rather than maintaining duplicate bodies.
Compilation or CUDA timing alone does not establish AMD correctness or benefit.

## Reduction and indexing work

- **Softmax:** continue from the shared ATen-derived row and persistent-worker
  implementations. Register and streamed wide-row paths still need complete
  performance coverage. Do not restart from retired cache-specific schedules.
- **LayerNorm:** preserve the aligned F32 vector route and separate moments/affine
  fallback, including every operand-alignment predicate. F64 short-row
  performance, an ATen HIP numerical reference and any fused fallback remain
  separate work. Forward results do not qualify backward statistics.
- **Extrema:** preserve distinct scalar value and indexed argmin/argmax contracts,
  including strict/relaxed exports. Complete the per-layout performance matrix
  and native HIP coverage before making broader support or speed claims.
- **Shared row/column reductions and sorting:** finish performance work without
  changing stable bit-key, NaN, signed-zero, wave-participation or reduction-tree
  behavior. Source sharing does not establish a speedup on every backend.
- **Scatter-add:** retain the ordered base-copy and atomic-update phases.
  Duplicate atomic updates are not source-ordered; plain scatter and additive
  scatter have separate correctness and performance contracts.

## Selective compilation and ordered image overrides

Just-in-time compilation of a limited operation/dtype set and ordered cubin
overrides remain deferred.

- Reuse compatible images and compile only requested kernels plus their required
  device-function dependencies.
- Cache identity must include source/dependencies, target architecture and
  effective compiler options.
- Resolve an ordered image list such as custom then stock per kernel. The first
  matching definition wins; a partial custom image must not hide unrelated
  stock kernels.
- Preserve existing kernel names, launch ABI, selective-build and image-loading
  infrastructure.

The implementation needs cold/warm loading checks, duplicate-name precedence,
custom-plus-stock execution and cache invalidation when code or target options
change. Record compile time and peak host memory for the selected workload.

## Thread coordinates and index widths

The extrema-local changes do not justify a global indexing rewrite. Audit
remaining callers for unnecessary reconstruction of native thread coordinates
and unnecessarily wide bounded counters.

Reuse native X/Y coordinates where the execution geometry proves their meaning.
CPU logical coordinates are not interchangeable with native workgroup coordinates.
Use U32 counters only when bounds, final increments and oversized-input behavior
are proven; retain wide tensor offsets and pointer arithmetic.

Check the predicted instruction reduction with matched compiler/profiler output,
then apply the existing runtime gates. Fewer instructions alone do not establish
a faster kernel.

## Remaining specialization work

| Area | Remaining boundary |
| --- | --- |
| Where and pointwise traversal | Complete larger-size, contiguous and strided performance coverage, including inline-metadata limits and wide fallbacks. Rebuild host/device argument contracts together. |
| Large one-axis launch caps | Evaluate the actual selected math configuration and layout; CUDA and HIP occupancy choices require separate evidence. |
| Contiguous packet scheduling and dense Abs | Complete small/tail and scalar-control performance coverage before generalizing specialized entries to other operations. |
| Custom GEMM schedules | Compare each optional worker against the matching reference mode and workload. Candidate-only autotuning and unrelated vendor comparisons do not close these gates. |
| Cooperative tile copies and byte splats | Preserve alignment proofs, bounds/assertion behavior, collective participation and shared CPU/native semantics while evaluating performance. |
| Non-vendor CUDA math | Exercise the actual CUDA fallback configuration. CPU software leaves do not qualify CUDA-only algorithms. |
| RNG bounded logarithms | Preserve the declared radial-input domains and RNG sequence contract. Treat these separately from general Log/ATen comparisons. |
| Accurate activation formulas | Keep their mathematical identities and working-precision policy explicit. Native execution and performance remain separate from CPU accuracy checks. |
| CUDA FP8 packet overrides | Compare native scalar and packet behavior under each arithmetic policy. CPU packed-value tests and AMD conversion support do not establish SM89 packet benefit. |

For FP8 packed Add/Sub/Mul, Full uses F32-working FMA; Approx can permit
native-half arithmetic. Scalar multiplication and division retain their own
policy owners. Do not describe every packed or scalar path as using the same
intermediate precision.

Decimal GPU exports remain explicit opt-ins. Use selective unary/binary/ternary
builds and the [build controls](../docs/src/kernels/build-configuration.md);
CPU numerical checks alone do not establish native decimal execution or compiler
performance.

## Preserve backend ownership boundaries

Keep high-level traversal, arithmetic selection and shared algorithms in their
existing common owners. Driver/storage/launch ABI, native atomics, shuffles,
barriers, address-space operations, conversions and matrix instructions belong
at backend-specific boundaries.

AMD supports native wave32/wave64 execution and logical32 collectives, but
`SubgroupValue<T,32>` does not select or subdivide the compiled artifact's wave width.
Physical lane ownership, convergence and reduction trees still matter.

A shared API or successfully compiled backend is not evidence of hardware
numerical parity or a performance improvement. Complete the applicable workload
checks before widening dispatch or advertising another backend's benefit.
