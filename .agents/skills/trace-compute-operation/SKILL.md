---
name: trace-compute-operation
description: >-
  Trace a Tensor operation through clumsy-compute abstractions, scalar and packet
  math, derivative rules, traversal, exported kernels and target-specific leaves.
  Use for BinaryOp orientation, CPU fallback questions or locating implementation.
---

# Trace an operation to its owning implementation

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Start with a concrete call, dtype, layout, backend and numerical
policy. Use [scalar operations](../../../docs/src/kernels/scalar-operations.md)
for operation traits and scalar/packet behavior, or
[kernel architecture](../../../docs/src/kernels/architecture.md) for traversal,
exports and dispatch. Trace the owning component with bounded searches.

## Separate the compute abstractions

| Abstraction | Responsibility and source |
| --- | --- |
| `UnaryOp<T>`, `BinaryOp<T, R>`, `TernaryOp<T>` | Value semantics, output type, scratch and scalar/packet hooks in [ops.rs](../../../clumsy-compute/src/ops.rs) |
| `Operation`, optional `OperationConfig`, `BindRhs` | Identity, persistence and bound RHS configuration in [configuration.rs](../../../clumsy-compute/src/ops/configuration.rs) |
| `UnaryBackward`, `BinaryBackward`, `TernaryBackward` | Local derivative contributions in [backward.rs](../../../clumsy-compute/src/ops/backward.rs) |
| Shared unary derivative recipes | Scalar/native and recorded-Tensor interpretations of [recipe.rs](../../../clumsy-compute/src/ops/backward/recipe.rs) |
| SIMD packet hooks | Stored-value lane semantics and target-specific overrides in `ops.rs` and [simd](../../../clumsy-compute/src/simd/) |
| `RawTensor`, layout and `Memory` | Addressing, IO and traversal; follow [use-raw-tensor-memory](../use-raw-tensor-memory/SKILL.md) |
| `LazyWork` and launch coordinates | Planning versus execution in [work.rs](../../../clumsy-compute/src/work.rs) and [execution.rs](../../../clumsy-compute/src/execution.rs) |

Scalar/packet operations do not allocate Tensor storage or choose launch geometry.
Packet overrides preserve value semantics, not scalar invocation count or order.
`scalar_into` initializes a caller-supplied destination; scratch is exclusive
temporary workspace and may be dirty on reuse. Read that hook's contract before
adding an override. `LazyWork` is a deferred launch plan, not a Rust `Future`.

Prefer `Memory<T>` in public low-level interfaces when its contract is sufficient.
Its access bounds and capabilities preserve target-specific IO lowering.
Use pointers at required ABIs or explicitly pointer-only algorithms; avoid
erasing a Memory backend merely for convenience.

## Follow division end to end

1. [Tensor methods](../../../clumsy-tensor/src/tensor.rs) generate `div`
   using `Div::default()`; `div_custom` carries an explicit policy.
   Unary `apply` and binary `map_binary` are separate adapters.
2. [Tensor execution](../../../clumsy-tensor/src/execution.rs) checks the owner
   pair and runtime dtype, prepares broadcasting/layout, and allocates output.
   The CPU branch calls the shared binary mapper.
3. Native [CUDA](../../../clumsy-tensor/src/execution/cuda.rs) and
   [HIP](../../../clumsy-tensor/src/execution/hip.rs) adapters require a typed
   `BinaryKernel` export and bind allocations to the owner's stream.
4. [arguments.rs](../../../clumsy-kernels/binary/src/arguments.rs) selects the
   layout role; [exports.rs](../../../clumsy-kernels/binary/src/exports.rs)
   declares entries such as `clumsy_div_f32_contiguous`,
   `clumsy_div_f32_inline_strided` and `clumsy_div_f32_strided`.
   Check the selected image for the actual backend/export.
5. [binary.rs](../../../clumsy-kernels/binary/src/binary.rs) reaches the shared
   RawTensor traversal. Current Tensor binary exports select scalar roles;
   a packet override alone does not mean this call uses it.
6. [ops/division.rs](../../../clumsy-compute/src/ops/division.rs) selects
   `Division::div_full` or `div_approx`; [division.rs](../../../clumsy-compute/src/division.rs)
   owns the target leaf.

For F32 under ordinary full-math settings, NVPTX uses `nvvm::div_rn_f` or
`nvvm::div_approx_f`. CPU and HIP use ordinary division; Approx uses the full
leaf there. Read the configured math policy before promising identical rounding.
See [configure-clumsy](../configure-clumsy/SKILL.md) for build-time controls.

This is compile-target scalar selection. An unsupported GPU Tensor operation
returns an error; it does not silently move computation to CPU.
[Approximate sqrt](../../../clumsy-compute/src/ops/sqrt.rs) supplies another
example with an AMD intrinsic and a host scalar path.
Use [add-gpu-intrinsic-lowering](../add-gpu-intrinsic-lowering/SKILL.md)
for generated bindings, AMD marker passes or a missing target lowering.
The [kernel macro](../../../clumsy-compute-macros/src/lib.rs) emits target ABIs
and descriptors; it does not establish that every body works on every target.

## Trace derivatives separately

A scalar `BinaryBackward` rule returns local contributions using the actual
forward values. It owns no tape, broadcast reduction or destination accumulation.
Tensor binary rules live in
[autograd/builtin.rs](../../../clumsy-tensor/src/autograd/builtin.rs);
they preserve the supported graph, reduce broadcasts and use `GradientSink`.
A local scalar-rule edit does not automatically change that Tensor expression.

`BinaryOp::OP` is a semantic promise of the matching built-in forward and
derivative behavior. Do not attach a built-in identity to a different formula.
For unary recipes, `#[scalar_recipe]` generates synchronous scalar siblings;
kernel execution does not block on an async executor.
Use [extend-autograd](../extend-autograd/SKILL.md) for missing VJP/JVP/Taylor
support and [use-higher-order-autograd](../use-higher-order-autograd/SKILL.md)
for consuming it.

## Check the layer that changed

For this division trace, choose the relevant existing checks:

```sh
cargo test --locked -p clumsy-compute --test division \
  explicit_cpu_division_and_default_keep_ieee_working_results -- --exact

cargo test --locked -p clumsy-tensor --no-default-features \
  --test division
```

Use `--features alloc --test operation_scratch` for scratch behavior; without
`alloc` that target is disabled. Rebuild and execute selected native images
through [build-and-verify](../build-and-verify/SKILL.md) before claiming GPU
coverage. Finish with the concrete call path, the owning decision, and evidence
for the requested dtype/layout/backend.
