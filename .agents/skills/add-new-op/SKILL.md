---
name: add-new-op
description: >-
  Add or extend a Clumsy scalar operation, typed TensorOperation or native kernel
  export. Use when implementing custom math or deciding where a proposed Tensor
  operation belongs and which capture and dispatch contracts it needs.
---

# Add an operation at the smallest complete layer

Follow [Tensor API ownership](../../../AGENTS.md#tensor-api-ownership) in the
selected checkout. A missing method name is not a missing operation. Establish
shape, dtype, layout, numerical and differentiation requirements, then choose
the smallest owner below. Use
[custom operations](../../../docs/src/tensors/custom-operations.md) for typed
producers and Tensor integration, or
[scalar operations](../../../docs/src/kernels/scalar-operations.md) for scalar/packet math.

## Choose the extension level

| Need | Existing owner or example |
| --- | --- |
| Compose existing differentiable operations | An ordinary async function in the consuming module or on the type that owns the state |
| Apply an existing compute operation to Tensor values | [use-clumsy-tensor](../use-clumsy-tensor/SKILL.md), unary `apply` and binary `map_binary` |
| Forward one common math operation, with optional input checks | [`sqr` and `affine`](../../../clumsy-tensor/src/tensor/unary.rs) or [`add_same_shape`](../../../clumsy-tensor/src/tensor.rs), which retains its shape check on replay |
| Specialize an ordinary operation | Keep selection and equivalent fallback together. For example, [`Linear::with_activation`](../../../clumsy-nn/src/linear.rs) uses the [matrix projection](../../../clumsy-tensor/src/nn/projection.rs), not a `Tensor::try_*` probe |
| Add scalar mathematics | [ops.rs](../../../clumsy-compute/src/ops.rs), `UnaryOp`, `BinaryOp`, `TernaryOp` |
| Inspect a small arithmetic leaf | [power.rs](../../../clumsy-compute/src/ops/power.rs), `Sqr` and `Cube` |
| Give a computation explicit inputs, saved state and derivative rules | [operation.rs](../../../clumsy-tensor/src/operation.rs), `TensorOperation` and `invoke` |
| Add a native pointwise operation | [unary exports](../../../clumsy-kernels/unary/src/unary_exports.rs), [binary exports](../../../clumsy-kernels/binary/src/exports.rs) or [ternary family](../../../clumsy-kernels/ternary/src/ternary.rs) |
| Extend supported signatures for an existing operation | [Unary dispatch](../../../clumsy-tensor/src/execution/unary.rs), [binary dispatch](../../../clumsy-tensor/src/execution.rs) and [capabilities](../../../clumsy-tensor/src/capabilities.rs) |
| Give an operation a persistence/capture identity | [configuration.rs](../../../clumsy-compute/src/ops/configuration.rs), `Operation` and `OperationConfig` |

Prefer composition when existing operations already express the required behavior.
Registered CPU dtypes can use the existing `apply` / `map_binary` adapters for
supported scalar operation signatures. Native exports and derivative rules
remain explicit capabilities.

## Implement the required contracts

1. Trace the nearest working operation end to end. Preserve the actual reference
   operation sequence and dtype when matching HF/PyTorch behavior; mathematical
   accuracy and reference parity are different checks.
2. Put numerical behavior in the owning compute operation. Reuse packet defaults
   unless the task needs a specialized implementation. Keep per-call parameters
   in the existing by-value configuration path. Prefer `Memory<T>` in public
   low-level interfaces where it can express the access contract, preserving
   target-specific IO lowering; see [raw memory](../use-raw-tensor-memory/SKILL.md).
3. For a typed producer, make trainable values explicit inputs. Validate
   metadata in `resolve`, return the required output specs, and finish `forward`
   through `ForwardContext::finish`. Save values through `SaveContext` and
   retain `Saved` handles. Keep output visitation order stable.
4. Preserve local ownership. Invocation state and tensor/model futures do not
   require blanket `Clone`, `Send` or `Sync` bounds. Respect the bounds of each
   actual trait rather than imposing new ones for executor convenience.
5. For native built-ins, add the typed export and supported layouts/dtypes to
   the current family. [Select native paths by instruction capability](../../../docs/src/kernels/architecture.md#select-kernels-by-instruction-capability).
   Check feature forwarding through family, catalogue and
   builtin crates. Entry enums represent execution roles, not a growing list
   of operation names.
6. For capture, keep `Operation::KEY`, `VERSION` and configuration semantics
   coherent. A captured name does not automatically make an operation executable
   by every consumer.
7. Add only the derivative capabilities that are implemented and qualified.
   Use [extend-autograd](../extend-autograd/SKILL.md) for VJP/JVP/Taylor support.

## Choose synchronization from the memory dependency

For each workgroup phase, name the storage written by its producers and read by
its consumers. Use `workgroup::shared_barrier()` when the handoff and scratch reuse
involve only workgroup memory. On CUDA/HIP, use `workgroup::barrier()` when the
boundary orders global accesses across work-items, including reads that must finish
before another item overwrites the storage. The shader implementation orders
workgroup memory only; do not infer storage-buffer publication from that call.
Follow the [primitive's target contract](../../../clumsy-compute/src/workgroup.rs). Preserve every
required execution barrier and uniform participation, including partial tiles,
virtual CPU lanes and reuse between grid-stride jobs. A workgroup barrier alone
does not publish between workgroups.

Trace generic `Memory` arguments and every caller before narrowing a helper's
scope; its name does not prove the scratch is shared. State address-space and
aliasing requirements in the unsafe contract. Keep full barriers, atomics and
device fences required by grid-wide handoffs. Check the emitted native ordering
when adding collectives; see [HIP barrier diagnosis](../../../docs/src/development/hip-debugging.md#keep-shared-memory-barriers-local).

## Check a concrete consumer

The [downstream producer example](../../../tools/custom-operation-example/examples/producer_graph.rs)
uses the public APIs:

```sh
CARGO_TARGET_DIR="$PWD/target" cargo run --locked \
  --manifest-path tools/custom-operation-example/Cargo.toml \
  --example producer_graph
```

For a typed-operation change, choose relevant cases from:

```sh
cargo test --locked -p clumsy-tensor --no-default-features \
  --test operation_contracts --test producer --test gradient_destinations
```

Add focused checks for the actual behavior: values and failures, shapes,
broadcasting, strided/empty views, aliasing, dtype policy and configuration.
Use [build-and-verify](../build-and-verify/SKILL.md) for rebuilt native images.
Document forward-only or backend-specific limits explicitly, and preserve
source attribution for imported implementations.
