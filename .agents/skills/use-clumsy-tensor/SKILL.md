---
name: use-clumsy-tensor
description: >-
  Use Clumsy's public Tensor API for construction, views, mutation, devices,
  compute operations and gradients. Use for a first Tensor workload, applying a
  clumsy-compute operation, understanding ownership, or locating API behavior.
---

# Use the Tensor surface

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Start with the requested API or owner below, dtype, shape/strides,
storage aliases and execution owner. Use
[your first tensor](../../../docs/src/getting-started/first-tensor.md) for setup
or an initial example, [ownership and views](../../../docs/src/tensors/ownership.md)
for aliasing or mutation, and [operations](../../../docs/src/tensors/operations.md)
for operation selection or API behavior.

## Find an existing operation

1. Search the checkout's generated `clumsy_tensor` rustdoc by method name or
   path (for example, `Tensor::clamp`). Read the signature: scalar literals
   and Tensor operands are different interfaces. To build the searchable index,
   run `cargo doc --locked --no-deps -p clumsy-tensor --lib` with the consumer's
   features and open `target/doc/clumsy_tensor/index.html`.
2. For a quick terminal lookup or stale docs, search the owning sources, e.g.
   `rg -n -i 'clamp' clumsy-tensor/src clumsy-compute/src/ops`. Check named
   methods **and** typed operations usable through `apply` or `map_binary`
   before proposing a wrapper or a new kernel.
3. If the caller tracks gradients, check the method contract and
   [backward coverage](../../../docs/src/tensors/backward-coverage.md) for
   the required input dtype, gradient dtype, backend and derivative order.
   A forward method in rustdoc does not establish backward support.

Use [quantized storage](../../../docs/src/tensors/quantization.md) for encoded
tensors, [scaled FP8](../../../docs/src/tensors/scaled-fp8.md) for that
representation, and [paged attention](../../../docs/src/tensors/paged-attention.md)
for KV-cache behavior. Plain FP8 dtype, encoded reconstruction and cache policy are distinct;
check each operation's derivative and capture support instead of inferring it
from a format's storage support.

For an opt-in BF16 training projection over F32 parameters, use the
[projection autocast scope](../../../docs/src/tensors/precision-contracts.md#opt-in-bf16-projection-autocast)
around forward and loss, not backward or the optimizer step.

Use Tensor's `do_tuning` for eligible native GGML products, binary maps and
[dense GEMM](../../../docs/src/kernels/autotune.md#dense-matrix-products).
On CUDA and HIP, Clumsy can time F16, BF16, raw FP8 and explicitly permitted
TF32 products. The default `Heuristic` reuses a saved winner or selects a
kernel without timing.
Follow [packed GGML selection](../../../docs/src/kernels/packed-ggml.md)
for complete pack/compute/reduction recipes and route-specific numerical checks.
Keep physical F32 reconstruction, format/layout admission and cotangent fallback
explicit. `without_tuning` bypasses enrollment; effort 0 may reuse a saved winner.

## Understand the handle

A `Tensor` shares initialized storage and carries a logical layout and absolute
element offset. Its storage retains the execution owner. Numerical operations
use an async API; metadata, views and already-local CPU reads are synchronous.
An executable enters that API with `#[clumsy_tensor::main]` or
`clumsy_tensor::block_on`; tests use `#[clumsy_tensor::test]`.
Awaiting a method preserves its backend completion contract, not a guarantee
that every operation is nonblocking.

| Task | API and ownership effect |
| --- | --- |
| Copy borrowed CPU values | `Tensor::from_slice`; the Rust element type chooses dtype |
| Choose a CPU dtype for [numeric strings](../../../docs/src/tensors/datatypes.md#parse-numeric-strings) | `Tensor::parse(values, dtype)` parses directly into a dense vector; use `reshape` for other shapes. Avoid an F64 intermediate for exact Decimal inputs. |
| Require a specific CPU allocation alignment | `operation::creation::from_slice_aligned` |
| Adopt CPU values | `Tensor::from_vec`; exact capacity is adopted, spare capacity takes a copy |
| Construct on an explicit owner | `Tensor::from_slice_on(..., &device).await` |
| Allocate constants, identity or ranges | `operation::creation::{full, eye, arange}` allocate dense values. `scalar_like(&x, value)` matches dtype and device; `full_like` and `ones_like` broadcast one independent scalar. Use [parsed decimals](../../../docs/src/tensors/composition.md#constants-and-grids) for exact inputs. |
| Draw random values | `Rng::new(seed)` or `Rng::thread_default()`, then `uniform` or `normal`; use `into_tensor()` for read-only values |
| Share a logical view | `clone`, `reshape`, `permute`, `transpose(-2, -1)`, `unsqueeze`/`squeeze`, `flatten(0, -1)`, `broadcast_as`, `narrow` |
| Use [complex values](../../../docs/src/tensors/datatypes.md#complex-numbers) | Construct `Complex<f32>`, `Complex<f64>` or, on CPU, `Complex<BigDecimal<3>>` or `Complex<BigDecimal<15>>`. For interleaved pairs, use `view_as_complex()`; `view_as_real()`, `real()` and `imag()` share storage. |
| Join or split along an axis | In `operation::shape`, `stack`/`cat` and `gather_rows` pack fresh storage; `split`/`chunk` return `narrow` views |
| Keep a shape dependency for capture | `operation::shape::{reshape_like, broadcast_like, unflatten_like}` use the reference's shape, not its values |
| Pack logical order | `contiguous().await`; may reuse storage when already contiguous |
| Obtain independent dense values | `copy().await`; preserves a supported copy adjoint |
| Remove derivative history | `detach()`; still shares numerical storage |
| Obtain independent writable values | `TensorMut::copy(&value).await`; detached storage |
| Read local data | `as_slice::<T>()` returns a guard for compatible contiguous CPU values |
| Serialize values | `bytes::{to_le_bytes, from_le_bytes}` for logical dense order without history, `bytes::read_le_bytes(&x, room)` to read into a buffer used before; `quantized::encoded_bytes` for physical encoded blocks |
| Count retained storage | `memory::retained_bytes([&x, &view])?` counts distinct root allocations |
| Move to another owner | `to_device(&device).await`; same owner can reuse storage |
| Stage CUDA/HIP data | [Transfers](../../../docs/src/runtime/transfers.md): `HostBuffer::upload`, `HostBuffers::{download, transfer}` or `PinnedTensor::from_tensor` for an immutable CPU snapshot |

Broadcast axes can have zero strides. `view(layout, offset)` is a checked raw
storage view using an absolute element offset; tracked raw views are rejected.
Use semantic view methods when their derivative behavior is required.

Keep a CPU read guard alive while using its slice and release it before writes
to the same storage. GPU formatting shows metadata; explicitly transfer to CPU
to inspect values. A cross-owner transfer preserves the backing range and view;
`copy()` first when the transfer should contain only packed logical values.

## Apply compute operations through the right adapter

Inside an async workload, existing operations can be used directly:

```rust
use clumsy_compute::ops::{Add, UMul};
use clumsy_tensor::Tensor;

let x = Tensor::from_slice(&[1.0f32, 2.0], &[2])?;
let y = x.apply(UMul(2.0f32)).await?;
let z = x.map_binary(&y, &Add).await?;
assert_eq!(z.as_slice::<f32>()?, &[3.0, 6.0]);
```

- `apply(op)` owns one `UnaryOp`; `map_binary(&rhs, &op)` borrows a
  `BinaryOp`. Named methods such as `add` and `div` use the same boundary.
- For [CPU decimals](../../../docs/src/development/bigdecimal-scientific.md#execution-and-operation-surface),
  use `x.powi(n)` with a `u32`, and `x.apply(Clamp::new(lo, hi)?)` for fixed
  same-width bounds. `x.clamp(&lo, &hi)` broadcasts tensor bounds and can
  differentiate them, but only at first order. Neither form captures decimals.
- CPU Decimal `min` and `max` split gradients among tied winners and reject
  empty buckets with `DecimalError::Domain`. `argmin` and `argmax` retain the
  axis and return untracked U32 indices, choosing the first tie or zero for
  an empty axis. See [reductions](../../../docs/src/tensors/operations.md#reductions-and-row-access).
- For CPU Decimal real powers, `x.powf(p)` takes a same-width constant and
  differentiates the base. `x.map_binary(&p, &Powf)` and `x.apply(Asin)`
  support capture but are forward-only. Negative bases need integral powers;
  arcsine takes values in `[-1, 1]` and returns radians.
- CPU Decimal `sigmoid`, `silu`, `gelu`, `gelu_erf`, `erf` and `normcdf`
  support gradients and capture. `elu(alpha)` takes a same-width Decimal
  constant and supports gradients but not capture. Use `normcdf()` directly
  for the negative tail; adding one to rounded `erf` can lose it.
- For a once-rounded Decimal multiply-add, use `x.affine(w, b).await?` with
  same-width constants or `operation::invoke(Fma(policy), &[x, w, b]).await?`
  with tensors. Only the tensor form can record Decimal capture.
- Operators `&a + &b`, `&a * 2.0f32` and `-&a` return a `Pending` future that
  runs the named method when awaited; see
  [operator syntax](../../../docs/src/tensors/operations.md#operator-syntax-and-scalars).
- `mul_scalar(value)` uses the bound unary operation `UMul(value)`.
  Its scalar is per-call configuration, with no scalar Tensor allocation.
  Make a trainable scalar an explicit Tensor operand instead.
- Runtime capability dispatch selects supported input/output signatures.
  Keep dtype conversion explicit. Scalar support does not guarantee a native
  export or differentiation; opaque tracked binary operations can be rejected.
- Use `operation::invoke` and `TensorOperation<I,O>` when authoring a custom
  producer with explicit inputs, saves and derivative rules. That separate
  interface does not choose an owner or infer transfers or derivatives.

Follow [trace-compute-operation](../trace-compute-operation/SKILL.md) from
these adapters into scalar rules, traversal and kernel exports.
Use the [dimension API](../../../clumsy-tensor/src/dims.rs) for the last axis (`-1`).
For a projection with activation, configure [the Linear layer](../../../docs/src/models/modules.md#sequential-models).
If the behavior is missing, follow [Tensor API ownership](../../../AGENTS.md#tensor-api-ownership)
and use [add-new-op](../add-new-op/SKILL.md) to choose the implementation layer.

## Keep ownership and differentiation explicit

Reuse or clone one `Device` execution owner; physical GPU ordinal alone does not
identify its stream/cache. Binary operations use the left owner. Mixed-owner
operations need explicit transfer or the existing opt-in automatic-transfer
policy. Tensor/model values are local; do not add `Send` or `Sync` requirements
to accommodate an executor.

With `dynamic`, link a provider crate explicitly and select it through
`Device::dynamic(name, args)`, `Device` parsing, or `from_env`. `DeviceSelector`
describes only native CPU/CUDA/HIP discovery. Provider descriptors are cached
once per thread; each initialization creates a distinct owner. Check the actual
provider's operation admission before claiming support: transfers and selected
binary/matmul/custom execution do not imply every Tensor family or derivative.
See [dynamic backends](../../../docs/src/backends/dynamic.md).

Use Tensor's `wgpu` feature to link the separate WGPU provider, or retain that
crate explicitly beside `dynamic`. Select `wgpu(adapter=N)` and check the
[Tensor capability tables](../../../docs/src/features/clumsy-tensor.md) and
[WGPU guide](../../../docs/src/backends/wgpu.md) for dtype, layout and tracking
limits. To verify native Tensor execution, keep automatic transfers off: leave
`CLUMSY_AUTO_TRANSFER` unset or `0`, and check that the code under test does not
call `set_auto_transfer(true)` or `auto_transfer_scope(true)`; the variable does
not revoke a permission the program grants. An embedded shader alone does not establish support.
Preserve the generic Tensor resource boundary and regenerate changed shaders
through the existing LLVM artifact owner. For shared-machine development
checks, coordinate the same physical GPU with an explicit shared lock path when
WGPU and CUDA/HIP indices differ; follow the canonical
[development coordination guidance](../../../docs/src/getting-started/environment.md#queue-gpu-jobs-across-checkouts).

Dynamic transfers keep physical format/range and logical view metadata separate,
hold Tensor storage guards, and use owned completion staging. The byte-only
TensorPool cache and registered host upload streams remain native facilities;
format-aware `TensorPool::load_bytes` uploads Dynamic buffers directly. Native
physical selection uses fallible `device.selector()?`, which rejects Dynamic
rather than inventing a hardware identity. Budgets that include providers key on
`device.memory_domain()`; `Arena::on(&device)?` records a Dynamic owner as
`Arena::Provider` with its owner ID and memory domain.

Use `with_grad()` before the forward expression. Import `backward` and
`BackwardMode` from `clumsy_tensor::autograd`. Use
`backward(&loss, None, BackwardMode::Detached).await?` for a fresh store or
`gradients.accumulate(&loss, None).await?` to add to a `GradStore`.
Reset once per [accumulation window](../../../docs/src/tensors/autograd.md#accumulation-windows-and-failure).
`TensorMut` supplies writable operations, not differentiable optimizer steps.
Its clones and `to_tensor()` still share values. Finish derivative reuse before
mutating saved storage; there is no implicit copy-on-write or saved-value
version repair. Follow [use-higher-order-autograd](../use-higher-order-autograd/SKILL.md)
for products and retained graphs.

## Run and locate a small example

```sh
CLUMSY_DEVICE=cpu cargo run --locked -j 2 -p clumsy-tensor \
  --no-default-features --example device
```

[device.rs](../../../clumsy-tensor/examples/device.rs) adds `[1,2,3,4]` to
itself. If it only lists devices, check for inherited `CLUMSY_DEVICE_LIST=1`.
Use [build-and-verify](../build-and-verify/SKILL.md) before native execution.
In a browser, start with the [CPU example](../../../clumsy-tensor/README.md#run-on-the-browser-cpu).
For [first-order gradients](../../../docs/src/features/clumsy-tensor.md#browser-operation-coverage),
run the [Tensor worker](../../../docs/src/backends/wgpu.md#browser-webgpu) on
WebGPU or add `?cpu` for the CPU. Use `Device::webgpu().await?` rather than a
native adapter index. Do not count an explicit CPU fallback as GPU coverage.
For cached decoding and a checked SGD step, use the [tiny F32 SmolLM3 example](../../../docs/src/backends/wgpu.md#smollm3-in-a-browser-worker).
It uses Tensor operations, not the native checkpoint loader.

Trace public exports in [lib.rs](../../../clumsy-tensor/src/lib.rs), then the
actual methods in [tensor.rs](../../../clumsy-tensor/src/tensor.rs),
[tensor_mut.rs](../../../clumsy-tensor/src/tensor_mut.rs) and
[tensor/unary.rs](../../../clumsy-tensor/src/tensor/unary.rs).
Read [storage.rs](../../../clumsy-tensor/src/storage.rs) for access/alias rules,
[device.rs](../../../clumsy-tensor/src/device.rs) for execution ownership and
[capabilities.rs](../../../clumsy-tensor/src/capabilities.rs) for dtype admission.
Report which dtype, shape, owner and derivative mode the example actually checks.
