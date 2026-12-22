# Custom operations

Use `clumsy_tensor::operation::invoke` to give a Tensor computation its own
backward rule. The inputs can include activations, trainable parameters and frozen
values. Every trainable value is an explicit input: a Tensor hidden in a rule's
configuration is not a gradient edge.

For a complete five-input example with all parameter gradients, see
[An MLP with a custom backward](custom-mlp.md). It uses the same public interface
on CPU/CUDA/HIP, including prepared mixed-owner inputs.

`TensorOperation<I, O>` describes a fixed number of inputs and output slots. Its
associated output can be a Tensor, array, vector, tuple, or a user structure
implementing the existing `TensorOutputs` visitor. Immutable and mutable visits
must enumerate the same slots in the same order. Repeated Tensor handles remain
separate output positions rather than being deduplicated by storage address.

Execution uses async methods: await `invoke`, `forward`, derivative callbacks,
and `GradientSink` writes/contributions. A direct writer is an `async` closure
that may borrow its destination. Metadata resolution, managed-save registration
and `ForwardContext::finish` remain synchronous. The typed path does not require
`Send` or a `'static` invocation future.

## Complete downstream example

The following consumer defines an owned, non-Copy operation returning a square
and an identity. `backward` with `BackwardMode::Recorded` invokes its VJP once with both
cotangents; the returned gradient can be differentiated again.
It imports only public APIs; no private graph/storage or built-in catalogue edit
is required by an operation author.

Run [producer_graph.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/custom-operation-example/examples/producer_graph.rs) from the repository root:

```sh
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --offline \
  --manifest-path tools/custom-operation-example/Cargo.toml \
  --example producer_graph
```

This example is a
CPU F64 consumer; it does not demonstrate a new native kernel or mixed-device
operation. Compositions of supported Tensor methods also execute on their
existing CUDA/HIP owners without changing the graph interface.

```rust
{{#include ../../../tools/custom-operation-example/examples/producer_graph.rs}}
```

## Scientific workloads and decimal inputs

Write a scientific formula as an async function taking Tensor inputs and explicit
parameters. Existing Tensor operations supply their own derivative and Taylor
rules, so the same expression can serve every dtype that supports those operations.
Keep typed constant construction and result inspection at the caller boundary.
The [parameter-sensitivity example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/parameter_sensitivity.rs)
uses this arrangement for F32, F64, DECIMAL128 and DECIMAL512.

For example, this field and its path sensitivities use ordinary Tensor methods:

```rust
use clumsy_compute::{BigDecimal, BigInteger};
use clumsy_tensor::{Tensor, Result, autograd};

async fn field(x: &Tensor, rate: &Tensor) -> Result<Tensor> {
    x.sqr().await?.mul(rate).await?.neg().await?.exp().await
}

async fn decimal_path_sensitivities() -> Result<Vec<Tensor>> {
    type Decimal = BigDecimal<15>; // DECIMAL512
    let exact = |coefficient: i32, scale: i32| {
        Decimal::from_parts(BigInteger::from(coefficient), scale)
    };
    let x = Tensor::from_slice(&[exact(15, 1)], &[])?.with_grad()?;
    let rate = Tensor::from_slice(&[exact(125, 3)], &[])?.with_grad()?;
    let speed = Tensor::from_slice(&[exact(5, 1)], &[])?.with_grad()?;
    let bend = Tensor::from_slice(&[Decimal::ZERO], &[])?.with_grad()?;
    let slope = speed.sqr().await?;
    let output = field(&x, &rate).await?;
    let rows = autograd::taylor_graph(
        &[&output], &[&x], &[&[&slope, &bend]],
        autograd::ConstantOutputs::Reject,
    ).await?;
    autograd::grad(&rows[2][0], &[&x, &rate, &speed, &bend]).await
}
```

This CPU example uses the path `x(t) = x + speed*speed*t + bend*t*t`.
`rate` is constant along that path but retains its parameter history; the returned
sensitivities are with respect to `x`, `rate`, `speed` and `bend`. The stored zero
in `bend` remains a live seed. Keep these original Tensor handles when asking for
later derivatives; converting a tracked value to a host scalar and reconstructing
a Tensor loses that dependency.

`BigDecimal::from_parts(coefficient, scale)` represents `coefficient * 10^-scale`.
Construct finite decimal inputs from integer coefficients and scales, and use
`BigDecimal::<N>::pi(&context)` or the other
[context-aware constants](../development/bigdecimal-scientific.md#context-aware-constants)
when needed. The registered Tensor widths are `BigDecimal<3>` (DECIMAL128) and
`BigDecimal<15>` (DECIMAL512). Scalar `MathContext` arguments select the precision
and rounding of that scalar calculation; they do not change a surrounding Tensor
graph's arithmetic policy. Ordinary decimal Tensor arithmetic uses the registered
default context. See the [decimal numerical contract](../development/bigdecimal-scientific.md#numerical-contract).

For an opaque numerical implementation, use `TensorOperation` with the declared
dtype, shape and owner checks described below. Its inner forward expression is
not retained, so implement the derivative capabilities the workload needs. Admit
a dtype only when its forward and required derivative arithmetic are implemented.
The [scalar operation guide](../kernels/scalar-operations.md) covers numerical
leaves; the [Gamma and zeta guide](special-functions.md) shows how a common Tensor
interface can retain different numerical implementations and order limits.

## Operation and VJP responsibilities

Define metadata, execute the forward, then describe contributions to the
inputs. The authoring sequence follows these owners:

| Responsibility | API contract |
| --- | --- |
| Validate input metadata and declare each output | [`TensorOperation::resolve`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/operation.rs) |
| Run the opaque forward and finish its saved state | [`TensorOperation::forward`, `ForwardContext::finish`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/operation.rs) |
| Return requested input cotangents, with explicit shape/broadcast reduction | [`Vjp`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/operation.rs) |
| Write first-order gradients into retained destinations | [`GradientSink`, `Contribution`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/operation/sink.rs) |

The operation must preserve each input's declared cotangent contract.
Structural absence is distinct from a supplied numerical zero.
A direct writer must write the supplied `TensorMut`, honoring overwrite/add
mode; replacing its handle invalidates the accumulation window. Return a value
contribution for a separately allocated result. See
[accumulation recovery](autograd.md#accumulation-windows-and-failure).

Use ordinary Tensor composition when no custom derivative is needed.
The authoring traits work independently of whether inputs are tracked; they
are Rust interfaces, not a stable binary plugin ABI.

## Managed saves and higher derivatives

Save input/output slots or an explicit auxiliary through [`SaveContext`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/operation/saves.rs),
and retain its `Saved` handles in the backward context.
The save owner documents invocation identity, output reconstruction and
avoidance of producer ownership cycles.

Saves share live storage. Do not mutate them between forward and backward.
An opaque auxiliary has no derivative provenance: expose an intermediate as an
output or recompute it from saved inputs when later derivatives require that
history. Hiding saved tensors in opaque Rust state bypasses managed alias checks.

Declare `Vjp::supports_graph()` only when returned Tensor expressions retain
both original-input and incoming-cotangent dependencies. A direct-only writer
does not supply graph-producing backward.

## Optional direct JVP rules

Implement [`operation::Jvp<I, O>`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/operation.rs)
on the backward type. It uses the same managed saves and returns output-aligned
tangents. VJP-only operations remain valid but reject unsupported JVP requests.

Declare `Jvp::supports_graph()` independently of VJP graph support.
It promises that the returned expressions preserve primal and direction
history. The trait owns tuple shape, structural-zero handling and metadata
requirements; a numerical-zero direction is still supplied data.

## Optional Taylor rules

Implement `operation::Taylor<I, 1>` on a custom
operation's `Backward` type to participate in automatic coefficient propagation.
This capability is independent of VJP and JVP. The current typed adapter admits
**single-output** producers; declaring `Taylor<I, O>` for `O > 1` does not enable
multi-output propagation.

The `coefficients` callback receives the existing managed-save context, one
`TaylorSeries` per input, the original output as degree zero, and the requested
order. Return a complete output prefix with the matching shape, dtype and owner.
`TaylorSeries` stores ordinary coefficients: for a square, the coefficient of
degree `k` is `sum(x[j] * x[k-j], j=0..k)`, with no factorial factors. The public
series helpers preserve the Tensor expressions used to form those products:

```rust
use clumsy_tensor::{Tensor, Result, autograd::TaylorSeries};

async fn square_coefficients(
    input: &TaylorSeries, output: &Tensor, order: usize,
) -> Result<[Option<TaylorSeries>; 1]> {
    let mut result = TaylorSeries::constant(output.clone())?;
    for degree in 1..=order {
        result.push(input.mul_coefficient(input, degree).await?)?;
    }
    Ok([Some(result)])
}
```

Call this coefficient helper from a square operation's `Taylor::coefficients`
implementation. Override `supports()` when the rule depends on the operation's
configuration. Declare `Taylor::supports_graph()` only when the returned
coefficient expressions preserve original primal and supplied-seed histories,
including numerical-zero seeds. Managed saves follow the same rules as VJP/JVP;
detached intermediates cannot restore those histories. Missing Taylor capability
rejects preparation instead of falling back to repeated JVP. Use `jet_graph`
explicitly when the operation has the required graph-producing JVP support.

The [custom identity rule in the checkpoint test](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/checkpoint_taylor.rs)
shows the operation, forward and VJP traits together with a Taylor callback. The
[FMA implementation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/operation/fma.rs) shows a three-input
coefficient rule with configuration admission; its current domain is F32/F64.
Use it as an authoring example; a decimal FMA rule would also need its own fused
rounding contract and numerical checks.
For a new scientific rule, first check a small analytically known series, then
check later gradients with respect to original inputs and trainable seeds.
Choose tolerances for the dtype and application; a high-order demonstration does
not establish the same accuracy at every center or degree.

## Forward capture

Implement compute's existing `OperationConfig` to describe a replayable custom
operation. `invoke` uses its KEY, VERSION, named ports and serialized configuration
without requiring Copy/Clone on the owned operation. Capture and backward are
independent capabilities: a custom VJP does not automatically provide a recipe.

When capture is active, the invocation constructs/checks the description and
input provenance before forward. Configuration serialization occurs once, not
on ordinary inference calls. Metadata resolution cannot extract Tensor payloads
while describing a captured operation. A missing/invalid description fails
before forward; a caught error leaves the capture session invalid and prevents
a later custom forward from running in that failed session.

The numerical forward runs once with inner capture and autograd events suppressed.
The outer boundary then publishes one capture node and the declared producer.
This also handles outputs aliasing inputs and repeated output handles. The capture
trace describes the operation; loading/replay still requires registering its
implementation with the model consumer. A name alone does not make it executable.
Captured backward and persistent mutation inside capture remain unsupported.

For optional input-axis inference, override `TensorOperation::shape_rule()` with
the operation's typed `capture::ShapeRule`. For example, a fresh contiguous
shape-preserving result can return `ShapeRule::Preserve { input: 0 }`; an alias
must use its actual view/layout rule. The callback runs only while capture
describes the operation. Its default `Opaque` reports a propagation boundary.
`Description::with_shape_rule` supplies the same contract for explicitly
described pure boundaries. These tags describe dimension relationships, not
kernel choices, and do not replace ordinary `resolve` validation. See
[declared input axes](../models/capture.md#infer-declared-input-axes) for checked
specialization, structural views and current capture limits.

## Native kernels and guarded storage

`operation::kernel::Kernel` borrows a concrete `Device`, an external or built-in
`Module`, and a `TypedKernel`. It reuses the existing module loader, allocation
owners, stream and submission machinery; no central family entry is required for
a downstream module.

| Call | Contract |
| --- | --- |
| `Kernel::new(&device, &module, &entry)` | Select a descriptor; no image load or allocation. |
| `kernel.native_available()?` | Resolve an optional CPU/CUDA/HIP entry without launching. Missing images or entries return `false`; other loader errors propagate. Dynamic providers use packet admission instead. |
| `kernel.unavailable(&error)` | After `allocate` fails, recognize a missing native image or entry, or a dynamic provider's refusal of this entry. Propagate other errors rather than retrying. |
| `unsafe { allocate(inputs, output_specs, scratch_bytes, work, bind).await }` | Allocate fresh final dense outputs and publish them after successful initialization. |
| `unsafe { allocate_mut(inputs, output_specs, scratch_bytes, work, bind).await }` | Initialize fresh dense allocations and retain writable ownership for a following kernel stage. No existing Tensor is upgraded or copied. |
| `unsafe { write_into(inputs, destinations, scratch_bytes, work, bind).await }` | Write into existing initialized, disjoint `TensorMut` destinations without replacing their handles. |
| `unsafe { prepare_into(inputs, destinations, scratch_bytes, work, bind).await }` | Retain native bindings, scratch and Tensor borrows for repeated `run()` / `time(n)`. |

The binder receives read-only `Input` descriptions, `Output` descriptions and
explicit scratch. Dense pointers have their Tensor origin applied and retain the
original logical strides. Encoded inputs expose their physical block base, byte
extent, decode dtype and separate logical origin through `encoded::<B>()`; they
cannot be borrowed as a decoded scalar pointer. Only registered Tensor encodings
are accepted. Encoded output construction is not supplied by this dense-output API.

Inputs and outputs must share the selected concrete owner. Prepare a different
owner explicitly; the bridge does not cast, pack or transfer operands. It rejects
aliased destinations, invalid output descriptions and conflicting storage borrows.
All-empty output domains skip binding, scratch and numerical images; a nonempty
zero-valued output still requires complete initialization.

**Raw execution remains unsafe.** The caller guarantees the packet/entry ABI,
all addressed extents, initialized reads, complete fresh-output writes, scratch
use and kernel participation rules. A binder only constructs the packet: it must
not submit independent work, stash addresses, or access them after the call. GPU
addresses are not CPU references. Fresh outputs and scratch must not be read before
initialization. Existing destinations can be read for accumulation, with the
`GradientSink`'s overwrite/add convention preserved.

Storage borrows and native use guards span submission. The existing allocation
owners retain stream-ordered freeing or draining behavior through last use; this
does not introduce another completion scheduler or promise that early drop is
nonblocking. A failed write may leave partial values and follows the enclosing
gradient-window contract. No automatic CPU retry follows a native fault.

Use this bridge within `TensorOperation::forward` and its VJP. Raw calls on tracked
inputs outside that boundary require explicit `no_grad`, rather than silently
dropping derivatives. During capture, raw allocation/launch is allowed only within
a described opaque operation. Writes to existing Tensor storage remain rejected.

### Dependent outputs of a fused kernel

Use `operation::invoke` for one producer with independent output slots. When
one launch computes `state = f(x)` and `y = g(state, q)`, sibling slots would
lose the edge from `state` to `y`. Run the raw launch once under `no_grad`,
then use `operation::kernel::stage` **outside** that scope. Stage `state`
first and pass the returned handle, not the raw value, into the second stage.

Each stage names its inputs with `Operation`, declares the result's
`GradientSpec` and builds a `Vjp` through managed saves. It can also implement
`Jvp` and `Taylor`. Stages describe derivatives, not replayable forward code:
use ordinary operations or a described opaque forward for capture.
The [DeltaNet recurrence](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/gated_delta/step/derivatives.rs)
uses this pattern to make the returned state a differentiation target.
Its [dispatch](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/gated_delta/step.rs)
uses `DeviceRef::native_gpu()` to compare the native reduction plan with
the ordinary one before selecting a tracked implementation.

### Retained execution and device timing

Awaiting `prepare_into` returns `Prepared`, with `run()`, `time(repetitions)`,
`launch_decision()` and `entry_name()`. Inputs stay read-borrowed and destinations
exclusively borrowed until the handle is dropped. Read-only inputs may alias each
other; writable destinations must remain disjoint. Binding a new `Prepared` is
rejected during capture and does not supply an autograd rule; its later `run()`
calls can participate in native command capture.

`prepare_pair_into` binds `clumsy_compute::Passes<A>` for one or two invocations
of the same entry. `prepare_dispatches_into` binds `Passes<(TypedKernel<A, W>, A)>`
when each pass selects its own entry from the module. The sequence always has
a first pass. Every `run()` executes all bound passes in order with their own
packets and the retained work, including any scratch or counter initialization.
Inputs, destinations and scratch stay guarded across the complete sequence.

Native preparation resolves each selected entry and validates its loaded-image
ABI once. Repeated `run()` uses retained owner-bound entries without catalogue,
entry-name or metadata lookup, while reacquiring the buffer guards needed for
submission and capture retention. It still evaluates the launch policy using
current work and resource limits. The decisions exposed by `launch_decision()`
and `second_launch_decision()` describe preparation, not a frozen replay policy.

`time(n)` returns `DeviceTiming { elapsed_ms, repetitions, method }`; `mean_us()`
divides the batch interval by its repetition count. CUDA/HIP use native events
around retained graph replay. [WGPU](../backends/wgpu.md#prepared-kernel-timing)
uses timestamps around one compute pass when the device enables them.

Timing synchronously completes its measurement through the backend's existing
completion owner. CPU, empty invocations and zero repetitions return errors
rather than host-clock measurements. Callers own warmup, sampling and
physical-GPU exclusivity. `fastrace` can remain enabled:
`time(n)` suppresses its additional CUDA/HIP event pairs during the measured
capture/replay scope. Ordinary `run()` stays traceable, and GPU durations remain
separate from host span lifetimes. See [profiling](../development/profiling.md#fastrace-host-spans-and-gpu-durations).

### Independent native example

`tools/downstream-kernel-example/src/bin/tensor_vjp.rs` defines an owned operation
computing `gain * sum(x * x, columns)` using its own F32/F64 CPU/CUDA/HIP entries.
Its direct VJP uses the same checked binding and writes into `GradientSink` buffers.
It covers strided/broadcast input, empty contractions, scratch lifetime and a Q8
decode binding without changing the built-in catalogue. It is not a new optimized
reduction algorithm or quantized training implementation.

The package disables built-in image embedding. Full native graph backward still
uses Tensor's existing data-family fill/copy services, supplied as runtime images;
the external numerical module is embedded independently. A missing data service is
an error, not an implicit upload or uninitialized gradient. See the example's README
for image preparation and exact commands. The original u32 packaging example still
runs without those training services.

### Kernels on dynamic devices

With Tensor's `dynamic` feature, the same `Kernel` call launches on an initialized
provider owner. `allocate`, `allocate_mut`, `write_into` and single-entry `prepare_into` invoke
the same binding callback as on CPU/CUDA/HIP, so one packet description serves
every owner. On Dynamic the `Input`, `Output` and `Scratch` pointers are stand-in
addresses that name a bound resource and a byte offset inside it. Build the
packet from them as usual; never dereference them or compare them with real
addresses.

Two things on the entry's descriptor make this possible, and `#[kernel]`
supplies both:

- **A shader argument form.** The packet type implements `ShaderArg`, usually by
  `#[derive(ShaderArg)]`, so Tensor can hand the provider the packet's bytes and
  the resource behind each view field instead of addresses. See
  [`shader_arg`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/shader_arg.rs).
- **An admission predicate.** `#[kernel(admit = path)]` names a
  `fn(&Args) -> Result<u64, LaunchError>` that counts the packet's logical work.
  A launch policy needs a native driver's device facts, so the provider sizes
  the launch from this count instead. The entry's policy should call the same
  predicate.

An entry without either reports an unsupported operation on Dynamic. Every view
in the packet must point into one of the call's inputs, outputs or scratch, and
a packet whose work is zero cannot serve a nonempty output, as on a native
device. The launch policy's work value `W` is not consulted on Dynamic.

The provider receives an `Operation::Kernel` with the module's descriptor,
the packet bytes, the view list and the work count, plus each resource's physical byte origin and extent
through its checked `TypedResource`. A shader provider refuses a packet its
entry could not rebuild, for example a view misaligned for its element.

Every preparation trial and run must initialize fresh outputs and scratch before
reading them. Provider capability and module loading are checked before fresh
output allocation. Real loader errors propagate without a CPU retry. Existing
destinations may contain partial results after a failed preparation or run, as
on the native path.

Prepared Dynamic execution retains the provider's concrete command together with
Tensor's input read guards and output write guards. Repeated `run()` does not
rebuild the packet, load modules, recover resource types or consult the provider
registry. The SDK owns resource completion and cancellation; retained handles do
not replace the Tensor access guards. Device timing requires provider support;
native multi-entry preparation is unsupported.

The separate [backend example](https://github.com/Wireless4024/clumsy-tensor/tree/main/tools/backend-sdk-example)
registers `example_scale` and demonstrates this schema. The public Tensor
[integration test](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/dynamic_backend.rs) covers fresh
allocation, retained preparation, region origins, foreign-owner rejection and
loader failure. These use CPU-backed provider storage; GPU execution depends on
the separately linked provider described in [dynamic backends](../backends/dynamic.md).

## Scalar derivative adapters and numerical checking

`pointwise::Binary::<T, Op>::new(op)` and `pointwise::Ternary::<T, Op>::new(op)`
adapt compute's `BinaryBackward`/`TernaryBackward` traits into the same invocation,
managed saves and sink. They preserve the owned scalar configuration, use its
associated primal/result/cotangent types, and reduce broadcast gradients to each
input's logical domain. There is no new graph walker or operation-name whitelist.

These are **CPU scalar reference adapters**, not automatic GPU code generation or
performance-tuned traversals. Arbitrary downstream scalar Rust does not acquire
native exports by implementing the trait. A native implementation supplies its
own `TensorOperation` and `TypedKernel`, as above. The reference adapters are
first-order only; functional higher derivatives require an explicitly graph-producing
rule. Existing native built-in paths are not replaced by these adapters.

`operation::gradcheck::check` compares an ordinary smooth CPU F64
VJP to central differences through public `invoke` and `backward`:

```rust
use clumsy_compute::ops::Fma;
use clumsy_tensor::{Tensor, Result};
use clumsy_tensor::operation::{gradcheck, pointwise::Ternary};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[1.0f64, 2.0], &[2])?;
    let multiplier = Tensor::from_slice(&[3.0f64], &[])?;
    let bias = Tensor::from_slice(&[0.5f64], &[])?;
    let seed = Tensor::from_slice(&[2.0f64, -1.0], &[2])?;
    let report = gradcheck::check(
        || Ternary::<f64, _>::new(Fma::default()),
        &[x, multiplier, bias], &[seed], gradcheck::Options::default(),
    ).await?;
    assert_eq!(report.checked_elements, 4);
    Ok(())
}
```

The factory creates fresh owned operation state; no Clone requirement is added.
Inputs are copied and each input port is perturbed independently. Tied parameters
and repeated-input accumulation need separate graph tests. Options bound perturbed
input elements and set the step/tolerances; they cannot bound arbitrary user forward
work. Errors identify the operation, port and element. This is not a proof of unsafe
kernel correctness, a GPU checker, or a finite-difference oracle for quantizers,
stochastic operations, discontinuities or FP8 perturbations erased by rounding.

## Current boundaries

One reverse traversal schedules a producer once after all reachable consumers
have supplied their output cotangents. It does not wait for consumers outside
the current request. Repeated backward calls have fresh scheduling state and
reuse the documented gradient-store lifecycle. Checkpoint regions replay into this
same traversal; it is not a parallel scheduler.

All differentiable built-in families use this same producer/sink protocol:
elementwise values, casts, matrix products, selection, indexing/sorted values,
reductions/normalization/loss, dropout, convolution, pooling, resizing and image
columns. Their rules and numerical signatures live with the operations, not in
the graph traversal. Frozen numerical dependencies are retained without requesting
their gradients. Existing derivative formulas and backend limits are unchanged.

The compact built-in single-output adapter and the fixed-arity downstream adapter
both implement that protocol; neither has a separate traversal or gradient store.
Structural zeros use the same accumulation-window rules, while concrete numerical
cotangents still execute the operation's derivative. Unsupported cotangent signatures
fail locally; dropout rejects an incompatible signature before reserving RNG state.

The guarded native bridge covers CPU/CUDA/HIP.
The Dynamic kernel bridge uses the same publication and graph boundary;
each provider admits its own operations, and derivative execution still requires
the operations used by that derivative to be available.
CPU/CUDA/HIP cross-owner preparation is differentiable: prepare inputs before the
opaque invocation using [the shared transfer path](../runtime/transfers.md#gradients-across-owners).
The binder remains same-owner and performs no implicit copies itself. Deterministic
[activation checkpointing](checkpointing.md) can replay regions using these same VJPs.
General mixed-precision signatures, quantized training and stateful replay remain
separate capabilities. No CPU fallback occurs after a native failure.
