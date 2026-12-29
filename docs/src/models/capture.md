# Forward graph capture

Export a supported evaluation forward as a registered model recipe. Capture
records structure and state references. Untracked external Tensor constants are
discovered automatically and saved separately with generated names. Capture is
not GPU graph capture, backward recording, or an automatic compiler for arbitrary code.

Ordinary Tensor operations record into the task-local session of
`with_capture(future).await`.
There is no GraphBuilder argument to thread through forward methods and no
backward-tape serialization. The same numerical forward executes exactly once.
The completed recipe is a normal `ModelSpec` for the
[native registry and graph executor](modules.md#loading-a-recipe-with-existing-weights).
The NN capture result also owns snapshots of its automatically discovered
constants and the original metadata trace, including intermediate layouts and
optional operation shape rules.

Reference `Tensor::matmul` records `clumsy.nn.matmul` without bias or
`clumsy.nn.matmul_bias` with a third input. The latter keeps the `[N]` bias
constraint in shape analysis and on replay. Dense BF16 products with bias
do not support capture. Linear forwards trace into permutation, matmul and
optional broadcast addition. The `*_same_shape` arithmetic methods record
distinct checked nodes and suppress their inner ordinary arithmetic event, so
the equality precondition is enforced on replay even if input boundary shapes
are later relaxed. These checked nodes reuse the existing arithmetic and
autograd implementations; they add no second numerical kernel.

`ModuleRegistry::with_builtins()` also replays captured casts, min/max reductions,
argmin/argmax and softmax. Index reductions retain their recorded axis and strict
selection policy. Softmax records axis moves separately from row normalization.
Replay requires a backend that supports the recorded operations and dtypes.

## Capture an existing forward

Use the [typed module interface](modules.md): name the inputs by destructuring the
array, return Tensor or a fixed Tensor array, and let the attribute derive the rest.

```rust
# clumsy_runtime::block_on(async {
use clumsy_nn::{capture, *};
use clumsy_compute::ops::{UAdd, UPowi};
struct Network { gain: Tensor }
impl Network {
    async fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self { gain: vb.get(&[], "gain", Init::Const(3f32.into()).into()).await? })
    }
}
#[module(outputs("prediction"))]
impl ModuleImpl for Network {
    async fn forward_impl_t(&self, [features]: &[Tensor; 1], _train: bool) -> Result<Tensor> {
        features.mul(&self.gain).await?.apply(UAdd(0.5f32)).await?.apply(UPowi(2)).await?.add(features).await
    }
}
let store = VarStore::new();
let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
let model = Network::new(vb).await?;
let inputs = [Tensor::from_slice(&[2f32], &[])?];
let captured = capture::with_capture(async { model.forward(&inputs).await }).await?;
assert_eq!(captured.output.as_slice::<f32>()?, [44.25]);
let json = captured.spec.to_json()?;
store.get_mutable("gain")?.fill(4f32).await?;
let loaded = Model::from_json(&json, store, Device::Cpu, &ModuleRegistry::with_builtins()?, Rng::new(42)).await?;
assert_eq!(loaded.forward(&inputs).await?[0].as_slice::<f32>()?, [74.25]);
assert_eq!(&loaded.signature().outputs[0], "prediction");
# Ok::<(), clumsy_nn::Error>(())
# }).unwrap();
```

`model.capture(&inputs).await` is the equivalent convenience. The generated boundary
identifies inputs and outputs; builder-named state is discovered on use, without
a store field or an enumeration in forward. Nested annotated calls add scopes
instead of new model inputs. The operation hooks generate all intermediate nodes.
Low-level input/output/scope functions remain for custom integration, not routine
model authoring. Scalar operation parameters such as `UAdd(0.5f32)` remain
OperationConfig values. A preconstructed, untracked Tensor used by forward can
instead become an automatically named constant, as described below. Unknown
tracked values still require a named state or input boundary. A Tensor constructed
inside the current capture still needs a recorded producer or an explicit boundary.

The recipe references only named weights used by the forward, not every entry
in the store. For external state without a builder label, call
`capture::state("gain", &gain)?` before use inside `with_capture`. Explicit
registration always declares a boundary. Transparent capture needs no
`SerializableModule` implementation. See the runnable
[capture_forward.rs example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/capture_forward.rs):

```sh
cargo run -p clumsy-nn --locked --release --no-default-features \
  --example capture_forward -- target/capture/model.safetensors
```

The example observes gain=3 and an anonymous offset Tensor containing 0.5, then
packages the same recipe with later gain=4 values and the captured offset snapshot.
It writes a neighboring `.json` recipe and reloads the complete checkpoint using
only builtin modules. `Captured::save_with_state` packages the anonymous constants
with the supplied store's current named state. Packaging needs no registry, native
module construction, forward execution, or active capture; it uses the existing
snapshot saver. The example selects one `Device::from_env()` owner for construction,
inputs and replay, and explicitly reads results back to CPU for comparison.

Inputs are registered in their intended argument order. `output` optionally names
returned Tensors in the same order; without it, names default to output0, output1,
and so on. Tensor, Vec/array of capture outputs, and pairs are supported; a custom
result struct can implement TensorOutputs. The capture result contains the ordinary
typed output, its recipe, and any anonymous constant snapshots. Graph JSON stores
state references, without Tensor payloads or activation bytes.

## Anonymous external constants

An unnamed, untracked Tensor constructed outside the current capture becomes a
constant when first used as an operation input or returned output. Clones of the same handle
share one state entry. Distinct view handles are distinct logical constants,
even when they share backing storage. Names follow first use: `unnamed.0`,
`unnamed.1`, and so on. Assignment skips explicit state names discovered anywhere
in the capture, including names encountered later. The source Tensor is not renamed.

```rust
# clumsy_runtime::block_on(async {
use clumsy_nn::{capture, *};
let offset = Tensor::from_slice(&[0.5f32], &[])?;
let features = Tensor::from_slice(&[2f32], &[])?;
let captured = capture::with_capture(async {
    capture::input("features", &features)?;
    features.add(&offset).await
}).await?;
assert_eq!(captured.unnamed_state().len(), 1);
assert_eq!(captured.unnamed_state()[0].name, "unnamed.0");
let registry = ModuleRegistry::with_builtins()?;
let replay = captured.into_model(VarStore::new(), Device::Cpu, &registry, Rng::new(0)).await?;
assert_eq!(replay.forward(&[features]).await?[0].as_slice::<f32>()?, [2.5]);
# Ok::<(), clumsy_nn::Error>(())
# }).unwrap();
```

`clumsy_nn::capture::with_capture` copies these values after the numerical forward
and low-level recording session finish. The snapshots preserve logical values,
dtype and shape, with canonical storage layouts. Subsequent changes through a
source TensorMut alias do not change the captured constant. Dense noncontiguous
views and nonzero offsets are materialized in logical order; original storage
aliasing, strides and offsets are not preserved. Encoded values retain their format
and remain subject to the existing encoded export constraints.

The builtin graph reshape materializes logical order when a preceding permutation
leaves a noncontiguous value. Contiguous reshape inputs keep their storage. The
lower-level `Tensor::reshape` remains a strict view operation; a saved graph must
also handle the canonical layout of a captured external constant.

Keep source values stable until the capture future completes; snapshot copies can
await device work after the recorder has stopped.

Use `captured.save_with_state(&store, path).await` to save those snapshots alongside
the store's current named parameters, or `captured.into_model(store, device,
&registry, rng).await` to build a replay model directly. The supplied store is not
modified. Packaging can choose different generated names to avoid canonical names
or aliases in that store, as well as explicit references and bindings in nested
builtin graphs, updating the packaged graph's generated references together.
The reusable capture and its snapshots keep their original names. Direct replay
shares the named handles, so later named parameter updates remain visible; anonymous
constants keep their captured values.

`captured.spec.to_json()` contains the recipe only. It cannot carry anonymous
payloads, so keep the Captured result until packaging or model construction is
complete. `ModelSpec::save_with_state` and `Model::from_json` remain suitable when
the caller already supplies every referenced state value, as in the named-only
example above.

The lower-level `clumsy_tensor::capture` result keeps anonymous external handles in
`unnamed_state` without copying them. Its `Trace` remains metadata-only. Applications
using that layer directly must snapshot values themselves when they need independent
storage. Neither layer treats an unknown tracked Tensor or an unrecorded Tensor
created during the active forward as an anonymous constant.

## Infer declared input axes

The existing trace can propagate declared input dimensions through supported
operations without another forward or an activation tape. Declare an axis once
at an input boundary, then inspect its expressions at every intermediate value:

```rust
# clumsy_runtime::block_on(async {
use clumsy_nn::{capture, *};
use clumsy_tensor::capture::shapes::InputAxis;
let layer = linear_b(4, 8, false,
    VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu)).await?;
let input = Tensor::from_slice(&[1f32; 4], &[1, 4])?;
let captured = capture::with_capture(layer.forward_single(&input)).await?;
let shapes = captured.trace.infer_shapes(&[InputAxis {
    input: "input".into(), axis: 0, name: "tokens".into(),
}])?;
let output = captured.trace.outputs[0].value;
assert!(shapes.value(output)?.shape[0].depends_on("tokens"));
assert!(!shapes.value(output)?.shape[1].depends_on("tokens"));
let at_64 = shapes.specialize(&[("tokens", 64)])?;
assert_eq!(at_64.value(output)?.shape, [64, 8]);
# Ok::<(), clumsy_nn::Error>(())
# }).unwrap();
```

Names express declared identity. Two axes do not become related merely because
their observed extents match. Reusing a symbol name deliberately binds those
axes together. Named and anonymous state geometry stays fixed; state contents
are not frozen by shape inference. Dynamic root inputs currently require
canonical row-major strides, including singleton axes; other layouts remain
observed-only. Symbolic strides are derived alongside shapes and
offsets, so changing token count can also change a leading batch stride.

Operation owners supply typed `ShapeRule` metadata. Pointwise maps, broadcast
arithmetic, checked same-shape arithmetic, dense and encoded-weight matmul,
RMSNorm/LayerNorm, F32/F64
softmax, copies, casts, detach and permutations carry their established shape
contracts. A
Linear's weight fixes its feature geometry while the activation prefix flows
through. This also covers direct SiLU/multiply operations between the projections
of an MLP and a residual join. Matmul keeps the existing distinction between
rows and leading batch dimensions; analysis does not flatten them implicitly.
Encoded matmul retains the existing reconstruction policy and codec-bearing
state; its logical dimensions use the same Matmul rule. Anonymous encoded state
still follows the whole-block snapshot/export restrictions described above.

Structural view helpers preserve intent: `flatten`, `unsqueeze`, `squeeze` and
`squeeze_all` retain their axis relationships. Squeeze decisions are guarded;
specialization rejects a binding that would change whether an axis is removed.
The alias/copy choice in `contiguous()` is guarded too, including a permuted
singleton layout that would need materialization at a larger extent.
Use `reshape_like(&x, &reference)`, `broadcast_like(&x, &reference)` or
`unflatten_like(&x, axis, &reference, start, end)` from `operation::shape` when a target shape comes from
another value. The inclusive reference range in `unflatten_like` must multiply
to the replaced source axis. These helpers retain a shape-only dependency,
without a numerical input or gradient for the reference. During capture that
reference must already be a recorded value or an explicit input/state boundary.

Literal `reshape` and `broadcast_as` calls cannot establish where their target
numbers came from. With declared dynamic axes they remain observed-only, even
when their data source is fixed: Rust code may have read the target from a
different dynamic tensor. Unsupported/custom operations likewise identify where
propagation stops. Blocked dependencies propagate to their consumers; independent
supported branches remain analyzable. Asking a specialized result for a blocked
value returns its diagnostic. Equal observed dimensions never justify guessing a
broadcast relation between distinct symbols.

A custom `TensorOperation` can override `shape_rule()` with the applicable
`clumsy_tensor::capture::ShapeRule`; the default is `Opaque`. A manually described
pure operation can use `Description::with_shape_rule`. These are lazy capture
callbacks and must describe the operation's actual shape/layout contract. The
analysis checks the rule against the captured metadata, while ordinary `resolve`
validation still controls execution. The rule hook does not make an operation
replayable without its existing registered description or execution contract.

The result uses the original trace's integer value/node IDs. A planner can inspect
input and output expressions with `depends_on("tokens")` to select affected
coordinates, while fixed parameter branches need no token-axis sweep. Shape
analysis itself does not benchmark kernels, bind autotuning profiles, alter the
serialized recipe, or update a native replay graph. The exported `ModelSpec`
continues to enforce its observed boundary and literal view configuration.

For comparison, the [tiny SmolLM3 MLP recipe](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/tests/fixtures/smollm3/mlp/recipe.json)
uses `[null, 16]` for a variable token count and a fixed hidden width.
The wildcard in `InputSpec` only relaxes that boundary check; it cannot turn
a literal reshape or broadcast inside a graph into a function of the token count.

When modules retain a model tuning context, capture also records its local
numeric construction site. `clumsy_nn::tuning::AxisSweep` uses those sites and
native expressions to bind a declared input coordinate to an operation's rows.
For example, an explicit flatten of `[2,tokens,K]` establishes `M=2*tokens`;
the workload's samples remain indexed by tokens. Runtime selection uses retained
handles and does not match trace positions or module names. See
[model input-coordinate profiles](../kernels/autotune.md#model-input-coordinate-profiles).

This is analysis of the supported observed path, not inference of arbitrary Rust
control flow. Host shape-dependent branches and loops still need explicit
contracts or separate representative captures. Current capture restrictions on
indexing/Embedding and configurable dense GEMM remain in force;
the complete transformer path needs those owners enrolled before token-input
coverage can be claimed. General reductions without a structural rule remain
observed-only. No per-dispatch symbolic walk occurs outside explicit analysis.

Run the residual MLP example, which prints affected operation axes and derives
shapes at token counts 1, 16, 64 and 2048 without executing those extra forwards:

```sh
cargo run --locked -p clumsy-nn --no-default-features --example shape_axes
```

`Captured::trace` preserves original source layouts before the NN layer copies
anonymous constants. The exported recipe describes their canonical snapshots;
the original trace remains the appropriate input for analyzing the observed
forward's intermediate layouts.

## Named signatures, with no duplicate arity table

```rust
use clumsy_nn::Signature;
let signature = Signature::named(&["input", "state"], &["output", "next_state"]);
assert_eq!(signature.inputs.len(), 2);
assert_eq!(signature.outputs.position("next_state"), Some(1));
signature.validate()?;
# Ok::<(), clumsy_nn::Error>(())
```

Compute's `Operation` owns static `INPUTS`/`OUTPUTS`; `INPUTS.len()` gives the
input count. Generic NN bindings use those lists rather than another port definition.
`ModuleRegistry::with_builtins()` loads the built-in operations supported by
forward capture. Custom operations still need an explicit registry binding.
`UPowf` has one `base` input; its exponent remains configuration. `Fma` has three
inputs and retains its numerical policy. F16 and BF16 captures through the
pointwise reference adapter require CPU replay. F32, F64 and supported FP8
inputs use the Tensor FMA operation.

Loaded graphs own runtime names through shared PortNames. Signature clones share
those allocations. GraphConfig's output_names supplies public result labels;
older graphs without labels receive output0, output1, etc. ValueRef::port selects
a named node output, resolved once into an integer slot during graph construction.
Forward does not perform per-edge name lookup. Graph input/output port names are
validated independently, so an input and an output may legitimately share a name.

## Session and scope lifetime

One root owns the recorder. Annotated forward calls supply their scope automatically.
Explicit nested `scope` calls only push diagnostic prefixes;
they do not create independent graphs. `capture_scope!` can be written in ordinary
forward code: without an active session it only awaits the supplied future and
does not evaluate its name expression.

`if_capture(|| ...)` lazily prepares metadata outside recorder borrows. The shared
operation hooks call OperationConfig only while active. Recursive Tensor operations
inside metadata preparation invalidate export. No mutable recorder borrow spans a
user forward, configuration callback, numerical execution, or kernel submission.

Scoped futures remove scopes and sessions on success, error, cancellation and panic unwinding.
An independent nested with_capture is rejected; it cannot silently disconnect an
outer graph. Unsupported recording remains a session error even when the caller
catches the immediate error. A caught numerical panic likewise invalidates export.

Capture follows the explicitly scoped future across suspension; constructing it
does not execute the forward or activate a session. Interleaved tasks do not inherit
each other's recorder, and separately spawned tasks do not automatically inherit
capture. Subgraph capture with independent nested sessions is not implemented;
ordinary awaited nested module execution uses the one active recorder.

## Pure opaque native boundaries

`capture::opaque(spec, &module, inputs, false)` records one registered module and
suppresses its internal Tensor events. The module still runs once. This permits
native value-dependent control flow to remain native, rather than exporting only
the branch observed on sample inputs. Input/output names come from the module.

The provided specification must reconstruct that actual module, including all
named parameter bindings. Native factories remain trusted application code, not a
sandbox or a way to infer hidden state. Persistent Tensor mutation is unsupported
during capture, even inside opaque modules. Opaque identity outputs
receive distinct capture provenance without copying numerical storage; their normal
backward relationship is preserved when autograd is recording.

## Capture contract

The trace stores operation descriptions, connections, and observed dtype/shape/
layout metadata. The recorder never retains intermediate Tensor handles or
activation buffers. Anonymous external state is retained separately, with independent
snapshots in the completed NN capture result.
Capture-only session/value tokens live in Tensor headers, preventing recycled
allocation addresses or views from being mistaken for an earlier producer.
Token identities are not serialized and are independent of gradient TensorIds.

Captured graphs specialize evaluation forward and the observed boundary shapes and
dtypes. Explicit inputs and named state retain their observed strides and offsets;
anonymous state uses its snapshot's canonical layout. Loading with incompatible
state or running with incompatible inputs fails. Optional axis analysis of the
metadata trace does not relax those executable contracts or infer arbitrary Rust
control flow. Python/ONNX tracing compatibility is not implied. Host variables, environment choices, and
configuration-dependent Rust loops describe the one program selected at export.

Ordinary Tensor host-value extraction is rejected during transparent capture;
otherwise an input-dependent branch could be silently frozen. TensorMut mutation,
raw storage views, cross-device transfers, independent nested sessions, unknown
operation configurations, and backward execution inside capture also fail.
AdamW construction, updates and learning-rate mutation reject capture before
changing host metadata or tensors, including an all-missing gradient call. Catching
that error does not make the attempted effect exportable.
Preexisting host slices and unsafe/external raw operations can bypass Tensor hooks;
using them to make unrecorded input-dependent decisions is outside the contract.
Explicit pure opaque modules supply the alternative to flattening such control flow.

Untracked and integer computations are recorded too. Recording is independent of
autograd, but eager Tensor capability checks are unchanged. Detach is an explicit
view node; no_grad regions are lowered through a registered no-grad wrapper so a
later autograd-capable runtime cannot silently reconnect them. A capture does not
require gradients and does not itself enable or disable eager gradient recording.
An exporter preserves explicit `no_grad` regions,
including a region enclosing `with_capture`; nested scopes restore their prior mode.
CUDA Tensor backward and higher-order unary restrictions remain unchanged.

A checkpoint's named state should be stored in its canonical dense representation.
An explicitly named state view with noncanonical strides/offsets must still meet
its recorded contract on reload; put the view operation inside forward instead of
assuming a logical-row-major checkpoint will retain the original physical layout.
Automatic constants preserve logical tensor values through materialization. A custom
or opaque module that depends on a particular physical layout should use an explicit
input or named state boundary with the required layout contract.

## Performance boundaries

Loading recipes and packaging later weights do not require an active capture.
While capture is inactive, hooks check TLS and skip configuration, names, edges,
and record allocation. That is not a claim of zero instruction cost. Active
capture pays metadata and observed forward costs. NN capture additionally copies
and retains the automatically discovered constants and original metadata trace.
Axis inference/specialization run only when explicitly requested. They retain no
activation tape. No throughput improvement is promised by capture.

Tests: capture and anonymous state packaging (`clumsy-nn/tests/capture.rs`),
named signatures (`clumsy-nn/tests/signatures.rs`), and the Tensor-internal
capture lifetime/layout tests. The existing Graph executor allocation test remains
in execution (`clumsy-nn/tests/execution.rs`). Native residual axis propagation
and exact recipe behavior are covered in `clumsy-nn/tests/shape_inference.rs`.

References: [Rust TLS and reentrancy](https://doc.rust-lang.org/std/thread/struct.LocalKey.html)
and [Rust destructors](https://doc.rust-lang.org/reference/destructors.html).
