# Writing modules

Write the numerical method once. `#[module]` derives its input names, parameter
array, result type, and dynamic-executor adapter. Author the method as `async fn`
and await the same public `forward` call in normal execution and inside capture.
Typed methods retain concrete futures; erased `DynModule` dispatch boxes a borrowed
local future without adding `Send` or `'static` invocation requirements.

```rust
# clumsy_runtime::block_on(async {
use clumsy_nn::{module, Module, ModuleImpl, Tensor, Result};

struct Transformer;

#[module]
impl ModuleImpl for Transformer {
    async fn forward_impl_t(&self, [xs, arg]: &[Tensor; 2], _train: bool) -> Result<Tensor> {
        xs.add(arg).await
    }
}

let model = Transformer;
let inputs = [Tensor::from_slice(&[2f32], &[])?, Tensor::from_slice(&[3f32], &[])?];
let result: Tensor = model.forward(&inputs).await?;
assert_eq!(result.as_slice::<f32>()?, [5.]);
assert_eq!(Transformer::parameter_names(), ["xs", "arg"]);
assert_eq!(Transformer::parameter_count(), 2);
# Ok::<(), clumsy_nn::Error>(())
# }).unwrap();
```

`xs` and `arg` borrow the actual input elements. The adapter uses the standard
checked conversion from `&[Tensor]` to `&[Tensor; 2]`, not a transmute or element
clone. An incorrect length reports the module and expected names, for example
`Transformer expects 2 inputs ["xs", "arg"], got 1`.

## Single-input calls

Use `module.forward_single(&input).await` for evaluation or
`module.forward_single_t(&input, train).await` to pass the training mode. These helpers
borrow one Tensor and use the existing public forward path, including input
validation and capture boundaries. Calling them on a module that expects a
different input count returns the ordinary arity error.

Single refers to the input count. A typed module still returns its declared
`Tensor` or `[Tensor; N]`; `DynModule` and `Model` provide the same helpers and keep
their `Vec<Tensor>` results. The helpers remove caller-side `slice::from_ref`
boilerplate; that borrowed slice already requires no allocation or Tensor clone.

For a config-selected element-wise operation, deserialize `clumsy_nn::Activation`
and call `activation.forward_single(&input).await?`. For example, `"swish"` selects
SiLU, while `"gelu"` and `"gelu_pytorch_tanh"` select different GELU formulas.
`"tanh"` uses the build default. `"clumsy.tanh.accurate"` selects
`Activation::TanhAccurate` independently of that default.
The activation does not multiply by a second projection; that part of a gated
MLP stays with the layer.

## Sequential models

Use `SequentialConfig` to describe a chain of one-input, one-output layers
before you have weights. Each name scopes the layer's `VarBuilder`. Load the
same recipe against a training store, a checkpoint or a
[Newton–CG trial](../training/optimizers.md#named-module-steps).

```rust
# clumsy_runtime::block_on(async {
use clumsy_nn::*;

let store = VarStore::for_training()?;
let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu)
    .with_rng(Rng::new(42));
let network = SequentialConfig::new()
    .add("hidden", LinearConfig::new(4, 32).with_activation(Activation::Gelu))
    .add("output", LinearConfig::new(32, 2));
let model = network.clone().load(vb).await?;

let observations = Tensor::from_slice(&[0f32; 8], &[2, 4])?;
let predictions = model.forward_single_t(&observations, true).await?;
assert!(predictions.layout().dims().eq([2, 2]));
// The store owns hidden.weight, hidden.bias, output.weight and output.bias.
assert_eq!(store.parameters().len(), 4);
# Ok::<(), clumsy_nn::Error>(())
# }).unwrap();
```

`add` takes a `ModuleConfiguration`, including another `SequentialConfig`.
Use `add_fn` for a custom constructor: it receives the scoped builder once
per load. If you already have layers, `seq().add(hidden).add(output)` builds
the same `Sequential` directly, without a recipe.

`with_activation` applies GELU after bias and any LoRA update. The default is
identity. An untracked dense F32/F64 CPU projection can compute the activation
before storing its output. Other paths use the ordinary operations, including
when recording gradients or capturing a graph. `Sequential` runs the layers you
give it; a separately added activation stays a separate layer.

`linear` and `LinearConfig` look up `[out, in]` weights by default. For a
named `[in, out]` right operand, use `config.builder().in_matmul_order()`
with optional [weight and bias initializers](initialization.md#per-layer-linear-initialization).
If you already have the tensors, `Linear::from_matmul(weight, Some(bias))`
keeps their handles. Both forms use the same projection and activation.
The `[in, out]` layout is for dense resident layers, not placement, encoded
projections or LoRA. Reuse the builder to reload these weights; they cannot
be saved as a standard `[out, in]` `Linear` module recipe.

`Sequential` has a stable type, so it can be a field in a larger model or be
constructed with a loop. `Sequential::add` accepts `ModuleImpl` layers with
one input and one Tensor output, including another sequence. An empty sequence
returns the original Tensor handle. Training mode reaches every child, and
gradients continue through the ordinary Tensor operations.

Keep the store separately for `store.parameters()` and the shared
[checkpoint APIs](saving.md). A sequence does not rename or
copy its layers' state. `SequentialConfig` is a Rust constructor, not part of
the saved store. To reload the weights, pass a `VarBuilder::from_existing`
for the restored store to `network.load`. Forward capture also
works through the normal `Module::capture` path and retains named state.

This heterogeneous container uses the existing `DynModule` dispatch, which
boxes each borrowed local future and needs no `Send` or `Sync` bounds. It reuses
one output vector within a forward call. Write a typed composite module when
you need static dispatch, multiple outputs, branches, or extra inputs.

## Registered models own training state

A custom model implements `ModuleImpl` for its forward computation and
`SerializableModule` for its configuration and constructor. The constructor
receives a `VarBuilder`, creates named layers, and is reused during checkpoint
loading. The application can then use `Model` without creating or maintaining a
separate parameter store.

`Model::for_training::<M>` creates the trainable state and calls the factory in
the supplied registry. Register custom modules once; the helper does not change
the registry or replace an existing factory. Builtin modules already belong to
`ModuleRegistry::with_builtins()`:

```rust
# clumsy_runtime::block_on(async {
use clumsy_nn::*;

let registry = ModuleRegistry::with_builtins()?;
let model = Model::for_training::<Linear>(
    LinearConfig::new(4, 2),
    DType::F32,
    Device::Cpu,
    &registry,
    Rng::new(42),
).await?;
let parameters = model.parameters();
assert_eq!(parameters.len(), 2); // Canonical weight and bias for the optimizer.
let checkpoint = model.to_safetensors().await?;
let loaded = Model::from_safetensors(
    &checkpoint, Device::Cpu, LoadMode::Inference, &registry,
).await?;
assert_eq!(loaded.spec(), model.spec());
# Ok::<(), clumsy_nn::Error>(())
# }).unwrap();
```

The [runnable MLP training example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/train_mlp.rs)
registers a custom `#[module]` model. The checkpoint records the hidden width,
and the registered constructor builds a `SequentialConfig` from that width
for both training and reload. The AdamW loop uses `model.parameters()`.
Optimizer state has its own owner and is saved separately when training
continuation is needed.

The example calls `Device::from_env()` once and keeps its data, model, and AdamW
state on that execution owner. CPU is the default. GPU inputs use
`Tensor::from_slice_on`; host reporting explicitly transfers progress scalars and
displayed predictions back to the CPU. Select a backend after following the [CUDA](../backends/cuda.md)
or [HIP](../backends/hip.md) setup guide:

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-nn --example train_mlp
CLUMSY_DEVICE='cuda(0)' cargo run --locked -p clumsy-nn --features cuda --example train_mlp
CLUMSY_DEVICE='hip(0)' cargo run --locked -p clumsy-nn --features hip --example train_mlp
```

Checkpoint loading takes an explicit device; the example reloads onto its existing
owner to compare predictions on the same backend.

`Model` dispatch returns `Vec<Tensor>` because registered modules may have several
outputs. The underlying native module retains its typed `Tensor` or fixed-array
result. `Model::build` remains available for existing stores, custom root scopes,
bindings, and dynamically assembled `ModelSpec` recipes.

## Loading a recipe with existing weights

Use [`clumsy_nn::Model::from_weights`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/model.rs)
to pair a `ModelSpec` with [plain weights](loading.md#plain-weights) without
repacking them. The archive supplies Tensor values; the recipe says how to use
them. Plain loading is strict about dtype. For a custom constructor that needs
an explicit conversion, see
[`VarBuilder::from_archive_with_cast`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/var_builder.rs).

[`SerializableModule::spec()`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/module.rs)
records the module's kind, schema version and construction config, not its
prepared execution state. Callers attach weight scopes and bindings to canonical
names. `ModuleRegistry` resolves each kind and version to a native factory.
For a graph, [`GraphConfig`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/graph.rs)
also connects inputs, named state, node outputs and result ports. A list of
layers alone cannot tell the executor which values to multiply.

[Rust capture](capture.md) is one way to produce this recipe, not a loading
requirement. An external exporter can target the same registry and graph
executor. It must supply supported operations, configurations and edges;
numerical Tensor support alone does not imply registered replay support.
See [substituting a SmolLM3 MLP](#substituting-a-smollm3-mlp) for a concrete example.

## Results stay typed

Return `Result<Tensor>` for one result or `Result<[Tensor; N]>` for a fixed number.
Only erased `DynModule` execution needs an output Vec; its adapter moves the
returned handles into the caller's vector without an intermediate Vec.

```rust
# clumsy_runtime::block_on(async {
use clumsy_nn::*;
use clumsy_compute::ops::UPowi;
struct Pair;
#[module(outputs("same", "squared"))]
impl ModuleImpl for Pair {
    async fn forward_impl_t(&self, [xs]: &[Tensor; 1], _train: bool) -> Result<[Tensor; 2]> {
        Ok([xs.clone(), xs.apply(UPowi(2)).await?])
    }
}
let input = Tensor::from_slice(&[3f32], &[]) ?;
let [same, squared] = Pair.forward_single(&input).await?;
assert_eq!(same.as_slice::<f32>()?, [3.]);
assert_eq!(squared.as_slice::<f32>()?, [9.]);
# Ok::<(), clumsy_nn::Error>(())
# }).unwrap();
```

Without an `outputs(...)` option, a Tensor result is named `output`; array results
are named `output0`, `output1`, etc. Counts derive from the declared types. Output
labels must be unique and match the result count. Empty arrays are valid for
ordinary execution; the current capture contract requires at least one output.

`ModuleImpl::forward_impl_t` is the required primary method. Its `train` argument
must be passed to children's `forward_t` or `forward_single_t`; calling a child's
`forward` or `forward_single` deliberately selects evaluation. The default
`forward_impl` calls `forward_impl_t(..., false)`.
Public `forward(inputs)` likewise selects false; `forward_t(inputs, true)` selects
training. The macro emits the numerical body once. A mode-independent
`forward_impl` shorthand is still accepted and lowered to `forward_impl_t` with
an unused training argument. Prefer the explicit `_t` form in composite models.

```rust
# clumsy_runtime::block_on(async {
use clumsy_nn::*;
use clumsy_compute::ops::UMul;
struct Layer;
#[module]
impl ModuleImpl for Layer {
    async fn forward_impl_t(&self, [xs]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        xs.apply(UMul(if train { 3f32 } else { 2f32 })).await
    }
}
struct Stack { layer: Layer }
#[module]
impl ModuleImpl for Stack {
    async fn forward_impl_t(&self, [xs]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        self.layer.forward_single_t(xs, train).await
    }
}
let model = Stack { layer: Layer };
let inputs = [Tensor::from_slice(&[2f32], &[])?];
assert_eq!(model.forward(&inputs).await?.as_slice::<f32>()?, [4.]);
assert_eq!(model.forward_t(&inputs, true).await?.as_slice::<f32>()?, [6.]);
# Ok::<(), clumsy_nn::Error>(())
# }).unwrap();
```

Training mode and autograd recording remain independent; the current capture
contract exports evaluation forward only.

## Logical-weight preparation

[Placement](placement.md) adds `Weight` handles and an optional
`ModuleImpl::execution_group` hook shared by typed and erased calls. A grouped
custom constructor retains `vb.execution_group()?`; resident builders return None.
Logical layers acquire prepared values for execution instead of retaining permanent
Tensor replicas. Protected resident/deferred groups preserve tracked activations;
`Placement::materialize_training` establishes canonical trainable parameters before
acquisition. Streamed groups still reject tracked execution, and placement capture
remains unsupported. See [resident training](../training/resident-models.md).

## Export without manual boundary code

In the exporter, the annotated outer call registers its
input/output names; nested annotated calls add scopes, not new model inputs.
The ordinary Tensor hooks record the intermediate operations automatically.

Construct weights through a VarBuilder, just as Candle's model constructors do.
The source selects initialization or strict loading; the model retains its
layers and weight/value handles, not the builder or VarStore. During capture, canonical
names are discovered when the weights are used. Unused store entries are not
registered merely because they exist. The application keeps the store separately
when it needs checkpoint restoration or optimizer access.

```rust
# clumsy_runtime::block_on(async {
use clumsy_nn::{capture, *};
use clumsy_compute::ops::{UAdd, UPowi};

struct Config { initial_gain: f32 }
struct Network { gain: Tensor }
impl Network {
    async fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        Ok(Self { gain: vb.get(&[], "gain", Init::Const(cfg.initial_gain.into()).into()).await? })
    }
}
#[module(outputs("prediction"))]
impl ModuleImpl for Network {
    async fn forward_impl_t(&self, [features]: &[Tensor; 1], _train: bool) -> Result<Tensor> {
        features.mul(&self.gain).await?.apply(UAdd(0.5f32)).await?.apply(UPowi(2)).await?.add(features).await
    }
}
let store = VarStore::new();
let cfg = Config { initial_gain: 3. };
let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
let model = Network::new(&cfg, vb).await?;
let inputs = [Tensor::from_slice(&[2f32], &[])?];
let captured = capture::with_capture(async { model.forward(&inputs).await }).await?;
assert_eq!(captured.output.as_slice::<f32>()?, [44.25]);
let json = captured.spec.to_json()?;
// Equivalent convenience: model.capture(&inputs).await?
store.get_mutable("gain")?.fill(4f32).await?;
let replay = Model::from_json(&json, store.clone(), Device::Cpu, &ModuleRegistry::with_builtins()?, Rng::new(42)).await?;
assert_eq!(replay.forward(&inputs).await?[0].as_slice::<f32>()?, [74.25]);
// The constructor is identical when loading existing values. Missing weights fail.
let vb = VarBuilder::from_existing(store, DType::F32, Device::Cpu);
let restored = Network::new(&cfg, vb).await?;
assert!(restored.gain.shares_storage(&model.gain));
assert_eq!(restored.forward(&inputs).await?.as_slice::<f32>()?, [74.25]);
# Ok::<(), clumsy_nn::Error>(())
# }).unwrap();
```

`VarBuilder::get` is lazy: it fills the final storage only for a missing entry in
an initializing builder. Do not construct a fallback `TensorMut::full` before
lookup; argument evaluation would allocate even when the weight already exists.
Checkpoint-loaded stores are already lookup-only with `from_store`, without a
mode flag. `from_existing` also binds a complete in-memory store without filling
gaps. `with_init(recipe)` changes a fresh parameter's recipe, never the source's
permission to create state. Pass scoped
builders (`vb.pp("model").pp("layers").pp(index)`) to child constructors. A native
`SerializableModule::load` delegates to this same `new(&cfg, vb)` constructor.

An exporter runs the same numerical body once, then receives its actual typed output
and the recipe. The named-only example above can reload JSON with its existing
store. A preconstructed, untracked Tensor field used by the forward is discovered
automatically as `unnamed.0`, `unnamed.1`, and so on, with explicit name collisions
skipped. NN capture takes independent snapshots of those anonymous constants while
named parameters remain references to the caller's current state.

Use `captured.unnamed_state()` to inspect the captured constants. Package them with
later named values through `captured.save_with_state(&store, path).await`, or build
a replay model with `captured.into_model(store, device, &registry, rng).await`.
Recipe JSON alone contains no Tensor payloads. `ModelSpec::save_with_state` remains
available when the supplied store already contains every referenced value. Loading
the resulting checkpoint does not require capture.

Named-state metadata retains a canonical name, without a VarStore or the other
weights. Aliases keep that name; new computed values and views do not inherit it.
Distinct values with a conflicting canonical name fail capture instead of silently
becoming tied weights. Remove `state = self.store` from `#[module]`; capture
uses the names on the tensors themselves.

Use `forward`/`forward_t`, not direct `forward_impl_t`, as the normal public entry.
Calling the implementation directly intentionally bypasses slice validation and
the automatic module boundary. Low-level capture APIs remain available for custom
integration but are not necessary to author or export an annotated module.

## Text-generation configuration

SmolLM3, Qwen3.5 and Gemma4 read one checkpoint-shaped JSON document into
typed settings for their modules. For example, `config.embedding` and
`config.norm` both obtain their residual width from the same `hidden_size`.
Change it once with `config.edit_hf(|doc| doc["hidden_size"] = 512.into())?`.
The edit rebuilds the parts together, or leaves the model config unchanged when
the edited document no longer parses. Editing or exporting does not establish
that the model can be built: the family checks its supported features, and the
constructors check the values they use against the weights. Directly editing
two parts to disagree makes export fail. Changing geometry does not resize weights.

The Rust field names are not new checkpoint keys. Qwen3.5 keeps separate
settings for full attention and DeltaNet; Gemma4 uses its per-layer head
geometry and per-kind rotary rules. Use the family parser or `TransformerConfig`
for a composite checkpoint containing `text_config`. Only modeled settings are
exported, not unrelated HF metadata.

For Gemma4, an omitted `per_layer_config` and an explicitly empty `{}` are
different: only omission enables the global full-attention defaults. If an
older native export wrote `{}` for a GGUF-derived config that relied on those
defaults, regenerate the export from the original GGUF.

Qwen3 Embedding and the Qwen3-VL text encoder use the same checkpoint-edit
interface. For embedding, `config.backbone` goes directly to the causal
decoder; its final-normalized last token is pooled and L2-normalized. Its
`config.rope` is saved under `rope_parameters`. Editing a checkpoint key does
not load its weights or check that the resulting encoder can run. A nonempty `rope_scaling`
replaces that entire rule, so a missing base comes from the root or the Qwen3
default of 10,000, not from the replaced rule. TTS uses the same precedence
but requires the checkpoint to supply a base. These dense stacks run only
full-head, unscaled rotation. For VL
conditioning, `config.layer` configures each text layer and `config.rope`
retains the `rope_parameters` checkpoint key. The output is all hidden rows
before final normalization, not a pooled embedding. Use the VL family parser
for a composite `text_config` or legacy rotary keys. Editing or exporting a VL
text config does not construct an encoder. The encoder and the Image 2.1
pipeline refuse unsupported text architectures and rotary kinds at load time.
In Qwen3-VL text and the
Qwen and Gemma vision towers, a nonempty `rope_scaling` replaces
`rope_parameters`. The vision towers save their axial rule under
`rope_parameters`. Older native vision exports that stored `rope_theta` as a
flat field load with the family default without a warning. If the saved base
was nondefault, regenerate the export from the original checkpoint.

## Substituting a SmolLM3 MLP

Ordinary SmolLM3 loading passes `config.mlp` directly to the generated
[`gated_mlp::MlpConfig`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/gated_mlp.rs)
loader. `ModuleConfiguration::load` builds a concrete `Mlp` without a registry.
The registered factory calls that same constructor. The qualified HF class name
is a lookup key for native code, not a request to run Python; version `2` is the
native config schema, not a Transformers release. Another model with the same
projections, activation and rounding can reuse the module without SmolLM3's `Config`.

Similarly, `config.attention.load(...)` takes the `self_attn` weight scope.
The [grouped-query module](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/grouped_attention.rs)
owns the head geometry and projections.
`rotary::Frequencies::from_config(&smollm3::ROPE, &config.rope, config.attention.head_dim())`
resolves the checkpoint's default or YaRN frequencies, and refuses a kind, base
or head width the rotary cannot compute with. SmolLM3 still decides
which layers rotate and which KV-cache policy to use.

To load an explicit `ModuleSpec` replacement, call
[`Model::from_archive_with_mlp`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/smollm/smollm3.rs).
It returns `Model<DynModule>` and applies the supplied recipe to every layer.
Ordinary loading does not discover sidecar overrides.

The replacement receives the layer's scoped builder and requests its own
weights. Both a registered `Mlp` and an imported graph must preserve the model's
BF16 input/output contract. Neither replaces attention, the decoder session or
its KV cache. See the constructor for the exact scope, shape and binding rules.

For the supported HF component exporter and its generated references, see
[SmolLM3 MLP export](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/smollm/smollm3.md#smollm3-mlp-component-export).
Its evaluation export does not establish training or whole-model export support.

## Extension and compatibility

`ModuleImpl` can be implemented manually. Its Parameters implements
`ModuleParameters`; its Output implements `ModuleOutput`. The macro infers both
for the supported array/Tensor forms, so do not repeat their associated types or
name methods in the annotated impl. Generic impls are preserved. Module-level
conditional compilation is supported; conditionally removing only forward_impl
is rejected. A renamed dependency needs no `crate_path` option: the generated
implementation uses the trait path you wrote.

The attribute intentionally accepts named, fixed shared Tensor arrays and literal
lengths, not dynamic slices, mutable inputs, synchronous methods, or arbitrary result
containers. These restrictions concern automatic metadata derivation; the lower
`Module` interface supports dynamic results such as Graph's `Vec<Tensor>`.

Custom dynamic executor implementations implement `Module::forward_into` and
set `type Output`, usually `Vec<Tensor>`. DynModule's private adapter erases that
type; no application trait object needs to describe every possible result shape.
Existing SerializableModule implementations retain their configuration/factory
contract. Annotated native types do not need SerializableModule to export their
transparent Tensor forward; it is needed only to reload the native type itself.

The capture limits in [Forward capture](capture.md) still apply: observed boundary
shapes, one awaited evaluation, no transparent value-dependent Rust branches or
persistent mutation. Explicit input and named-state layouts stay fixed; anonymous
constants use canonical logical snapshots. Unknown tracked Tensors still require
explicit input/state registration, and values constructed during capture require
a recorded producer or explicit boundary. This macro does not infer arbitrary hidden
fields, create missing kernels, or change backward formulas.

References: [function patterns](https://doc.rust-lang.org/reference/items/functions.html),
[checked slice/array conversion](https://doc.rust-lang.org/std/primitive.slice.html),
[attribute macros](https://doc.rust-lang.org/reference/procedural-macros.html).
