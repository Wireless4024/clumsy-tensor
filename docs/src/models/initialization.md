# Random values and initialization

`clumsy-compute::rng` owns an indexed Philox4x32-10 generator and F32/F64
distribution transforms. The data kernel family executes the same code on supported backends. `clumsy_tensor::Rng` owns construction sequence state; `clumsy_nn::Init`
describes a seed-free weight recipe. Use `Rng::new(seed)` for an independent
sequence or `Rng::thread_default()` to share this thread's stream counter.
The thread default starts from process entropy unless you call
`Rng::seed_thread_default(seed)`. `uniform` and `normal` return writable values;
for a read-only standard normal draw use
`rng.normal(&dims, DType::F32, &device, 0., 1.).await?.into_tensor()`.

## Use

```rust
# clumsy_runtime::block_on(async {
use clumsy_nn::*;

let rng = Rng::new(42);
let store = VarStore::for_training()?;
let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu)
    .with_rng(rng.clone());
let layer = linear(128, 64, vb.pp("projection")).await?;
let no_bias = linear_b(64, 32, false, vb.pp("output")).await?;

// Direct tensor construction returns a fresh, untracked mutable owner.
let noise = rng.normal(&[32, 64], DType::BF16, &Device::Cpu, 0., 1.).await?;
let noise = noise.into_tensor();
# Ok::<(), clumsy_nn::Error>(())
# }).unwrap();
```

`Model::build(spec, store, device, registry, rng)` and `Model::from_json` take
the construction RNG explicitly. Standalone builders start at seed zero unless
`with_rng` supplies a handle. Clone one builder/RNG across a construction pass;
independently constructing `Rng::new(seed)` deliberately restarts the sequence.

## Sequence and precision

The same explicit RNG also supports [dropout and mask replay](../training/normalization-and-loss.md#dropout-with-explicit-replay).
That operation consumes one stream for a nonempty interior probability; replay,
backward and probability endpoints consume none. Its four-word mask addressing
is separate from the distribution-specific uniform/normal conversion below.

The 64-bit seed is the two-word Philox key, low word first. The 128-bit counter
is `[block_low, block_high, stream_low, stream_high]`. A nonempty random tensor
reserves one stream and starts at logical sample offset zero. Cloning `Rng`
shares the next-stream counter. Constants, empty tensors, zero-std normals,
existing parameter lookups, aliases, and bindings consume no stream. Distribution
parameter/layout validation and allocation precede reservation. A failed submission
can consume its reservation; no stream is rolled back or silently wrapped.
The host counter reports exhaustion instead of reserving stream `u64::MAX`.

Lower-level kernel arguments accept an explicit stream and U64 sample offset.
They support partitioned fills without changing sample values. Four F32/BF16
samples or two F64 samples share each block. The complete requested logical
range must fit U64, independently of the output pointer's physical position.

| Output | Distribution arithmetic | Samples per block | Final conversion |
|---|---|---:|---|
| F32 | F32 | 4 | None |
| F64 | F64 | 2 | None |
| BF16 | F32 | 4 | F32 to BF16 at store |

F32 unit uniforms use the high 24 bits of a U32; F64 unit uniforms use the high
53 bits of a U64 assembled from consecutive words, first word in the high half.
These values lie in `[0,1)` and are exactly reproducible across CPU/CUDA. Affine
uniform output is clamped below the upper bound in its working dtype; final
BF16 rounding can include that bound. Host F64 distribution parameters are
converted once for F32/BF16, with finite/distinct bound checks and a check that
positive normal standard deviation remains positive in F32.

Normal sampling uses Box-Muller pairs, sine first and cosine second. Its radial
conversion uses the full integer word with a positive half-step, giving `(0,1]`
after rounding. This avoids `log(0)` and preserves a wider tail than converting
the 24/53-bit unit uniform. Standard F32 radial support ends near 6.764; F64 ends
near 9.493. These are finite discrete approximations, not unbounded exact normal
distributions. Large finite mean/std can still overflow the output dtype.

The F32 sine/cosine transform reduces its angle in turns to `[-pi/4,pi/4]` and
evaluates degree-11/12 polynomials in F32. Its log/sqrt paths also remain F32.
This avoids the F64 intermediates in the general-purpose `libm::sincosf` helper.
F64 uses F64 libm. Normal CPU/CUDA outputs are compared within tolerance;
cross-backend bit identity is not part of the normal contract. No statistical
quality or throughput claim beyond the specified algorithm and measured tests
is implied. This generator is for numerical sampling, not cryptographic use.

## Initialization policies

Recipes are `Zeros`, exact typed `Const`, `Uniform`, `Normal`, `KaimingUniform`,
`KaimingNormal`, `XavierUniform`, and `XavierNormal`. Kaiming selects `Fan::In` or
`Fan::Out`. Fan-based shapes are `[out, in, spatial...]`; spatial dimensions
multiply both fans. Kaiming variance is `gain^2 / fan`; Xavier variance is
`2 * gain^2 / (fan_in + fan_out)`. Uniform bounds are `sqrt(3)` times the
corresponding standard deviation. Zero fan or zero gain produces zeros.

Layers request their own initialization hints. The source decides whether a
missing value may be created; there is no caller-managed initialization mode.
Pass `WeightOptions` to `vb.get(shape, name, options)` for a resident tensor or
`vb.get_weight(shape, name, options)` for a weight that may be placed later.
`Default::default()` requests a parameter without declaring an optimizer policy;
`init.into()` supplies a recipe. Use `WeightOptions::Constant` for immutable
checkpoint state. A missing constant is always an error.

| Source | Parameter creation | Buffer creation |
|---|---|---|
| Fresh `VarStore::new()` or `for_training()` | Use the layer hint, or zeros by default | Use the exact buffer hint |
| Checkpoint-loaded store | Missing value is an error | Missing value is an error |
| `VarBuilder::from_existing` for a complete in-memory store | Missing value is an error | Missing value is an error |

`VarBuilder::new(store, dtype, device)` and `from_store` have the same source
behavior. `from_store(loaded.store().clone(), dtype, device)` is already
lookup-only: cloning a checkpoint source or changing an initializer cannot
silently regenerate a missing weight. Existing values still support updates and
in-place restore. A lookup-only view does not change another handle's policy.

`vb.with_init(recipe)` is an optional parameter-recipe override, not permission
to initialize. It cannot relax checkpoint lookup or override a buffer recipe.
To create a fresh optimizer on pretrained weights, pass a fresh optimizer store;
to resume, pass the loaded optimizer state. Existing AdamW metadata also forces
complete moment lookup without a separate resume flag.

`linear(in_features, out_features, vb)` includes bias;
`linear_b(in_features, out_features, bias, vb)` makes the switch explicit.
`LinearConfig` stores the geometry and [output activation](modules.md#sequential-models);
neither factory requires a configuration object.
Fresh Linear weights use Kaiming normal, fan-in, ReLU gain `sqrt(2)`; bias uses
uniform with bound `1 / sqrt(in_features)`. A zero input fan uses zeros. This
matches Candle's weight/bias recipes, not its random sequence. Bias still disables
weight decay by default. Existing checkpoint values are unchanged.
`WeightOptions::Parameter { init, policy: Some(policy) }` supplies both the
initializer and the optimizer policy in one lookup.

### Per-layer Linear initialization

Use `LinearConfig::builder()` when a layer needs its own recipes. For example,
initialize the weight with Xavier normal and the bias with zeros:

```rust
use clumsy_nn::*;
let hidden = LinearConfig::new(3, 8)
    .with_activation(Activation::TanhAccurate)
    .builder()
    .with_weight_init(Init::XavierNormal { gain: 1. })
    .with_bias_init(Init::Zeros);
let network = SequentialConfig::new().add("hidden", hidden);
```

Omit either initializer to keep that parameter's usual behavior. The builder
does not turn on a disabled bias or change its weight-decay policy. For a
dense resident `[in, out]` weight, call `in_matmul_order()` on the builder.
Fan-in still means the input width. See [weight order](modules.md#sequential-models)
for the checkpoint and placement limits.

### Scoped Linear weight initialization

Use the existing `Init` recipe to scope a construction future:

```rust
use clumsy_nn::*;
# clumsy_runtime::block_on(async {
let vb = VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu)
    .with_rng(Rng::new(42));
let projection = with_linear_init(Init::Uniform { min: -0.1, max: 0.1 }, async {
    // Bias keeps its own initializer; this override only selects the weight recipe.
    linear(1, 1, vb.pp("projection")).await
}).await?;
let other = linear(1, 1, vb.pp("default")).await?; // Kaiming normal again.
# Ok::<(), clumsy_nn::Error>(())
# })?;
# Ok::<(), clumsy_nn::Error>(())
```

The factory reads the active initializer when construction executes, so a builder
or construction future can be created before entering the scope. Creating the
scoped future does not activate the override. It is installed only while polling
or dropping the wrapped work; suspension restores the caller's recipe. Nested
awaited scopes restore the enclosing recipe on completion, error or panic.
Interleaved scopes remain independent, and cancelling one drops its work under
its own recipe, even if never polled, without changing another scope.

The future owns the scope; there is no manually dropped initializer guard.
Returned layers do not retain it. The future is local (`!Send`, `!Sync`) and can
borrow from its caller. Directly awaited work sees the scope; independently
scheduled tasks and new threads need explicit scopes rather than automatic
inheritance.

Precedence for weights is `vb.with_init(recipe)` > `with_weight_init` >
innermost active `with_linear_init` > the default. `vb.with_init` also overrides
`with_bias_init`. Use a weight-only recipe for fan-based initialization so a
one-dimensional bias does not receive it. None of these settings change optimizer
buffer recipes or the source's permission to create missing state. The scoped
override does not affect other parameter types, LoRA A/B initialization, RNG state,
or already constructed layers. No initializer lookup occurs during forward.

`Init`'s Rust documentation contains the activation/architecture selection table:
Kaiming for ReLU/leaky-ReLU, gain-one or Xavier for plain projections, Xavier for
tanh, model-specific residual/Transformer scaling, and separate LoRA A/B recipes.
There is no universal best recipe based on total model size. Generic
`Init::default()` remains `Zeros`; it is not the Linear default.

The backend receives a borrowed `Initialization { recipe, rng }` only when
creation is allowed. `Request` remains structural metadata for lookup and
validation. `VarStore::get_or_init_with` checks existing state before invoking
the initializer, outside its registry borrow. Even an invalid recipe is ignored
on a valid hit. Distribution-parameter validation is before reservation, but a
completed initializer can be followed by an insertion error (for example,
unsupported autograd storage or a reentrant insertion conflict). That later
failure can consume its stream; model construction is not a transaction.
Ordinary checkpoint loading and LoRA discovery/replay use lookup-only source
handles, so a constructor cannot fill a missing checkpoint value by overriding
its recipe. Checkpoints contain actual values, not RNG state.

## LoRA and current boundaries

Forward capture rejects RNG sequence advancement, including inside opaque
callbacks, and remains invalid if the caller catches that error. Construct
random weights before capture. Empty requests and zero-std normal fills do not
advance the RNG and retain ordinary constant-construction semantics.

The existing startup callback borrows the same initializer without another
adapter type or API:

```rust,no_run
# clumsy_runtime::block_on(async {
use clumsy_nn::*;

async fn load_adapters(path: &std::path::Path, registry: &ModuleRegistry,
    config: LoraConfig) -> Result<Model> {
    let rng = Rng::new(42);
    Model::load_with_lora(path, Device::Cpu, registry, config, async |request| {
        Init::KaimingUniform { fan: Fan::In, gain: 1. / 3f64.sqrt() }
            .tensor(request.shape, request.dtype, request.device, &rng).await
    }).await
}
# })
```

The callback runs once per selected A after strict discovery. B stays zero,
preserving the initial dense output. Ordinary resume never runs an initializer.
The runnable `lora_pipeline` example uses this path, trains, resumes, and merges.

F32/F64/BF16 random storage works on CPU, CUDA and HIP. This does not expand the
current autograd or Linear dtype support, introduce full autocast, or implement
FP8/F16 sampling. The storage/working-type boundary allows later kernels to use
F32 arithmetic for narrow storage without inserting a tensor-wide cast.
