# Train a small neural network

This lesson fits `y = sin(x)` with a multilayer perceptron: one hidden layer,
one nonlinear activation, and one output. It connects the complete training
workflow: define a module, initialize its named parameters, differentiate a loss,
update those parameters, and save a model that can be reconstructed for inference.

Follow the runnable
[`train_mlp.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/train_mlp.rs)
alongside this chapter. It uses `clumsy-nn` modules, initialization, AdamW, and
checkpointing; the application supplies the dataset and training objective.

## Run the example

From the workspace root:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-nn --example train_mlp
```

CPU needs no Cargo feature; the default `built-in` feature selects the GPU kernel images used by the CUDA and HIP commands.
CPU is also the default device when `CLUMSY_DEVICE` is unset. To choose the output
file, pass one positional argument:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-nn \
  --example train_mlp -- target/examples/sine.safetensors
```

Without that argument, the example writes `target/examples/mlp.safetensors`.
It creates the parent directory, prints parameter names and shapes, reports
mean squared error before training and every fifty updates, and displays four
predictions after saving and reloading the model.

The final `MLP_TRAINING_PASS` marker is emitted only when the final training loss
is finite and lower than its initial value, and the reloaded model produces
exactly the same predictions on the four probe inputs using the same execution
owner. Read the printed values to assess the run; the marker does not require a
particular final error or establish generalization.

| Setting | Example value |
| --- | --- |
| Training inputs | 65 evenly spaced points from `-2` to `2` |
| Target | `sin(x)` |
| Input and target shape | `[65, 1]` |
| Hidden width | 16 |
| Dtype | F32 |
| Initialization seed | 42 |
| Optimizer | AdamW, learning rate `0.01`, dense moments, no weight decay |
| Training budget | 300 full-batch updates |

## Describe the forward computation

The model holds its serializable configuration and a sequence of layers:

```rust,ignore
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MlpConfig {
    hidden: usize,
}

struct Mlp {
    config: MlpConfig,
    layers: Sequential,
}

#[module(outputs("prediction"))]
impl ModuleImpl for Mlp {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        self.layers.forward_single_t(input, train).await
    }
}
```

`#[module]` supplies the public module adapters for this numerical method. The
signature declares one Tensor input; `outputs("prediction")` names its one
output. Forwarding `train` lets child layers choose their training behavior.
The layers here have no dropout or running statistics, but preserving the flag
keeps the composite correct when such layers are introduced.

`Sequential` executes one-input, one-output layers in order. Its constructor
uses `seq()` inside `SerializableModule::load`:

```rust,ignore
let layers = with_linear_init(Init::XavierUniform { gain: 1.0 }, async {
    Ok::<_, Error>(seq()
        .add(linear(1, config.hidden, variables.pp("hidden")).await?)
        .add(Tanh::default())
        .add(linear(config.hidden, 1, variables.pp("output")).await?))
})
.await?;
```

For a batch of `N` examples, shapes progress from `[N, 1]` to `[N, 16]`, remain
`[N, 16]` through Tanh, and return to `[N, 1]`. Tanh supplies the nonlinearity;
without it, composing these two affine layers would still give an affine function
of `x`.

`variables.pp("hidden")` and `variables.pp("output")` give the layers stable
names. Each `linear` owns its weight and bias through the model's named state:

| Name | Shape | Trainable values |
| --- | --- | --- |
| `hidden.weight` | `[16, 1]` | 16 |
| `hidden.bias` | `[16]` | 16 |
| `output.weight` | `[1, 16]` | 16 |
| `output.bias` | `[1]` | 1 |

There are **49 trainable values**. The sequence composes the layers without
renaming their parameters. The scoped Xavier setting initializes fresh weights;
the `linear` constructors retain their ordinary bias initialization.

## Register a construction recipe

`SerializableModule` connects `MlpConfig` to a constructor. The example uses the
registry key `example.sine_mlp`, returns the saved config through `config()`, and
implements `load(config, registry, variables)` to validate the hidden width and
build the sequence above.

Register that constructor, then let `Model` own its trainable state:

```rust,ignore
let mut registry = ModuleRegistry::with_builtins()?;
registry.register::<Mlp>()?;
let model = Model::for_training::<Mlp>(
    MlpConfig { hidden: 16 },
    DType::F32,
    device.clone(),
    &registry,
    Rng::new(42),
)
.await?;
```

`Model::for_training` creates the trainable parameter store and passes a scoped
`VarBuilder` to the registered constructor. Parameter setup belongs inside that
constructor; the training loop obtains the canonical selection from
`model.parameters()`.

The same constructor also builds a model from its checkpoint. During loading,
the builder requires the saved values instead of initializing missing parameters.
The registry remains necessary: a checkpoint stores a recipe key and configuration,
and the application registers the Rust implementation of that recipe. It does not
serialize executable Rust code.

## Put data and model on one execution owner

The example calls `Device::from_env()` once. It passes clones of that device to
the input tensors, model constructor, optimizer state, and checkpoint loader.
Cloning shares the execution owner; opening the same physical GPU again would
create another owner. See [devices](../../getting-started/devices.md).

Each row of the training input contains one scalar feature. Targets have the
same shape:

```rust,ignore
let input = Tensor::from_slice_on(&inputs, &[inputs.len(), 1], &device).await?;
let target = Tensor::from_slice_on(&targets, &[targets.len(), 1], &device).await?;
```

The training objective averages squared prediction errors into one scalar:

```rust,ignore
let prediction = model.forward_single_t(input, true).await?.remove(0);
prediction.sub(target).await?.sqr().await?.mean(.., false).await
```

`Model` returns a vector of outputs because registered modules may have several
results; this model has one. Its underlying typed `Mlp` forward still returns a
single `Tensor`.

After following the [CUDA](../../backends/cuda.md) or
[HIP](../../backends/hip.md) setup guide, the same example can select that backend:

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --release --locked -p clumsy-nn \
  --features cuda --example train_mlp
CLUMSY_DEVICE='hip(0)' cargo run --release --locked -p clumsy-nn \
  --features hip --example train_mlp
```

These commands retain the package's default `built-in` feature and add the chosen
GPU backend. Native execution needs compatible hardware, drivers, and kernel
artifacts. Selecting a device does not establish numerical parity across backends.
The example explicitly copies progress scalars and displayed predictions back to
the CPU, and checkpoint export snapshots the weights. Forward, backward, and
optimizer computation use the selected owner.

## Update the named parameters

The shared AdamW optimizer receives `model.parameters()`. Its own `VarStore`
holds moments and counters on the same device. Keeping that state separate makes
the model checkpoint an inference artifact with a clear boundary.

The example chooses learning rate `0.01`, weight decay zero, dense moments, and
the default step schedules. `AdamW::<f32>` explicitly selects the optimizer's
arithmetic type; its state builder also uses `DType::F32`.

`MomentPolicy::Dense` retains the first and second running gradient averages as
F32 buffers. For 49 parameters their payload is only `49 * 2 * 4 = 392` bytes,
so the example keeps an inspectable baseline without moment quantization. This
override matters: fresh AdamW's `Auto` default can choose 8-bit moments even for
small supported tensors. The choice does not change the execution device or
learning rate. Moments survive gradient resets and remember preceding updates;
see [optimizer state policies](../../training/optimizers.md#bnb8-moments-and-master-weights).

The training loop is:

```rust,ignore
let mut gradients = GradStore::new();
for _ in 0..300 {
    gradients.reset();
    let loss = objective(&model, &input, &target).await?;
    loss.backward_into(None, &mut gradients).await?;
    drop(loss);
    optimizer.step(&gradients).await?;
}
```

Reset starts a new gradient accumulation window. Forward builds a fresh graph,
backward differentiates its scalar objective, and AdamW updates the named
parameters using those gradients. Complete backward and release the old loss
before updating shared parameter values. The optimizer does not clear the
gradient store for the caller.

All 65 rows participate in each update. The input and target tensors are created
once and reused; there is no data-loader or minibatch shuffle in this small
example. Progress calculations run under `no_grad` because their scalars are
reported rather than differentiated. Training mode and gradient recording are
separate controls.

Read [optimizers](../../training/optimizers.md) for gradient accumulation,
gradient clipping, reusable minibatch buffers, and optimizer-state choices when
moving beyond this full-batch exercise.

## Save, load, and inspect predictions

The model checkpoint combines its construction recipe with named parameter values
in safetensors:

```rust,ignore
model.save(&checkpoint).await?;
let restored = Model::load(
    &checkpoint,
    device.clone(),
    LoadMode::Inference,
    &registry,
)
.await?;
```

The example compares predictions before and after reload at `-1.9`, `-0.7`,
`0.3`, and `1.4`. Those points lie inside the training interval but between its
sampled grid points. The equality check compares the original and restored
models on the **same backend and execution owner**. It checks checkpoint
fidelity; it does not require exact agreement with `sin(x)` or across different
devices.

The file contains the model's architecture recipe and inference weights. AdamW
moments and counters remain in the separate optimizer store, so loading this file
does not resume the exact training session. See
[saving and restoring](../../models/saving.md) for state ownership and export
options.

## Change one part of the experiment

- Change the hidden width while keeping inputs, seed, and update budget fixed.
  Compare parameter count and final training error.
- Evaluate a separate dense input grid and report its error. The displayed four
  probes illustrate behavior but are not an aggregate validation score.
- Try inputs outside `[-2, 2]`. A low training error on that interval does not
  ensure accurate extrapolation.
- Change the target function without changing the module or optimizer. The
  dataset and objective define what the model is learning.

Continue with [a custom environment](../reinforcement-learning/custom-environment.md)
to reuse the module and optimizer approach when the training signal comes from
rewards and collected trajectories.
