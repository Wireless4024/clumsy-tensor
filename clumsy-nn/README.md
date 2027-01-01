# clumsy-nn

Build neural networks from named parameters and typed modules over Clumsy
tensors. A `ModuleRegistry` maps each module's key and version to the factory
that builds it from its configuration. Saving a model preserves its
configuration and weights, not an autograd tape.

Building this crate needs nightly Rust; the [installation guide](../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

```rust
use clumsy_nn::{DType, Device, Model, ModelSpec, ModuleRegistry, Rng, Tensor, VarStore, builtin};

#[clumsy_tensor::main]
async fn main() -> clumsy_nn::Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let spec = ModelSpec::new(builtin::upowi(3)?, DType::F32);
    let model = Model::build(spec, VarStore::new(), Device::Cpu, &registry, Rng::new(0)).await?;
    let output = model.forward(&[Tensor::from_slice(&[2f32], &[])?]).await?;
    assert_eq!(output[0].as_slice::<f32>()?, [8.]);
    Ok(())
}
```

Construction and forward passes are async, and the application chooses the
executor. `#[clumsy_tensor::main]` needs `clumsy-tensor` as a direct dependency;
`clumsy_tensor::block_on` runs the same future from a synchronous `main`. Inside
another executor, await [`clumsy_runtime::nested`](../docs/src/runtime/index.md#embed-in-tokio),
from a direct `clumsy-runtime` dependency.

See the [model construction and round-trip example](src/lib.rs) for building,
saving and running a model on the CPU.
Use [`SequentialConfig`](../docs/src/models/modules.md#sequential-models) to
build named layers or `seq()` to chain layers you already have. The
[beam PINN](../clumsy-tensor/examples/taylor_pinn.rs) trains one `Sequential`
with AdamW or [CPU Newton–CG](../docs/src/training/optimizers.md#named-module-steps).
The same configuration binds the live weights and the solver's trial values.
For [selected full-rank training](../docs/src/training/resident-models.md#select-full-rank-weights),
choose layers or matrices before loading. To distribute training,
[place each parameter](../docs/src/training/optimizers.md#values-held-in-parts)
and [train in windows](../docs/src/training/mesh-training.md).
The [browser mesh example](../clumsy-tensor/examples/browser_mesh/README.md)
uses `Trainer::new` for a two-replica ZeRO-1 step without a launcher or disk log.
