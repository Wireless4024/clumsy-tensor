# clumsy-nn

Build neural networks from named parameters and typed modules over Clumsy
tensors. A `ModuleRegistry` resolves configuration names to constructors.
Saving a model preserves its configuration and weights, not an autograd tape.

```rust
use clumsy_nn::{DType, Device, Model, ModelSpec, ModuleRegistry, Rng, Tensor, VarStore, builtin};

async fn cube() -> clumsy_nn::Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let spec = ModelSpec::new(builtin::upowi(3)?, DType::F32);
    let model = Model::build(spec, VarStore::new(), Device::Cpu, &registry, Rng::new(0)).await?;
    let output = model.forward(&[Tensor::from_slice(&[2f32], &[])?]).await?;
    assert_eq!(output[0].as_slice::<f32>()?, [8.]);
    Ok(())
}
```

See the [model construction and round-trip example](src/lib.rs) for building,
saving and running a model on the CPU.
