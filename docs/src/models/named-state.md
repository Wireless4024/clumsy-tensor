# Named state and builders

`VarStore` associates canonical names with values. `VarBuilder` supplies a prefix,
dtype, execution owner, initialization policy, and optional bindings to a
constructor. Resolve names while constructing a model rather than during its
numerical forward loop.

```rust
use clumsy_nn::*;

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
    let weight = vb.pp("layer").get_with_hints(&[2], "weight", Init::Const(3f32.into())).await?;
    store.alias("tied.weight", "layer.weight")?;
    assert!(weight.shares_storage(&store.get("tied.weight")?));
    assert_eq!(store.parameters().len(), 1);
    store.get_mutable("layer.weight")?.fill(4f32).await?;
    assert_eq!(weight.as_slice::<f32>()?, [4.0, 4.0]);
    Ok(())
}
```

## Roles and identity

Parameters participate in optimizer selection when mutable. Buffers are mutable
runtime state and remain untracked. Constants are read-only model values.
Encoded parameters preserve their parameter role but are excluded from mutable
optimizer enumeration.

Aliases resolve to one canonical entry. Do not insert independently named mutable
values sharing the same storage; declare an alias instead. Compatible lookups
preserve storage and tracked identity. Wrong shapes, dtypes, and owners fail rather
than casting or replacing live state.

## Initializing versus strict sources

A fresh `VarStore` can create missing values using the constructor's initializer.
A loaded checkpoint, plain archive, or `from_existing` builder requires the named
value to exist. A layer's initialization hint cannot hide missing checkpoint data.
`with_init` changes an allowed recipe, not permission to create missing state.

`pp` extends the construction prefix. `ModuleSpec::scope` and explicit bindings
control constructor naming independently of graph-node diagnostic names. Cloning a
builder shares its prefix. A positive presence query can affect a constructor, so
model loading retains those dependencies for later export.

Application initializers run only on a miss and outside registry borrows. A failed
constructor can leave earlier entries in a caller-owned store; construction is not
a full-store rollback transaction.

## Parameter selections and metadata

Build modules before taking `store.parameters()`. The selection is a snapshot of
canonical membership and options, while its handles retain live values. Changing
selection options does not change autograd tracking. Bias can declare a no-decay
policy without renaming it.

Metadata is application data, not placement or executable code. Release borrowed
metadata guards before mutation or restore. For optimizer behavior see
[AdamW](../training/optimizers.md); for group declarations see [placement](placement.md).

API source: `clumsy-nn/src/store.rs` and `clumsy-nn/src/var_builder.rs`.
