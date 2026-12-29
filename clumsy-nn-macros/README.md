# clumsy-nn-macros

Procedural macros for Clumsy model configuration and typed module adapters.
`clumsy-nn` re-exports the macros for model authors.

```rust
use clumsy_nn_macros::Constructor;

#[derive(Constructor)]
struct Width {
    channels: usize,
}

assert_eq!(Width::new(64).channels, 64);
```

See the [macro definitions](src/lib.rs) for `ModelConfiguration`, `Constructor`
and the `module` attribute. They derive constructors and metadata only: a
module's numerical behaviour is the forward method its author writes.

`Constructor` expands to plain Rust. The code `ModelConfiguration` generates
names `clumsy_nn`, `serde` and `serde_json`, so a crate deriving it depends on
all three directly. The `module` attribute derives port names from the typed
forward method. Builder-named weights are discovered on use during capture;
the module does not need a store field.
