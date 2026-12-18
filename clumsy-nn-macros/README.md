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
and the module attribute. The module's forward method owns the computation.
