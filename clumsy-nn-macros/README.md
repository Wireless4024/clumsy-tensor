# clumsy-nn-macros

Procedural macros for Clumsy model configuration and typed module adapters.
`clumsy-nn` re-exports the macros for model authors.

Use `#[derive(ModelConfiguration)]` to read and write nested module configs
as one JSON object. The generated code names `clumsy_nn`, `serde` and
`serde_json`, so the deriving crate depends on all three directly.

Use `#[module]` on an `impl ModuleImpl` to derive port names from the typed
forward method. You write the numerical behavior. Capture discovers builder-named
weights on use, so the module does not need a store field.

See the [macro definitions](src/lib.rs) for the supported attributes.
