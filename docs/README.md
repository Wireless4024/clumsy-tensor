# Clumsy's Tensor documentation

Read the [guide](src/index.md) or browse the [table of contents](src/SUMMARY.md).

Start with [serving a model](src/inference/serving.md),
[paged attention](src/tensors/paged-attention.md),
[TurboQuant/KV formats](src/tensors/turboquant.md), or the
[environment-variable reference](src/getting-started/environment.md).
[Current inference limitations](src/inference/limitations.md) collects support
boundaries and integrations deferred for later.

From the repository root:

```sh
cargo install mdbook --locked
mdbook build docs
mdbook serve docs
```

The HTML book is generated in `target/book/`. Chapters are under `docs/src/`.
See [editing the guide](src/development/documentation.md) for contributor checks.
