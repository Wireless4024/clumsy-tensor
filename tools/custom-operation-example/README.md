# Custom Tensor operations

An independent consumer of `clumsy_tensor::operation`. There is no local tape,
saved-value implementation, gradient store or alternate VJP evaluator. Operations
attach to the production graph through `operation::invoke`, and ordinary Tensor
backward invokes their callbacks.

The example resolves its Clumsy dependencies from this checkout, not crates.io.
Run from the repository root to reuse the existing build cache:

```sh
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --offline \
  --manifest-path tools/custom-operation-example/Cargo.toml \
  --example producer_graph
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --offline \
  --manifest-path tools/custom-operation-example/Cargo.toml \
  --example precision_contracts
```

[`producer_graph`](examples/producer_graph.rs) defines an owned, non-Copy two-output operation, exercises ordinary
and graph-producing backward, and checks a second derivative and reusable gradient
slots.

[`precision_contracts`](examples/precision_contracts.rs) checks one fixed F32 edge receiving contributions computed in
different local precisions, reversed branch construction, and different per-input
cotangent types in one custom operation. These are CPU numerical examples, not
automatic native exports for arbitrary Rust code.

## Contract tests

```sh
CARGO_TARGET_DIR="$PWD/target" cargo test --locked --offline \
  --manifest-path tools/custom-operation-example/Cargo.toml
```

The example's operation definitions do not depend on tracking. Boundary
tests verify untracked inference, forwarded aliases with distinct output identities,
original-leaf gradients, and capture rejection before an undescribed forward runs.
The direct-writer test exercises the actual `GradientSink` and `GradStore`, including
overwrite/add reuse and local rejection of graph-producing backward.

The production allocation controls remain in
`clumsy-tensor/tests/producer_allocations.rs` and `gradient_destinations.rs`; this
consumer does not duplicate their allocator instrumentation.

For CPU/CUDA/HIP custom-kernel binding use `tools/downstream-kernel-example`. For a
five-input MLP and checkpoint replay use `tools/custom-mlp-example`. The user guide
is `docs/src/tensors/custom-operations.md`.
