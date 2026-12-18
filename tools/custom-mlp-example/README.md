# Custom MLP backward

A separate Cargo workspace using only Clumsy's public Tensor/operation APIs.
It computes a two-layer tanh MLP with ordinary Tensor operations, but puts one
custom VJP boundary around the forward. This is not a physically fused kernel.

From the Clumsy checkout:

```sh
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --offline \
  --manifest-path tools/custom-mlp-example/Cargo.toml -- cpu
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --offline \
  --manifest-path tools/custom-mlp-example/Cargo.toml --features cuda,hip -- cuda
```

Replace the final `cuda` with `hip` for HIP. On the first invocation in a fresh
copy, omit `--locked` to create this example's ignored lockfile. `--offline`
requires the dependency packages already cached. CPU also works with
`--no-default-features`; native examples use the existing built-in images.

The relative dependencies test the unpublished checkout; adjust their sources
when copying the example. Cargo/nightly configuration is supplied locally, not
inherited from a dependency. The explicit CUDA target is SM89. Native execution
requires matching data, arity, reduce and NN images; reuse the existing images or
follow the repository's CUDA/HIP build guide for your processor. The checked HIP
configuration uses gfx1201. No architecture or CPU fallback is selected silently.

[`src/lib.rs`](src/lib.rs) is the reusable operation and VJP. [`src/main.rs`](src/main.rs) composes an input
square before the MLP and a seeded scalar loss afterward. It checks that
`backward(&loss, None, BackwardMode::Detached)` invokes the custom rule once and returns all five original
leaf gradients, matching the ordinary compositional reference. `Calls` is just
example instrumentation; it does not control the engine or hide parameters.

```sh
CARGO_TARGET_DIR="$PWD/target" cargo test --locked --offline \
  --manifest-path tools/custom-mlp-example/Cargo.toml
CARGO_TARGET_DIR="$PWD/target" cargo test --locked --offline \
  --manifest-path tools/custom-mlp-example/Cargo.toml --features cuda,hip \
  -- --include-ignored --test-threads=1
```

The explicit native tests cover F32/F64, every nonempty requested-role mask,
strided/offset inputs, shared weights/biases, multiple calls, reset/accumulation,
empty dimensions, saturated tanh tails, and prepared mixed-owner inputs. The CPU
gradient checker checks all 21 scalar inputs of a small fixture independently
using central differences. Capture records one described MLP, not its inner
operations; model replay still needs the consumer to register this operation.

The backward saves preactivation and hidden values as managed auxiliaries.
It is first-order only and rejects `BackwardMode::Recorded` rather than inventing
their derivative provenance. The tanh slope uses a stable exponential expression
instead of subtracting a rounded saturated activation from one. This is a
reference Tensor composition, with normal temporary allocations and numerical
tolerances, not a performance optimization or bitwise backward-equivalence claim.

Prepare different owners with `transfer::prepare_inputs` before `operation::invoke`.
The invocation records its prepared inputs, then transfer VJPs return cotangents
to the original leaves. Parameters remain unchanged until backward is finished.
No automatic snapshots, mutation versioning, quantized training or new optimizer
is implemented here. The checkpoint example below reuses this same public VJP.

## Activation checkpointing

[`src/checkpoint.rs`](src/checkpoint.rs) wraps the same MLP with `operation::checkpoint::region`, using
its existing output resolver and creating fresh operation state on replay. It does
not duplicate the derivative or implement another graph walker.

Runnable source: [`examples/checkpoint.rs`](examples/checkpoint.rs).

```sh
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --offline \
  --manifest-path tools/custom-mlp-example/Cargo.toml \
  --example checkpoint -- cpu
```

Select `cuda,hip` and final `cuda`/`hip` for the corresponding native owner.
The baseline is deterministic, same-owner first-order execution; automatic
RNG/state preservation, cross-owner
replay and higher-order checkpointing are not supplied. See the mdBook's Activation
checkpointing chapter for metadata, explicit dependencies, failure and memory contracts.
