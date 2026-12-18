# An MLP with a custom backward

An operation can use ordinary Tensor methods for forward while supplying its
own vector-Jacobian product (VJP). Callers use
`autograd::backward(&loss, None, BackwardMode::Detached)` rather than calling
the derivative manually. The custom boundary can later use native
kernels without replacing the graph or accumulator.

The independent `tools/custom-mlp-example` workspace implements:

```text
Z = X @ W1ᵀ + b1
H = tanh(Z)
Y = H @ W2ᵀ + b2
```

All five inputs are explicit edges: `X [batch,in]`, `W1 [hidden,in]`,
`b1 [hidden]`, `W2 [out,hidden]`, and `b2 [out]`. This example accepts dense
F32/F64 values and matching cotangents on a common CPU/CUDA/HIP owner. Strides
and origins need not be contiguous; existing Tensor matmuls/views handle them.

With incoming cotangent `G`, the rule returns the requested subset of:

```text
dW2 = Gᵀ @ H                 db2 = sum_batch(G)
dH  = G @ W2
dZ  = dH * sech(Z)²
dX  = dZ @ W1                dW1 = dZᵀ @ X
db1 = sum_batch(dZ)
```

The tanh slope uses `(2e / (1 + e²))²`, where `e = exp(-abs(Z))`.
It retains small tails when the rounded forward activation has saturated;
`1 - H²` would lose those tails. Tensor exponentials keep their existing backend
accuracy contracts, so comparison with the built-in derivative uses explicit
F32/F64 tolerances. The numerical kernels themselves are not changed.

## Run it

From the repository root, with dependencies cached and the local lockfile present:

```sh
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --offline \
  --manifest-path tools/custom-mlp-example/Cargo.toml -- cpu
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --offline \
  --manifest-path tools/custom-mlp-example/Cargo.toml --features cuda,hip -- hip
```

Use `cuda` for CUDA.
On a fresh copy, omit `--locked` once to create the example's ignored lockfile.
The example README describes native image/target requirements. The executable
puts an ordinary square before the MLP and a nonuniform seeded loss after it,
checks one custom VJP call, and compares every original leaf gradient with the
plain Tensor composition.

```rust
{{#include ../../../tools/custom-mlp-example/src/main.rs}}
```

## Operation implementation

`resolve` checks local shapes, representations, owners and cotangent precision
before forward. `ForwardContext::finish` constructs managed saves and the owned
backward context only when tracking is needed. Frozen weights remain available
when their values are needed for another input's derivative; they do not receive
unrequested gradients. Bias values are not needed by this VJP.

The `Calls` counters demonstrate invocation behavior, not numerical scheduling.
Neither the operation nor its backward context requires Copy or Clone. `OperationConfig`
describes one capture node around the entire forward; the inner matmuls and tanh
are not separately captured or differentiated alongside the custom rule.

```rust
{{#include ../../../tools/custom-mlp-example/src/lib.rs}}
```

## Integration and limits

The tests compare F32/F64 forward and all requested input/parameter gradients on
CPU/CUDA/HIP, including all 31 nonempty role masks, shared parameters and repeated
uses, reset/accumulation, strided inputs, zero dimensions, and saturated tanh tails.
A small CPU F64 fixture independently checks all 21 scalar input elements through
the public [gradient checker](custom-operations.md#scalar-derivative-adapters-and-numerical-checking).

Use `transfer::prepare_inputs` before invoking a same-owner custom operation with
mixed-owner inputs. That records transfer edges outside the opaque forward's
suppressed tape, so gradients return to the original parameter owners. See
[transfers](../runtime/transfers.md#gradients-across-owners).

This is a custom graph boundary, not physically fused execution or an optimized
backward. Tensor compositions allocate normal temporaries; repeated gradients use
the existing store. Its saved preactivation/hidden auxiliaries have no derivative
provenance, so it deliberately supports first-order backward only. Calling
`BackwardMode::Recorded` fails before the VJP executes. Do not mutate saved inputs before
backward or treat these saves as snapshots.

Activation checkpoint replay is a separate capability. This sample supplies one
ordinary VJP that replay can later reuse; it does not claim retained-memory savings,
quantized training, streamed mutable-state support, or a new optimizer.
