---
name: extend-autograd
description: >-
  Add or repair Clumsy VJP, JVP, retained-graph and Taylor differentiation rules.
  Use for missing gradients, higher-order dependency loss, custom derivative
  capabilities, broadcast adjoints or gradient destination behavior.
---

# Extend differentiation without losing dependencies

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Identify the affected operation, derivative mode and dependency
that must be preserved. Use
[custom operations](../../../docs/src/tensors/custom-operations.md) for producer
contracts, [higher-order differentiation](../../../docs/src/development/higher-order-differentiation.md)
for retained histories and derivative interpreters, or
[Taylor coefficients](../../../docs/src/tensors/taylor.md) for Taylor rules.
For using existing transforms in an application, follow
[use-higher-order-autograd](../use-higher-order-autograd/SKILL.md).

## Locate the rule and its interpreter

| Surface | Owner |
| --- | --- |
| Scalar gradient types and terminal backward rules | [ops/backward.rs](../../../clumsy-compute/src/ops/backward.rs) and [unary registrations](../../../clumsy-compute/src/ops/backward/unary.rs) |
| Shared operation-owned derivative recipes | [recipe.rs](../../../clumsy-compute/src/ops/backward/recipe.rs), `AsyncUnaryVjpRecipe` and `AsyncUnaryVjpAlgebra` |
| Tensor rule/capability admission | [autograd/unary.rs](../../../clumsy-tensor/src/autograd/unary.rs) and [builtin.rs](../../../clumsy-tensor/src/autograd/builtin.rs) |
| Recorded Tensor and native interpreters | [unary/graph.rs](../../../clumsy-tensor/src/autograd/unary/graph.rs) and [unary/gpu.rs](../../../clumsy-tensor/src/autograd/unary/gpu.rs) |
| Custom VJP/JVP/Taylor contracts | [operation.rs](../../../clumsy-tensor/src/operation.rs); [FMA example](../../../clumsy-tensor/src/operation/fma.rs) |
| Transform engines | [jvp.rs](../../../clumsy-tensor/src/autograd/jvp.rs), [taylor.rs](../../../clumsy-tensor/src/autograd/taylor.rs), [jet.rs](../../../clumsy-tensor/src/autograd/jet.rs) and [series.rs](../../../clumsy-tensor/src/autograd/series.rs) |
| Direct destinations and accumulation | [operation/sink.rs](../../../clumsy-tensor/src/operation/sink.rs) and [autograd/store.rs](../../../clumsy-tensor/src/autograd/store.rs) |

## Declare support independently

1. Identify the requested mode, derivative order, input/output structure, dtype
   and backend. First-order VJP support does not imply JVP, retained graphs or
   Taylor support.
2. Use the existing operation-owned recipe for both scalar/native evaluation and
   Tensor graph interpretation where that mechanism applies. Keep incoming and
   outgoing gradient dtypes explicit.
3. A graph-capable VJP must retain primal and incoming-cotangent dependencies.
   A graph-capable JVP must retain primal and direction dependencies. Preserve
   these when implementing `supports_graph()`.
4. Preserve live numerical zero seeds. They are not the same as structural
   `None` or `Zero`; detaching them can silently break higher derivatives.
5. Treat Taylor values as ordinary polynomial coefficients. Recover the nth
   derivative using the factorial convention documented by the API. Current
   custom Taylor producers admit one output; a multi-output trait implementation
   alone does not enable propagation.
6. Reduce broadcast adjoints in the rule. Obey `GradientSink` overwrite/add
   semantics and write into the supplied destination. The accumulator does not
   repair an incorrect gradient shape or a replaced destination.
7. Preserve the registered training precision and exact order factors for wide
   numeric types. Reject unsupported modes explicitly.

## Validate dependencies as well as values

Choose a small independent reference and the relevant existing test targets:

```sh
cargo test --locked -p clumsy-compute --features serde \
  --test unary_backward --test unary_recipe

cargo test --locked -p clumsy-tensor --no-default-features \
  --test operation_contracts --test gradient_destinations --test jvp --test taylor
```

Inspect [custom JVP cases](../../../clumsy-tensor/tests/jvp/custom.rs) and
[custom Taylor/checkpoint cases](../../../clumsy-tensor/tests/checkpoint_taylor.rs)
before adding a new contract test. Cover retained primal/seed histories,
broadcasting, repeated inputs, zero seeds and destination reuse where relevant.
For claimed higher-order support, check that differentiating the retained rule
works; a correct terminal numeric gradient is insufficient.

Use [build-and-verify](../build-and-verify/SKILL.md) for actual native coverage.
Record which modes, orders, dtypes and backends passed. Keep independent accuracy,
reference parity and performance results distinct.
