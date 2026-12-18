---
name: use-higher-order-autograd
description: >-
  Use Clumsy's existing gradient, JVP, VJP, Hessian-product, jet and Taylor APIs.
  Use for parameter sensitivities, JtJv or J^T Jv, higher-order derivatives,
  differentiable coefficients, and choosing a transform for scientific work.
---

# Use higher-order differentiation

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Identify the derivative quantity and whether later
differentiation must pass through its result. Use
[choosing derivative transforms](../../../docs/src/tensors/derivative-transforms.md)
to select an API, or [Taylor coefficients](../../../docs/src/tensors/taylor.md)
when working with path coefficients or Taylor APIs.
Import public transforms from `clumsy_tensor::autograd`.

## Choose the quantity first

| Needed quantity | API and result layout |
| --- | --- |
| All reachable leaf gradients | `backward(&output, seed, BackwardMode::Recorded)` retains history; `BackwardMode::Detached` returns numerical gradients. Query the `GradStore` by leaf identity |
| Scalar-loss gradient | `grad` / `grad_graph`, indexed by input |
| Directional response `Jv` | `jvp` / `jvp_graph`, indexed by output |
| Seeded response `Jᵀu` | `vjp` / `vjp_graph`, taking `(output, seed)` pairs; indexed by input |
| Joint forward-over-reverse `Hv` | `hvp_forward_many` / graph variant, indexed by direction then input |
| Reverse-over-reverse curvature | `hvp` / `hvp_graph` computes `Hᵀv`; equal to `Hv` for a smooth symmetric Hessian |
| Automatic ordinary Taylor coefficients | `taylor` / `taylor_graph` for recorded outputs; `taylor_with` / `taylor_graph_with` for a callback |
| Repeated-JVP path coefficients | `jet` / `jet_graph` with a callback |
| Explicit Jacobian blocks | `jacfwd` / `jacrev`, indexed by output then input |

Use products when the consumer only needs a contraction. A dense Jacobian of
`M` output coordinates and `N` input coordinates stores `M*N` entries.
The `*_many` APIs collect sequential sweeps; they do not promise fused kernels
or add a tangent axis to a Tensor. There is no singular `hvp_forward` API.

## Preserve the intended dependencies

1. Select all parameter blocks jointly to include their cross terms. Product
   APIs take unique tracked values that are not computed from one another.
   Record the forward graph before requesting derivatives.
2. Match each seed or direction to its value's shape, dtype and exact device
   owner. Read the transform guide for the stronger common-dtype/common-owner
   requirements of dense Jacobians and callback jets.
3. Use graph variants when a later derivative must pass through a result.
   Terminal results are detached. Directions and cotangents are fixed during
   the current product; their retained histories matter in a later derivative.
4. Preserve live zero seeds and unchanged saved storage. `ConstantOutputs::Allow`
   admits deliberate constant outputs; it cannot restore accidentally detached
   history or supply a missing derivative rule.
5. Check the specific operation, dtype, order and backend. Shared F32/F64 and
   registered-decimal traversals do not imply identical numerical leaves.
   These transforms do not execute inside forward capture.

For `Jᵀ(Jv)`, let `residuals`, `inputs` and `direction` be slices of
`&Tensor` at the same parameter point:

```rust
let jv = jvp(residuals, inputs, direction, ConstantOutputs::Reject).await?;
let seeds = residuals.iter().copied().zip(jv.iter()).collect::<Vec<_>>();
let jtjv = vjp(&seeds, inputs, ConstantOutputs::Reject).await?;
```

Use both graph variants if this product itself needs later differentiation.
The [production adapter](../../../clumsy-tensor/src/optim/newton_cg.rs) reuses
a residual graph for these products. Follow
[fit-with-gauss-newton](../fit-with-gauss-newton/SKILL.md) for a complete solve.
For nonlinear residuals, this product differs from the exact loss Hessian action.

## Interpret Taylor coefficients correctly

Supply one common order of ordinary path coefficients:
`x(t) = x + a1*t + a2*t² + ...`. Returned rows are
`rows[degree][output]`, including degree zero.
Use `direction_coefficients` for a straight path and
`TaylorRows::derivative(degree, output).await` to restore the factorial.
For example, a second coordinate derivative is `2*c2`, a fourth is `24*c4`.

Automatic Taylor uses whole-series rules through the recorded graph; its active
operation set is narrower than JVP and has no repeated-JVP fallback.
Callback `*_with` forms accept detached, nonleaf or repeated primals while
retaining their original histories in graph mode.
Repeated-JVP `jet` is a separate implementation whose graph can grow rapidly
with order. Agreement between the two is useful but is not an independent oracle.

## Start with an analytic example

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --example parameter_sensitivity -- \
  --dtype f64
```

Read [parameter_sensitivity.rs](../../../clumsy-tensor/examples/parameter_sensitivity.rs).
It checks joint weight/bias curvature, exact polynomial Taylor coefficients and
later derivatives of a path coefficient, then prints `PARAMETER_SENSITIVITY_OK`.
The example also accepts `f32`, `decimal128` and `decimal512`.

For changed transform behavior, select cases from
[functional_autograd.rs](../../../clumsy-tensor/tests/functional_autograd.rs),
[jvp.rs](../../../clumsy-tensor/tests/jvp.rs) and
[taylor.rs](../../../clumsy-tensor/tests/taylor.rs).
Trace implementations through [functional.rs](../../../clumsy-tensor/src/autograd/functional.rs),
[jvp.rs](../../../clumsy-tensor/src/autograd/jvp.rs),
[taylor.rs](../../../clumsy-tensor/src/autograd/taylor.rs) and
[jet.rs](../../../clumsy-tensor/src/autograd/jet.rs).
Use [extend-autograd](../extend-autograd/SKILL.md) for an identified missing rule,
and [run-scientific-workloads](../run-scientific-workloads/SKILL.md) for applications.
Report numerical checks, retained-history checks and native execution separately.
