---
name: fit-with-gauss-newton
description: >-
  Formulate nonlinear least-squares residuals and use Clumsy's CPU Gauss-Newton
  or Newton-CG solver. Use for matrix-free JtJv, scientific parameter fitting,
  prepared curvature operators, damping, line-search behavior or solver reports.
---

# Fit residuals with Gauss–Newton

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Identify the objective, residual blocks and required curvature
operator. Use the [optimizer guide](../../../docs/src/training/optimizers.md)
when choosing or configuring a solver. Use
[`clumsy_nn::NewtonCg`](../../../clumsy-nn/src/optim/newton.rs) for a named
module or [`clumsy_tensor::optim::newton_cg`](../../../clumsy-tensor/src/optim/newton_cg.rs)
for explicit Tensor blocks.

## Select the existing driver

| Problem | Public entry |
| --- | --- |
| Named module with a scalar objective or residual blocks | `NewtonCg::step` or `NewtonCg::step_residuals` |
| Squared residual blocks | `gauss_newton_step<T>` |
| Scalar objective with exact Hessian products | `newton_cg_step<T>` |
| Scalar objective with another fixed symmetric curvature model | `newton_cg_step_with_curvature`, `PreparedCurvature`, `CurvatureOperator` |
| A fixed symmetric linear operator and right-hand-side blocks | `conjugate_gradient<T>` |
| Matching scalar residual loss | `least_squares_loss<T>` |

The solver drivers currently require CPU F32, F64, DECIMAL128 or DECIMAL512.
The loss helper can use other supported execution owners; that does not enable
a native optimizer. Keep local Tensor ownership and existing async callbacks;
do not introduce executor-driven `Send`/`Sync` bounds.

## Define the actual objective

For residual blocks `r_i`, the shared loss is
`L = 0.5 * Σ_i Σ_j r_ij²`. Gauss–Newton uses
`g = Jᵀr` and `Bv = Jᵀ(Jv)`.
The exact Hessian also includes residual-weighted second derivatives.
Use [higher-order transforms](../use-higher-order-autograd/SKILL.md) when
building or inspecting those contractions.

1. Keep parameter and residual blocks in one dense working dtype and exact
   owner; blocks can have different shapes. Supply a nonempty residual list.
2. Obtain every trainable value from the callback's trial module or parameter blocks.
   Keep observations and captured numerical data fixed for an entire step.
   The initial evaluation records dependence; trial evaluations run detached.
3. Put projections, weights and normalization in the residual expression.
   A nonnegative squared-error weight `w` contributes `sqrt(w)`.
   For `0.5*mean(e²)`, use `e/sqrt(N)`; for `mean(e²)`, use
   `e*sqrt(2/N)`. Choose each block's normalization explicitly so reported loss
   and curvature describe one objective.
4. For a [named module](../../../docs/src/training/optimizers.md#named-module-steps),
   pass its `ModuleConfiguration` to `step_residuals` and inspect the returned
   report. It writes accepted values to the live handles. For Tensor blocks,
   call `gauss_newton_step(&parameters, &config, residuals).await`, inspect
   `step.report`, and adopt `step.parameters`.
5. Check status explicitly. `Accepted` means one accepted step; stationarity
   does not prove a minimum. `LineSearchFailed` preserves parameter values,
   while invalid signatures and objective errors propagate.
6. Keep decimal tolerances and values in the chosen arithmetic. The Tensor
   drivers return detached parameters and gradients. Neither interface
   differentiates through optimizer updates.

The initial residual evaluation supplies both the scalar loss and retained
graph. CG products reuse that graph through terminal JVP followed by VJP;
no dense Jacobian or second residual forward is needed during preparation.
The driver releases prepared state before line-search trials.
`objective_evaluations` counts the initial residual callback and each trial.

For custom curvature, prepare at the same fresh parameter point, return the
actual gradient of the scalar loss, and own the handles needed by one fixed
linear operator. Return undamped `Bv`; the driver adds configured damping once
and owns CG, descent fallback, Armijo backtracking and reports.

## Check a small analytic case first

```sh
cargo test --locked -p clumsy-tensor --no-default-features \
  --test newton_cg cpu_f64_residual_adapter -- --exact
```

The [test](../../../clumsy-tensor/tests/newton_cg.rs) checks the public residual
adapter against an analytic system, including callback counts, mixed residual
shapes, constants and retained caller history. The same target's
`external_gauss_newton_reuses_residual_graph` case distinguishes `JᵀJ` from
the exact Hessian through custom curvature preparation.

For an end-to-end application using the existing trajectory residuals:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --example scientific -- \
  hamiltonian-fit --optimizer gauss-newton --dtype f64 --iterations 1
```

This is a bounded update check, not convergence qualification. Read the
[Hamiltonian fitting guide](../../../docs/src/tensors/autograd.md)
and [shared residual/observation callbacks](../../../clumsy-tensor/examples/common/hamiltonian_fit.rs)
before selecting a longer budget, a neural potential, position-only observations
or trainable initial momentum.
The scientific CLI exposes Gauss–Newton for `hamiltonian-fit`; it does not
automatically add that optimizer to its fluid or Neural ODE training modes.
That CLI uses typed solver defaults; use the library's `NewtonCgConfig<T>`
for custom CG, damping or line-search settings.

Finish with the objective convention, working dtype, initial/final loss,
accepted/rejected status, CG termination and residual, and held-out application
metrics where relevant. Keep a finite update, optimizer progress and physical
solution accuracy as separate conclusions.
