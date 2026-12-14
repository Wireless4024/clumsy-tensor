# Opt-in higher-order algorithm verification

`CLUMSY_HIGHER_ORDER_VERIFY=1` selects a bounded, dataset-free reference suite in
`maml` and `scientific`. It runs the **real example algorithm helpers**, exports
CPU F64 inputs and results as NumPy `.npy` files, then invokes an independent
Python verifier. A failed comparison or unavailable reference exits nonzero.

This mode requires the `verify` task (the default). It does **not** validate an
arbitrary training run or use that run's CLI hyperparameters. It replaces the
normal dataset-dependent `verify` workload only when explicitly enabled. Normal
behavior is unchanged when the variable is absent or `0`; other values are errors.
Checkpoint/resume and `--output` options are rejected in this mode. No datasets
are downloaded and no algorithm/derivative performance comparison is performed.

## Run

Use a Python environment containing NumPy, SciPy, and JAX. The earlier
`differentiation-pilot.md` describes isolated installation inside the workspace.
`CLUMSY_HIGHER_ORDER_PYTHON` selects the interpreter; otherwise `python3` is used.

Sources: [`maml.rs`](../clumsy-tensor/examples/maml.rs),
[`scientific.rs`](../clumsy-tensor/examples/scientific.rs), and their
[shared exporter](../clumsy-tensor/examples/common/higher_order_verify.rs).

```sh
export CLUMSY_HIGHER_ORDER_VERIFY=1
export CLUMSY_HIGHER_ORDER_PYTHON=/path/to/jax/environment/bin/python

cargo run --locked -p clumsy-tensor --example maml
cargo run --locked -p clumsy-tensor --example scientific

unset CLUMSY_HIGHER_ORDER_VERIFY
```

Each invocation creates a new directory under the repository's own target:

```text
target/higher-order-verify/{maml,scientific}/{timestamp}-{pid}/
    manifest.json              # fixture inventory, hashes, compiled executable identity
    *.npy                      # saved Clumsy inputs, intermediate results, outputs
    reference/
        *-reference.npy        # independently calculated expected arrays
        report.json            # elementwise checks and separate accuracy measurements
```

The path is printed before export. Files are create-only; failures retain their
fixtures. The Rust exporter writes little-endian, C-order F64 NPY v1 files; scalar
rank and tensor shapes are preserved. Python reads with `allow_pickle=False`,
checks hashes/dtype/finiteness/shape and requires every exported array to be used.
The saved manifest and report identify the verifier source; the report records
library versions. JAX is explicitly restricted to CPU with F64 enabled.

To verify saved files again without rerunning Clumsy, choose a new output folder:

```sh
"$CLUMSY_HIGHER_ORDER_PYTHON" tools/verify-higher-order.py \
  target/higher-order-verify/maml/RUN/manifest.json \
  --output target/higher-order-verify/maml/RUN/recheck
```

## MAML

Two noncommuting coupled-quadratic cases and two small sinusoid MLP cases use one
and three fixed-SGD inner steps. Export calls existing `adapt`, `meta_gradient`,
`update`, model, and loss helpers; it does not reproduce their implementations.

The independent path differentiates **through unrolled SGD in JAX**, rather than
copying Clumsy's explicit reverse Hessian-vector traversal. Checks include each
inner-step parameter, support loss and gradient; adapted parameters; query loss
and prediction (MLP); every meta-gradient element; the separately labeled
first-order approximation; and one single-episode outer update. The quadratic
reference is additionally checked against independent affine-map composition.
An exact-versus-first-order difference is required to avoid a vacuous test.

The elementwise gate is `abs(actual-reference) <= 1e-12*max(abs(reference),1)`,
from the existing MAML analytic verification. No mean-error pass criterion is used.
This is not full Omniglot, meta-batch training, or learning-curve qualification.

## Scientific algorithms

The saved suite contains three ODE fields (Riccati, matrix, and a small neural
field), plus analytic Taylor–Green and neural-field physics cases.

For every ODE field, orders **1–4** run through **both GraphJvp and Recurrence**
engines on the same two-step grid. The real `PreparedField` and `rollout_on_grid`
produce every step's coefficients and states. The exporter also differentiates
the final state with respect to every parameter, initial-state component, start
time, and step size.

There are two deliberately separate comparisons:

1. **Finite-algorithm correctness:** JAX jet supplies ordinary RHS coefficients;
   JAX differentiates the complete finite-order rollout. Coefficients, states,
   and full final-state Jacobians use the existing ODE gate `3e-10` with the same
   elementwise scaling as above.
2. **Continuous-solution accuracy:** Riccati uses its analytic flow; matrix flow
   uses SciPy `expm` and `expm_frechet`; the small non-stiff neural case uses an
   independent DOP853 integration of state and sensitivities. JAX supplies vector
   field partials for the sensitivity equations, including time controls. DOP853
   is run at `(rtol,atol)=(1e-11,1e-13)` and `(1e-13,1e-15)`; disagreement above
   `3e-12` scaled error makes the reference inconclusive and the run fail. The
   finer result supplies the reference. This stability check is empirical, not a
   rigorous error bound or a claim that DOP853 is best for every ODE.

Continuous errors are **measurements, not implementation passes**. The report
uses `implementation_verified` only for the finite-algorithm comparisons and
explicitly labels solution accuracy separately. A correct Taylor implementation
can still have substantial state or sensitivity error at the chosen order/grid.
No continuous-accuracy threshold is invented or used to excuse a finite-map failure.

The physics reference uses JAX coordinate Jacobians/Hessians, **not jet**, then
an independent residual loss and parameter/viscosity gradient. It checks physical
coordinate normalization, second-derivative scaling, all six field/derivative
arrays, residuals, and loss at the existing physics gate `2e-11`. The analytic
field must additionally satisfy the PDE. The neural case checks gradients through
those coordinate derivatives.

## Limits

This is reproducible algorithm-level validation, not all shapes, parameter scales,
stiffness regimes, datasets, training paths or backends. CPU F64 references are not
exact arithmetic. A solver failure or unstable reference is not evidence that
Clumsy is wrong. Challenging new cases need a suitable independent reference and
an explicit accuracy criterion, not a relaxed existing gate. Performance remains
limited to forward kernels in the separate benchmark tools.
