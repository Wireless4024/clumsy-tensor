---
name: run-scientific-workloads
description: >-
  Run or adapt Clumsy scientific examples for fluid dynamics, Navier-Stokes,
  Taylor-Green fields, cylinder PINNs, inverse fPINNs, beam equations, Taylor ODE
  rollouts, Hamiltonian dynamics, N-body gravity, two-state quantum evolution,
  two-qubit Bell states, memory identification and gate control, Caputo
  derivatives and fractional integrals.
  Use for bounded experiments and numerical qualification.
---

# Run a scientific workload with a useful oracle

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Choose the requested equations, dtype, execution owner, explicit
run budget and small independent reference. Use
[scientific setup](../../../docs/src/getting-started/scientific-examples.md) when
preparing an environment or first run; otherwise start with the relevant consumer
below before extending an application.

## Find the closest consumer

| Application | Starting owner |
| --- | --- |
| Coordinate derivatives and incompressible velocity/pressure residuals | [scientific_fields.rs](../../../clumsy-tensor/examples/common/scientific_fields.rs) and [physics.rs](../../../clumsy-tensor/examples/scientific/physics.rs) |
| Cylinder-data PINN and held-out evaluation | [data.rs](../../../clumsy-tensor/examples/scientific/data.rs) and [data preparation](../../../tools/prepare-cylinder-data.py) |
| Differentiable ODE rollout | [ode.rs](../../../clumsy-tensor/examples/scientific/ode.rs), [coefficients.rs](../../../clumsy-tensor/examples/scientific/coefficients.rs) and [time_grid.rs](../../../clumsy-tensor/examples/scientific/time_grid.rs) |
| Train a named `Sequential` with AdamW or Newton–CG | `beam_network` in [taylor_pinn.rs](../../../clumsy-tensor/examples/taylor_pinn.rs) and [named module steps](../../../docs/src/training/optimizers.md#named-module-steps) |
| Automatic Taylor derivatives for a beam PINN | `beam_objective`, `verify_derivatives` and `benchmark_operators` in [taylor_pinn.rs](../../../clumsy-tensor/examples/taylor_pinn.rs) and [Taylor guide](../../../docs/src/tensors/taylor.md#beam-equation-and-operator-cost) |
| Symplectic dynamics and potential fitting | [Hamiltonian guide](../../../docs/src/tensors/autograd.md) and [hamiltonian_fit.rs](../../../clumsy-tensor/examples/common/hamiltonian_fit.rs) |
| F64 and Decimal accuracy, runtime and memory | [decimal_precision.rs](../../../clumsy-tensor/examples/decimal_precision.rs) and [the fixed-step CPU comparison](../../../docs/src/getting-started/scientific-examples.md#compare-cpu-precisions-at-a-fixed-timestep) |
| N-body gravity and two-state quantum evolution | [physics_verlet.rs](../../../clumsy-tensor/examples/physics_verlet.rs) and [CPU reference orbits and amplitudes](../../../docs/src/getting-started/scientific-examples.md#gravity-and-a-two-state-quantum-system) |
| Two-qubit Pauli–Bloch evolution and Bell preparation | [two_qubit.rs](../../../clumsy-tensor/examples/two_qubit.rs), [C128 reference](../../../docs/src/getting-started/scientific-examples.md#prepare-a-bell-pair) and [Caputo checks](../../../docs/src/getting-started/scientific-examples.md#give-the-pulses-a-memory) |
| Identify fractional order and pulse gains | [inverse.rs](../../../clumsy-tensor/examples/two_qubit/inverse.rs) and [calibration shots and held-out sequence](../../../docs/src/getting-started/scientific-examples.md#recover-the-order-and-pulse-gains) |
| Optimize bounded two-qubit pulses | [control.rs](../../../clumsy-tensor/examples/two_qubit/control.rs) and [gate fidelity and robustness checks](../../../docs/src/getting-started/scientific-examples.md#optimize-an-entangling-gate) |
| Fractional derivatives of uniform samples and thermal order fitting | [Caputo L1 guide](../../../docs/src/tensors/caputo.md) and [caputo_l1.rs](../../../clumsy-tensor/examples/caputo_l1.rs) |
| Riemann–Liouville integrals, higher Caputo orders from real Taylor rows and CPU real/complex precision checks | [fractional_calculus.rs](../../../clumsy-tensor/examples/fractional_calculus.rs) and [order conventions](../../../docs/src/tensors/caputo.md#integrate-a-history). For Decimal histories pass parsed Decimal orders and spacings, not F64 approximations. |
| Recover tracer order and diffusivity with a CPU fPINN | [inverse_fpinn.rs](../../../clumsy-tensor/examples/inverse_fpinn.rs) and [data split and training budget](../../../docs/src/tensors/caputo.md#infer-tracer-transport) |

These applications live in `clumsy-tensor` examples. Read
[scientific.rs](../../../clumsy-tensor/examples/scientific.rs) for task-specific
flags. Its bare/default `verify` task requires prepared cylinder data.

## Begin with focused CPU verification

These commands construct their own inputs:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --example scientific -- \
  physics-verify --dtype f64

CLUMSY_DEVICE=cpu cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --example scientific -- \
  ode-verify --dtype f64
```

The physics check covers analytic field derivatives, residuals, a nonzero
parameter-gradient witness and normalization. The ODE check covers exact
solution families and parameter/initial-state sensitivities.
These focused tasks also accept `decimal512`, using fixed fixtures.
That is separate from configurable decimal training or full MPFR qualification.

For a short automatic-Taylor beam/optimizer example, use the documented budget:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --example taylor_pinn -- \
  8 4 32 1 --optimizer newton-cg --newton-damping 32
```

The positional arguments are updates, interior points, width and cost batch.
This checks optimizer composition, not a converged PDE solution. The unrestricted
defaults include 3,000 updates and a larger repeated-JVP cost comparison.
Use [higher-order transforms](../use-higher-order-autograd/SKILL.md) for API
selection and [Gauss–Newton](../fit-with-gauss-newton/SKILL.md) for residual fitting.

## Preserve the physical derivative contract

- Use `[N,3]` physical coordinates `(t,x,y)` and pointwise fields `(u,v,p)`.
  The current fluid helper takes order one in time and two in each spatial
  coordinate: three callbacks and five JVP sweeps. Ordinary coefficients give
  `dxx = 2*c2`, likewise `dyy`.
- Put coordinate normalization inside the differentiated field closure so its
  chain rule produces physical derivatives. Layers mixing collocation points
  change the meaning of the shared batched coordinate direction.
- Preserve momentum and divergence residuals, observations/initial/boundary
  conditions, and pressure gauge. Residual loss alone does not identify a flow.
  The fluid helper uses `1/(2N)` times the sum of all three squared residuals.
- For an ODE Taylor step, construct solution coefficients sequentially:
  `a[k+1] = b[k]/(k+1)` from the RHS along the growing solution path.
  A straight-path RHS jet omits higher curved-trajectory terms.
  Keep step outputs live when differentiating through a rollout.
- Rebuild prepared parameter series after an optimizer update. State, time and
  activation prefixes belong to one expansion point. The current ODE example
  is a fixed-grid runner with explicit order/step limits.

## State the application's current limits

The `navier-stokes` task uses F64 SGD and analytic Taylor–Green observations.
Its viscosity demonstration fits a coefficient against a separate known exact
field. Completion establishes finite updates; it does not establish joint
neural-field/viscosity recovery or accurate pressure. Read the recorded
[fluid study](../../../docs/src/development/higher-order-applications.md)
before claiming solution accuracy.

The `cylinder` task needs an existing prepared dataset. Its converter does not
download the source; inspect its prerequisites before using it.
The workload holds out whole time frames within one simulation, supervises
velocity, and evaluates pressure with its gauge accounted for. This is temporal
extrapolation within that simulation.

Use the [optimizer recipes](../../../docs/src/training/optimizers.md) for
CPU Newton–CG and Gauss–Newton. F64 fluid training rejects `--dtype`;
the flag belongs to supported verification and Hamiltonian tasks.
For native work, use [build-and-verify](../build-and-verify/SKILL.md) and
[scientific native coverage](../../../docs/src/development/scientific-native-gpu.md).
Selected analytic image features do not supply every neural training kernel.

Choose fresh report destinations. `scientific --output` refuses an existing
file; `taylor_pinn --output` can overwrite and needs an existing parent.
Report equations, normalization, dtype, backend, budget, derivative evidence
and held-out metrics. Separate analytic correctness, finite optimizer progress,
physical accuracy and measured performance.
