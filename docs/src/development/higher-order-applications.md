# Higher-order applications

The workspace includes application examples that compose tensor operations,
functional derivatives and ordinary Taylor coefficients. Start with
[the runnable scientific examples](../getting-started/scientific-examples.md)
for installation and CPU/CUDA/HIP build instructions, then choose the
[derivative transform](../tensors/derivative-transforms.md) your problem needs.

| Application | Main idea | Entry point |
| --- | --- | --- |
| Few-shot adaptation | Differentiate fixed SGD updates jointly across parameter blocks | [MAML example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/maml.rs) |
| Velocity-pressure fields | Keep parameter gradients live through coordinate derivatives | `scientific` tasks `navier-stokes` and `cylinder` |
| Neural ODEs | Construct trajectory coefficients and differentiate the finite rollout | `scientific` task `neural-ode` |
| Regularized dynamics | Penalize total trajectory derivatives independently of solver order | `scientific` task `neural-dynamics` |
| Inverse dynamics | Fit constrained physical parameters against fixed observations | `scientific` task `inverse-dynamics` |

The scientific runner's ordinary training modes use F64. Focused decimal
consumers have their own contracts in
[BigDecimal scientific execution](bigdecimal-scientific.md).
[Native scientific execution](scientific-native-gpu.md) describes backend and
kernel-image requirements. Selecting a device does not expand operator coverage.

## Functional updates and retained history

An optimizer iteration and a differentiable trajectory have different boundaries.
Renewing parameter leaves after an optimizer update is intentional. Inside a
trajectory, retain the original state, parameter, time and coefficient histories
so later losses can differentiate through all preceding steps.

Select related parameter blocks together for joint gradients and Hessian
products. Treating each block independently drops mixed terms. Use graph
variants when the returned derivative will itself be differentiated, and keep
the saved values unchanged until the dependent computation is complete.
See [graph history](../tensors/derivative-transforms.md#input-domains-and-graph-history)
and [checkpoint replay](../tensors/checkpointing.md).

## MAML with fixed SGD adaptation

The [MAML method](https://proceedings.mlr.press/v70/finn17a.html) learns initial
parameters that adapt to a task using a small support set. Clumsy's example
uses CPU F64 and functional SGD updates with fixed learning rates:

```text
theta[k+1] = theta[k] - alpha[k] * grad L_support[k](theta[k])
q[K] = grad L_query(theta[K])
q[k] = q[k+1] - alpha[k] * H_support[k](theta[k])^T * q[k+1]
```

Each support gradient is joint across all parameter blocks. Reversing the
updates applies the corresponding joint Hessian action. Multiple adaptation
steps require repeated second-order actions. FOMAML is an explicit option
that omits those Hessian terms.

Updates allocate new values and preserve saved support states. The example
retains support gradient graphs for the reverse recursion; recomputing them
is a possible memory/work tradeoff. This interface computes the first exact
meta-gradient for fixed SGD. Differentiating learning rates, momentum state,
Adam adaptation or the meta-gradient again requires additional contracts.

Sinusoid tasks use a smooth MLP. Omniglot uses a compact convolutional
classifier and prepared [official data](https://github.com/brendenlake/omniglot).
The preparation protocol separates original character identities before
rotation augmentation. Each episode has distinct support/query images,
local class labels and a consistent rotation for each class. Training and
evaluation use separate random streams.

Keep the dataset manifest, preprocessing choices, split assignment and notices
with the prepared data. The held-out-character protocol differs from the
original alphabet-separated evaluation. Report before/after adaptation
query loss and held-out accuracy for the actual protocol and model.

## Fluid fields and physical-coordinate derivatives

The fluid examples follow the
[physics-informed neural-network formulation](https://maziarraissi.github.io/PINNs/).
A pointwise model maps physical coordinates `(t,x,y)` to `(u,v,p)`.
For viscosity `nu`, the incompressible velocity-pressure residuals are:

```text
r_u = u_t + u*u_x + v*u_y + p_x - nu*(u_xx + u_yy)
r_v = v_t + u*v_x + v*v_y + p_y - nu*(v_xx + v_yy)
r_c = u_x + v_y
```

Coordinate jets use first order in time and second order in each spatial
direction. Ordinary Taylor coefficients give `u_x=b[1]` and `u_xx=2*b[2]`.
Keep coordinate normalization inside the differentiated model so its chain
rule is included. Parameter histories must remain live through those jets.
A batched coordinate direction assumes the model does not mix collocation
points.

The Taylor–Green task uses an analytic field, initial/boundary observations
and a residual loss. Its separate viscosity example fits the residual
coefficient against a known exact field. That separation matters: learning a
field and identifying viscosity jointly is a different inference problem.

The cylinder task uses the authors'
[cylinder-wake dataset](https://github.com/maziarraissi/PINNs/blob/master/main/Data/cylinder_nektar_wake.mat).
Its prepared representation preserves physical coordinates, times and field
ordering. Training, validation and test use disjoint whole time frames within
one simulation. This measures temporal extrapolation within that simulation.

Cylinder training supervises velocity and fixes a pressure gauge; upstream
pressure is retained for evaluation. Compare predicted and reference pressure
after centering both over the same complete spatial frame. Report velocity,
pressure, divergence, momentum residuals and inferred coefficients separately.
A small residual or improved velocity loss alone does not establish accurate
pressure or physical parameter recovery.

Velocity-pressure residuals need second spatial derivatives. Streamfunction
formulations can require third or fourth derivatives and mixed terms, so
check the active graph's derivative coverage before changing formulations.

## Taylor ODE integration

For `z'=f(t,z)`, write a local trajectory as
`z(t0+tau)=sum(a[k]*tau^k)`. If the vector field along that evolving polynomial
has coefficient `b[k]`, construct `a[k+1]=b[k]/(k+1)` sequentially.
A straight-line jet through the initial state omits curved-trajectory terms.

The scientific example provides graph-JVP and explicit recurrence coefficient
engines. [Taylor coefficients](../tensors/taylor.md) explains ordinary
coefficients, automatic recorded-graph propagation and later differentiation.
`TaylorSeries` represents a finite polynomial; absent degrees are structural
zeros, not an inferred analytic tail.

A prepared recurrence field can reuse its parameter series within a rollout.
Rebuild that preparation after changing parameter handles. State, time and
activation coefficients belong to each new expansion point. Advance the state
by evaluating only the requested solver-order prefix, even if another
consumer requests higher coefficients.

For an explicitly time-dependent field, the local time polynomial is
`t0+tau`: its first coefficient is one and higher coefficients are zero.
Keep the state connected across steps. Recreating each state as an unrelated
leaf can preserve forward values while severing parameter or initial-state
sensitivities.

Compare derivatives against the same finite-step Taylor map used by the
solver. Separately refine the step size to study convergence toward the
continuous solution. Exponential, Riccati, oscillator and noncommuting matrix
references expose different coefficient and sensitivity errors.

## Differentiable controls and time grids

The shared scientific helpers retain scalar start-time, interval and terminal
histories. Active controls must match the state dtype and exact device owner.
F64 controls must be finite; intervals and normalized weights must be positive.
The helpers use normal graph recording and do not establish a whole-solver
recording scope inside `no_grad`.

| Grid | Construction | Sensitivity meaning |
| --- | --- | --- |
| Uniform | `t[n]=t0+n*h` | Changing `h` with a fixed step count also changes the horizon |
| Independent intervals | `t[n+1]=t[n]+h[n]` | Equal numerical intervals can have independent histories |
| Normalized weights | `h[n]=(T-t0)*w[n]/sum(w)` | Retains start, terminal and mesh-weight dependencies |

The scientific CLI accepts explicit intervals or a terminal time with mesh
weights for neural rollout tasks. These choices are mutually exclusive with
an explicitly supplied uniform step size. The resolved grid is shared by
training and evaluation, and targets remain fixed during differentiation.

Normalization preserves the computed prefix endpoint; rounded arithmetic can
leave it slightly different from the requested terminal value. A detached
last-interval correction would change the derivative contract.

The example bounds solver orders to 1..8 and grids to at most 64 intervals.
Generic empty rollouts preserve the initial state without callbacks;
normalized and regularized empty trajectories reject. These are application
limits, separate from the public transform APIs.

## Trajectory regularization and inverse problems

The regularized dynamics task uses the total trajectory derivative
`d^K z/dt^K = K! * a[K]`, following the motivation in
[Learning differential equations that are easy to solve](https://proceedings.neurips.cc/paper_files/paper/2020/file/2e255d2d6bf9bb33030246d31f1a79ca-Paper.pdf).
It is not the partial derivative in time while holding state fixed.

Its left-endpoint penalty is
`sum_n h[n] * mean_batch sum_state (K! * a_n[K])^2`.
Solver order `P` and regularizer order `K` are independent: compute through
`max(P,K)` and advance only through `P`. Preserve histories through both
the coefficients and the quadrature intervals.

Inverse dynamics fits a damped-rotation field using raw damping and signed
rotation parameters, optionally including the initial state. The positive
damping constraint is part of the differentiated parameterization. Keep raw
optimizer coordinates in checkpoints; equal physical damping from opposite
raw signs does not imply equal optimization behavior.

Generate observations once from fixed physical timestamps. Perturbing model
parameters or solver controls must not silently regenerate targets.
Distinguish interpolation, forecast continuation and held-out trajectories.
Measure prediction error, solver error and runtime separately; fewer
coefficient evaluations alone do not demonstrate faster training.

## Checkpoints and evaluation replay

Training tasks support `--checkpoint`, `--resume` and `--evaluate-only`.
The checkpoint boundary is a completed update; live graphs are reconstructed
from restored values for the next objective.

On resume, `--iterations` is the absolute target update count. A checkpoint
at update two resumed to five performs three updates. Evaluation-only requires
a checkpoint and performs no optimizer updates. Verification/probe tasks
reject training checkpoint flags.

Keep checkpoint files intact. Restoration checks the executable, numerical
protocol, data/evaluation identity, parameter layout, dtype/backend and
sampler state. A different executable or protocol is not an exact continuation.
Report and checkpoint destinations must be new; existing files are rejected.

These application checkpoints are distinct from autograd activation
checkpointing. The latter recomputes a graph region during differentiation;
see [activation checkpointing](../tensors/checkpointing.md).

## Scope and interpretation

MAML remains a CPU F64 example. Ordinary fluid and neural-dynamics training
use F64; focused decimal entry points do not make every training task
dtype-generic. The scientific Newton–CG and Hamiltonian Gauss–Newton training
paths currently require CPU; see [optimizer recipes](../training/optimizers.md).

The examples use fixed grids and explicit derivative rules. Adaptive
accept/reject decisions, event sensitivities and stiff-solver behavior need
their own implementation. Public transforms having no fixed order cap does
not imply that arbitrary orders are practical or supported by every operator.

Separate implementation correctness, discretization error, model error,
parameter identifiability and floating-point error when interpreting results.
Use independent references and held-out data appropriate to the claim.
[JAX's jet convention](https://docs.jax.dev/en/latest/jax.experimental.jet.html)
is useful for cross-checks; ordinary coefficients require
`factorial_scaled=False`.
