# Training with autograd

Start with one trainable weight. Mark it with `with_grad()`, compute a loss,
run backward, then update the weight. Build a fresh graph for the next step.

## Run the training example

Run [training_bootstrap.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/training_bootstrap.rs)
from the repository root. It fits `2 × weight = 6` on CPU:

```sh
cargo run --locked --release -p clumsy-tensor --no-default-features --example training_bootstrap
```

Look for `TRAINING_BOOTSTRAP_PASS` with a weight close to `3` after 12 updates.
The readable alias sees the new weight at the same address; the independent
copy still holds `0`.

- Call `GradStore::reset()` once per [accumulation window](#accumulation-windows-and-failure).
  Each `GradStore::accumulate` adds to the current window.
- Finish all backward passes that need the old values **before** updating.
  [Live aliases](#caller-managed-update-ordering) are not snapshots. Never reuse
  an old graph after changing its saved values.

Next, run [`train_linear` with AdamW](../training/optimizers.md#start-with-ordinary-training)
or [prepare text for a tiny training run](../training/datasets.md#run-a-tiny-wikitext-training-example).
For scientific workloads, jump to [higher-order derivatives](#higher-order-derivatives-and-examples)
or [Hamiltonian dynamics](#symplectic-hamiltonian-dynamics).

The following CPU loop shows the explicit update with **different inputs**:
it fits `target = 2 × input` and checks a final weight of `2`.

```rust
use clumsy_tensor::{GradStore, Result, Tensor, TensorMut};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let mut weight = TensorMut::from_slice(&[0.0f32], &[])?.with_grad()?;
    let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
    let target = Tensor::from_slice(&[2.0f32, 4.0, 6.0], &[3])?;
    let rate = Tensor::from_slice(&[0.025f32], &[])?;
    let mut gradients = GradStore::new();
    for _ in 0..16 {
        gradients.reset();
        {
            let difference = input.mul(weight.as_tensor()).await?.sub(&target).await?;
            let loss = difference.mul(&difference).await?.sum(.., false).await?;
            gradients.accumulate(&loss, None).await?;
        } // Release this forward graph before changing the parameter.
        let gradient = gradients.get(weight.as_tensor())?.expect("tracked weight");
        let updated = clumsy_tensor::no_grad(async { weight.sub(&gradient.mul(&rate).await?).await }).await?;
        weight.set(&updated).await?;
    }
    assert!((weight.as_slice::<f32>()?[0] - 2.0).abs() < 1e-5);
    Ok(())
}
```

For named model parameters, use `VarStore::for_training()` or the explicit
[resident training loader](../training/resident-models.md). Untracked inference
creates no graph nodes or saved backward state.

## Graph and backward APIs

The same producer/VJP system serves built-in and downstream operations. Each
operation owns its numerical rule and cotangent signature; the traversal owns
scheduling, accumulation and saved lifetimes. The paths described here are qualified
on CPU/CUDA/HIP as specified by their operation guides.

Backward and functional derivative APIs are async; await their results. Metadata
and local CPU accessors, including `GradStore::get`, remain synchronous.

Import `backward` and `BackwardMode` from `clumsy_tensor::autograd`. Choose
the seed independently of whether you need to differentiate the result:
`None` supplies cotangent ones (differentiate the sum, not a full Jacobian);
`Some(&seed)` supplies a VJP seed matching the declared shape, dtype and owner.

| API | Meaning |
|---|---|
| `backward(&output, seed, BackwardMode::Detached)` | Fresh store of numerical leaf gradients. |
| `backward(&output, seed, BackwardMode::Recorded)` | Fresh store of derivative expressions, retaining primal and seed dependencies where supported. |
| `gradients.accumulate(&output, seed)` | Add detached gradients to an existing `GradStore`. |
| `no_grad(future).await` | Suppress operation recording while polling the scoped future, with nested and unwind-safe restoration. |
| `clumsy_tensor::autograd::recording()` | Check the current recording policy, independently of a module's `train` flag or a tensor's `requires_grad()`. |

Recording policy is shared with forward capture and defaults to enabled outside
an explicit scope. `no_grad` scopes every poll of its future without leaking the
policy into an interleaved task. Return, error, unwind and cancellation restore
the surrounding context. It does not stop forward capture: captured operations
retain their stop-gradient policy.

The explicit backward mode is scoped and restores the previous recording mode.
Detached passes evaluate formulas without recording and use independent dense
`TensorMut` buffers. Recorded passes build derivative expressions even inside
an ambient `no_grad`; they cannot reconstruct an unrecorded forward graph.
Further differentiation requires support from every involved rule.
In-place mutations are never an implicit differentiable optimizer step.

`GradStore::get(&value)` returns `Result<Option<&Tensor>>`: a present gradient,
valid absence, or an invalid-window error. `len()` and `is_empty()` are also
fallible. `check_valid()` verifies logical validity without waiting for a GPU.

First-order [narrow unary entries](../kernels/unary-backward.md) write directly
into the store's destination with F32 cotangents, or BF16 cotangents for an
explicit BF16 gradient on a BF16 value. Each contribution is rounded to that
type before accumulation. A fresh destination is initialized; after `reset()`,
the next contribution overwrites the retained buffer. This avoids a separate
unary contribution tensor. Other operations and graph metadata can still allocate.

## Accumulation windows and failure

`GradStore::accumulate` adds contributions until `reset()` or `clear()`. A requested structural
zero initializes an inactive leaf to a present zero; it leaves an already active
gradient unchanged. Intermediate structural zeros can remain symbolic. A concrete
Tensor containing numerical zeros is still processed numerically, including its
normal signed-zero and nonfinite behavior. Never infer disconnection by scanning
values. Unrequested/frozen values remain absent.

A preflight rejection before any stored value or presence changes preserves the
previous valid window. An error or unwind after a destination may have changed
invalidates the whole window, even if an earlier loss succeeded. Fallible queries,
further backward accumulation, and `AdamW::step` reject it. Reset and redo **all**
losses in that window before updating. No partial-prefix rollback is promised.
`clear()` also releases stored buffers. A retained Tensor clone cannot be revoked
by a store-validity flag; do not consume such aliases after a failed pass.

This validity check adds no device-wide synchronization. Successful submission
and a later asynchronous device failure retain the execution owner's normal
error/lifetime rules. Resetting a gradient store does not repair a failed GPU.
Saved forward values must still not be mutated before backward; there is no new
snapshot or saved-value version checker.

## Roles and sharing

`with_grad()` gives a logical value a leaf identity sharing its numerical data.
An already tracked value keeps its identity. Clones and TensorMut's readable
handles also preserve it; `detach().with_grad()` deliberately creates another leaf.
Distinct leaves may share backing while retaining different gradient identities.
A strided leaf receives a dense gradient in its own logical shape.

An untracked input may still be saved to differentiate another operand. For example,
matmul needs a frozen weight to compute its activation gradient, but does not create
a weight gradient merely because it retained the weight. Repeated input positions
such as `x.mul(&x)` contribute separately to the same logical slot.

`detach()` shares values while removing graph connectivity; it is not a snapshot.
`Tensor::copy()` creates independent dense values and records an identity adjoint
when tracked. `TensorMut::copy()` makes independent writable values without history.
See [ownership and CPU access](ownership.md) for slice guards, aliases and mutation.

## Caller-managed update ordering

The intended order is forward, backward, then parameter update. TensorMut aliases
are live views of shared values. Do not mutate inputs/constants needed by backward
between forward and backward, and do not rerun an old graph after modifying its
saved values. No automatic detection is promised. This is a numerical correctness
obligation; ordinary Rust slice aliasing is still protected by storage guards.

Mutations are not recorded. They remain available while readable Tensor handles
and old graphs exist. There is no implicit graph disposal or mandatory freezing.
Use `copy()` when a value must remain independent of future updates.

## Higher-order derivatives and examples

Selected gradients, JVPs, VJPs, Hessian products, dense Jacobians, polynomial
jets and automatic Taylor propagation use the same Tensor graph machinery for
**F32, F64, DECIMAL128 and DECIMAL512**, with matching primal/cotangent dtypes.
The reverse walk, forward derivative plans and coefficient algebra are shared;
there is no separate decimal traversal. Each reachable operation still needs its
own admitted derivative or Taylor rule for the chosen dtype and execution owner.

Use [choosing derivative transforms](derivative-transforms.md) to select a
product or result layout. [Taylor coefficients](taylor.md) explains the two
coefficient engines: `jet` composes repeated JVPs, while `taylor` propagates whole
series through supported producers in one recorded-DAG walk. Their graph forms
retain original primal, parameter and seed histories for later derivatives.

| Runnable example | Scope | What it demonstrates |
| --- | --- | --- |
| [parameter_sensitivity.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/parameter_sensitivity.rs) | F32/F64/DECIMAL128/DECIMAL512, CPU by default | One dtype-selectable workload for joint JVPs, gradients and Hessian products, followed by path coefficients and a derivative through an original Taylor seed. |
| [taylor_pinn.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/taylor_pinn.rs) | F64 physics-informed network | Second/fourth coordinate derivatives, a repeated-JVP comparison, and one beam objective trained with AdamW or CPU Newton–CG. |
| [decimal_li.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/decimal_li.rs) | DECIMAL128/512, current CPU workflow | Taylor coefficients of log-xi, the Li transform and a retained center derivative. See the [Li example and accuracy policy](taylor.md#decimal-li-example). |
| [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs) | Scientific training and dtype-selectable verification | `physics-verify` and `ode-verify` accept F64/DECIMAL512. Hamiltonian verification and potential fitting accept all four working dtypes; fitting uses SGD or CPU Gauss–Newton. `neural-ode` uses SGD or CPU Newton–CG. |

[Matrix-free Newton–CG](../training/optimizers.md#matrix-free-newtoncg-on-cpu)
uses a recorded gradient and repeated JVP curvature products in an optimizer.
Its objective and [custom curvature callbacks](../training/optimizers.md#custom-curvature-and-gaussnewton)
keep the scientific model and curvature approximation separate from the solve
and line search. The existing Neural ODE and beam PINN trainers use this interface.

These examples exercise the existing APIs; they are not promises of all-order
accuracy, every operator or model convergence. Core contracts are exercised by
[functional autograd](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/functional_autograd.rs),
[automatic Taylor](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/taylor.rs),
[checkpoint Taylor](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/checkpoint_taylor.rs) and
[decimal special-function](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/big_decimal_special.rs)
tests. Their fixtures and operation guides define the executed coverage.

[Checkpoint history tests](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/checkpoint_shared.rs)
run one exact polynomial fixture on CPU across all four dtypes. They check
agreement between detached and recorded Taylor coefficients, original root and
nonlinear/numerically zero Taylor-seed histories, later derivatives after dropping
intermediate handles, and release of the checkpoint callback. The two decimal
[coefficient-prefix checkpoint tests](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/big_decimal_prefix_backward.rs)
cover replay of a low-order log-Gamma prefix, retained VJP-seed and Taylor-root
histories after dropping intermediates, and callback release at both widths.

Sharing the graph path preserves each dtype's numerical contract. Decimal
coefficient scaling uses exact integer factors, and saturated tanh derivatives
use certified decimal slope leaves. Binary floats retain their configured
arithmetic and exceptional-value behavior. Operation availability also differs:
registering a decimal elementary function does not automatically add its
F32/F64 counterpart. See [special-function coverage](special-functions.md) and
[backward coverage](backward-coverage.md) for those boundaries.

CPU decimal derivative examples use `--no-default-features`.
Decimal Tensor kernels are host-only; see
[build configuration](../kernels/build-configuration.md#selecting-device-kernels-for-iteration).
A missing GPU kernel returns the native lookup error. Wider dtypes, additional
operator families, mixed/narrow transforms and multivariate jets need their own
scoped checks. [Custom Taylor rules](custom-operations.md#optional-taylor-rules)
support single-output producers. Differentiate the recorded Tensor computation,
not a [forward capture](../models/capture.md#capture-contract) trace.

## Symplectic Hamiltonian dynamics

The reusable [`dynamics::verlet_step`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/dynamics.rs)
integrates a separable Hamiltonian

\[
H(q,p)=T(p)+V(q)
\]

with a kick–drift–kick Störmer–Verlet step:

\[
p_{1/2}=p-\tfrac h2\nabla V(q),\qquad
q_1=q+h\nabla T(p_{1/2}),\qquad
p_1=p_{1/2}-\tfrac h2\nabla V(q_1).
\]

Callers supply the kinetic and potential gradients as asynchronous callbacks.
The core does not assume unit mass or a particular potential. A state Tensor can
hold several coordinates or a batch; both state tensors and each returned
gradient must have matching logical shapes, dtype and execution owner.
The timestep is a scalar Tensor on that owner. Values stay in their original
dtype, including decimal inputs.

Analytic callbacks are useful for inexpensive simulation. Alternatively,
`energy_gradient_graph` obtains a force from a user-supplied scalar energy,
retaining dependencies on both the coordinate and captured model parameters:

```rust
use clumsy_tensor::{Result, Tensor};
use clumsy_tensor::autograd::ConstantOutputs;
use clumsy_tensor::dynamics::{energy_gradient_graph, verlet_step};
use clumsy_tensor::operation::creation::ones_like;

async fn pendulum_step(q: &Tensor, p: &Tensor, h: &Tensor, theta: &Tensor)
    -> Result<(Tensor, Tensor)>
{
    verlet_step(q, p, h,
        async |p: &Tensor| Ok(p.clone()),
        async |q: &Tensor| {
            energy_gradient_graph(q, ConstantOutputs::Reject, async |x: &Tensor| {
                ones_like(x).await?.sub(&x.cos().await?).await?
                    .mul(theta).await?.sum(.., false).await
            }).await
        },
    ).await
}
```

Here `T(p)=sum(p²)/2` and `V(q)=theta*sum(1-cos(q))`. Replace the energy
callback to introduce a different potential or a trainable model. The callback
must describe the stated separate energy: an arbitrary vector-valued force
does not automatically give a symplectic method. A general `H(q,p)` mixing the
two coordinates needs an appropriate implicit method or another valid splitting.

The step follows ordinary recording mode and preserves existing nonleaf state,
parameter and timestep histories. Mark the original inputs with `with_grad()`
when trajectory derivatives are needed. The energy adapter explicitly records
its forward and retained VJP even inside `no_grad`; `ConstantOutputs::Allow`
permits a constant energy to return zero force. With `Reject`, an unexpectedly
unrecorded energy is an error. Separate `T(p)` and `V(q)` differentiation
avoids jointly selecting dependent intermediate coordinates.

Signed timesteps support reversal. A step with a live zero-valued timestep
still executes the arithmetic, preserving its generally nonzero timestep
derivative. Numerical finiteness and a stable step size remain application
responsibilities; the core validates metadata without GPU-to-host readback.
Use a fixed, state-independent timestep for the demonstrated symplectic map.
Long diagnostics can use analytic forces inside `no_grad`; short recorded
rollouts demonstrate sensitivities without retaining a long trajectory graph.

### Shared example and checks

The [Hamiltonian workload](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/hamiltonian.rs)
runs through [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs):

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked --offline -p clumsy-tensor \
  --no-default-features --example scientific \
  -- hamiltonian-verify --dtype f64
CLUMSY_DEVICE=cpu cargo run --release --locked --offline -p clumsy-tensor \
  --no-default-features --example scientific \
  -- hamiltonian-verify --dtype decimal512
```

The other choices are `f32` and `decimal128`. This fixed verification mode
accepts only `--dtype` and optional `--output`; its JSON contains ordinary
configuration and numerical results, with no producer manifest.

[Focused tests](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/hamiltonian.rs) exercise the same
workload and separate API contracts:

| Check | Scope and acceptance |
| --- | --- |
| Exact quadratic history | All four dtypes; analytic and energy-derived callbacks agree exactly on state, gradients and a later derivative through original nonleaf histories. |
| Oscillator integration | F32/F64; independently derived one-step map, second-order refinement and forward/backward reversal. |
| Long oscillator energy | 1,000 steps at `h=0.1`; relative energy error at most `0.0025` plus a rounding allowance of `0.0003` for F32 or `1e-10` for F64. |
| Coupled canonical map | Two degrees of freedom with nontrivial kinetic and potential coupling; a 4×4 JVP Jacobian satisfies `JᵀΩJ≈Ω`, and state values match independent host stage arithmetic. |
| Pendulum sensitivities | Eight steps; gradients with respect to initial position, initial momentum and potential strength agree between analytic and energy-derived forces and with finite differences of the same discrete solver. |
| API contracts | Callback order/signatures, explicit constant energies, recording restoration and a live zero-valued timestep. |

For `H=(q²+p²)/2`, initial `(q,p)=(1,0)` and `|h|<2`, the Verlet map
preserves `[p²+(1-h²/4)q²]/2` in exact arithmetic. This gives the stated
`h²/4` physical-energy envelope. Energy error and trajectory/phase error are
reported separately; symplecticity does not imply exact physical-energy
conservation. Decimal checks use an exactly representable polynomial and
compare in the original dtype; they do not claim a full-precision
transcendental or long-trajectory qualification.

See [native scientific execution](../development/scientific-native-gpu.md#symplectic-hamiltonian-verification)
for the selected CUDA/HIP builds and executed coverage. The integration method
is independently implemented from the standard splitting described in Hairer's
[Symplectic integrators](https://www.unige.ch/~hairer/poly_geoint/week2.pdf).
His [Backward error analysis](https://www.unige.ch/~hairer/poly_geoint/week3.pdf)
explains the smoothness, bounded-trajectory and step-size conditions behind
long-time near-conservation.

### Learn a potential from trajectories

The [shared potential-fitting workload](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/hamiltonian_fit.rs)
learns the two coefficients of

\[
H(q,p)=\frac{p^2}{2}+V(q),\qquad
V(q)=\frac{a q^2}{2}+\frac{b q^4}{4}.
\]

It uses the same `verlet_step`, `energy_gradient_graph` and
[typed optimizer APIs](../training/optimizers.md) as application code. The learned
object is a parameterized scalar energy. SGD is the default; a residual callback
also supports the shared CPU Gauss–Newton adapter.

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked --offline -p clumsy-tensor \
  --no-default-features --example scientific \
  -- hamiltonian-fit --dtype f64
CLUMSY_DEVICE=cpu cargo run --release --locked --offline -p clumsy-tensor \
  --no-default-features --example scientific \
  -- hamiltonian-fit --dtype decimal512 --iterations 2
```

Entry point: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

Choices are `f32`, `f64`, `decimal128` and `decimal512`. The Duffing SGD default is 200
updates; `--iterations` allows a shorter demonstration. Optional `--output`
writes the ordinary numerical report. No experiment manifest or checkpoint
is required. The report always shows the recovery criteria, so a short run can
complete successfully without claiming full coefficient recovery. `--potential neural`
selects the neural model described below.

The fixture has four training initial states, three separate held-out states
and eight observation times spaced by `0.05`. Truth is `(a,b)=(1.2,0.4)`,
starting from `(0.4,0.1)`. Varied position amplitudes help distinguish the
linear and cubic force terms. Momentum SGD uses learning rate `1`, momentum
`0.8` and zero weight decay. These settings belong to this small fitting
problem, not to the reusable optimizer.

Frozen observations come from an independently written host F64 RK4 solver
using the analytic true force, with 16 substeps per observation. Its maximum
difference from eight substeps must be below `1e-9`; a separate test compares
the linear special case against its analytic solution. The observations are
uploaded once to the selected dtype. Decimal execution retains decimal
parameters, controls, optimizer state and differentiation, but the supplied
observations contain F64 information; it does not establish decimal-precision
physical truth.

The example separates the reusable pieces:

| Piece | Extension point |
| --- | --- |
| Scalar potential | `potential(parameters, q) -> scalar energy`; replace the Tensor expression and initial parameter blocks. Sum energies over independent systems so the force is not divided by batch size. |
| Rollout | `rollout` accepts the energy callback and differentiates it inside each Verlet force evaluation. The kinetic gradient is `p` for unit mass. |
| Initial state | An async `initial_state(parameters)` callback supplies q0/p0 from fixed Tensors or current parameter blocks, with retained histories. |
| Observation objective | An async `project(q,p)` callback selects observed Tensor blocks. `observation_residuals` compares them with frozen projected targets and `least_squares_loss` reduces them. |
| Fitting | `train` and `train_gauss_newton` accept the same energy callback and arbitrary parameter block shapes, using the public typed optimizer APIs. |
| Evidence | The RK4 generator, true coefficients, finite-difference checks and recovery budgets are specific to the Duffing fixture. Adapt these when changing the scientific problem. |

Each SGD update releases the forward/derivative graph before mutating the
parameters. Tensor clones and `detach` share storage; the training trace stores
host numbers rather than live parameter aliases. Final training and held-out
losses are evaluated again after the last update.

At the initial coefficients, both parameter derivatives are checked against
central differences at two perturbation sizes. The default fitting tests
require at least a 90% loss reduction on training and held-out trajectories
and maximum coefficient error at most `0.05`. Finiteness, selected owner and
dtype are checked during diagnostics. The held-out set is never part of the
training objective.

The report also evaluates the true coefficients with the original timestep
and with two half steps between the same observation times. The true-parameter
loss is a discretization reference, not a strict lower bound for the fitting
objective: slightly biased coefficients can compensate for the coarse
integrator. Halving the step must reduce that held-out loss to below 20% of
the original. These checks separate discrete-gradient correctness, optimizer
progress and continuous-trajectory approximation.

For F32/F64 native fitting, follow the
[native execution guide](../development/scientific-native-gpu.md#learned-potential-fitting)
with the existing Hamiltonian kernel selection. To substitute a
small network, use its Tensor expression as the scalar potential and include
the kernels and higher-order derivative rules required by those operations.
An additive energy constant is unidentifiable from trajectories alone; this
fixture fixes `V(0)=0`.

For background on learning scalar Hamiltonians, see
[Hamiltonian Neural Networks](https://papers.neurips.cc/paper_files/paper/2019/file/26cd8ecadce0d4efd6cc8a8725cbd1f8-Paper.pdf)
and [Symplectic Recurrent Neural Networks](https://arxiv.org/abs/1909.13334).
This small polynomial example is independently implemented and is not a
reproduction of either paper's network or experiment.

#### Gauss–Newton fitting on CPU

Either potential can use the same residual callback with the reusable
[Gauss–Newton adapter](../training/optimizers.md#residual-based-gaussnewton):

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked --offline -p clumsy-tensor \
  --no-default-features --example scientific \
  -- hamiltonian-fit --optimizer gauss-newton --dtype f64
CLUMSY_DEVICE=cpu cargo run --release --locked --offline -p clumsy-tensor \
  --no-default-features --example scientific \
  -- hamiltonian-fit --potential neural --optimizer gauss-newton --dtype f64
```

Source: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

The default budget is 20 outer steps for either potential. `--iterations` changes
that budget; stationarity or a failed line search stops earlier. `updates` counts
only accepted steps, while `requested_updates` records the budget. The
`optimization` report separates attempted steps, residual evaluations, CG
products and termination; per-step details are in `trace` when `--output` is used.
Initial derivative checks, held-out evaluation and refinement diagnostics are
additional work outside those optimizer counters.

With full-state observations, both optimizers use `0.5 * sum(r²)`, with each
position/momentum error divided by `sqrt(N*B)`. The normalization is constructed
once in the selected scalar domain.
It preserves the original mean over times, systems, position and momentum,
including the different training and held-out batch sizes. The loss and its
gradient are independently checked against the previous explicit MSE formula.

This example uses typed solver defaults: damping `0.001`, gradient tolerance
`1e-6`, CG relative tolerance `1e-4`, at most 16 CG products per step, and Armijo
backtracking. Decimal controls are constructed from integer ratios. The existing
`--cg-*` and `--newton-*` CLI tuning flags remain specific to the F64 Neural ODE
task; applications configure `NewtonCgConfig<T>` directly for other values.

SGD remains the default on CPU/CUDA/HIP. This Gauss–Newton driver currently
requires CPU and rejects a selected GPU instead of transferring the problem.
The scalar energy, residual definition, parameter blocks and fit acceptance
criteria are shared by both optimizers. Gauss–Newton replaces parameter values
functionally with the returned detached blocks; the original SGD loop retains
its existing in-place update discipline.

CPU F32/F64 fitting supports both potentials. Full decimal Gauss–Newton
convergence remains unqualified; use an explicit `--iterations` budget for
decimal experiments.

#### Neural potential

The same fitting task in [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs) can select a small neural energy:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked --offline -p clumsy-tensor \
  --no-default-features --example scientific \
  -- hamiltonian-fit --potential neural --dtype f64
```

The model has four sine hidden units and three trainable vector blocks
(frequencies `w`, biases `b`, and output weights `v`), twelve values in total:

\[
z=q^2/4,\qquad
V_\theta(q)=\sum_{j=1}^4v_j[\sin(w_jz+b_j)-\sin(b_j)].
\]

The even input feature expresses the known reflection symmetry of this
fixture, and the subtraction fixes `V(0)=0`. For an asymmetric problem,
replace the feature map as well as the energy callback. Sin/Cos give smooth
retained derivatives using the existing native Hamiltonian kernel selection;
the network is expressed with broadcasting and reductions.

All three parameter blocks are learned through the same residual callback,
objective and Verlet rollout as the polynomial fit. The SGD default is 2,000
updates at learning rate `0.1`, momentum `0.8` and zero weight decay.
`--potential duffing` retains the original 200-update coefficient example.
`--iterations` overrides either SGD default; Gauss–Newton uses the 20-step budget above.

Neural weights have permutation and periodic symmetries, so the checks use
predictions rather than comparison with unique true weights:

- Each block's nonuniform directional derivative is checked against central
  differences at two perturbation sizes; all blocks must have a nonzero tested
  sensitivity.
- Training and held-out MSE must each fall to at most 10% of their initial
  values, and final held-out MSE must be at most `1e-3`.
- Frequency, bias and output-weight blocks must each change.
- Frozen learned trajectories at `h`, `h/2` and `h/4` use the same observation
  times. The ratio of successive trajectory differences must lie in `[3,5]`,
  consistent with second-order convergence in this resolved fixture.

The report includes the learned effective stiffness `(dV/dq)/q` at several
amplitudes, both position and momentum errors, and all three refinement
losses. The learned model's error against observations need not decrease
monotonically when only the timestep changes: the fitted potential can absorb
some coarse-step integration error. Numerical self-convergence and prediction
error are separate diagnostics.

The fixed held-out initial states are validation cases used while developing
this example; they are excluded from the training objective. They are not a
statistical guarantee about arbitrary unseen trajectories. The largest held-out
amplitude extends slightly beyond the training amplitudes, making the force
shape diagnostic useful. This short local fit does not establish long-horizon
or out-of-domain accuracy.

[Native fitting instructions](../development/scientific-native-gpu.md#neural-fitting-on-the-same-images)
describe the required kernel images and current dtype and backend limits.

The same dtype dispatch supports decimal arithmetic. The reference observations
still contain F64 information, and `--iterations 2` is useful for a bounded
decimal update check. The focused tests also compare the neural force with
its analytic expression and verify that zero force at the origin retains its
nonzero curvature.

#### Position-only observations

The existing task in [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs) can fit from future position observations while evolving
momentum internally:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked --offline -j 2 -p clumsy-tensor \
  --no-default-features --example scientific -- \
  hamiltonian-fit --observe position --optimizer gauss-newton --dtype f64
CLUMSY_DEVICE=cpu cargo run --release --locked --offline -j 2 -p clumsy-tensor \
  --no-default-features --example scientific -- \
  hamiltonian-fit --potential neural --observe position \
  --optimizer gauss-newton --dtype f64
```

`--observe full-state` is the default and preserves the position-and-momentum
fitting problem above. By default, **initial position and initial momentum are
known and fixed**; position mode withholds only future momentum targets. Add
`--learn-initial-momentum` for the joint fit described below.

The observation extension point is an async callback:

```text
project(q, p) -> Result<Vec<Tensor>>
```

The built-in callbacks return `[q,p]` or `[q]`. A custom sensor can return ordinary
Tensor expressions, including multiple blocks with different shapes. For example,
the focused test uses `[q + 0.5*p, sum(q)]` and checks its loss and derivatives
against independent arithmetic. Adding this observable does not change the
potential, Verlet step, SGD loop or Gauss–Newton solver.

The fixture projects its frozen reference states once. Training receives those
projected targets and a normalization scalar, together with a separate initial-state
callback. Full reference trajectories are passed separately to evaluation. No zero-weight
momentum residual is evaluated in position mode: future momentum targets can
be absent or contain NaNs without affecting its fitting objective. Internal
momentum still drives later positions and retains its derivative history.
Full-state validation still requires complete, finite reference trajectories.

For `M` selected scalar observations across all times and blocks, the residual
scale is `sqrt(2/M)`. Thus `0.5*sum(r²)` equals ordinary MSE over observed entries:

- Full state: `M=2*N*B`, giving the existing `1/sqrt(N*B)` scale.
- Position only: `M=N*B`, giving `sqrt(2/(N*B))`.

The scale is constructed once in the selected scalar domain. Prediction and
target block counts and shapes must agree; broadcasting cannot silently change
the observation meaning. Projection values and metadata must remain fixed for
the same input state during an optimizer step.

Each training/held-out metrics record now makes the distinction explicit:

| Field | Meaning |
| --- | --- |
| `loss` | MSE of the selected observations; this is the optimized objective. |
| `full_state_mse` | Position-and-momentum MSE against the separate reference trajectory. |
| `position_rmse` / `momentum_rmse` | Errors in each state component; future momentum is validation-only in position mode. |
| `loss_ratio` / `full_state_loss_ratio` | Final/initial ratios for observed loss and full-state validation, respectively. |

The existing recovery budgets remain full-state checks. Acceptance requires both
observed loss ratios and both full-state loss ratios to be at most `0.1`. The
polynomial coefficient tolerance stays `0.05`. The neural held-out **full-state**
MSE limit stays `1e-3`, together with changes in all parameter blocks and the
`[3,5]` refinement ratio. The report exposes `observed_fit_passed` and
`full_state_recovery_passed` separately; `passed` requires both.
The refinement ratio still compares complete q/p trajectories, while
`observation_mse` follows the selected observation mode.

The default Gauss–Newton budget and typed configuration remain unchanged at
20 outer steps. Position data constrain force less directly over this short
window, so convergence status and withheld momentum error remain useful
diagnostics. Validation momentum never enters the objective, line search or
gradient stopping decision. The same projection also supports typed SGD and
the existing selected native kernel set.

Complete position-only fitting uses CPU Gauss–Newton. The
[native position examples](../development/scientific-native-gpu.md#position-only-observations-on-native-devices)
use bounded SGD updates. Full decimal position-only convergence remains
unqualified.

#### Learning initial momentum with the potential

Add `--learn-initial-momentum` to treat the four training trajectories' initial
momenta as one more Tensor parameter block. The block starts at zero,
independently of the reference momentum. Training initial positions remain known.

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked --offline -j 2 -p clumsy-tensor \
  --no-default-features --example scientific -- \
  hamiltonian-fit --observe position --learn-initial-momentum \
  --optimizer gauss-newton --dtype f64 --iterations 200
```

Source: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

For the neural energy, add `--potential neural` and set `--iterations 500`.
The `--learn-initial-momentum` flag also works with full-state observations and
SGD. It is false by default and is rejected outside `hamiltonian-fit`.
Gauss–Newton defaults to 20 steps, so specify the joint-fitting budget explicitly.

The reusable extension point is another async application callback:

```text
initial_state(parameters) -> Result<(q0, p0)>
```

It is evaluated from the current parameter argument on every rollout.
Custom initial states can use ordinary Tensor expressions, including transformed
parameters and retained histories. This matters for Gauss–Newton: the callback
must use the local parameter leaves supplied by the solver, rather than capturing
an original learned-momentum Tensor.

Projected training data now contain only targets and normalization. The initial
state comes from its separate callback. The built-in learned-momentum callback
captures known q0 and a parameter-block index, with no reference p0 fallback.
The energy callback receives only the potential prefix. Thus the existing solver
updates all blocks together without acquiring a special initial-state branch.

| Model | Potential blocks | Additional training block | Total optimized values |
| --- | --- | --- | ---: |
| Duffing | Two scalar coefficients | Initial momentum `[4]` | 6 |
| Neural | Three blocks `[4]` | Initial momentum `[4]` | 16 |

The neural energy still has 12 parameters. The report identifies all optimization
blocks through `configuration.parameter_roles` and `parameter_shapes`; flattened
`parameters` and trace rows include the momentum block. `potential_parameters`
contains only the energy parameters, and `initial_momentum` reports the zero
guess, learned values, validation reference, RMSE and maximum error.

There are two distinct validation questions:

- **Training initial-state recovery:** true initial momentum and future momentum
  are withheld from position-only optimization and assessed afterward.
- **Potential generalization:** held-out trajectories use their own known q0/p0.
  Their predictions ignore the fitted training-momentum block. This does not
  infer unknown initial momentum for an unseen trajectory.

The true-parameter diagnostic uses both true potential coefficients and true
initial momentum through a separate validation callback. The neural potential
block-change and force-shape checks exclude the extra momentum block.

Existing observed/full-state recovery criteria remain unchanged. Learned mode
adds a fixture-specific maximum initial-momentum error budget of `0.02`.
`initial_momentum_recovery_passed` is reported separately, and overall `passed`
requires this check as well as the existing potential and trajectory criteria.
Separately stored true initial momentum never controls the optimizer's line
search or stopping rule. In position-only mode, future reference momentum is
also excluded; full-state observations legitimately include future momentum.

The short observation window makes this joint fit more weakly constrained.
To leading order, initial momentum changes position in proportion to `t`,
while potential coefficients change it in proportion to `t²`. With the eight
existing observation times, allowing free initial momentum leaves about 6.14%
of the corresponding force information after removing the component proportional
to `t`. The joint fit therefore uses a larger explicit iteration budget than
fitting the potential with known initial momentum.

Assess neural potentials through force and held-out trajectory errors; hidden-unit
permutations make their parameter values nonunique. Meeting a fixture recovery
budget does not make the learned force exact.

In the [position-only joint recovery tests](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/hamiltonian.rs),
CPU F32 and F64 pass the full-state and initial-momentum checks with Gauss–Newton
budgets of 200 steps for Duffing and 500 for the neural potential. The CPU
DECIMAL128 and DECIMAL512 tests check one Duffing Gauss–Newton update. The
[native F32/F64 tests](../development/scientific-native-gpu.md#learning-initial-momentum-on-native-devices)
check two SGD updates for each potential. Neither bounded check establishes
joint convergence.

## Functional gradients and Hessian products

The single-direction functions below return a `Vec<Tensor>` in the selected
input order. This functional surface accepts unique tracked values not computed
from one another, leaf or not, with dense F32, F64, DECIMAL128 or DECIMAL512
storage and matching primal/cotangent dtypes. Strided logical leaves are supported. Detached results are contiguous; graph results retain
the matching logical shape and may preserve a seed or view layout. Distinct leaves
sharing storage remain distinct coordinates. Duplicate identities and selections
computed from one another reject explicitly.

| Function | Result |
| --- | --- |
| `grad(loss, inputs)` | Detached gradients of a tracked rank-zero loss. |
| `grad_graph(loss, inputs)` | Gradients retaining history for another derivative. |
| `vjp(outputs_and_seeds, inputs, constants)` | Detached sum of all seeded output VJPs. |
| `vjp_graph(outputs_and_seeds, inputs, constants)` | The same joint VJP retaining primal and seed dependencies. |
| `hvp(loss, inputs, directions)` | Detached joint Hessian-vector product. |
| `hvp_graph(loss, inputs, directions)` | The same product retaining history, including direction dependencies. |

Each request uses a private gradient store and the existing multi-root reverse
walk. Requested leaves disconnected from the outputs return shaped zeros. The
request does not mutate a caller's persistent gradient store. Output seeds and
directions must match the corresponding cotangent shape, dtype and concrete owner.
Tracked seeds/directions must also have matching primal and cotangent dtypes; this
restriction applies to both detached and graph-producing functional requests.

`hvp` and `hvp_graph` first record the loss gradient, then seed the whole gradient tuple with the
directions in one VJP. This includes off-diagonal blocks between parameters. The
calculation is `H^T v`, equal to `H v` for a smooth scalar loss with a symmetric
Hessian. Even detached `hvp` requires graph-capable rules for its first pass.

A supplied direction is a cotangent during the current VJP. Its history is retained
in a graph result for later differentiation. For example, with
`loss = x^3 / 3` and `direction = x`, HVP returns `2*x^2`; differentiating that
returned composition later gives `4*x`. Constructing a dot product and then
differentiating it would add the direction's chain-rule term during the first
request and answer a different question.

```rust
use clumsy_tensor::{Result, Tensor};
use clumsy_tensor::autograd::{grad_graph, hvp_graph, vjp, ConstantOutputs};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[2.0f64], &[])?.with_grad()?;
    let loss = x.sqr().await?.sqr().await?;
    let direction = Tensor::from_slice(&[3.0f64], &[])?;
    let gradient = grad_graph(&loss, &[&x]).await?;
    assert_eq!(gradient[0].as_slice::<f64>()?, [32.0]);
    let product = hvp_graph(&loss, &[&x], &[&direction]).await?;
    assert_eq!(product[0].as_slice::<f64>()?, [144.0]);
    let one = Tensor::from_slice(&[1.0f64], &[])?;
    let third = vjp(&[(&product[0], &one)], &[&x], ConstantOutputs::Reject).await?;
    assert_eq!(third[0].as_slice::<f64>()?, [144.0]);
    Ok(())
}
```

Repeated graph-producing VJPs have no fixed derivative-order cap; each step must
remain inside the supported operation set. A derivative can become an untracked
constant, such as the fourth derivative of a quartic. Pass
`ConstantOutputs::Allow` explicitly to `vjp` or `vjp_graph` when such outputs
should contribute structural zero on the next step. This is a caller assertion
about an untracked value; it cannot distinguish a true constant from an
accidentally detached computation. Use `Reject` unless the untracked outputs
are deliberately treated as constants. `grad` and `hvp` always reject an unrecorded initial
loss. Unsupported tracked rules always error, including with `Allow`.

### Multiple reverse seeds

Four helpers group multiple cotangent or direction tuples into one reverse request:

| Function | Result order and history |
| --- | --- |
| `vjp_many(outputs, inputs, cotangents, constants)` | Detached joint VJPs, seed-major then selected-input order. |
| `vjp_many_graph(outputs, inputs, cotangents, constants)` | The same products retaining primal and actual seed history. |
| `hvp_many(loss, inputs, directions)` | Detached reverse-over-reverse products `H^T v`, direction-major then selected-input order. |
| `hvp_many_graph(loss, inputs, directions)` | The same products retaining history for later derivatives. |

The nested slices have type `&[&[&Tensor]]`. Each VJP row supplies one seed per
output, and each Hessian row supplies one direction per selected input. Results
have type `Vec<Vec<Tensor>>`; no extra tensor axis is introduced. All seeded
outputs are differentiated jointly within a row. Repeated output positions are
legal and their separate seeds accumulate before the shared producer runs.

All rows are validated before any replay or derivative callback, including
shape, matching supported primal/cotangent domains, actual tracked-seed cotangent
dtype and exact concrete owner. Seeds for allowed constant outputs must also match. Empty
collections reject; empty tensor domains are valid. The selected inputs are
unique tracked values not computed from one another, including distinct leaves
sharing storage. A selected input is an independent variable: its cotangent is
collected there and its producer is not traversed, while unselected leaves
remain reachable.

```rust
# clumsy_runtime::block_on(async {
use clumsy_tensor::{Tensor, Result};
use clumsy_tensor::autograd::{vjp_many, ConstantOutputs};
let a = Tensor::from_slice(&[2.0f64], &[])?.with_grad()?;
let b = Tensor::from_slice(&[3.0f64], &[])?.with_grad()?;
let f = a.sqr().await?.add(&b).await?;
let g = a.mul(&b).await?;
let one = Tensor::from_slice(&[1.0f64], &[])?;
let zero = Tensor::from_slice(&[0.0f64], &[])?;
let seeds: &[&[&Tensor]] = &[&[&one, &zero], &[&zero, &one]];
let rows = vjp_many(&[&f, &g], &[&a, &b], seeds, ConstantOutputs::Reject).await?;
assert_eq!(rows[0][0].as_slice::<f64>()?, [4.0]);
assert_eq!(rows[0][1].as_slice::<f64>()?, [1.0]);
assert_eq!(rows[1][0].as_slice::<f64>()?, [3.0]);
assert_eq!(rows[1][1].as_slice::<f64>()?, [2.0]);
# Ok::<(), clumsy_tensor::Error>(())
# }).unwrap();
```

Hessian batches validate every direction before computing one joint
`grad_graph(loss, inputs)`. They then seed that entire gradient tuple once per
row with `ConstantOutputs::Allow`, preserving off-diagonal blocks and
constant/disconnected coordinates. The original loss must be tracked and scalar.
This is the same reverse `H^T v` strategy as `hvp`, and requires no JVP capability.
The [forward Hessian helpers](#multiple-directions) compute `H v`; the two agree
for a smooth symmetric Hessian. A custom declared gradient can distinguish
their orientations without implying that a smooth scalar Hessian is asymmetric.

Seeds are fixed during the current sweep. Graph forms explicitly enable recording
inside `no_grad` and preserve actual seed history for later differentiation,
including numerical zeros and input-dependent seeds. For `y=x^3`, `x=2` and
seed `x^2`, the current VJP is `48` and its later derivative is `96`. With seed
`x^2-4`, the current value is zero and its later derivative is `48`.

Each row gets a fresh gradient store and fresh consumed checkpoint state, so
later rows and requests do not overwrite earlier returned values. A later-row
runtime error returns no result prefix, but earlier callback side effects are
not rolled back. Recording state is restored on errors and unwinding; an
independent request can retry. These are sequential reverse sweeps, with no
fusion or shared-traversal speed claim. The Hessian batch shares its first
gradient, but later sweeps can revisit original checkpoints retained by that
gradient. Graph rows retain their own derivative values.

The shared `vjp_many` fixture covers CPU F32/F64: independent Jacobian/Hessian
oracles, forward/reverse orientation and adjoint pairing, tracked/zero seed
histories, aliases/strides/empty domains, prevalidation and exact
custom/checkpoint counts. Batch error/panic injection is CPU-only. General
mixed/narrow transforms and new backend qualification remain separate. See
[Taylor coefficients](taylor.md) for polynomial-path extraction.

The unary graph rules for same-domain F32/F64 are `Identity`, `Neg`, `Abs`, `Relu`, `Sign`,
`Ceil`, `Floor`, `Round`, `Sqr`, `Cube`,
`UAdd`, `USub`, `UMul`, `UDiv`, `Affine`, `Clamp`, `Exp`, `Log`, `Sqrt`, `Rsqrt`, `Recip`, `Sin`,
`Cos`, configured `Sigmoid`, `Silu`, `Tanh`, `Gelu`, `NormCdf`, `Erf`, `Elu`, `DerivativeExp`,
`UPowf` and `UPowi`, with `Log1p` for F32 only and `Gamma`, `LogGammaCoefficient` and
`Polygamma`, which run on the CPU. Their
operation-owned recipes are shared by the scalar first-order kernels and Tensor
graph evaluator, preserving parameter values and arithmetic grouping. Existing
binary arithmetic, matmul, semantic shape rules and sums supply the other
operations in the polynomial model tests. Other F32/F64 unary operations and mixed/narrow
cotangents have no graph-producing rule. [Polynomial jets](taylor.md) compose the
supported JVP rules along polynomial input paths; automatic Taylor requires its
own whole-series rule for each active producer.

Scalar `apply(Clamp::new(min, max)?)` freezes its interval decisions in retained derivatives:
the selected slope is one inside and at the endpoints, zero outside or at NaN.
The incoming cotangent or JVP direction retains its history, including a live
zero seed. Automatic Taylor propagation for clamp is unsupported. See
[scalar clamp bounds](../kernels/unary-backward.md#scalar-clamp-bounds) for dtype,
validation and native-backward limits.

## Dense Jacobian blocks

The four Jacobian helpers assemble explicit coordinate derivatives over the
recorded graph. They share one signature, `(outputs, inputs, constants)`, and
return `Vec<Vec<Tensor>>` in output-major then selected-input-major order.

| Function | Ordinary sweep | Result history |
| --- | --- | --- |
| `jacfwd` | JVP for each input coordinate | Detached |
| `jacfwd_graph` | Graph JVP for each input coordinate | Retained |
| `jacrev` | VJP for each output coordinate | Detached |
| `jacrev_graph` | Graph VJP for each output coordinate | Retained |

Block `result[o][i]` has shape `output[o].shape ++ input[i].shape`.
Its entries are `d(output logical coordinates) / d(input logical coordinates)`
in both strategies. Scalars contribute no axes: a scalar-to-scalar block is
rank zero. Coordinates follow logical row-major order, including offset and
strided leaves and permuted outputs. Repeated output positions produce duplicated
blocks. Distinct selected identities sharing storage remain independent;
duplicate selected identities and selections computed from one another reject.

All selected inputs and outputs, including allowed constants and empty tensors,
must share **one dtype from F32, F64, DECIMAL128 or DECIMAL512 and one exact
concrete owner**, with matching primal/cotangent dtypes. This cross-tensor restriction is stronger than the
product APIs' per-seed matching. Both lists must be nonempty. Every tensor,
constant policy, combined block rank, coordinate count and byte extent is
validated before basis allocation or derivative callbacks. Runtime rank is
supported; there is no additional fixed Jacobian rank limit.

```rust
# clumsy_runtime::block_on(async {
use clumsy_tensor::{Tensor, Result};
use clumsy_tensor::autograd::{jacfwd_graph, jacrev, ConstantOutputs};
let a = Tensor::from_slice(&[2.0f64], &[])?.with_grad()?;
let b = Tensor::from_slice(&[3.0f64], &[])?.with_grad()?;
let f = a.sqr().await?.add(&b).await?;
let g = a.mul(&b).await?;
let blocks = jacfwd_graph(&[&f, &g], &[&a, &b], ConstantOutputs::Reject).await?;
assert_eq!(blocks[0][0].as_slice::<f64>()?, [4.0]);
assert_eq!(blocks[0][1].as_slice::<f64>()?, [1.0]);
assert_eq!(blocks[1][0].as_slice::<f64>()?, [3.0]);
assert_eq!(blocks[1][1].as_slice::<f64>()?, [2.0]);
let next = jacrev(&[&blocks[0][0]], &[&a], ConstantOutputs::Allow).await?;
assert_eq!(next[0][0].as_slice::<f64>()?, [2.0]);
# Ok::<(), clumsy_tensor::Error>(())
# }).unwrap();
```

Basis tensors are detached immutable constants. Each sweep supplies a complete
direction or cotangent tuple, with numerical zeros outside the active coordinate.
Those zeros remain active arithmetic: they are not scanned or pruned into
structural absence. Ordinary nonfinite derivative expressions can therefore
evaluate `0 * Inf` or `0 * NaN`; finite smooth Jacobian equivalence does not
promise identical nonfinite results between strategies. A constant-output row in
a mixed reverse request still gives tracked outputs numerical-zero seeds and
can retain syntactic primal history. Entirely constant requests have no tracked
roots. Constant and empty blocks need not themselves require gradients.

Graph forms enable recording for both the product sweeps and their
concatenation, permutation and reshape assembly, even inside `no_grad`.
They preserve later derivatives of individual entries and weighted contractions.
A Hessian can be assembled compositionally by passing the output tuple of
`grad_graph(loss, inputs)` to either Jacobian strategy with
`ConstantOutputs::Allow`. No JVP capability is required by the reverse
strategy; terminal reverse also preserves its ordinary lazy structural-zero
checkpoint behavior. Unsupported tracked rules are never replaced by constants.

Let `N` be total selected-input coordinates and `M` total output coordinates.
Forward uses `max(1,N)` ordinary sweeps; reverse uses `max(1,M)`.
When the chosen directional total is zero, one all-zero sweep is executed and
discarded before returning correctly shaped empty blocks. This witness preserves
capability checks, checkpoint replay and ordinary callback errors. The opposite
coordinate total being zero does not skip the required sweeps.

Dense blocks contain `M*N` scalars. One fresh basis row is constructed at a
time, without a full identity allocation. Graph results can retain earlier basis,
derivative and replay-created tensors, so this is not a bound on retained graph
memory. Each sweep owns fresh derivative/checkpoint state. There is no shared
traversal, fusion or speedup claim. A failure returns no partial Jacobian; earlier
callback effects are not undone, and recording is restored on errors/unwinding.

The shared `jacobian` fixture covers CPU F32/F64, including rectangular
orientation, matrix/scalar and runtime-rank layouts, graph assembly inside
`no_grad`, Hessians and later derivatives, aliases, repeated outputs, constants,
empty-domain witnesses, exact replay counts, capability separation and
metadata/size rejection. Error/panic recovery is CPU-only. Existing kernel
images are reused; this group adds no backend qualification for CUDA/HIP or
mixed/narrow transforms.

## Direct Jacobian-vector products

`autograd::jvp(outputs, inputs, directions, constants)` returns one `Jv` per
output, in output order. `jvp_graph` keeps the result's history for later forward
or reverse differentiation. Both walk the recorded primal DAG in forward order,
evaluating each shared producer once after its inputs. They do not use two reverse
passes. Explicit checkpoint producers reconstruct their declared regions through
the replay contract below; an arbitrary unrecorded forward cannot be recovered.

Inputs must be unique tracked values not computed from one another, with dense
F32, F64, DECIMAL128 or DECIMAL512 storage and matching primal/cotangent
dtypes. Supply one direction with exactly the input's logical shape, dtype and
concrete owner. Strided directions and leaf aliases are
allowed. Distinct leaf identities sharing storage remain distinct coordinates.
An output can itself be a selected input, and repeated output positions repeat its
result. Detached JVPs may share a direction's storage or view layout; the request
does not mutate the primals, directions or a persistent gradient store.

Unselected leaves have structural-zero tangents. The engine does not evaluate
numerical rules whose inputs are all structural zero. A supplied numerical zero
still runs the rule and keeps its real history in graph mode. Untracked outputs
require `ConstantOutputs::Allow`, which asserts that they are to be treated as
constants. Every reachable tracked operation must support the requested JVP mode,
including otherwise inactive branches; missing rules produce `JvpNotSupported`.

The initial core covers add/subtract/multiply/divide, matmul, reshape,
permutation, broadcast, copy, sum-to/all, admitted CPU/CUDA/HIP transfers,
same-domain FMA, fixed-mask selection, and the shared unary recipe set described
above. Unary Jacobians are diagonal, so forward and reverse products use the
same compute-owned numerical recipe, stored parameters and actual forward
output. Fixed linear maps also cover `narrow`, `cat`, `gather_rows`, all five
checked indexing operations, and sorted values through their saved permutation.
Their recorded indexing adjoints support direct tangents too, so these maps
close under forward-over-reverse and further derivatives. Missing input tangents
produce independent zero segments; overwrite scatter keeps last-writer selection
and additive updates keep source-axis order. Softmax, LayerNorm, RMSNorm,
fixed-replay dropout, and class-index cross-entropy (all reductions) also support
direct JVP, including their recorded derivative producers. These families retain
actual direction/seed history for repeated JVP/VJP and forward-over-reverse
products. Other opaque producers still need their own tangent rules; existing
VJP coverage does not imply JVP coverage. Real casts among F32, F64, DECIMAL128
and DECIMAL512 with matching input cotangents, and binary/reduction min/max,
also support both JVP modes and graph VJP. Casts convert the actual direction or seed using the existing real-cast
convention; floating-point rounding is not differentiated. Extrema keep fixed
equality masks from their recorded output and split ties equally, including
frozen operands. Reduction JVPs sum the selected directions before dividing
by the number of winners. CPU Decimal min/max reject empty buckets.
Zero-winner and empty IEEE buckets remain zero maps through later forward and reverse
derivatives; a numerical zero direction still retains its history. These are
chosen nonsmooth conventions, so finite differences at ties need not agree.
Narrow/mixed cast signatures retain their first-order policy and do not gain
graph transforms. Image columns (`im2col`/`col2im` in both ranks), average
pooling, nearest resizing, both bilinear alignment modes and antialiased
bicubic resizing also support matching F32/F64 graph VJP and both JVP modes. Their fixed linear maps and
recorded seed-only adjoints close under further derivatives, preserving actual
tangent/seed history even for numerical zeros or empty domains. Maximum pooling
fixes the primal winner and supports both selected-map and adjoint derivatives,
preserving actual seed/direction history. Ordinary and transposed 1D/2D
convolutions support both operand tangents and closed bilinear input/weight
adjoints; original geometry and actual opposite-operand/seed histories preserve
mixed Hessian terms. These families use matching F32/F64 cotangents.
Ordinary CPU Conv1D also accepts matching DECIMAL128 or DECIMAL512 cotangents.
Deterministic same-owner checkpoint regions also support graph VJP and both
JVP modes when tracked ports and differentiable outputs have matching dense
primal and cotangent domains. Distinct per-port identities preserve nonleaf/repeated inputs, and
request-local replay preparation preserves strict preflight even on inactive
branches. See [checkpointing](checkpointing.md#graph-derivatives-and-direct-jvp)
for replay counts, actual seed/direction histories and the graph-mode memory
tradeoff. CPU F32/F64 paths are qualified by the direct JVP composition
fixtures.

Directions are fixed seeds during this sweep, even if computed from an input.
For `y=x^3` with direction `x^2`, `jvp_graph` gives `3*x^4`. Differentiating that
returned composition later gives `12*x^3`, including the direction's history.
This also permits forward-over-reverse Hessian products:

```rust
# clumsy_runtime::block_on(async {
use clumsy_tensor::{Tensor, Result};
use clumsy_tensor::autograd::{grad_graph, jvp, ConstantOutputs};
let x = Tensor::from_slice(&[2.0f64], &[])?.with_grad()?;
let loss = x.sqr().await?.sqr().await?;
let gradient = grad_graph(&loss, &[&x]).await?;
let direction = Tensor::from_slice(&[3.0f64], &[])?;
let product = jvp(&[&gradient[0]], &[&x], &[&direction], ConstantOutputs::Allow).await?;
assert_eq!(product[0].as_slice::<f64>()?, [144.0]);
# Ok::<(), clumsy_tensor::Error>(())
# }).unwrap();
```

The existing `hvp` helper remains reverse-over-reverse and computes `H^T v`;
this explicit composition computes `H v`. They agree for a smooth scalar loss.

### Multiple directions

Four helpers group several ordinary direction tuples into one request:

| Function | Result order and history |
| --- | --- |
| `jvp_many(outputs, inputs, directions, constants)` | Detached results, direction-major then output-major. |
| `jvp_many_graph(outputs, inputs, directions, constants)` | The same layout with primal and actual direction history. |
| `hvp_forward_many(loss, inputs, directions)` | Detached forward-over-reverse `H v`, direction-major then selected-input order. |
| `hvp_forward_many_graph(loss, inputs, directions)` | The same products retaining history for later derivatives. |

The direction collection has type `&[&[&Tensor]]`; every inner slice supplies one
ordinary tensor per selected input. The return type is `Vec<Vec<Tensor>>`.
Shapes, matching supported dense primal/cotangent domains, unique independent
tracked inputs and exact concrete owners follow the single-direction contract.
No leading tangent axis is added.
An empty direction collection rejects; tensors with empty logical domains remain
valid. All tuples, including the last, are validated before checkpoint replay or
derivative callbacks. The Hessian helpers perform that validation before their
first gradient pass as well.

```rust
# clumsy_runtime::block_on(async {
use clumsy_tensor::{Tensor, Result};
use clumsy_tensor::autograd::{jvp_many, hvp_forward_many_graph, ConstantOutputs};
let x = Tensor::from_slice(&[2.0f64], &[])?.with_grad()?;
let loss = x.sqr().await?.sqr().await?;
let one = Tensor::from_slice(&[1.0f64], &[])?;
let direction = Tensor::from_slice(&[3.0f64], &[])?.with_grad()?;
let directions: &[&[&Tensor]] = &[&[&one], &[&direction]];
let tangents = jvp_many(&[&loss], &[&x], directions, ConstantOutputs::Reject).await?;
assert_eq!(tangents[0][0].as_slice::<f64>()?, [32.0]);
assert_eq!(tangents[1][0].as_slice::<f64>()?, [96.0]);
let products = hvp_forward_many_graph(&loss, &[&x], directions).await?;
assert_eq!(products[0][0].as_slice::<f64>()?, [48.0]);
assert_eq!(products[1][0].as_slice::<f64>()?, [144.0]);
# Ok::<(), clumsy_tensor::Error>(())
# }).unwrap();
```

The forward Hessian helpers record one joint `grad_graph(loss, inputs)` tuple,
then differentiate that entire tuple once per direction. This includes mixed
parameter blocks and allows constant or disconnected gradient coordinates.
The original loss must still be tracked and scalar. Its recorded gradient must
support the requested JVP mode; this does not require every primal producer to
remain in the derivative graph. Existing `hvp`/`hvp_graph` keep their `H^T v`
semantics. Directions are fixed during each current sweep and remain live graph
values for later differentiation, including when numerically zero. Graph helpers
explicitly enable recording inside `no_grad` without recovering missing history.

Each direction uses a fresh sequential plan because prepared producer state is
consumed. Checkpoints are prepared again for each sweep; the first gradient for
a Hessian request may also retain original checkpoint outputs that later sweeps
revisit. Returned graph rows retain their separate graphs and replay-created
values. This API does not promise fewer traversals, replays or kernel launches.
A later runtime error returns no partial result, but earlier callbacks may have
run; their side effects are not rolled back. Recording state is restored on errors
and panics, and subsequent independent requests may retry.

CPU F32/F64 are covered by `jvp_many`, including independent polynomial/Hessian
oracles, bad-last-tuple prevalidation, direction histories and exact
shared/nested checkpoint counts. Further orders compose inside the supported
rule set. [Polynomial jets](taylor.md) use fresh sequential JVPs; automatic
Taylor instead propagates whole coefficient series in one graph walk. Neither
API promises kernel fusion. JVP adds no tangent storage or extra saved values to
ordinary backward or inference.

## Shared numerical derivative rules

Scalar backward and graph differentiation share operation-owned recipes.
The [coverage table](backward-coverage.md#elementwise-values-and-reductions)
summarizes the visible rules, including the distinct piecewise conventions:
Abs multiplies a frozen sign by the seed, ReLU selects zero or the actual seed,
and sign/rounding return constant zero. Their treatment of nonfinite seeds and
later seed derivatives therefore differs.

Follow the owner for the precise arithmetic and its rationale:

| Contract | Owning source |
| --- | --- |
| Elementary and piecewise recipes; scalar/graph vocabulary | [`AsyncUnaryVjpRecipe` and `recipes!`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/backward/recipe.rs) |
| Stable activation tails and guarded inactive branches | [activation recipes](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/backward/recipe/activation.rs) |
| [Decimal activations and statistics](../development/bigdecimal-scientific.md#activations-and-statistics) | [Decimal activation recipes](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/backward/recipe/decimal_activation.rs) |
| Erf, ELU and power domain/parity choices | [smooth recipes](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/backward/recipe/smooth.rs) |
| Exponential and other derivative leaves | [recipe leaves](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/backward/recipe/leaves.rs) |
| Recorded Tensor interpretation | [unary graph adapter](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/autograd/unary/graph.rs) |
| Softmax and normalization expressions | [shared row rules](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/backward/row.rs) and [Tensor row graphs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/reduce/graph.rs) |

Graph mode retains the primal and seed dependencies supported by each rule.
A selected branch is a declared derivative convention, not a smoothness
guarantee at a discontinuity. Finite higher-order guarantees require the
operation's supported domain.

`where_cond` selects values; it does not make arbitrary graph branches lazy.
Selecting away an invalid earlier calculation does not generally make its
derivatives safe. The activation owners explain why their inactive inputs
are sanitized before recording arithmetic.

For operation-specific use and limits, see [composition](composition.md#continued-derivatives),
[indexing](indexing.md#value-gradients), [sorting](sorting.md#gradients-and-unsupported-paths),
and [normalization/loss/dropout](../training/normalization-and-loss.md).
A shared recipe or admitted dtype does not establish native execution coverage.
The [piecewise checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/jvp_piecewise.rs)
contain independent value and seed-history expectations.

## Write a custom operation

Use [`operation::invoke`](custom-operations.md) to connect an owned operation and
its VJP to ordinary Tensor backward. `TensorOperation<I, O>` declares fixed input
and output slots; `Vjp<I, O>` returns contributions or writes into supplied gradient
destinations. The operation type is usable for untracked inference. Trainable
parameters are explicit inputs, never hidden in opaque configuration.

For scientific formulas and exact decimal inputs, see
[scientific workloads](custom-operations.md#scientific-workloads-and-decimal-inputs).
The optional public [Taylor authoring hook](custom-operations.md#optional-taylor-rules)
adds coefficient propagation to a custom single-output operation while preserving
the same input and seed histories.

The [custom MLP](custom-mlp.md) shows five input/parameter gradients on CPU/CUDA/HIP.
The [native-kernel bridge](custom-operations.md#native-kernels-and-guarded-storage) binds
external numerical kernels without changing the built-in catalogue. A custom
borrowed `map_binary` callback does not automatically acquire a derivative: tracked
calls reject unless a supported operation-owned path is used.

## Use mixed devices

Explicit `to_device` and group preparation preserve tracked CPU/CUDA/HIP value
identities. Backward returns each cotangent to its original concrete owner.
Standalone implicit preparation is default-off; enable
`transfer::set_auto_transfer(true)` or prepare operands explicitly. Recorded
transfers do not request permission again during backward.

Execution-owner defaults are operation-specific, not a cost optimizer: binary
arithmetic and matmul follow the left operand, while convolution follows its input.
Do not reorder operands to change placement. See [gradients across owners](../runtime/transfers.md#gradients-across-owners)
for layouts, logical-gradient packing, same-owner fast paths and transfer limits.

## Cotangent precision

A recorded value has one fixed gradient contract. Its logical dimensions and
concrete owner determine the gradient domain; its selected service determines
cotangent dtype. `gradient_spec()` reports that metadata without reading values.
Consumers must honor it: the gradient store never picks precision from the first
contribution and never silently casts an incompatible contribution.

The [capability page](../features/clumsy-tensor.md#leaves) lists the default
cotangent of each leaf type and the overrides `with_grad_dtype` accepts.
`with_grad()` on an already tracked value preserves its
chosen contract. Detach before intentionally creating a different leaf identity.
This does not convert numerical storage. Shape views, copies and sums preserve
the producer's contract; a real F32/F64 cast returns its contribution in the
input's declared cotangent dtype. Root seeds use the output's cotangent dtype,
not its forward storage dtype.

Leaf admission does not qualify every numerical operation on that storage type.
For a runnable F32-primal/F64-gradient unary, FP8 FMA, frozen Q8 matmul and distinct
per-input contracts, use [precision examples](precision-contracts.md). Narrowing
tracked masters or encoding them does not acquire an implicit quantizer surrogate.

## Reuse memory or recompute activations

`GradStore::with_pool(TensorPool::new(byte_budget))` optionally reuses idle
intermediate gradient backing and ordinary unary and binary pointwise, F32/F64 sum, fill and copy outputs
created by detached derivative rules across fresh forward graphs. Persistent leaf
buffers remain in their ID-keyed slots. `TensorPool::scope` also selects a pool
for ordinary operations and detached functional derivatives such as `vjp`.
See [allocation reuse](pools.md) for scope, lifetime and trimming; this does not
eliminate every temporary.

[Activation checkpointing](checkpointing.md) is explicit and per-region. It trades
saved interior activations for replay of a deterministic same-owner computation,
using the same VJPs and JVPs. Graph transforms over matching domains preserve
boundary and seed/direction history; graph results may retain replayed values.
Ordinary operations do not checkpoint themselves. RNG/stateful and internal
mixed-owner replay remain separate capabilities.

## Shapes and coverage

Which element types an operation differentiates, and whether it has a
graph-building reverse rule, a JVP or a Taylor rule, is tabulated once, on the
[capability page](../features/clumsy-tensor.md#differentiation). The chapters
below explain what the rules compute:

| Workload | Chapter |
| --- | --- |
| Arithmetic, matmul, views, copies and sums | [Tensor operations](operations.md) |
| Slices, concatenation and row gathering | [Composition](composition.md) |
| Selection, extrema, indexing and sorted values | [Backward coverage](backward-coverage.md) |
| Softmax, normalization, loss and dropout | [Normalization and loss](../training/normalization-and-loss.md) |
| Pooling, resizing, image columns and convolution | [Spatial coverage](backward-coverage.md#convolution-and-spatial-values) |
| Checkpoint regions | [Checkpointing](checkpointing.md) |
| FP8 FMA and frozen quantized weights | [Precision contracts](precision-contracts.md) |

Graph-producing backward records derivative expressions even inside `no_grad`,
but every participating rule must support that mode. The unary set
listed above has shared graph-producing recipes. Other unary rules, BF16 indexing
adjoints and the precision proofs retain their documented first-order
boundaries; a capability flag does not create derivatives for an opaque native kernel.

Raw `view(layout, absolute_offset)` can select unrelated backing, so tracked raw
views reject. Use the semantic reshape/permutation/broadcast/slice operations or
explicitly detach. Empty domains remain checked logical domains: an empty
contraction may still require initializing a nonempty zero result or gradient.
Numerical zero cotangents never skip arithmetic with nonfinite values.

Captured backward, general mixed-precision/QAT, streamed mutable training and broad
higher-order/Taylor transforms are not implied by the common engine.
