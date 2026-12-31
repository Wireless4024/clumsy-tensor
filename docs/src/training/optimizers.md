# Optimizers and parameter selection

`clumsy_nn` optimizers update named parameters. For AdamW, fixed-momentum
NAdamW, SGD and Muon, build a fresh forward graph, finish backward, then step
the optimizer. Keep it across minibatches so its history and schedule clock
survive. For [Newton–CG and Gauss–Newton](#named-module-steps), supply the
objective instead: a single step may evaluate it at several trial points.

## Start with ordinary training

To see one [explicit weight update](../tensors/autograd.md#run-the-training-example),
start with `training_bootstrap`. To train a layer with AdamW, run
[train_linear.rs][train-linear] from the workspace root:

```sh
CLUMSY_DEVICE=cpu cargo run --locked --release -p clumsy-nn \
  --no-default-features --example train_linear
```

Look for `updates 300`, a lower loss, weights near `[2, -3]` and a bias near
`0.5`. The example constructs its model and optimizer together:

```rust,ignore
{{#include ../../../clumsy-nn/examples/train_linear.rs:optimizer_setup}}
```

Each accumulation window follows the same loop:

```rust,ignore
{{#include ../../../clumsy-nn/examples/train_linear.rs:optimizer_step}}
```

Optimizers do not clear gradients. Reset once per intended
[accumulation window](../tensors/autograd.md#accumulation-windows-and-failure),
and finish every backward that needs the old parameter values before updating.
Use `step_with` when gradients come from an explicit callback instead of a
`GradStore`; see [AdamW's update contract][adamw].

Append `-- --bf16-amp` to use [BF16 projection autocast](../tensors/precision-contracts.md#opt-in-bf16-projection-autocast)
for the forward pass. For a loop that reads examples from files, see
[load, prepare, train](datasets.md#load-prepare-train).

### Global gradient norm clipping

Call `optim::clip_grad_norm(optimizer.parameters(), gradients, max_norm).await?`,
then pass the prepared view to `step_with(async |parameter| clipped.get(parameter))`.
Its `norm()` is the global norm before clipping. Missing gradients stay missing;
the source gradients are unchanged.

The view borrows the accumulation window. Complete the step and drop the view
before resetting the window. Supported dtypes, device reductions, finite-value
checks and a complete example live with [`clip_grad_norm`][clipping].

### Reusable minibatch inputs

Use [`BatchBuffer<T>`][batch] when minibatches have a known maximum capacity:
fill `rows_mut(rows)`, then await `upload(rows)` for the active tensor view.
A later upload changes earlier views, so finish their consumers before refilling
the buffer. Keep separate buffers for batches that must remain live together.

For detached intermediate gradient backing across fresh graphs, use
[`GradStore::with_pool`](../tensors/pools.md). Input buffers, leaf gradients and
idle scratch have different reuse boundaries.

## AdamW, NAdamW and SGD

| Choice | Use and owner |
| --- | --- |
| `AdamW` | Adaptive first/second moments with decoupled weight decay. [State and updates][adamw]. |
| `AdamWConfig { nesterov: true, .. }` | Fixed-momentum NAdamW. [Exact direction and bias corrections][adamw-config]. |
| `Sgd` | Ordinary momentum with coupled weight decay; zero momentum gives plain SGD. [Supported options][sgd]. |

NAdamW here uses constant momentum; it does not claim parity with a
time-varying momentum implementation. SGD exposes neither dampening nor Nesterov
momentum. Numerical formulas and rounding choices are documented beside
[`AdamWConfig` and its scalar update][adamw-config] and
[`SgdUpdate`][typed-updates].

## Dtype capabilities and working precision

Parameter storage, declared gradient dtype, optimizer arithmetic, moment storage
and master weights are separate choices. Query [`DTypeCapabilities`][capabilities]
on `parameter.format()` for the actual view, or on a `DType` for a dense
declaration. `parameter.dtype()` alone does not distinguish encoded weights.
A supported dtype does not guarantee every operation or native image exists;
decimal Tensor execution is CPU-only.

For AdamW and SGD, `new` uses F32 configuration. `new_typed` supports F64 and
registered decimal working types. The state builder must match that dtype
and the parameter's execution owner. Construct decimal coefficients from exact integer
coefficients/scales. Operations round individually in the working type.

An explicit BF16 gradient does not select BF16 optimizer arithmetic. Encoded
weights having a gradient contract does not make their storage writable by an
optimizer. The [capability owner][capabilities] and [typed update owner][typed-updates]
define the admitted combinations.

## BNB8 moments and master weights

[`AdamWOptions`, `MomentPolicy` and `MasterWeights`][state-policy] choose the
retained representation independently of the update coefficients.

- `MomentPolicy::Auto` uses BNB8 whenever supported, with **no size threshold**.
- `Dense` keeps both moments in the working dtype.
- `Bnb8 { min_elements }` compares the threshold with the **whole parameter**,
  not the part held here. Smaller parameters stay dense; enabled parameters
  meeting the threshold must support BNB8.

If the policy selects BNB8, [storage cuts](#values-held-in-parts) must keep
each block intact. A split block is an error, not a reason to switch formats.

For [first-order training on WGPU](../backends/wgpu.md#first-order-training),
`Auto` selects by format, not by device limits. Vulkan SPIR-V needs nine
storage bindings for BNB8 even without master weights. If the adapter has
fewer, choose `MomentPolicy::Dense` explicitly with `AdamW::new_with_options`
and F32 parameters. A refused update does not change the moment format.

Use dense moments for an inspectable baseline; consider BNB8 when optimizer
state materially affects the memory budget. Measure training quality and the
complete update time. The [MLP lesson](../learn/supervised-learning/mlp.md) and
[PPO lesson](../learn/reinforcement-learning/ppo-design.md) explain their own
optimizer choices.

`MasterWeights::Working` retains an authoritative working-precision parameter
and publishes a rounded model copy. The default `Parameter` uses the model
parameter directly. SGD and Muon do not expose this option.

For physical byte accounting, block layout and explicit inspection, see
[`Bnb8Moments`][bnb8]. The policy's supported dtypes and strict resume rules
belong to [`MomentPolicy`][state-policy]. Changing the policy does not convert a
live checkpoint. Restore model and optimizer state together to continue a run;
start fresh optimizer state when comparing different storage policies.

Within each block of 256 elements, AdamW reserves the unsigned zero code for
an exactly zero second moment. A positive second moment below the first
positive code rounds **up** to that code instead. This keeps a small variance
from being discarded while momentum survives: at the next zero gradient,
AdamW would otherwise divide that momentum by epsilon alone. The tradeoff is
a potentially smaller update for that lane than with dense moments. This
changes rounding, not the codebook or state size; it cannot recover a variance
already stored as zero.

BNB8 status checks synchronize, and an error can follow partial writes.
Kernel timing alone is not complete optimizer-step timing. Writable quantized
model weights, stochastic shadow rounding and optimizer mutation during capture
are outside this interface.

## Learning-rate and weight-decay schedules

[`StepSchedules<T>`][schedules] holds independent absolute learning-rate and
weight-decay curves. Choose `Constant`, `Linear`, `Cosine` or `Piecewise`,
and use `new_scheduled` or AdamW's `new_with_options`.

The clock counts completed updates with at least one present gradient, starting
at zero. In a [mesh window](mesh-training.md#bind-the-weights), a compute-only
seat follows the owners' clock. Missing gradients and present zeros differ.
`next_controls().await` previews the next controls; `last_controls()` reports
the last completed update.
Replace curves with `set_schedules()`; direct rate setters reject changes while
that field has an active schedule.

Endpoint semantics, exact step boundaries and typed interpolation live with
[`Schedule::value_at`][schedules]. Schedules do not run backward or control
gradient accumulation.

## Muon and parameter geometry

[`Muon`][muon] selects parameters explicitly declared
`ParameterGeometry::DenseMatrix`; a rank-two shape alone does not select them.
Declare the geometry before taking the parameter snapshot. Standard-geometry
parameters remain available to AdamW or SGD.

Its momentum and Newton–Schulz arithmetic stay in the working dtype. See
[`MuonConfig`][muon] for normalization, coefficients and limits. This is a typed
variant, with no implicit BF16 conversion or upstream BF16 bit-parity promise.
[Source attribution][nn-notices] remains with the crate.

## Canonical selections and local options

Construct modules and declare policies before calling `store.parameters()`.
The resulting [`Parameters`][parameters] is a snapshot of membership and local
options whose handles share the original values. Use named/prefix selections,
partitions or exclusions to assign optimizers.

Exclusion skips optimizer writes, decay and state allocation; it does not stop
autograd. A selection also does not turn an inference tensor into a tracked leaf.
[`ParameterOptions` and `ParameterDecay`][parameters] document local overrides,
alias handling and exact decay multipliers. `Linear` and `LayerNorm` biases
disable decay by default; an explicit `Inherit` override can use global decay.

## Update and failure contracts

For gradient-based updates from a `GradStore`, a missing gradient skips that
parameter. A present zero still performs an update.
An all-missing call does not advance the schedule clock. [AdamW][adamw],
[SGD][sgd] and [Muon][muon] share [preflight checks and per-parameter counters][optimizer-state].

A poisoned `GradStore` must be reset and its complete accumulation window rerun.
Dense updates do not generally scan tensor values for finiteness. A backend
failure after mutation can leave partial state; the incomplete-update marker
blocks continuation until a complete checkpoint is restored. Device recovery
still follows the backend's own error contract.

## Values held in parts

A process of a [mesh program](../tensors/mesh.md) may hold a part of a value,
some rows of a weight say, beside values it holds whole. Declare a dense
parameter by its canonical name, global dimensions, element type and training
policy. Place it separately. For example, store a projection by column, form
the complete gradient on each slice and use the weight by output row. For
two slices, cut the 768 columns at 256 and the five rows at two:

```rust,ignore
use clumsy_nn::{DType, ParameterPolicy, VarStore, mesh::Parameter};
use clumsy_tensor::mesh::{GradientPlacement, dry_run};

let gate = Parameter {
    name: "gate".into(), dims: [5, 768].into(), dtype: DType::F32,
    policy: ParameterPolicy::default(),
}.place(columns, GradientPlacement::Via(replicated), rows)?;
let plan = dry_run(mesh, [samples, gate.declared()], project).await?;

let model = VarStore::for_training()?;
gate.load(coord, &model, async |held| read_columns(held).await).await?;
let parameters = model.parameters(); // Give these to AdamW on this coordinate.
```

`gate.local(coord)` gives the storage, gradient, compute and update ranges.
Only storage holds persistent weights. Each selected range has **one** updater:
pin or shard storage on every nontrivial mesh axis, or shard the update
instead on the replica axis for [ZeRO-1 or ZeRO-2](mesh-training.md#shard-weights-across-replicas).
A shared scale can live on one slice and be broadcast to the others each forward. A coordinate
without storage reads no bytes and keeps no moments for that weight. For
a frozen weight set `policy.enabled` to `false` and use `GradientPlacement::Frozen` for the
gradient: its operation can still send gradients to earlier inputs.
For weights stepped where stored, `exclude_names` skips their moments and
updates without turning off gradient tracking. A sharded update needs every
updater; freeze the weight instead of excluding its owners.

`PlacedParameter::encode_frozen_rows()` opts a local frozen BF16 matrix into
[Q8_0 storage](mesh-training.md#qwen35-text-on-slices) before declaration.
Its compute and storage layouts must match; the local operation owns decoding.

The same [mesh row](../tensors/mesh.md#going-backward) describes the views
for one owner or many. To [share weights across gangs](mesh-training.md#bind-the-weights),
pin storage on replica 0 or shard the update. `mesh::inputs` binds named
inputs to the store and `Run::backward` returns the complete reduced gradient
for ZeRO-1 or just the owned pieces for ZeRO-2 and ZeRO-3. See
[the CPU training fixture](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/tests/held.rs).

[`Held`][held] is the dims of the whole value and the ranges of it that the
tensor lists along each axis it is cut on. It names no mesh, so a store on
another mesh that holds the same ranges describes the value alike.
[`clumsy_nn::mesh::held`][nn-mesh] derives it from a value's label and a
coordinate, and `Held::new` and `Held::entire` build one by hand. Describe a
value that is held whole too when other holders have parts of its neighbours:
the [window driver](mesh-training.md) settles their steps together.

An ordinary parameter without `Held` can bind only to a whole value of
the declared shape. `PlacedParameter::load` declares `Held` even for a
whole value, so a mesh checkpoint can restore it under another legal cut.

For **BNB8**, number each parameter's elements in global row-major order.
Each group of 256 belongs to one updater, including a shorter group at the
very end. In the example, the first slice owns blocks 0, 3, 6, 9 and 12.
Moving the column cut to 128 would split a block in every row. AdamW rejects
that storage when constructed. Change the storage cut or choose `Dense`
explicitly. A compute cut can cross blocks: backward returns the gradient to
the owner before the update.

| What | For a described value |
| --- | --- |
| Optimizer record | Keeps the dims of the whole value. Holders with the same named parameters write the same record regardless of their cuts |
| Dense moments and optional master weight | Same ranges as the stored parameter, except for ZeRO-1 and ZeRO-2: dense moments follow the update cut and a separate master is not supported |
| BNB8 moments | Both U8 code arrays follow the flat element ranges. Both F32 scale arrays follow the corresponding block indices. A new cut moves these bytes without decoding or requantizing |
| Checkpoint | The [state manifest][checkpoint] says what each tensor holds. Restoring a store's own file requires the same ranges, not just the same local shapes. A [mesh checkpoint](mesh-training.md#what-restores-and-into-what) saves each named range once and can restore it across different owners |
| `Sgd`, `Muon`, `clip_grad_norm` | Refuse a parameter that holds a part. Muon's update and a gradient norm are functions of the whole value. All three take a value that is described as whole |

AdamW updates dense moments per element and BNB8 per intact block. For
ZeRO-1 and ZeRO-2, use `AdamW::for_mesh` and the window driver to share
updated ranges. For an optimizer that steps storage directly, hand on what
`Run::backward` returns, zeros included. Omitting a cotangent skips the
step for that value in one process only. Every process must take the same steps.

With the [window driver](mesh-training.md#bind-the-weights), an optimizer can
have a different subset of the parameters on each seat. The checkpoint merges
bindings and counters by name, not by their position in a local record.

## Named state and strict resume

Use a stable state-builder prefix such as `optimizer`. Save model and optimizer
state from the same completed update. Reconstruct modules and selections first,
then load the saved configuration and schedules with a strict builder.

Default AdamW constructors retain saved storage options; `new_with_options`
requires an exact match. Live restore retains storage owners. The versioned
binding, counter and incomplete-update checks are enforced by the
[shared optimizer state][optimizer-state]. Old state schemas are not migrated.

See [model loading](../models/loading.md) and [LoRA training](lora.md) for checkpoint
workflows. Cross-backend bitwise continuation and differentiation through mutable
optimizer updates are not promised.

## Matrix-free Newton–CG on CPU

### Named module steps

Use [`clumsy_nn::NewtonCg`][named-newton] with the same `ModuleConfiguration`
that built your live model. Its `load` method must get every parameter from the
supplied `VarBuilder`. Here `network` is a
[`SequentialConfig`](../models/modules.md#sequential-models), and `trial`
is an ordinary `Sequential` with the same forward method as `model`:

```rust,ignore
let network = SequentialConfig::new()
    .add("hidden", LinearConfig::new(1, 16).with_activation(Activation::TanhAccurate))
    .add("output", LinearConfig::new(16, 1));
let model = network.clone().load(variables).await?;
let mut optimizer = NewtonCg::new(store.parameters(), NewtonCgConfig::<f64>::default())?;
let report = optimizer.step(&network, async |trial| {
    let prediction = trial.forward_single(&x).await?;
    prediction.sub(&target).await?.sqr().await?.mean(.., false).await
}).await?;
// The live model sees the accepted weights without being rebuilt.
let prediction = model.forward_single(&x).await?;
```

`step` differentiates a scalar objective. For [least squares](#residual-based-gaussnewton),
use `step_residuals` and return the **unsquared** residual tensors instead.
Neither call needs a `GradStore`. Use the supplied `trial`, not a captured
live model, and keep the data fixed. Only `NewtonCgStatus::Accepted` writes
the new values. Inspect `report.status` before counting an update.

Include all the module's whole, resident CPU parameters in one working dtype.
Exclude fixed parameters rather than omitting them: `VarBuilder::from_parameters`
binds them as constants and maps the remaining trial tensors in `Parameters::active`
order. It resolves aliases but never initializes a missing parameter. This path
does not supply mutable buffers, sharded weights or optimizer moments.

### Tensor blocks

`clumsy_tensor::optim::newton_cg` provides functional CPU solvers
for F32, F64, DECIMAL128 and DECIMAL512. `newton_cg_step` uses JVPs of the recorded
gradient to approximately solve `(H + lambda*I)p = -g`. Parameter values remain
fixed during CG; returned parameters are detached.

`conjugate_gradient` also accepts an async fixed symmetric operator.
`CgConfig<T>` controls residual tolerances and iteration limits.
`NewtonCgConfig<T>` adds damping, gradient tolerance and Armijo backtracking.
Nonpositive curvature or a non-descent direction falls back to negative gradient.
A failed search returns unchanged values with `LineSearchFailed`; convergence
indicates stationarity, not proof of a minimum.

Keep objectives deterministic, observations fixed and every trainable dependency
in the supplied parameter blocks. The exact-Hessian route requires JVP support
through the objective's gradient. See [Hessian-free optimization](https://icml.cc/2010/papers/458.pdf)
for the distinction between Hessian and Gauss–Newton curvature.

### Custom curvature and Gauss–Newton

`newton_cg_step_with_curvature` accepts a preparation callback returning
`PreparedCurvature { gradients, operator }`. `CurvatureOperator::apply`, also
implementable by an async closure, returns undamped products with matching block
shapes, dtype and owner. Preparation happens once per outer step; the driver adds
damping, runs CG and line search, and releases prepared state before trial evaluations.

### Residual-based Gauss–Newton

`gauss_newton_step<T>` accepts residual blocks and uses `Jᵀ(Jv)`.
`least_squares_loss<T>` defines the matching objective `0.5*sum(r²)`.
The driver is CPU-only; the loss helper works on supported native owners too.
No dense Jacobian is formed. The initial residual graph supplies both gradients
and curvature products, and each residual callback counts as an objective evaluation.

Put projections, weighting and normalization inside the residual callback:
a squared-error weight `w >= 0` belongs in its residual as `sqrt(w)`.
Keep observations fixed throughout the step. See the
[Hamiltonian fit](../tensors/autograd.md#position-only-observations) and
[least-squares formulation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html).

### Neural ODE application

The [scientific trainer](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs) fits a neural vector field through a differentiable
Taylor rollout. Select its CPU Newton–CG path with:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --example scientific -- \
  neural-ode --optimizer newton-cg --newton-damping 0.1 \
  --coefficient-engine recurrence \
  --width 4 --batch 8 --steps 2 --order 2 --iterations 8 \
  --step-size 0.1 --seed 73
```

`graph-jvp` differentiates the `Sequential` forward. The recurrence engine
propagates the Taylor coefficients explicitly. Both use the same ordered
`[in, out]` weights and `[out]` biases in reports and checkpoints. Newton–CG uses
backtracking rather than SGD's `--learning-rate`; `--cg-iterations`,
`--cg-tolerance`, `--newton-damping` and `--newton-backtracks` configure it.
Only accepted updates advance the training checkpoint boundary.

### Beam PINN application

The [Taylor PINN](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/taylor_pinn.rs)
and neural ODE use [`Sequential`](../models/modules.md#sequential-models)
with `Activation::TanhAccurate` on hidden layers. The ODE binds existing
parameter blocks with `seq()` and `Linear::from_matmul`. The beam adds three
[configured Linear layers](../models/initialization.md#per-layer-linear-initialization)
to a `SequentialConfig`. Each requests `[in, out]` weights with seeded
Xavier normal initialization and zero biases.
The beam scales the coordinates before calling [`model.forward_single(&z)`](../models/modules.md#single-input-calls),
so Taylor differentiation includes the change of coordinates.

AdamW and [named Newton–CG](#named-module-steps) use the same F64 parameter
selection, forward method and fourth-derivative objective.

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --example taylor_pinn -- \
  8 4 32 1 --optimizer newton-cg --newton-damping 32
```

The positional arguments select training steps, interior points, network width
and coefficient-cost batch size. Omit both optimizer flags to use AdamW.
`--output PATH` saves parameter blocks and grid predictions. A few updates show
optimizer composition; final PDE solution accuracy requires its own assessment.

[train-linear]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/train_linear.rs
[named-newton]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/optim/newton.rs
[optimizer-state]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/optim/state.rs
[adamw]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/optim/adamw.rs
[adamw-config]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/optim/src/scalar.rs
[sgd]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/optim/sgd.rs
[typed-updates]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/optim/typed.rs
[capabilities]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/capabilities.rs
[clipping]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/optim/gradients.rs
[batch]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/batch.rs
[state-policy]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/optim/policy.rs
[bnb8]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/optim/bnb8.rs
[schedules]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/optim/schedule.rs
[muon]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/optim/muon.rs
[parameters]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/parameters.rs
[nn-notices]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/THIRD_PARTY_NOTICES.md
[held]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/held.rs
[nn-mesh]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/mesh.rs
[checkpoint]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/checkpoint.rs
