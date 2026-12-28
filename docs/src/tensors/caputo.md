# Caputo derivatives of sampled histories

Use `clumsy_tensor::operation::fractional::caputo_l1` when the **path** to a
measurement matters. Two devices can have the same temperature and cooling
rate now but have warmed up at different times. The Caputo derivative gives
recent changes more weight without discarding the earlier history.

```rust,ignore
use clumsy_tensor::{Tensor, operation::fractional::caputo_l1};

// Two sensors, one reading every quarter second. Differentiate along time.
let rise = Tensor::from_slice(&[0f64, 1., 2., 3., 0., 0., 1., 2.], &[2, 4])?;
let rate = caputo_l1(&rise, -1, 0.5, 0.25).await?;
// Approximately [[0, 2.257, 3.192, 3.909], [0, 0, 2.257, 3.192]].
```

Pass the **values**, not a function or timestamps. The first sample sets the
lower limit `a`; index `n` means `t = a + n h`. Use one positive finite spacing
`h` and one order `0 < α < 1` for the whole batch. Irregular observations need
a uniform grid first. Cutting a history short changes the lower limit.

For `t > a`, the left-sided Caputo derivative is

```text
Dᵅ f(t) = (1 / Γ(1−α)) ∫[a,t] f′(s) (t−s)^(−α) ds.
```

L1 integrates the slope of the straight line between each pair of samples.
It is exact for piecewise-linear histories with knots on the grid, up to
rounding. See the [operation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/operation/fractional.rs)
for the discrete weights. The result has the same shape as the input. Index 0
is zero by the empty-history convention, **not** a right-hand limit. A single
sample gives just that zero; an empty time axis is invalid.

## Check the approximation

For `f(t) = t²` starting at zero, the exact answer is `2 t^(2−α) / Γ(3−α)`.
At `t = 1`, the half derivative is `8 / (3√π)`. The [convergence test](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/caputo_l1.rs)
compares orders 0.5 and 0.8 at the **same physical times** on grids of 8, 32
and 128 intervals. For a smooth history expect error of order `h^(2−α)`, not
exact agreement on a coarse grid.

Allow for cancellation in adjacent differences, noise amplified by `h^(−α)`
and rounding in long sums. Prefer F64 for fine grids. Even when the leading
weight fits, older weights can underflow. Computing all prefixes takes O(N²)
work per history for N intervals. One length-N weight vector serves every
prefix and batch member; there is no dense history matrix. See [Tensor support](../features/clumsy-tensor.md#fractional-derivatives)
for gradients and device requirements.

## Try five physical examples

Run the [CPU example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/caputo_l1.rs)
from the repository root. No files or models are needed.

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor --no-default-features --example caputo_l1
```

- **LED heating and cooling.** Compare early and late warm-ups ending 10 K
  above ambient at −1 K/s. In `P = G ΔT + C Dᵅ ΔT`, replacing the fractional
  term with an ordinary slope gives 8 W for both. The history term separates them.
- **Fit an order.** Sweep α on the early trace only. The synthetic powers come
  from the analytic ramp response, with known coefficients and no noise. The
  true order 0.8 is on the search grid. Compare power RMSE against the
  first-order model on the held-out late warm-up, not on the fitting data.
- **Surface heat flux.** For a uniformly initialized semi-infinite solid,
  incoming flux equals thermal effusivity times the half derivative of the
  surface temperature rise. A rise of `2√t` gives a constant half derivative
  `√π` for `t > 0`. The first L1 step overestimates it by a factor `4/π` on
  every grid because the initial slope is singular. Watch the errors shrink
  at 0.25 s and 1 s instead.
- **Battery response.** A voltage ramp drives constant current through an ideal
  capacitor. A constant-phase element of order 0.8 draws current proportional
  to `t^0.2` instead.
- **Viscoelasticity.** A springpot under a strain ramp gives stress proportional
  to `t^(1−α)`. Increasing α takes the response from spring-like linear growth
  toward the constant stress of a viscous damper.

## Infer tracer transport

Can eight measurements tell ordinary diffusion from subdiffusion? Run the
[inverse fPINN](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/inverse_fpinn.rs)
on CPU, including the independent one-neuron gradient check:

```sh
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-tensor --no-default-features --example inverse_fpinn
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor --no-default-features --example inverse_fpinn
```

On the dimensionless unit square, solve `Dᵅ_t u = κ u_xx` for `t > 0` with
lower limit zero, `u(x,0) = sin(πx)` and zero values at both ends. The sensor
generator uses `sin(πx) E_α(−κπ² t^α)` with `α = 0.8`, `κ = 0.1` and a
25-term Mittag–Leffler series, not an L1 rollout. Only the generator and final
comparison know these parameters. Each row samples every position at every time:

| Use | Positions | Times |
| --- | --- | --- |
| Fit the network and κ | 0.24, 0.57 | 0.06, 0.21, 0.47, 0.93 |
| Select α | 0.38, 0.76 | 0.035, 0.14, 0.34, 0.69, 0.98 |
| Final field error | 16 equal-cell midpoints | 64 equal-cell midpoints |

The network adds `4x(1−x) √t Nθ(x−0.5, √t)` to the prescribed initial field,
so the initial and boundary conditions hold for any weights. One batched
[Taylor expansion](taylor.md) along x gives the predicted histories and
`u_xx = 2 c₂` at fixed time. Apply L1 to those **predictions**, not the
irregular sensor readings. One set of weights covers all prefixes at
`x = 0.1, 0.3, 0.5, 0.7, 0.9` and `t = j/64`, `j = 0,…,64`. Score the PDE only
at positive times. The ordinary PINN uses a JVP for the first time derivative
there, not L1 at 1.

Every fit starts from the same F64 six-unit tanh layer (seed 42) and `κ = 0.2`.
Train all 24 network parameters and `log κ` together, minimizing
`(PDE MSE + 4 × sensor MSE) / 2`. Each fit gets up to 20 damped
[Gauss–Newton steps](../training/optimizers.md#residual-based-gaussnewton)
with up to 32 conjugate-gradient iterations per step. Damping starts at
`10⁻³` and halves after each update down to `10⁻⁵`.

Rank `α = 0.50, 0.55, …, 0.95` by validation relative L2 error
`‖prediction − reference‖₂ / ‖reference‖₂`. Inspect the full printed curve:
near ties matter more than extra decimal places in the winning score.
The known-order control reuses the fit at the true order **after** selection.
The total includes all ten candidates and the ordinary baseline, counting
line-search trials as residual evaluations. Only then generate the test field
at positions and times absent from the sensor and collocation grids.

For example, a seeded CPU run gave validation errors of 0.00790, 0.00390 and
0.01447 at orders 0.75, 0.80 and 0.85 respectively. The inverse fit therefore
picked the same network as the known-order control:

| Fit | Order | κ | Absolute κ error | Test relative L2 |
| --- | ---: | ---: | ---: | ---: |
| Ordinary PINN | 1 (fixed) | 0.108284 | 0.008284 | 4.61% |
| Known-order fPINN | 0.80 (fixed) | 0.101505 | 0.001505 | 0.30% |
| Inverse fPINN | 0.80 (selected) | 0.101505 | 0.001505 | 0.30% |

This compares a fixed budget, not converged optima. All 11 fits used 20 updates
each (644 residual evaluations and 4,415 CG products in total). Measurements
are noiseless and the true order is on the search grid. A different grid,
training budget or sensor noise can change the winner.
