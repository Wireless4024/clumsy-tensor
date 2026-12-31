# Fractional calculus on sampled histories

Choose the operation by the data you have:

| Goal | `clumsy_tensor::operation::fractional` |
| --- | --- |
| Caputo order between zero and one, given values | `caputo_l1` |
| Negative derivative order, given values | [`riemann_liouville`](#integrate-a-history) with the positive integration order |
| Higher Caputo order, given a smooth function | [`caputo_from_taylor`](#differentiate-above-order-one) with derivatives at every grid point |

## Differentiate a history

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

For CPU Decimal histories, pass a parsed order and spacing to start with exact
decimals. The component dtype selects the precision of the grid, powers, Gamma,
weights and convolution. A floating literal instead imports the stored binary
value. F32/F64 histories use F64 grid arithmetic and round the weights to the
sample dtype. For complex samples both components use the same real weights.

```rust,ignore
use clumsy_compute::BigDecimal;
use clumsy_tensor::{Tensor, operation::fractional::caputo_l1};

type D = BigDecimal<15>; // Use BigDecimal<3> for DECIMAL128.
let h: D = "0.1".parse()?;
let alpha: D = "0.8".parse()?;
let rise = Tensor::from_slice(&[D::ZERO, h, h + h], &[3])?;
let rate = caputo_l1(&rise, 0, alpha, h).await?;
println!("{}", rate.get::<D>(&[2])?);
```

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
and rounding in long sums. Higher precision reduces rounding, not grid error. Even when the leading
weight fits, older weights can underflow. Computing all prefixes takes O(N²)
work per history for N intervals. One length-N weight vector serves every
prefix and batch member; there is no dense history matrix. See [Tensor support](../features/clumsy-tensor.md#fractional-calculus)
for gradients and device requirements.

## Integrate a history

Run the [fractional calculus example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/fractional_calculus.rs)
for both integrals and higher derivatives:

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor --no-default-features --example fractional_calculus
```

The first three lines compare a real unit ramp and a constant complex drive
`3−4i` on the same four intervals at F64, DECIMAL128 and DECIMAL512 component
precision. For order ½ and `t = 0.4`, the ramp derivative is `2√(t/π)` and the
drive integral has five times that magnitude. The printed errors compare with
these references rounded to the working precision. The remaining refinement
and Taylor examples use F64.

A derivative order `q < 0` denotes the left-sided Riemann–Liouville integral
of order `β = −q`. For `q = −2.1`, call `riemann_liouville(&samples, axis, 2.1, h)`
**once**. It integrates values, not differences. No Taylor expansion is needed.

```text
Iᵝ f(t) = (1 / Γ(β)) ∫[a,t] (t−s)^(β−1) f(s) ds
```

The first sample sets `a`. The approximation holds the **left** value constant
over each interval, so the first result is zero and the last input has no
influence. At index `n`, weight `j` multiplies sample `n−1−j`. This is the same
causal sum as L1, which instead integrates the interval slopes with `β = 1−α`.

- For `f = 1`, expect `(t−a)^β / Γ(β+1)` up to rounding, even at a nonzero
  lower limit. For `f = t−a`, refine the grid at a fixed elapsed time to approach
  `(t−a)^(β+1) / Γ(β+2)`.
- In continuous time two half integrals equal one ordinary integral. On a
  finite grid the second pass samples an approximation. Compare the two answers
  as `h` shrinks, not for exact equality.
- Integrating a Caputo derivative cannot generally recover the initial data.
  Even a nonzero constant and the zero function have identical half derivatives.

Use a nonempty time axis and finite positive `β` and `h`. The same dtype,
shape, batch and cost rules apply as for L1. Extreme orders or spacings can
overflow intermediate powers or Gamma. Weight construction rejects nonfinite
taps, a zero leading tap and Decimal calculation errors. Tiny contributions
can round to zero and large sums can overflow.

## Differentiate above order one

For real Taylor rows, split `α = m + β`, where `m = floor(α)`, in the grid precision.
For `0 < β < 1`, apply L1 of order
`β` to **the history of the ordinary m-th derivative**. For example, order 2.1
means the 0.1 derivative of `f″`, not two derivatives of a fractional result.
At exact integer orders return the ordinary derivative, including its value at
`a`; order zero returns the original values.

Use a smooth pointwise function with an absolutely continuous `f⁽ᵐ⁾` for the
fractional step. Expand at **every** grid point, including `a`, not just at the
last one. A [unit linear Taylor path](taylor.md) shifts every time by the same
amount, holding other coordinates fixed. The outputs must not couple different
times. Supplying `h` as the direction instead of one would scale the m-th
derivative by `h^m`. These derivatives cannot be inferred from noisy samples.

`caputo_from_taylor(&rows, output, axis, alpha, h)` selects the zero-based
output and restores `m!` with `TaylorRows::derivative`. Use `taylor_graph_with`
for [parameter gradients](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/caputo_taylor.rs),
or `taylor_with` for values alone. The rows must reach degree `m`. Each active
operation must support that Taylor order. High degrees can lose precision in
the coefficients or overflow during rescaling. Orders are not snapped to
integers, so check how a computed order rounds before splitting it.

For several orders with the same fractional part, the example expands `t³`
once through degree four, stacks derivatives zero through four along a new
batch axis, then calls `caputo_l1` once with `0.1`. This shares the weights
for orders 0.1 through 4.1; each history still needs its own weighted sums.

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
