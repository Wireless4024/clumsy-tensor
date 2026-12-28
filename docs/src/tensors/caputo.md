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
