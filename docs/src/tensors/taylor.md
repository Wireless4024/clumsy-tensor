# Taylor coefficients along polynomial paths

`autograd::taylor` and `taylor_graph` propagate ordinary coefficients directly
through an existing recorded Tensor graph. `jet` and `jet_graph`, described
below, construct a path through a callback and extract coefficients using JVPs.

## Automatic coefficient propagation

```rust,ignore
async fn taylor_graph(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    coefficients: &[&[&Tensor]],
    constants: ConstantOutputs,
) -> Result<Vec<Vec<Tensor>>>
```

Inputs are distinct tracked values not computed from one another; each is expanded
as an independent variable. Each coefficient row describes the finite
path `x_i(t)=x_i+sum_(k=1)^P a_i,k*t^k`, without factorial scaling. The result is
degree-major: `result[k][o]` is output `o`'s ordinary coefficient of degree `k`.
The primal values are the already-recorded outputs. `taylor` detaches its
results; `taylor_graph` preserves the original primal, parameter and coefficient
histories for subsequent gradients. Both support dense F32, F64, DECIMAL128
and DECIMAL512 when every reachable operation has the required coefficient rule.
Unsupported producers fail preparation; there is no repeated-JVP fallback.

The [Gamma-family and decimal zeta functions](special-functions.md) have coefficient rules.
Their normalized local derivative leaves retain history, so differentiating a
coefficient `C_n(x)=f^(n)(x)/n!` gives `(n+1)*C_(n+1)(x)`. Gamma composes log-Gamma
with the exponential recurrence. CPU F32/F64 Gamma-family composition uses ordinary
local coefficient leaves through order 16. Decimal special-function composition
gets the requested local coefficient range from one shared log-Gamma/zeta
prefix evaluation, with a separate certified enclosure for each degree. Decimal retained
backward and JVP reuse adjacent values from that prefix while preserving the
original primal and seed histories; the last degree evaluates its next leaf on
demand. Composition uses explicit Tensor polynomial products: the arithmetic count is cubic in P
for a general dense input series, and this is not a fused high-order device
kernel. Stored numerical zeros retain their graphs and are not pruned.

The callback forms `taylor_with` and `taylor_graph_with` record the callback once
and use this same coefficient engine. `direction_coefficients(&direction, P)`
constructs the linear path's seed row. `TaylorRows` provides checked
`coefficient(degree, output)` access and `derivative(degree, output)` to restore
factorial scaling. See the [Taylor PINN example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/taylor_pinn.rs)
for a batched fourth-order PDE operator and later parameter gradients.

## Runnable examples

All four admitted real dtypes use the same traversal, replay and Tensor-series
rules. Arithmetic leaves, exact constants and available operation families remain
dtype-specific. CPU F32/F64 support the Gamma family; zeta and the Li composition
below remain decimal-only.

| Example | What it demonstrates |
| --- | --- |
| [Parameter sensitivity](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/parameter_sensitivity.rs) | One F32/F64/DECIMAL128/DECIMAL512 workload comparing automatic Taylor and repeated JVP, with parameter products and retained seed histories |
| [Taylor PINN](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/taylor_pinn.rs) | F64 automatic Taylor versus repeated JVP, batched second/fourth derivatives, and a beam objective shared by AdamW and [CPU Newton–CG](../training/optimizers.md#beam-pinn-application) |
| [Fractional calculus](caputo.md#differentiate-above-order-one) | Expand a whole time grid before applying a fractional Caputo derivative; reuse one expansion for several orders |
| [Decimal Li](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/decimal_li.rs) | DECIMAL128/512 high-order special-function composition, final Li values and a retained center derivative |
| [Scientific workloads](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs) | Shared physics/ODE verification and F64 Neural ODE fitting with SGD or [CPU Newton–CG](../training/optimizers.md#neural-ode-application) |

Run CPU examples from the checkout with `--no-default-features`.
The [autograd guide](autograd.md) is the entry point for shared derivative APIs.

```sh
cargo run --release --locked --offline -p clumsy-tensor \
  --no-default-features --example parameter_sensitivity \
  -- --dtype decimal512
cargo run --release --locked --offline -p clumsy-tensor \
  --no-default-features --example scientific \
  -- physics-verify --dtype decimal512
cargo run --release --locked --offline -p clumsy-tensor \
  --no-default-features --example scientific \
  -- ode-verify --dtype f64
```

`parameter_sensitivity` selects `f32`, `f64`, `decimal128` or `decimal512` and
uses one mathematical workload, with exact input constants and typed checks.
It runs `taylor_graph` on the recorded objective and `jet_graph` on the same
expression and path. Both are checked against the exact polynomial coefficients
`[2.5, 11, 21.5, -3, 2]` and the retained quadratic-seed gradient `[2, -2]`, using
the existing dtype-specific tolerances.
F64 remains the default. The scientific verification tasks select `f64` or
`decimal512`: their inputs and checks differ, and the report identifies the
selected scope. The DECIMAL512 cases retain their exact tail and history
witnesses; their full reference gates live in the
[Taylor-Green](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/big_decimal_taylor_green.rs) and
[neural ODE](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/big_decimal_neural_ode.rs) tests. These commands
replace the separate decimal neural-ODE and Taylor-Green executables. Existing
scientific training modes keep their F64 configuration and behavior.

To adapt a workload, start with the existing Tensor expression and supply new
parameters and path coefficients. The [scientific custom-operation guide](custom-operations.md#scientific-workloads-and-decimal-inputs)
explains exact decimal inputs and retained histories. An opaque custom operation
can add an [optional Taylor rule](custom-operations.md#optional-taylor-rules)
through the public authoring interface; the current typed adapter supports
single-output producers.

### Beam equation and operator cost

[taylor_pinn.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/taylor_pinn.rs) computes a tanh network's Taylor coefficients along the input
direction at every collocation point with one `taylor_graph_with` call.
`beam_objective` uses `24 * c_4` for the interior equation
`u'''' = (2 pi)^4 sin(2 pi x)` and `c_0` and `2 * c_2` for the two end
conditions. The default optimizer is F64 AdamW.

To adapt the example, start with `beam_network`, `beam_field`, `beam_objective`
and `main` above `// Boilerplate`. In the same file, `verify_derivatives`
checks the coefficients of `sin(2 pi x)` against their closed form and the
network's fourth derivative against repeated JVP and finite differences.
`benchmark_operators` times Taylor and repeated JVP before training.
`TAYLOR_PINN_JET_BUDGET_GIB` (default 4) limits the repeated-JVP timings.
Set it to `0` to skip those timings without skipping the derivative checks.

From the checkout, run on CPU or, after [native setup](../getting-started/scientific-examples.md#native-build-prerequisites),
CUDA:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example taylor_pinn
CLUMSY_DEVICE='cuda(0)' cargo run --release --locked -p clumsy-tensor \
  --features cuda --example taylor_pinn
```

The bounded [CPU Newton–CG example](../training/optimizers.md#beam-pinn-application)
checks optimizer composition; it does not qualify PDE solution accuracy.
Taylor and repeated-JVP cost depends on order, shape, retained history and the
execution owner. Use the example's timing and peak-memory output to measure
your workload, including launch overhead for small GPU batches.

## Decimal Li example

The [shared workload](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/decimal_li.rs)
constructs log-xi with ordinary Tensor operations:

\[
L(s)=\log\Gamma(1+s/2)-\frac{s}{2}\log\pi
     +\log1p\!\left((s-1)Z(s)\right),\qquad
Z(s)=\zeta(s)-\frac1{s-1}.
\]

In the [definition of xi](https://dlmf.nist.gov/25.4.E4), the
[Gamma recurrence](https://dlmf.nist.gov/5.5.E1) combines `s*Gamma(s/2)/2` into
`Gamma(1+s/2)`. [Zeta's pole](https://dlmf.nist.gov/25.2) at one has residue one, so
`(s-1)*zeta(s) = 1 + (s-1)*Z(s)`. The directly deflated zeta primitive evaluates
the analytic remainder `Z` at one before multiplication and `log1p`; xi(1) is 1/2.

Seeds `[1,0,...]` describe the formal input path `s(t)=center+t`. At center one,
the output is `L(1+t)=sum(c_k*t^k)` with `c_k=L^(k)(1)/k!`, so coefficients
already include the factorial division. The [Li derivative definition](https://arxiv.org/abs/math/0404394)
gives `lambda_n = sum_{k=1}^n k*binomial(n,k)*c_k`. Repeated adjacent Tensor
additions apply these Pascal weights and retain coefficient history; the shared
code comments show the first three Li coefficients. Li and Keiper conventions differ
by `Li_n = n * Keiper_n`.

Both decimal widths run this expression. F32/F64 have
[CPU log-Gamma rules](special-functions.md#floating-gamma-on-cpu) but lack the
deflated-zeta coefficients it also needs.

```sh
cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --example decimal_li \
  -- 128 cpu 4 full
```

Entry point: [decimal_li.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/decimal_li.rs).

Arguments are `[128|512] [cpu|cuda|hip] [order] [full|prefix]`. CPU is the default.
The repository's CUDA/HIP family catalogues do not export decimal entries, so
use `cpu`; selecting a native device without compatible external kernels returns
a missing-kernel error.
Both modes compute the same selected prefix, `lambda_1` through `lambda_order`,
with retained history. `prefix` accepts orders 1–128 and stops after reporting
these values. `full` accepts 1–127 and adds a detached-value comparison and a
derivative of the final transform with respect to its center. Here full means
these additional checks at the requested order, not evaluating every supported order.
The derivative moves the expansion center with the Li index held fixed; since
`d c_k(center)/d center = (k+1)*c_(k+1)(center)`, it consumes one more
special-function order. These limits describe supported requests, not a guarantee
of equal accuracy or cost at every order.

### Accuracy policy

The CPU Li example is verified at order 20 for **both DECIMAL128 and DECIMAL512**
under the application gate. That gate requires half the dtype's available
decimal precision for Li values, xi(1) and the retained derivative. The checker
reports intermediate log-xi accuracy and a stricter diagnostic profile separately.

| Dtype | Stored decimal digits | Application relative-error gate | Strict diagnostic gate |
| --- | ---: | ---: | ---: |
| DECIMAL128 | 28 | 1e-14 | 1e-20 |
| DECIMAL512 | 144 | 1e-72 | 1e-136 |

Cancellation can make the relative error of a small intermediate coefficient
much larger than its contribution to the final Li transform. Check the final
Li values and retained derivative independently rather than inferring their
accuracy from the worst intermediate relative error. Application acceptance
does not imply that every intermediate meets the stricter diagnostic gate.

### Reproduce the checks

The full checker supports P4, P8 and P20 using committed independent Arb
fixtures. It is a [manual-only accuracy check](../development/testing.md#manual-only-expensive-checks):
first uncomment the `#[clumsy_compute_macros::test]` registration on `cpu` in
`clumsy-tensor/tests/big_decimal_li_native.rs`, then select that exact entry:

```sh
mkdir -p target/decimal-li
CLUMSY_LI_WIDTH=512 CLUMSY_LI_ORDER=20 CLUMSY_LI_PREFIX=0 \
CLUMSY_LI_ACCURACY=application CARGO_TARGET_DIR="$PWD/target" \
cargo test --release --locked --offline -j 2 -p clumsy-tensor \
  --no-default-features --test big_decimal_li_native \
  -- --exact cpu --nocapture \
  > target/decimal-li/cpu512-p20.log 2>&1

python3 tools/verify-decimal-li-fixture.py \
  target/decimal-li/cpu512-p20.log \
  clumsy-tensor/tests/fixtures/big_decimal_li20_512.json \
  --output target/decimal-li/cpu512-p20-audit.json
```

For DECIMAL128, set `CLUMSY_LI_WIDTH=128`, use `big_decimal_li20_128.json`
and give the log and audit files distinct names. Confirm that the named test ran,
and comment its registration back out before running the general matrix.
Both commands return zero when application acceptance succeeds. Set
`CLUMSY_LI_ACCURACY=strict` to select the stricter profile as the exit criterion.
Both profiles remain in every result. The Python tool recomputes errors from
exact integer coefficient/scale pairs with rational arithmetic and accepts
full reports only.

The workload checks recorded/detached agreement, tracking state, scalar
dtype/shape/owner, and preservation of returned values, center and seeds. Its
seeds are constant; trainable-seed and checkpoint contracts have their own tests.
The separate `big_decimal_li` CPU test retains its focused P4 scalar anchors.
Normal checking needs no reference-generation library. To regenerate P20 fixtures
in an environment with python-flint and the generator's MPFR dependency:

```sh
python3 clumsy-compute/tests/big_decimal_li_arb.py --order 20 \
  --output-dir clumsy-tensor/tests/fixtures --check
```

### Higher orders and native scope

The order-100 run demonstrates that a user-written scientific expression can be
evaluated through the library's Taylor mode. It is a capability showcase with
workload-dependent speed and error, not a requirement to optimize Li or recover
every stored digit. The intended extension path is to reuse the Tensor expression,
change the scientific model, and add operation rules where needed. The established
P4/P8/P20 checks and their accuracy gates remain separate regression coverage.

Save the [decimal_li.rs example's](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/decimal_li.rs) report to inspect its coefficients:

```sh
mkdir -p target/decimal-li
cargo run --release --locked --offline -j 2 -p clumsy-tensor \
  --no-default-features --example decimal_li \
  -- 512 cpu 100 prefix > target/decimal-li/li100.log
```

An optional numerical check compares a selected Li value against
[Johansson's published reference intervals](https://fredrikj.net/math/hurwitz_zeta.html).
`--digits` sets the requested relative-error bound for that check:

```sh
python3 clumsy-tensor/examples/verify_decimal_li.py \
  target/decimal-li/li100.log --digits 72
```

That verifier needs network access and Python 3.11+, but no extra Python package.
It checks one selected coefficient; it does not qualify every coefficient or the
retained derivative of a whole high-order run. Matching leading digits and a
required relative-error bound are different measurements.

For the longer order-127 prefix showcase, run the same
[decimal_li.rs example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/decimal_li.rs):

```sh
mkdir -p target/decimal-li
cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example decimal_li \
  -- 512 cpu 127 prefix > target/decimal-li/li127.log
python3 clumsy-tensor/examples/verify_decimal_li.py \
  target/decimal-li/li127.log --order 127
```

`prefix` does not request the extra retained derivative; `full` does. Use the
verifier's explicit `--digits` argument to choose a required relative-error bound.

The expression uses generic Tensor arithmetic and special-function Taylor
rules at DECIMAL512's 144-digit precision; the final binomial transform is the
Li-specific step. Arb computes these coefficients much faster with a dedicated
algorithm. A finite positive prefix proves nothing about the Riemann hypothesis;
the example demonstrates how the same autodiff machinery composes a different
scientific calculation.

Decimal Tensor kernels are host-only; see
[build configuration](../kernels/build-configuration.md). These CPU recipes do
not require device images.

## Repeated-JVP coefficient extraction

`autograd::jet` and `jet_graph` return normalized coefficients of a function
along a polynomial input path. They compose existing JVP rules with a private
scalar parameter; they do not change the derivative engine or add specialized
jet propagation.

For each input, supply the coefficients in
`x_i(t) = x_i + a_i,1*t + ... + a_i,P*t^P`. The returned coefficient of order
`k` is `b_k = (d^k/dt^k f(x(t)) at t=0) / k!`.

## Arguments and result order

Supply one coefficient list per primal, with the same requested order `P`.
`coefficients[i][k-1]` is the ordinary coefficient of degree `k` for input
`i`. The result has `P+1` rows: `result[k][o]` is output `o`'s coefficient
of degree `k`, retaining that output's logical shape.

The [`jet` API](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/autograd/jet.rs)
owns the exact signature, tuple validation, dtype/owner requirements,
order-zero behavior and callback contract. Use that reference when building a
generic caller instead of inferring layout from an example.

For `f(x)=x^3` on `x(t)=2+3t+5t^2+7t^3+0t^4`, the output coefficients
are `[8, 36, 114, 291, 537]`. A zero input coefficient does not require the
same-order output coefficient to vanish.

## Coefficient history and later derivatives

`jet` returns detached coefficient tensors. `jet_graph` retains primal and
coefficient history for subsequent differentiation. Coefficients stay fixed
with respect to the private parameter during extraction, while their
dependence on caller variables remains live afterward.

```rust
use clumsy_tensor::{Result, Tensor};
use clumsy_tensor::autograd::{jet_graph, vjp, ConstantOutputs};
use clumsy_tensor::operation::creation::ones_like;

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[2.0f64], &[])?.with_grad()?;
    let zero = Tensor::from_slice(&[0.0f64], &[])?;
    // x(t) = x + t*x; a_1 shares the primal's recorded identity.
    let result = jet_graph(&[&x], &[&[&x, &zero, &zero]],
        ConstantOutputs::Reject, async |p| Ok(vec![p[0].cube().await?])).await?;
    for (row, expected) in result.iter().zip([8.0, 24.0, 24.0, 8.0]) {
        assert_eq!(row[0].as_slice::<f64>()?, [expected]);
    }
    let one = ones_like(&result[1][0]).await?;
    let dx = vjp(&[(&result[1][0], &one)], &[&x], ConstantOutputs::Allow).await?;
    assert_eq!(dx[0].as_slice::<f64>()?, [36.0]);
    Ok(())
}
```

Here the first coefficient is `3*x^3`, whose later derivative is `9*x^2`.
This differs from recursively taking directional derivatives in `x` while
differentiating through an input-dependent direction during each extraction step.

Both helpers record path construction and callback execution even inside
`no_grad`, and restore the surrounding recording mode on return, error or
unwind. Existing missing history is not reconstructed. Constant coefficients
need not be tracked; use `ConstantOutputs::Allow` in a later VJP when such
coefficients should contribute zeros.

## Constants, order zero and capability boundaries

Choose `ConstantOutputs::Allow` deliberately when untracked outputs represent
constants. It cannot distinguish a true constant from an accidentally detached
calculation. Order zero calls the function without checking JVP capabilities;
positive orders require the staged JVP support documented on
[`jet` and `jet_graph`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/autograd/jet.rs).

Automatic Taylor follows active paths from the selected inputs. Repeated-JVP
extraction uses ordinary JVP preflight, which checks all reachable tracked
histories, including unseeded primal/coefficient branches. Unsupported history
can therefore reject a repeated-JVP request even when that branch is fixed
during extraction. No engine silently detaches missing history.

## Cost, checkpoints and limits

Repeated JVP builds a fresh sweep for each order; graph size and replay work can
grow rapidly. Automatic Taylor propagates coefficient series in one graph walk,
but this does not promise kernel fusion or a universal speedup. Compare the
engines using the [transform-cost guide](transform-cost.md).

Returned graph coefficients can retain path and replay-created values.
Detachment shares storage and is not a snapshot: preserve saved values until
their consumers finish. Callback effects are not rolled back on failure.
Numerical zero still participates in ordinary arithmetic, including nonfinite
products; nonsmooth or singular inputs gain no additional accuracy guarantee.

The execution and error contracts belong to
[repeated JVP](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/autograd/jet.rs)
and [automatic Taylor](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/autograd/taylor.rs).
Admitted dtypes do not establish qualification of a native backend or arbitrary
higher-order composition.

## Nonlinear and classifier closure

The [`jet_model` fixture](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/jet_model.rs)
checks scalar series and LayerNorm/RMSNorm classifiers, including checkpoint
replay and later derivatives through live coefficients. Its independent
polynomial/classifier oracles and complete request accounting live with the
test. This is bounded CPU F32/F64 evidence, not a general higher-order model or
native qualification.
