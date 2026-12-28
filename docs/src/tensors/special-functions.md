# Gamma and zeta

For a single Gamma value or coefficient, use a Tensor method. For a range of
coefficients, use `clumsy_tensor::operation::special`. CPU F32/F64 and registered
decimals share the derivative machinery. Numerical leaves, order limits and backend
availability depend on the dtype. Zeta and deflated zeta are decimal-only, so
the [Li example](taylor.md#decimal-li-example) requires a decimal dtype even
though floating log-Gamma is available.

## Floating Gamma on CPU

F32 and F64 support `gamma()`, `log_gamma()`, `digamma()`, `polygamma(n)`,
`log_gamma_coefficient(n)` and `operation::special::log_gamma_coefficients(&x, first, end)`
on CPU.
Both terminal and recorded VJP/JVP rules are available, and their
[automatic Taylor rules](taylor.md) use the same Tensor series composition as
the decimal family.

```rust,ignore
use clumsy_tensor::{Tensor, autograd};

let x = Tensor::from_slice(&[1.5f64], &[])?.with_grad()?;
let y = x.gamma().await?;
let first = autograd::grad_graph(&y, &[&x]).await?;
let second = autograd::grad(&first[0], &[&x]).await?;
```

Normalized log-Gamma coefficients admit forward orders **0 through 16**;
polygamma admits orders **0 through 15**. A subsequent derivative consumes one
more order and reports an error at the ceiling. The floating prefix function
evaluates ordinary coefficient leaves that retain the original input history.
Decimal prefixes additionally share numerical evaluation and saved neighbors,
as described below. Floating Gamma leaves have no native GPU exports.

The floating domain is `x > 0`. NaN, nonpositive values and negative infinity
produce NaN. Positive infinity produces positive infinity for Gamma, log-Gamma
and digamma; higher derivatives approach alternating signed zeros. Ordinary
floating overflow and underflow apply. Negative-real reflection is not admitted.

The [scalar owner](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/math/gamma.rs) delegates Gamma
and log-Gamma values to the existing `libm` implementation. Derivatives use
recurrence shifts to at least 32 and eight Bernoulli terms. F32 derivative leaves
use F64 working arithmetic and one final F32 rounding; F32 Gamma/log-Gamma values
use the F32 library functions. These new numerical leaves use ordinary ordered
arithmetic, while terminal and recorded VJPs share the existing arithmetic recipes.
Direct polygamma applies its factorial scale before inverse powers, preserving
representable derivatives when the corresponding normalized coefficient underflows.

The [scalar checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/tests/float_gamma.rs) use directed
MPFR references at exact binary inputs, independently regenerated at 256 and
512 bits. Relative gates are `2e-6` for F32 and `2e-13` for F64;
log-Gamma and digamma also allow absolute errors of `2e-6` and `2e-14` near their
zeros. High-order nonzero coefficients use relative checks without an absolute
floor. Separate checks cover domain errors, signed zeros, order ceilings,
overflow and a direct polygamma result that survives normalized underflow.

The [Tensor checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/float_gamma.rs) cover Gamma and
log-Gamma Taylor coefficients through order eight, a later center derivative,
original root/seed histories, and detached agreement. This qualification uses
finite moderate centers. Shared floating composition can still overflow or
underflow intermediate normalized coefficients at extreme inputs; it does not
provide the decimal evaluator's certified-rounding contract.

Run both floating test targets on CPU from the checkout root:

```sh
cargo test --release --locked --offline -j 2 -p clumsy-compute -p clumsy-tensor \
  --no-default-features --test float_gamma
```

The Rust tests consume committed reference constants. Regeneration uses
`python3 clumsy-compute/tests/float_gamma_reference.py --check` and the existing
MPFR library binding; it is not a prerequisite for ordinary checking.

## Decimal gamma and zeta

DECIMAL128 and DECIMAL512 expose the following Tensor operations. Their scalar
`BigDecimal<3>` / `BigDecimal<15>` counterparts take a `MathContext` and return
`Result`, for example `x.gamma_with_context(&context)`.

Decimal Tensor work uses CPU execution; see the [autograd guide](autograd.md).
CUDA/HIP family catalogues do not export decimal kernels, as described in
[build configuration](../kernels/build-configuration.md#selecting-device-kernels-for-iteration).

| Tensor method or `operation::special` function | Meaning | Real domain |
| --- | --- | --- |
| `gamma()` | Gamma(x) | x>0 |
| `log_gamma()` | log(Gamma(x)) | x>0 |
| `digamma()` | first derivative of log(Gamma(x)) | x>0 |
| `polygamma(n)` | nth derivative of digamma | x>0; n<=127 |
| `log_gamma_coefficient(n)` | nth derivative of log(Gamma(x)), divided by n! | x>0; n<=128 |
| `zeta()` | Riemann zeta, including continuation below one | x>=0; x!=1 |
| `deflated_zeta()` | zeta(x)-1/(x-1), evaluated directly | x>=0, including x=1 |
| `zeta_coefficient(n,deflated)` | nth normalized derivative of the selected zeta function | same domain; n<=128 |
| `special::log_gamma_coefficients(&x, first, end)` | normalized log-Gamma coefficients first through end, returned together | x>0; first<=end<=128 |
| `special::zeta_coefficients(&x, first, end, deflated)` | normalized zeta coefficients first through end, returned together | same zeta domain; first<=end<=128 |

The scalar evaluator uses directed decimal enclosures, explicit truncation
bounds and increasing guard precision. It returns a rounded value only when
the enclosure certifies that rounding. It reports invalid domains, the raw
zeta pole, precision/order limits, scale overflow or unresolved rounding as
errors. `Unnecessary` accepts exact recognized values and rejects proven
inexact results; unresolved exactness returns `RoundingUncertain`.
The Tensor leaves follow the existing finite-decimal kernel contract: an
arithmetic error traps rather than producing a wrapped coefficient or NaN.
Tensor unary dispatch validates uniform order parameters before allocation or
launch, including generic `apply` and recorded derivative leaves. Terminal
backward also rejects exhausted derivative capacity before writing or launching.
Negative-real gamma reflection and negative-real zeta are outside
this implementation's admitted domain.

CPU leaves use the shared scalar code. Runtime derivative
order and the deflated flag are uniform operation parameters, not separately
exported kernels for every order. Terminal VJP, recorded VJP/JVP/HVP and
[automatic Taylor propagation](taylor.md) share differentiable local leaves.
Later derivatives require remaining order capacity: a request for a derivative
of an order-128 leaf returns an order error. Its forward value remains available.
General Tensor
Taylor composition is separate from a scalar normalized-derivative request;
support for one does not establish throughput or rounding of a long composed
series.

The two range functions return one Tensor per requested degree, preserving the input
shape, dtype, device and configured derivative history. They share recurrence
shifts, logarithms, exponentials and Bernoulli work across degrees. Each degree
still has its own rigorous remainder and rounding decision; a precision retry
rebuilds the entire working prefix. Automatic special-function Taylor rules use
these functions. A retained coefficient reuses its next requested neighbor
for backward and JVP, preserving the arithmetic `(g * C_(n+1)) * (n+1)` and the
neighbor's original input history for later derivatives. Histories attach from
the highest degree downward, with no reference cycle or derivative-request cache.
The final requested degree keeps its ordinary configured unary rule and computes
its next coefficient only when differentiated. A forward prefix ending at 128
therefore does not request degree 129; exhausted derivatives still return their
existing order errors. Numerical-zero cotangents and Taylor seeds retain history.

The scalar `log_gamma_coefficients_into` / `zeta_coefficients_into` APIs accept
caller-owned Memory for strided output and scratch. They publish output only
after all requested coefficients are certified. Allocate `end+1` aligned
`DecimalCoefficientScratch<15>` entries for DECIMAL128 or
`DecimalCoefficientScratch<33>` entries for DECIMAL512, even when `first` is
nonzero; lower degrees are needed by intermediate recurrences. Scratch can be
uninitialized and is overwritten before use. The unsafe API documents required
extents, disjointness and alignment. CPU Tensor kernels allocate the same workspace
per input element and execute that shared numerical body.
CPU range functions return numerical errors through Rust without crossing the
kernel's non-unwinding C ABI. CUDA/HIP Tensor requests fail at missing-kernel
lookup rather than executing decimal arithmetic.

## Current limits

Decimal Tensor execution is CPU-only with the repository's kernel catalogues.
An admitted high-order request does not imply equivalent coverage for every
center, layout, seed path or backend.

`RoundingUncertain` is a stable answer for some arguments, not a transient one:
each width has a largest working precision and never tries more digits.

- Directed rounding has to know on which side of a representable decimal the
  value lies, and returns the error where the value is closer to such a
  decimal than the width can resolve and no bound settles the side. Half-even
  rounding returns the value there. With DECIMAL128 this includes `gamma` and
  `digamma` at tiny arguments (`gamma(1e-200)` is `1e200` less Euler's
  constant), zeta and deflated zeta near zero (`zeta(1e-1000)` is just below
  `-1/2`), high-order coefficients at small arguments, `polygamma` at huge
  arguments (`polygamma(1)` at `1e200` is just above `1e-200`) and deflated
  zeta coefficients of order one and above at large arguments whose pole term
  is a finite decimal (order one at `s=1001` is just below `1e-6`). DECIMAL512
  has more working digits and resolves, for example, `gamma(1e-200)`.
- Next to a zero of the function the result is far smaller than the terms of
  the series behind it, and the fixed coefficient table cannot bound the
  remainder that tightly. At the default 144 digits a DECIMAL512 argument
  within about `1e-132` of the zeros of `log_gamma` at 1 and 2, or within
  about `1e-134` of the zero of `digamma` near 1.4616, returns the error in
  every rounding mode. A context of fewer digits reaches closer: 28 digits
  resolve `log_gamma` to about `1e-142` from 1.
- `Unnecessary` proves an inexact result only from an enclosure that excludes
  the rounded candidate. Where the enclosure ends at a representable decimal,
  as zeta does at 1 for large arguments, it returns `RoundingUncertain` instead
  of `Inexact`.

Zeta and deflated zeta of order zero have no upper argument limit. Above one
zeta exceeds 1 and the deflated form lies between `1 - 1/(s-1)` and 1. The
enclosure is cut at those bounds, and the series is skipped beyond four times
the working digits, where the terms after the first sum to less than the last
working digit, so `zeta(1e1000)` rounds to 1 or to its upper neighbor as the
mode directs.
Coefficients of order one and above, and coefficient ranges that include them,
evaluate `q^-s` and return `ScaleOverflow` where that leaves the exponential's
range: from about s=1.2e9 at 144 digits and s=1.5e9 at 28, although the
coefficient itself stays representable up to about s=7e9.

The reusable fixtures are `big_decimal_special` and `big_decimal_whole_taylor`.
The [decimal Li accuracy policy](taylor.md#accuracy-policy) defines that
application's error gates and strict diagnostics; it does not change the scalar
or whole-Taylor contracts.

## Bernoulli coefficients at wider precision

`clumsy_compute::BernoulliCoefficients<N>` is an allocation-free generator using
only directed BigDecimal arithmetic. The caller supplies two mutable
`BigDecimal<N,i64>` scratch slices and the working precision. Each
`next_bounds()` returns a certified closed interval for `B_(2k)/(2k)!`, starting
with k=1. It does not call zeta, read the cached table, or use floating constants.
The positive tangent recurrence avoids the cancellation of the ordinary
Bernoulli recurrence. Generating K coefficients takes O(K^2) decimal operations
and O(K) scratch. Keep the returned bounds in a reusable preparation/cache
object when many values need them; regenerating them in each Tensor lane would
waste work and stack storage.

```rust,ignore
use clumsy_compute::{BernoulliCoefficients, BigDecimal, MathContext, RoundingMode};
type Work = BigDecimal<255, i64>;
let mut lower = vec![Work::ZERO; 512];
let mut upper = vec![Work::ZERO; 512];
let mut coefficients = BernoulliCoefficients::new(&mut lower, &mut upper, 2400)?;
let target = MathContext::new(2300, RoundingMode::HalfEven)?;
while let Some((lo, hi)) = coefficients.next_bounds()? {
    let rounded = lo.round(&target)?;
    assert_eq!(rounded, hi.round(&target)?); // otherwise retry with more guard digits
}
```

`DecimalSpecialFunctions<A>` consumes generated coefficients in the same
gamma/zeta algorithms. Construct it with the two scratch slices, then call
`workspace.gamma(x, &context)`, `workspace.zeta(x, &context)` or the corresponding
derivative methods. Result width N may be any N<=A. The workspace length bounds
available Bernoulli terms; the certified remainder determines how many are
needed. Prefixes are reused while working precision is unchanged and rebuilt
when a precision retry needs tighter bounds.

The current registered gamma/zeta Tensor kernels use a 320-coefficient,
324-digit certified cached prefix. The generic generator and scalar workspace
support larger counts and precision independently of that cache. Adding a wider
Tensor dtype still needs its arithmetic, guard-width, native storage and
workspace-plumbing registration. The scalar coefficient source itself has no
per-width registration or fixed table-size requirement.

## Numerical methods and references

Gamma uses recurrence shifts and the [DLMF 5.11](https://dlmf.nist.gov/5.11)
Stirling expansions. Higher derivatives use the positive-real Hurwitz remainder
bound in [Nemes (2017), Theorem 1.3](https://pmc.ncbi.nlm.nih.gov/articles/PMC5549576/).
Zeta uses Euler–Maclaurin summation and coefficientwise remainder bounds from
[Johansson's final manuscript](https://fredrikj.net/math/hurwitz_zeta.pdf),
equations 5–13 and Theorem 1. Near the pole, the deflated integral is an entire
exponential-moment series. Far above the pole it uses the stable exponential
quotient, avoiding a large alternating sum.

Within one log-Gamma or zeta evaluation, `LogarithmCache` lazily reuses the
complete directed bounds for `ln(2)` and `ln(5/4)` needed by logarithm range
reduction. It retains only successful evaluations and is recreated whenever
working precision changes. Standalone logarithms retain their existing supplier;
rounding, remainder bounds and arithmetic order are preserved. The cache is
local to that evaluation and working context.

The bootstrap uses the tangent/Bernoulli identity in
[Brent and Harvey (2013)](https://maths-people.anu.edu.au/~brent/pd/rpb242.pdf),
equation 14, with a positive coefficient recurrence derived from
`d(tan(z/4)/4)/dz = 1/16 + (tan(z/4)/4)^2`.
These are original implementations of published mathematical methods.
The independent scalar fixtures use FLINT/Arb intervals at two successful
precisions and MPFR cross-checks; the production recurrence is not their oracle.

The `big_decimal_special` CPU Tensor integration test registers `cpu128` and
retains `cpu512` as a [manual-only expensive check](../development/testing.md#manual-only-expensive-checks)
with its test-registration attribute commented out. Select
`CLUMSY_SPECIAL_AD_ORDER=<base order>` alongside its function, phase and AD-stage
selectors. The order selector applies to derivative fixtures; it requires the
derivative phase or the complete matrix. Selections with no
matching cases fail. These selectors do not change numerical tolerances.
