# BigDecimal scientific execution

For shared derivative APIs and runnable examples, start with
[autograd](../tensors/autograd.md#higher-order-derivatives-and-examples) and
[the Taylor/Li guide](../tensors/taylor.md#decimal-li-example). Current decimal
execution is CPU-only with the repository's kernel catalogues. Shared arithmetic,
NN, optimizers and transform admission remain available, but CUDA/HIP family
builds do not export decimal entries. Missing native entries fail at lookup;
see [build configuration](../kernels/build-configuration.md).
To separate arithmetic rounding from timestep error, [compare all three CPU precisions on the same Verlet rollout](../getting-started/scientific-examples.md#compare-cpu-precisions-at-a-fixed-timestep).

The registered decimal names describe the **complete stored value**, including
its I32 decimal scale.

| Dtype | Rust value | Signed coefficient | Scale | Stored bytes | Default significant digits |
| --- | --- | --- | --- | --- | --- |
| `DType::DECIMAL128` | `BigDecimal<3>` | 96 bits | 32 bits | 16 | 28 |
| `DType::DECIMAL512` | `BigDecimal<15>` | 480 bits | 32 bits | 64 | 144 |

Both use half-even rounding. The type's natural alignment remains four bytes.
An allocation aligned to 16 bytes retains that alignment at every element
offset because both strides are multiples of 16. This prepares ordinary
vector-sized transfers; it does not establish a new shared-memory staging
kernel or a measured throughput gain.

The earlier experimental Decimal512 registration used `BigDecimal<16>`,
68 bytes and 153 digits. Its kernel parameter ABI and serialized raw bytes are
not interchangeable with this registration. Generic `BigDecimal<16>` arithmetic
remains available; the runtime Tensor catalogue now registers three and fifteen
coefficient limbs.

See [Adding a BigDecimal width](adding-bigdecimal-widths.md) for the complete
registration and alignment checklist, and
[Completing higher-order differentiation](higher-order-differentiation.md) for
derivative contracts and the remaining boundaries.

## Numerical contract

Ordinary addition, subtraction, multiplication, division, negation and absolute
value use `BigDecimal::default_context()`. Assignment operators use the same
arithmetic. Context-taking methods retain explicit precision and rounding.
Construction, identity, copy, comparison and selection preserve every
representable stored coefficient digit.

The default precision is the number of significant decimal digits safely
available across the signed coefficient range. A particular coefficient can
store an extra digit, so arithmetic such as addition of zero may round it.
The scalar `exact_*` methods preserve all digits when the exact result fits.
For example, `one.exact_div(three)` returns `Inexact`, whereas
`one.try_div(three)` returns the same rounded quotient as `one / three`.

Each supported primitive follows its stated rounded operation. Square uses one
rounded multiplication. Cube uses a rounded square followed by a rounded
multiply, rather than one rounding of the exact cubic. Wider reductions and GEMM have
their own accumulation contracts below.

Correct primitive rounding is distinct from a guarantee on every digit of an
arbitrary composed scientific calculation. Conditioning, accumulated roundoff,
finite accumulation capacity and discretization must be assessed separately.
The scientific tests use independently constructed finite-polynomial values and
explicit absolute error bounds.

For a correctly rounded scalar operation using half-even mode at precision `p`,
let `z` be its nonzero exact result and define `e=floor(log10(abs(z)))`. One output ULP is
`10^(e-p+1)`; correct rounding bounds the absolute error by half that spacing.
The corresponding uniform relative bounds are `5e-28` for DECIMAL128 and
`5e-144` for DECIMAL512. These are single-operation bounds on the stored input
values. Relative error at exact zero is undefined, and an explicit arithmetic
failure is not a lower-accuracy result.

The implementation is finite-only. Division by zero and unrepresentable
coefficient/scale results remain failures. Ordinary operators use always-enabled
panic/trap paths; essential validity does not depend on debug assertions.
Binary imports instead return an indexed nonfinite-conversion error
without poisoning subsequent work.

## Context-aware constants

The scalar type provides context-taking constants for every valid compile-time
limb count and either signed scale type:

```rust
use clumsy_compute::{BigDecimal, MathContext, RoundingMode};

let context = MathContext::new(50, RoundingMode::HalfEven)?;
let pi = BigDecimal::<15>::pi(&context)?;
let half_pi = BigDecimal::<15>::frac_pi_2(&context)?;
let logarithm_of_two = BigDecimal::<15>::ln_2(&context)?;
```

Available getters are `pi`, `tau`, `frac_pi_2`, `frac_pi_4`, `e`,
`ln_2` and `ln_10`. Each returns `Result<Self, DecimalError>` and rounds
the mathematical constant once to the requested context. Pi-derived getters
apply their rational factor to the enclosure before rounding; multiplying an
already rounded pi is not their implementation. `Unnecessary` returns
`Inexact` for these irrational constants. Invalid destination precision is
rejected first.

The public getter is generic independently of Tensor dtype registration.
For example, `BigDecimal::<63>::pi` can use a 500-digit context; its fixed
coefficient supports that precision without registering another Tensor width.
`BigDecimal::<N, i64>` exposes the same getters and supplies the working
constants used by elementary evaluation. The destination remains a fixed-size
value; requesting more digits requires a sufficiently wide compile-time `N`.

The implementation first uses a read-only prefix containing 324 certified
fractional digits of each of pi, e, ln(2) and ln(10), stored in base-10^9 U32
chunks. A prefix represents a floor and its upper neighbor, not a rounded
constant treated as exact. A caller loads only the portion needed for its
context. Both interval endpoints must round to the same answer.

If the cached prefix cannot settle the request, integer-only generation uses
the existing four-coefficient-width scratch. Machin's arctangent formula
generates pi; positive atanh series generate ln(2)/ln(10); the factorial
series generates e. All quotient directions and omitted tails are bounded.
The decimal grid grows adaptively up to `3*max_precision()+4` fractional
places, with checked carries. This fallback introduces no heap allocation,
resizable scalar, F64 constant, or MPFR runtime dependency. An unresolved
finite-capacity certification returns `RoundingUncertain`.

The independent fixtures contain 1,372 cases across limb counts 1, 3, 9, 15,
33, 40 and 129, all ordinary rounding modes and small/maximal contexts.
Each runs with both I32 and I64 scales, for 2,744 value comparisons. The
40- and 129-limb maximal contexts exercise generation beyond the cache;
the latter has 1,242 significant digits. These standalone-width tests run on
CPU; Tensor trig qualification exercises working constants for the registered
Tensor widths.

### Regenerating cached constants

`xtask math-constants` generates the decimal prefixes with the
independent Clumsy integer interval calculator. It does not call the decimal
getters or use an old prefix as numerical input. Multiplying both enclosed
endpoints by the decimal scale must produce the same integer floor before a
prefix is emitted.

```sh
cargo --offline xtask math-constants --check
cargo --offline xtask math-constants --decimal-digits 325
cargo --offline xtask math-constants --decimal-digits 325 --check
```

The example requests 325 fractional digits and stores 333, rounding up to
complete nine-digit chunks. Use the same options when checking a nondefault
table. Running without options regenerates the default 324-place prefix.
Increase `--precision-bits` when endpoint agreement requires more binary
working precision. The host generator currently has a fixed 4,096-limb
working capacity and rejects requests it cannot hold or certify; this CLI
option is configurable, not unlimited.

In `--check` mode, the command also runs the exact-rational Bernoulli generator
with Python 3 (`CLUMSY_TEST_PYTHON`, or `python3`). It verifies all 320 coefficient
exponents and all 36 base-10^9 chunks per coefficient: a full 324-significant-digit
prefix, including the digits beyond the Rust bootstrap cross-check. The checker
compares values and declaration dimensions, so Rust formatting is immaterial;
a mismatched value fails without rewriting the cache. `--decimal-digits` controls
the other decimal constants, not this fixed-size Bernoulli table.

## Certified elementary functions

Import `clumsy_compute::DecimalElementary` to use the registered elementary methods.
The registered widths provide scalar `recip`, `rsqrt`, `log1p`, `log2`, `log10`, `sin`, `cos`,
`asin`, `powf`, `sqrt`, `cbrt`, `ln`, `exp`, `exp2`, `expm1`, `tanh` and `tanh_slope`, with
corresponding `*_with_context` methods. Tensor exposes `recip()`, `rsqrt()`,
`log1p()`, `log2()`, `log10()`, `sin()`, `cos()`, `sqrt()`, `cbrt()`, `log()`, `exp()`, `exp2()`, `expm1()`,
`powf(p)`, `apply(Asin)`, configured `Recip`/`Rsqrt`/`Sqrt`/`Tanh` and
`apply(clumsy_compute::ops::TanhSlope)`. Both decimal Recip/Rsqrt/Sqrt policies
and both decimal Tanh variants use certified evaluation; primitive
configuration and arithmetic stay unchanged. See also [activations and statistics](#activations-and-statistics).

Each successful scalar result is correctly rounded at the requested precision
and rounding mode. Half-even remains the default. All seven ordinary rounding
modes are supported. Recip uses exact division/remainder arithmetic; Sqrt,
Rsqrt and Cbrt use integer root/remainder constructions. The interval-certified functions
increase working precision and accept a result only when both inward-rounded
endpoints agree. `RoundingMode::Unnecessary` accepts Recip/Sqrt/Rsqrt/Cbrt
results exactly representable at the requested precision, exact integer
Log2/Log10 answers, exact Exp2 and Powf results that fit that context, `log(1)`
and the existing exact zero-input identities; it rejects inexact results.

The registered interval, Sqrt and Rsqrt evaluators use the following work values.
Cbrt uses separate 10/46-limb scratch as described below. Generic Recip instead
uses the existing decimal division scratch.

| Stored width | Working coefficient / scale | Maximum working digits | Default output digits |
| --- | --- | --- | --- |
| DECIMAL128 | `BigDecimal<9, i64>` | 86 | 28 |
| DECIMAL512 | `BigDecimal<33, i64>` | 317 | 144 |

Raw coefficients widen exactly before taking their magnitude, including the
stored signed minimum. A positive expm1 series uses exact power-of-two argument
reduction, a proved remainder bound, directed arithmetic and repeated
`u * (u + 2)` reconstruction. Exp, signed expm1, tanh and its slope are
derived from that enclosure. Directed saturation retains the correct neighbor
of one or minus one.

For square root, if a positive input is `c * 10^-s` with `d` coefficient
digits, let `e=floor((d-1-s)/2)` and `K=p-e`. The exact integer root of
`floor(c * 10^(2*K-s))` has `p+1` digits. Its square remainder and any
discarded input digits provide an exact sticky bit for one final rounding.
The radicand needs at most `2*p+2` digits: 58 and 290 for the registered
widths, within their 86- and 317-digit working capacities. The rescale work is
bounded by coefficient precision, including at both I32 scale endpoints.
Every finite nonnegative input has a representable rounded square root;
there is no uncertain-convergence exit in this path.

Logarithm evaluates `2*atanh((x-1)/(x+1))` directly for inputs in `[0.5,2]`.
Directed subtraction encloses the numerator, preserving tiny differences from
one when they fit the working precision. Other inputs use exact decimal
normalization and at most three directed halvings. Each bound is rounded outward;
the subtraction and halvings are exact only when their results fit.
The reconstruction uses freshly enclosed `log(2)` and `log(5/4)`, with
`log(10)=3*log(2)+log(5/4)`. The positive odd-power series has ratio at most
`1/9`; twice the first omitted term bounds its tail. Work depends on precision,
not the magnitude of the stored exponent. No F64 constant or rounded logarithm
subtraction supplies the near-one result.

Sine and cosine use radians. For magnitudes at most one they evaluate a
directed alternating series directly. Larger inputs are reduced by pi/2 using
working-precision downward/upward constants. Both quotient bounds must select
the same nearest integer before its low two bits determine the quadrant.
The quotient stays wide, including when it exceeds I64. Directed product and
subtraction bounds then enclose a remainder within [-1,1].

The local sine is evaluated as `r*sinc(r)`; this retains small input and
near-root scales. Cosine and sinc use decreasing alternating terms, with the
known sign and magnitude of the first omitted term bounding the tail.
Sign and quadrant transformations apply to the interval before final rounding.
An unresolved quadrant, remainder, or output sign retries at higher working
precision; an interval touching zero never enters inward endpoint rounding.

The required reduction precision grows with angle magnitude and cancellation
near a root. The current work widths certify the fixture angles `1e40` at
28 digits and `1e150` at 144 digits. The larger fixture angles `1e70` and
`1e250` succeed at seven requested digits but return `RoundingUncertain`
at their respective default precisions. This is a finite-work certification
boundary, not a mathematical domain restriction or a hardcoded angle cutoff.
I32 minimum-scale inputs fail promptly without traversing billions of digits.

`sin(0)` is exact zero and `cos(0)` is exact one. For a tiny stored nonzero
input, a directed result may require a scale beyond I32 even though half-even
rounding succeeds; that case reports `ScaleOverflow`.

`sqrt(0)` and `log(1)` are exact zero. Negative square-root inputs and
nonpositive logarithm inputs return `DecimalError::Domain` from context APIs.
The finite dtype has no NaN or infinity value. Square-root derivatives at zero
are singular and follow the ordinary division-by-zero failure path.

For the interval-based functions, fixed guard capacity is not a proof that every representable input succeeds.
A context-taking method returns `DecimalError::RoundingUncertain` if the
available precision cannot certify a result. Unrepresentable coefficient or
scale results also fail; a nonzero result below the stored range is not silently
flushed to zero. The ordinary scalar/Tensor operations use the existing
always-enabled panic/trap failure path, not structured propagation of
`DecimalError` through a kernel's C ABI.

The derivative rules preserve small tails independently of a rounded primal.
Tanh uses a separately evaluated slope,
`4*q/(1+q)^2` with `q=exp(-2*abs(x))`; subtracting the square of a rounded
tanh from one would lose that slope when tanh rounds to one. Expm1 differentiates
through exp directly, so a primal rounded to minus one can still have a nonzero
derivative. TanhSlope itself has the recorded derivative
`-2*tanh(x)*tanh_slope(x)`.

Square root uses `seed / (2 * saved_output)` and logarithm uses `seed / input`.
Their graph rules retain the actual saved output/input and incoming seed.
Sine uses `seed*cos(input)` and cosine uses `seed*(-sin(input))`.
Their opposite function is evaluated at the actual input, retaining a nonzero
slope even when a near-extremum primal rounds to one or minus one.
These composed derivatives round at each arithmetic operation; scalar correct
rounding does not make a derivative or Taylor coefficient a single rounded result.

Except for real powers and arcsine, the listed registered elementary operations
support terminal and graph VJP, JVP and automatic Taylor.
Taylor degree factors and divisors are exact decimal integers. Returned
derivative graphs and supplied coefficient/seed histories remain differentiable.
These are real-operation derivatives evaluated using rounded decimal
arithmetic, not derivatives of the representation's rounding map.

### Real powers and arcsine

Use `x.powf(p).await?` with a same-width Decimal constant, or
`x.map_binary(&p, &Powf).await?` with broadcastable Decimal tensors. Both
round the real power once, unlike `powi`'s separately rounded products.
`0^0` is one. A negative exponent at zero gives `DivisionByZero`; a negative
base requires an integral exponent or gives `Domain`. For checked scalar
evaluation use `x.powf_with_context(p, &context)`.

The reduced denominator of a decimal exponent has only factors two and five.
Exact roots and integer products resolve terminating values and rounding ties.
Otherwise the evaluator encloses `exp(p * ln(abs(x)))` at increasing working
precision, restoring the sign from the original exponent before rounding.

`x.apply(Asin).await?` returns the principal angle in radians. The checked
`x.asin_with_context(&context)` returns `Domain` outside `[-1, 1]`.
For `a = abs(x)` above one half, the evaluator uses
`pi/2 - 2*asin(sqrt((1-a)/2))` with exact subtraction and directed square
roots, keeping the series argument at most one half even at the endpoints.

As in F64, only the fixed-exponent form supports differentiation. It retains
the base and seed for [higher derivatives](../kernels/unary-backward.md#power-boundaries-and-approximation),
not an automatic Taylor rule. Decimal scalar exponents have no capture codec.
Tensor-exponent `Powf` and `Asin` record capture but reject tracked inputs.
Recompute their directed MPFR references with
`python3 clumsy-compute/tests/big_decimal_power_mpfr.py`.

### Activations and statistics

Use `x.sigmoid()`, `x.silu()`, `x.elu(alpha)`, `x.gelu()`, `x.gelu_erf()`,
`x.erf()` or `x.normcdf()` on CPU with either Decimal width. Each returns a
future and preserves shape and dtype. The ELU constant must match the input
width. All these operations record capture except ELU: the scalar codec cannot
store a Decimal alpha.

Both `Native` and `Accurate` sigmoid and SiLU use the same certified Decimal
evaluation. GELU variants select different functions. `gelu_erf()` computes
`x * Phi(x)` (Full); `gelu()` follows the configured default (Tanh in source).
Use `x.apply(Gelu::new(GeluVariant::Quick))` for `x * sigmoid(1.702*x)`.
The Tanh formula uses the exact decimal cubic coefficient `0.044715` and a
directed enclosure of `sqrt(2/pi)`. Gates and products round together once.
The Gaussian functions evaluate small tails directly, including when `erf`
at the corresponding argument would already round to minus one.

For checked scalar results import `DecimalElementary` and call
`sigmoid_with_context`, `silu_with_context`, `elu_with_context`,
`gelu_with_context`, `erf_with_context` or `normcdf_with_context`. Pass alpha
or `GeluVariant` before the context. A nonzero tail outside the scale range
returns `ScaleOverflow`, not zero. Default Tensor arithmetic panics on
numerical failure.

Use detached backward for first derivatives or retain a VJP or JVP graph for
higher derivatives. These operations do not support automatic Taylor.
ELU selects unit slope at zero.
Logistic slopes use `sech²(x/2)/4` to retain saturated tails and small
curvatures near zero. Derivative intermediates round at the input width and must
fit its scale range. Regenerate the independent value, slope and curvature
references with `python3 clumsy-compute/tests/big_decimal_activation_mpfr.py --write`.

### Square-root and logarithm references

The MPFR generator imports exact stored inputs with directed rounding and
certifies the rounded decimal answer from both bounds. Exact rational square
roots provide an independent check. The fixtures include rounding modes,
halfway roots, carry boundaries, values around one and scale endpoints.
Recompute their references without modifying them:

```sh
python3 clumsy-compute/tests/big_decimal_sqrt_log_mpfr.py --limbs 3
python3 clumsy-compute/tests/big_decimal_sqrt_log_mpfr.py --limbs 15
python3 clumsy-tensor/tests/big_decimal_sqrt_log_ad_mpfr.py --limbs 3
python3 clumsy-tensor/tests/big_decimal_sqrt_log_ad_mpfr.py --limbs 15
```

Correct rounding of a scalar primitive does not make a composed derivative
correctly rounded. Singular derivatives and invalid domains retain the scalar
error contract.

### Trigonometry references

The trigonometric oracle encloses exact stored inputs with directed MPFR
bounds and uses a unit Lipschitz bound for Sin/Cos rather than assuming
monotonicity across an interval. Fixtures include tiny values, quadrants,
pi-derived landmarks, large-angle reduction and scale endpoints. Requests
whose phase cannot be certified retain the documented error behavior.

```sh
python3 clumsy-compute/tests/big_decimal_constants_mpfr.py
python3 clumsy-compute/tests/big_decimal_trig_mpfr.py --limbs 3
python3 clumsy-compute/tests/big_decimal_trig_mpfr.py --limbs 15
python3 clumsy-tensor/tests/big_decimal_trig_ad_mpfr.py --limbs 3
python3 clumsy-tensor/tests/big_decimal_trig_ad_mpfr.py --limbs 15
```

## Reciprocal, reciprocal square root and Log1p

`BigDecimal<N,S>::recip_with_context` uses the existing decimal division
contract: divide exact one by the input, retain a guard digit and the exact
remainder, then round once. This scalar method is generic; Tensor registration
remains DECIMAL128/DECIMAL512.

The registered `rsqrt_with_context` methods compute a scaled integer quotient
and its integer square root directly. For `x=c*10^-s`, `d=digits(c)` and
requested precision `p`, choose `t=p+floor((d-1-s)/2)+1`. Compute
`Q=floor(10^(s+2t)/c)` with its exact remainder, then `r=isqrt(Q)`.
The result is `r*10^-t` with sticky information from either nonzero remainder
or `r*r != Q`. One final rounding handles directed modes, exact ties and
`Unnecessary`. The numerator uses the existing four-width magnitude scratch;
the quotient needs at most `2p+3` digits, fitting the existing guard widths.
The raw stored scale cancels out of the power-of-ten work.

This is distinguishable from a composition of destination-rounded operations:
at precision two, `rsqrt(1.5625)` is exactly `0.8`; rounded Sqrt followed by
Recip produces `0.83` under half-even rounding.

`log1p_with_context` preserves the original signed input. For `|x|<=1/2`,
it encloses `2*atanh(x/(2+x))` using directed arithmetic and the positive
odd-power series shared with Log. The strict inequality `ln(1+x)<x`
refines the upper endpoint, allowing directed rounding to resolve tiny inputs
such as `+/-1e-1000`. Outside that interval, it bounds `1+x` and applies
the monotone logarithm to both endpoints; near `-1`, range reduction avoids
a slowly converging small-input series.

| Function | Finite input domain and errors |
| --- | --- |
| Recip | Nonzero signed inputs; zero returns `DivisionByZero`; scale overflow remains explicit |
| Rsqrt | Positive inputs; zero returns `DivisionByZero`, negative input returns `Domain` |
| Log1p | `x>-1`; other inputs return `Domain`; zero is exact, other valid inputs reject `Unnecessary` |

Context precision is validated before identity/domain handling. Log1p uses the
existing certification retry policy and returns `RoundingUncertain` if fixed
guard capacity cannot choose one result. At the smallest stored magnitudes,
nearest Log1p may return the input while a directed neighbor needs an
unrepresentable scale and returns `ScaleOverflow`.

### Derivatives and Taylor histories

Terminal and graph derivatives share their decimal grouping:
Recip uses `-(g*y)*y`; Rsqrt uses `((-0.5*g)*y)/x`, with an exact decimal
half; Log1p uses `g/(1+x)`. The actual input and saved output remain tracked.
A Log1p denominator that rounds to one still retains its addition node, so
nonzero second and later derivatives survive.

For ordinary Taylor coefficients, the recurrences are:

```text
Recip: y_k = -sum(x_j*y_(k-j), j=1..k) / x_0
Rsqrt: y_k = -sum((2k-j)*x_j*y_(k-j), j=1..k) / (2k*x_0)
Log1p: y_k = (k*x_k - sum((k-j)*x_j*y_(k-j), j=1..k-1)) / (k*(1+x_0))
```

Integer factors use `degree_scale`, and divisions use the full decimal
contract. Both decimal policy settings use certified Recip/Rsqrt and admit
Taylor. Primitive Approx Recip/Rsqrt retain their rejection; Full primitive
Rsqrt additionally has the direct recurrence. This does not add primitive
Log1p Tensor kernels or change existing primitive forward leaves.

The combined `big_decimal_recip_log1p` scalar/Tensor suites cover all three
operations and both widths. Direct MPFR reciprocal/root/log1p leaves certify
scalar rounding at two working precisions, with independent rational tie
detection and scale normalization. The derivative oracle uses closed real
derivatives, rather than the production recurrences. It checks four derivative
orders, terminal/graph VJP, JVP, HVP, nonleaf seed/direction histories, three
Taylor coefficients and the third coefficient's gradients to its input and
all coefficient producers. Nonzero observations use relative gates
`1e-23`/`1e-139`; zero references must match exactly.

The CPU Tensor suite includes contiguous and offset-strided layouts, empty
tensors and mapped composition at both decimal widths. Scalar tests separately
exercise finite-domain errors.

### Reciprocal and Log1p checks

Independent references use exact stored inputs and require agreement at two
MPFR working precisions. Composed derivative gates are relative `1e-23` for
DECIMAL128 and `1e-139` for DECIMAL512. Structural zeros remain exact; an
expected nonzero result must not pass by rounding to zero. Comparisons account
for the rounding of the exported reference itself.

Check layouts, retained histories, mapped composition and invalid-input
behavior separately. A combined CUDA/HIP host build does not establish
native execution.

## Base-two and base-ten logarithms

The registered `log2_with_context` and `log10_with_context` methods evaluate
positive finite decimal inputs with the same scalar rounding contract and
86/317-digit work limits as Log. Default scalar, Tensor and BatchedTensor
methods use the matching decimal half-even context. Nonpositive inputs return
`Domain` from context methods; invalid context precision is checked first.
An unresolved finite guard interval returns `RoundingUncertain`.

### Exact powers and certified base conversion

For a rational input, a rational base-two or base-ten logarithm must be an
integer: writing the result as a reduced fraction and comparing the prime-two
valuations of the corresponding power equation forces its denominator to one.
Every finite exact result therefore has an exact-power path before interval
evaluation and before rejecting `Unnecessary`.

For `x=c*10^-s`, Log10 removes coefficient factors of ten and accepts an
integer answer only when the remaining coefficient is one. Log2 removes
coefficient factors of five, requires their count to equal `s`, then checks
that the remaining coefficient contains one set bit. These checks inspect the
raw stored coefficient, including its possible extra digit and noncanonical
scale. Their work is bounded by coefficient width, not by the magnitude of
`s`. Exponent subtraction uses I64, including `log10(1e2147483648)`.

The exact integer answer still rounds through the requested context.
For example, `log10(1e125)` rejects `Unnecessary` at precision two, whereas
`log10(1e1000)` succeeds at precision one. Non-power inputs have irrational
results and reject `Unnecessary`.

Other inputs use the existing directed natural-log enclosure divided by
working-precision directed `ln_2` or `ln_10` bounds. Denominator endpoint
choices reverse when the numerator is negative. Near one, the existing exact
subtraction retains the small logarithm. The destination is rounded only after
the resulting strict bounds agree; it is not obtained by composing two
already rounded destination values. At precision three and half-even:

| Input | Certified operation | Destination-rounded Log / constant |
| --- | --- | --- |
| `log2(3)` | `1.58` | `1.59` |
| `log10(3)` | `0.477` | `0.478` |

### Derivatives and retained coefficients

For base `b`, terminal and graph VJP both use `(g/x)/ln(b)`, with the matching
certified default-context decimal constant. The two-division grouping keeps
the original input and incoming seed tracked. An exact zero or integer primal
has the same nonzero derivative history as any other positive input.

The direct ordinary-Taylor recurrence follows `x*y'=x'/ln(b)`:

```text
y_k = (k*x_k/ln(b) - sum((k-j)*x_j*y_(k-j), j=1..k-1)) / (k*x_0)
```

Degree factors use exact decimal `degree_scale`; the base constant is
transported at full stored width on the actual input device. The selected
primal output is degree zero. The original input and all coefficient producers
remain tracked. This adds decimal rules without changing existing primitive
Log, reciprocal/root, FloatExpansion or F32/F64 degree arithmetic.
Composed derivatives and Taylor coefficients retain their ordinary decimal
rounding contract; they are not promised to be once-rounded real derivatives.

### Log2 and Log10 checks

Check direct scalar references separately from composed derivative accuracy.
Later derivatives must preserve the original input and supplied-seed histories,
including mapped composition. Independently certified reference intervals must
exclude zero when the expected result is nonzero; a zero placeholder cannot
stand in for a small derivative.

## Base-two exponential and real cube root

Both registered widths expose `exp2_with_context` and `cbrt_with_context`,
their default half-even scalar methods, and Tensor/BatchedTensor conveniences.
The shared scalar bodies back the host Tensor entries. Public storage stays 16/64
bytes; the extra scratch belongs only to the current operation.

### Exact ties and interval bounds

Exp2 first recognizes bounded integral exponents. Positive powers use exact
integer powers of two; negative powers use `5^m * 10^-m`. These pass through
the ordinary decimal rounding machinery with an exact remainder. This matters
for ties such as `exp2(-3)=0.125` at precision two, where half-even returns
`0.12`. Precision-dependent caps bound the work while covering every exactly
representable result and every possible decimal midpoint. A nonintegral
finite decimal exponent has an irrational result and rejects `Unnecessary`.

Other Exp2 inputs use directed `ln_2` bounds and the existing positive expm1
series. The original widened input is exactly halved to at most `1/16`
*before* multiplying by ln(2); this leaves space for all 38 possible halvings
even at the maximum guard precision. Saved halvings are reconstructed with
directed `u*(u+2)`. Agreement of inward-rounded endpoints certifies the result;
otherwise guard precision increases up to 86/317 digits. Finite stored-scale
limits and `RoundingUncertain` remain explicit errors. Tiny signed inputs
retain the correct directed predecessor or successor of one.

For Cbrt, widen before taking the magnitude, including the signed coefficient
minimum. For `x=sign*c*10^-s`, `d=digits(c)` and requested precision `p`, set

```text
e = floor((d-1-s)/3)
t = p-e
q = floor(c * 10^(3*t-s))
r = floor(cuberoot(q))
```

The root `r` has `p+1` digits. Discarded input digits and the exact cube
remainder supply one sticky bit, so the existing rounding machinery decides
every mode and exact midpoint once. Integer Newton iteration supplies the
floor root. Its work depends on coefficient width and precision, including
both I32 stored-scale endpoints.

| Stored dtype | Cbrt scratch | Maximum radicand digits | Scratch capacity |
| --- | --- | --- | --- |
| DECIMAL128 | `BigDecimal<10, i64>` | 87 | 96 digits |
| DECIMAL512 | `BigDecimal<46, i64>` | 435 | 442 digits |

Cbrt accepts negative finite values and zero. Every finite input has a
representable rounded real cube root; this exact root path does not need a
convergence-uncertainty fallback.

### Derivatives and Taylor history

For saved output `y`, terminal and tracked graph VJP use `(g*y)*ln(2)` for
Exp2 and `g/(3*(y*y))` for Cbrt, with identical grouping. The full-width
decimal constant comes from the existing certified constant API. Cbrt's
derivative is singular at zero; the finite decimal arithmetic fails instead
of inventing a finite derivative.

Automatic ordinary Taylor propagation retains the actual output at degree
zero and every input/coefficient producer. Its recurrences are

```text
Exp2: y_k = ln(2) * sum(j*x_j*y_(k-j), j=1..k) / k
Cbrt: y_k = sum((4*j-3*k)*x_j*y_(k-j), j=1..k) / (3*k*x_0)
```

Integer degree factors stay in decimal. Composed derivatives have the usual
per-operation decimal rounding; the scalar leaf's correct-rounding guarantee
does not imply once-rounded higher derivatives.

The focused suites are `clumsy-compute/tests/big_decimal_exp2_cbrt.rs` and
`clumsy-tensor/tests/big_decimal_exp2_cbrt.rs`. Independent MPFR generators
certify directed input/output intervals at two binary precisions, with exact
rational certificates for ties. They cover fourth derivatives, terminal and
graph VJP, JVP/HVP, Taylor degree three and retained seed/coefficient history,
vmap, offset-strided forward, empty tensors and a 257-row broadcast tail.

### Exp2 and Cbrt checks

Scalar rounding and composed derivative accuracy have separate contracts.
The focused CPU checks exercise scalar bounds, guard precision, Tensor
forward operations and retained derivative histories:

```sh
cargo test --locked -p clumsy-compute --test big_decimal_exp2_cbrt
cargo test --locked -p clumsy-compute --lib exp2_guard_tests
cargo test --locked -p clumsy-tensor --no-default-features \
  --test big_decimal_exp2_cbrt -- --nocapture
```

## Execution and operation surface

`RawTensor::map`, `map2` and `map3` accept `MemoryValue`. The baseline traversal
owns one complete scalar value per logical work item; a GPU thread can visit
several work items through its grid-stride loop. Primitive packet specialization
and its layout/alignment proofs remain available.

Use DECIMAL128 or DECIMAL512 on CPU. Both widths support the same operations
below. Other limb counts do not acquire Tensor kernels from generic scalar
support. Moving stored values to a GPU does not enable Decimal arithmetic.
For comparison with F64, see [operations by backend](../features/clumsy-tensor.md#operations-by-backend)
and [differentiation and capture](../features/clumsy-tensor.md#differentiation).

| Family | Forward | Derivative surface for registered decimals |
| --- | --- | --- |
| Add/Sub/Mul/Div | Scalar arithmetic with broadcasting | Terminal/graph VJP, JVP, Taylor |
| `Fma` | Three broadcast operands, one rounding of the exact sum under either policy | Terminal/graph VJP, JVP and automatic Taylor |
| `affine(mul, add)` | Same fused arithmetic with two same-width constants | Terminal/graph VJP and JVP for the input only |
| Identity/Neg/Sqr/Cube | Scalar arithmetic | Terminal/graph VJP, JVP, Taylor/jet |
| Sign/Floor/Ceil/Round | Ordered sign; all five `RoundMode` choices applied directly to the stored coefficient | Constant-zero VJP and JVP |
| ReLU, fixed `Clamp` | Select a stored value or zero; scalar bounds must be ordered | Terminal/graph VJP and JVP; freeze the branch and retain the selected seed |
| `clamp` with tensor bounds | Broadcast three operands; apply lower then upper, even for reversed bounds | First-order VJP only, summed to each input shape |
| `powi(n)` | U32 exponent, left-to-right squaring with half-even rounding after each product; `0^0 = 1` | Terminal/graph VJP and JVP; constant zero for `n = 0`, identity for `n = 1` |
| `powf(p)` | Same-width constant, one final rounding | Terminal/graph VJP and JVP for the base |
| `map_binary` with `Powf`, `apply(Asin)` | [Certified real powers and arcsine](#real-powers-and-arcsine) | Forward only |
| Sigmoid/SiLU/ELU/GELU/Erf/NormCdf | [Certified activations and statistics](#activations-and-statistics) | Terminal/graph VJP and JVP, retained derivative graphs |
| Recip/Rsqrt/Log1p/Log2/Log10/Sin/Cos/Sqrt/Cbrt/Log/Exp/Exp2/Expm1/Tanh/TanhSlope | Certified scalar elementary evaluation | Terminal/graph VJP, JVP, automatic Taylor and retained derivative graphs |
| Gamma/LogGammaCoefficient/Polygamma/ZetaCoefficient | Certified decimal special-function evaluation | Terminal/graph VJP, JVP, automatic Taylor and retained derivative graphs |
| `add_scalar`, `sub_scalar`, `mul_scalar`, `div_scalar` | Same-width Decimal parameter | Terminal/graph VJP, JVP and Taylor for the input |
| Comparisons | EQ/NE/LT/LE/GT/GE | Predicate metadata |
| Abs, binary min/max | Decimal comparison and value selection | VJP, JVP, Taylor under fixed-subgradient conventions |
| Where | U8/U16/U32/I64 masks | VJP, JVP and coefficientwise Taylor for value branches |
| Sum/mean | Wider scalar accumulation | VJP, JVP, Taylor |
| `sum_squares_to_shape` | Same-width squares followed by a widened sum | Terminal/graph VJP and JVP; no automatic Taylor |
| `weighted_sum_to_shape`, `weighted_mean_to_shape` | Same-width products, widened sums, division for the mean | As the composition for both values and weights |
| Min/max reductions | Exact selection of a stored value | Terminal/graph VJP and JVP with equal shares on ties |
| Argmin/argmax | U32 logical position, retaining the selected axis | Untracked |
| Softmax | Finite row maximum, decimal exponential, widened sum and division | Terminal/graph VJP, JVP, automatic Taylor and retained coefficient histories |
| Batched/strided GEMM | Wider scalar products and accumulation | Terminal/graph VJP, JVP, Taylor/jet; Hessians and HVPs |
| Ordinary [Conv1D](../tensors/convolution.md#direct-tangents-and-higher-derivatives) | Matching real input and weights | Terminal/graph VJP and JVP for both, including mixed derivatives; no automatic Taylor |
| [Caputo L1 and Riemann–Liouville integral](../tensors/caputo.md) | Real or complex histories, real weights in component precision | Terminal/graph VJP and JVP for real samples only; order and spacing are constants |
| Fill/copy/contiguous and exact constants | Stored-value transport | Applicable copy/shape rules retain history |
| Reshape/permute/broadcast/narrow/cat | Dense and strided composition | Graph derivatives and Taylor; Jacobian assembly |
| F32/F64 ↔ either decimal width | Direct checked import / rounded export | VJP, JVP and coefficientwise Taylor |
| DECIMAL128 ↔ DECIMAL512 | Exact widening / checked half-even narrowing | VJP, JVP and coefficientwise Taylor |
| [Complex Decimal](../tensors/datatypes.md#complex-numbers) | Component casts, pair views, arithmetic with matching real or complex values, conjugation, magnitude, squared magnitude and sums | Forward only; pair views, casts and sums reject capture |
| 8–64-bit primitive integer ↔ either decimal width | Exact import / checked exact export | No integer derivative |
| `creation::scalar_like`, `full_like`, `ones_like`, `eye`, `arange` | Typed constants and grids | Independent constants |
| Explicit device transfer on CPU/CUDA/HIP | Existing stored-value transport | Terminal/graph VJP, JVP and coefficientwise automatic Taylor |
| Deterministic same-owner checkpoint | Replay with declared output specifications | Graph VJP, terminal/graph JVP and prepared automatic Taylor for supported interiors |

`caputo_from_taylor` consumes existing real Taylor rows. Retain those rows for
parameter gradients. The quadrature itself has no automatic Taylor rule.

General indexing and scatter, `max_with_index`, layer and RMS normalization,
and transposed or 2D convolutions have no Decimal kernels.
Some elementary operations, including `Hypot`, `Atan2`, `Pown` and `Nroot`,
are absent from **both** F64 and Decimal. See the
[multi-limb operation table](../features/clumsy-compute.md#multi-limb-types).

### Differentiation and capture

Decimal leaves require same-width cotangents. Autograd differentiates the real
operation at the stored values, not the rounding map. Each derivative step
rounds in its working dtype. Integer factors, structural zeros and padding are
constructed directly, without importing binary floats. A finite primal need
not have a finite derivative: for example, `sqrt(0)` succeeds but its derivative
divides by zero. See the [numerical contract](#numerical-contract).

Use `grad_graph`, `vjp_graph` or `jvp_graph` to differentiate the result again.
Every operation on that path needs the requested rule. Automatic Taylor is a
separate capability. Checkpoint replay requires matching dense primal/cotangent
domains, explicit frozen dependencies and one device owner for all boundary
values and output specifications.

Forward capture is separate from autograd. Run derivative transforms outside
`with_capture`. Decimal casts and scalar construction are not capturable.
The trace cannot encode a bound Decimal literal: for arithmetic, pass a
rank-zero Tensor as an input and use `x.add(&c)` instead of `x.add_scalar(c)`
and likewise for subtraction, multiplication and division. Integer parameters
such as the exponent of `powi` do not need a Decimal literal.

Use `operation::invoke(Fma(policy), &[x, w, b]).await?` for tensor operands,
or `x.affine(w, b).await?` for constants. Both retain the exact product until
addition so cancellation can expose digits that `x.mul(&w).await?` would lose.
The final sum rounds half-even at 28 or 144 significant digits. Only the final
scale must fit; failure follows the ordinary arithmetic panic contract. The
single rounding applies to the forward value, not to a sequence of derivative
products and reductions. `Fma` records its policy in capture; `affine` rejects
capture for Decimal constants.

Abs and ReLU use derivative zero at the origin. Clamp passes the input seed
at both endpoints. Neither clamp form supports Decimal capture.
Binary min/max split ties equally between
input positions, so repeated inputs accumulate a full derivative. Where keeps
the mask fixed and differentiates both recorded value ports. Retained masks are
included in the saved-value alias inventory before a gradient store is reused.
These conventions do not claim an analytic expansion at a nonsmooth point.

Tracked narrow uses a zero-prefix / actual-gradient / zero-suffix concatenation
adjoint for decimals. Primitive narrow retains its index-add implementation.
This closes the decimal shape dependencies of forward/reverse graph Jacobians,
Hessians and Hessian-vector products for the supported operations.

## Reduction contract

`clumsy-kernels/reduce/src/decimal.rs` uses one scalar work item per output
bucket, traversing the prepared retained/reduced coordinates. Sums use these
accumulators:

| Input | Accumulator | Accumulator precision | Output precision |
| --- | --- | --- | --- |
| `BigDecimal<3>` | `BigDecimal<6>` | 57 digits | 28 digits |
| `BigDecimal<15>` | `BigDecimal<30>` | 288 digits | 144 digits |

The coefficient is sign-extended and streamed with `Memory::copy_to`. The bucket
is summed in the wider context, then rounded to the output context and checked
before narrowing. These capacities retain the tested residues
`10^40 + 1 - 10^40` and `10^200 + 1 - 10^200` respectively; they do not make
arbitrary-scale sums exact.

Empty sums produce zero. Mean divides by an exactly constructed integer count,
without a binary floating reciprocal. An empty decimal mean returns a
division-by-zero error. A zero-sized mapped batch with nonempty logical
samples is distinct: its mean is an empty result. See [vmap](vmap.md).

`min` and `max` compare stored decimals and return a winner without rounding.
There is no finite identity: reducing `[2, 0]` along axis 1 would need two
empty buckets and returns `DecimalError::Domain`. Reducing axis 0 returns an
empty tensor. `argmin` and `argmax` choose the first logical tie in either
math mode and return zero for an empty axis. Capture records the target
shape for values or the axis and strictness for indices. Value derivatives
keep the winner set fixed and [split ties](../tensors/backward-coverage.md#elementwise-values-and-reductions);
there is no automatic Taylor rule for these reductions.

`x.softmax(-1)` uses a finite row maximum and the existing decimal exponential,
widened sum and division, without a binary-float conversion. It records the smooth
softmax derivative rather than a derivative of the stabilizing maximum. The
ordinary-coefficient rule follows `y' = y * (x' - sum(y*x'))`, retaining primal
and coefficient histories and constructing degree factors as exact integers.
F32/F64 keep their optimized forward kernels and share this Taylor rule.

CPU checks in `clumsy-tensor/tests/big_decimal_softmax.rs` cover both registered
widths, strided inputs/seeds, tied and large-shifted rows, empty extents, higher
derivatives, curved Taylor paths and live coefficient histories. The adjacent
`big_decimal_softmax_reference.py` generates independent Python Decimal references
with 80 guard digits; comparison keeps the existing 23/139-digit derivative bounds.
The decimal row-max entries are host-only. No decimal-softmax performance claim
is made.
## Portable GEMM contract

`Tensor::matmul` and `linalg::gemm` use host decimal entries backed by the shared
scalar worker. `clumsy-compute/src/nn/gemm/decimal.rs` reuses the dense traversal's
batch broadcasting, matrix strides and empty-output behavior. Each logical
worker computes one output dot product. It does not convert operands through a
binary float or require a vendor BLAS/MMA implementation. Binary reduced-precision
`Gemm` flags do not change decimal arithmetic.

| Stored input/output | Local working value | Working digits | Output digits |
| --- | --- | --- | --- |
| `BigDecimal<3>` | `BigDecimal<9, i64>` | 86 | 28 |
| `BigDecimal<15>` | `BigDecimal<33, i64>` | 317 | 144 |

Stored coefficients and scales widen exactly **before** multiplication. The
current worker visits increasing logical K, computes products and additions in
the working half-even context, then rounds the completed sum to output precision.
The `2*N+3` coefficient policy retains every raw stored-coefficient product plus
the magnitude growth of a U64 contraction count at a common product scale.
It is finite guard precision: arbitrary scale separation and cancellation can
still discard a small contribution, so this is not a universally correctly
rounded exact dot product.

The local I64 scale permits products whose scales exceed I32 to cancel before
the final store. Finalization checks the coefficient and I32 scale, including
exact re-expression at `i32::MIN` when possible. A final result outside the
stored context remains an arithmetic failure. K=0 returns zero without reading
inputs; zero output extents preserve the prepared shape.

GEMM and sums use `BigDecimal::load_widened_parts` and `round_then_narrow`.
Elementary certification uses `narrow_then_round`: its coefficient must fit even
before rounding. Reduction accumulation remains at its own
6/30-limb precision and I32 scale; it does not acquire GEMM's wider policy.

Decimal matmul keeps same-width cotangents and uses the existing graph-capable
matrix rule. Its VJP is `G @ Bᵀ` and `Aᵀ @ G`, reduced to the original broadcast
shapes; JVP is `dA @ B + A @ dB`; Taylor uses matrix Cauchy convolution.
The test `big_decimal_gemm.rs` checks both input adjoints, actual retained seeds,
strided/broadcast inputs, empty axes, Hessians, HVPs, and third-order Taylor/jet
against independent matrix-polynomial formulas with sub-F64 decimal tails.

## Conversion contract

`f32/f64.try_conv::<BigDecimal<3>>()` (or `BigDecimal<15>`) reconstructs the exact finite binary
significand/exponent, then rounds once to the destination's 28- or 144-digit
context. Decimal128 imports can round F32 values whose exact decimal expansion
is longer than 28 digits; both widths retain enough precision for finite binary
round trips. NaN and infinity return `DecimalCastError::NonFinite`. Negative
binary zero becomes canonical decimal zero.

`decimal.conv::<f32/f64>()` rounds the exact decimal rational directly to the
binary destination, nearest/even. Overflow produces signed infinity; underflow
produces a subnormal or signed zero. F32 export has no F64 intermediate.
Integer decisions and bit construction avoid hardware flush-to-zero dependence.

The 80-word conversion scratch must hold the exact F64 import before rounding;
`53 + 1074*log2(5) < 2548` bits bounds that coefficient. Export first rejects
extreme decimal exponents, then uses checked integer scaling. Compile-time
guards enforce the supported coefficient/scratch bounds. The normalized
division scratch does not overwrite the original divisor used for rounding.

`decimal128.conv::<BigDecimal<15>>()` preserves the stored coefficient and scale,
even for raw values beyond the default arithmetic precision.
`decimal512.try_conv::<BigDecimal<3>>()` rounds half-even to 28 significant
digits and reports `DecimalCastError::Overflow` if the result does not fit.
Signed and unsigned 8-, 16-, 32- and 64-bit integers import exactly with `conv`.
Export with `try_conv` requires an integral value (`Fractional` otherwise) in
the destination range (`Overflow` otherwise). Neither path uses binary floats.

CPU Tensor `to_dtype` exposes [these pairs](../features/clumsy-tensor.md#casts)
outside capture. Checked kernels initialize output and status bytes. Tensor
reports `TensorError::DecimalCast` at the first failing logical index instead
of publishing a partial result.

## Independent references

The arithmetic generator combines exact rational half-even rounding, directed
MPFR operation enclosures and Python decimal. Both enclosure endpoints must
round to the same expectation. Exact decimal midpoint ties use integer parity
after enclosure is confirmed. Cube expectations follow the actual two-rounding
sequence.

The conversion generator independently rounds the exact rational, checks MPFR
bounds and checks Python decimal imports. Binary export cases first construct
a decimal value representable at the selected width. If an exact midpoint is
unrepresentable, neighboring decimal values bracket it.

| Fixture | Decimal128 | Decimal512 |
| --- | --- | --- |
| Arithmetic input pairs | 96 | 96 |
| Arithmetic expected results | 768 | 768 |
| F32 / F64 imports | 128 / 128 | 128 / 128 |
| Decimal values exported to both binary formats | 313 | 261 |
| Conversion expected results | 882 | 778 |

The saved fixtures contain 3196 independent expected results in total. MPFR
4.2.1 generation certified arithmetic expectations at 1024 bits (741 / 740),
4096 bits (8 / 8), or an exact decimal tie (19 / 20). Fixtures include signed
coefficient limits, extra stored digits, cancellation, wide scales, decimal
midpoints, subnormals, signed underflow and overflow thresholds.

Verify the checked-in expectations without modifying them:

```sh
python3 clumsy-compute/tests/big_decimal_mpfr.py --limbs 3
python3 clumsy-compute/tests/big_decimal_mpfr.py --limbs 15
python3 clumsy-compute/tests/big_decimal_conversion_mpfr.py --limbs 3
python3 clumsy-compute/tests/big_decimal_conversion_mpfr.py --limbs 15
```

Add `--write` only when regenerating fixtures intentionally. Ordinary Rust tests
consume saved JSON and do not need a production MPFR dependency.

The GEMM generator separately records 35 dot products per width, including
full raw coefficients, cancellation, rounding ties, random scaled operands and
a finite-guard-capacity witness. It independently rounds each working product,
each working sum and the final output using exact rationals, directed MPFR
enclosures and Python decimal. Exact zero is certified from the rational after
the MPFR enclosure contains zero. Its 518 staged expectations produce 70 final
dot outputs; these counts are separate from the arithmetic/conversion table.

```sh
python3 clumsy-compute/tests/big_decimal_gemm_mpfr.py --limbs 3
python3 clumsy-compute/tests/big_decimal_gemm_mpfr.py --limbs 15
```

The elementary generator encloses exact decimal-input exp, expm1 and tanh
with directed MPFR calls. Its independent slope reference uses
`1/cosh(x)^2`. Exact binary endpoint export and integer decimal rounding
must agree at both endpoints. Fixtures include all ordinary rounding modes,
tiny midpoint corrections, signed coefficient limits and saturated derivative
tails. Rust tests consume these saved references.

```sh
python3 clumsy-compute/tests/big_decimal_elementary_mpfr.py --limbs 3
python3 clumsy-compute/tests/big_decimal_elementary_mpfr.py --limbs 15
```

## A DECIMAL512 neural ODE workload

`scientific ode-verify --dtype decimal512` runs a two-state, two-hidden-unit neural field
`tanh([time, state] W1 + b1) W2 + b2` for two fourth-order Taylor steps.
Inputs, parameters, directions, step size and learning rate are constructed
from exact decimal coefficients and scales. One parameter includes a
`1e-100` perturbation.

The workload computes prediction loss, all parameter gradients, a
Hessian-vector product and gradients with respect to the actual tracked
direction tensors. It then creates updated parameters under `no_grad` and
builds a fresh rollout after one SGD step. Tensor dtype and the exact selected
owner are checked before detached observational readback.

Run [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs) on CPU.
The shared workload is in [common/decimal_neural_ode.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/decimal_neural_ode.rs):

```sh
cargo run --locked --offline -p clumsy-tensor \
  --no-default-features --example scientific \
  -- ode-verify --dtype decimal512
```

The report preserves exact coefficient/scale pairs and identifies the actual
device. It also compares the perturbed workload with its tail-removed
counterpart. This is the fixed decimal verification workload; `--dtype f64`
selects the established F64 ODE verification suite with its own inputs and checks.
The common entry point accepts dtype and output selection, while the broader
configurable F64 training path remains `scientific neural-ode`. The shared
executable also has the focused decimal grid/ODE consumer below. Decimal
execution uses CPU; the CUDA/HIP family catalogues contain no decimal entries.

`big_decimal_neural_ode_mpfr.py` independently evaluates the finite Taylor
map using directed MPFR intervals, explicit tanh coefficient formulas and
forward derivatives carrying the full gradient and its directional derivative.
Both 1024-bit and 2048-bit enclosures must certify identical 144-digit
reference exports.

```sh
python3 clumsy-tensor/tests/big_decimal_neural_ode_mpfr.py
cargo test --locked --offline -p clumsy-tensor --no-default-features \
  --test big_decimal_elementary --test big_decimal_neural_ode \
  -- --include-ignored --nocapture
```

The application comparison uses
`abs(actual-reference)/max(1,abs(reference)) <= 1e-136`.
All reference outputs here have magnitude below one, so this is an absolute
bound. In particular, it does not promise 144 relative digits for the
approximately `1e-104` tail-loss difference. The reference describes the
discrete two-step Taylor map and its derivatives; continuous ODE
discretization error requires a separate assessment.

### Interpreting arithmetic error

Compare exact coefficient/scale results against the independent rounded
references. Primitive rounding, composed finite-map error and continuous ODE
discretization are separate quantities. Small differences between rounded
outputs can require a distinct tail-relative gate; matching ordinary values
alone does not establish sensitivity to those tails.

## DECIMAL512 Taylor-Green fields and jets

`scientific physics-verify --dtype decimal512` uses the same field assembly,
physical-coordinate jets, Navier-Stokes residual and loss implementation as
the F64 physics application. That core lives in
[common/scientific_fields.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/scientific_fields.rs); the exact decimal workload and
coefficient/scale reporting live in [common/decimal_taylor_green.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/decimal_taylor_green.rs).
The broader scientific training executable remains F64.

For generating viscosity `nu`, the manufactured fields are
`u=-cos(x)*sin(y)*exp(-2*nu*t)`,
`v=sin(x)*cos(y)*exp(-2*nu*t)` and
`p=-(cos(2*x)+cos(2*y))*exp(-4*nu*t)/4`.
Three `jet_graph` passes extract the time derivative and first/second spatial
derivatives. The second normalized coefficients are multiplied by exact two.
Decimal basis directions and factors are constructed from integer
coefficients/scales on the coordinates' exact device owner.

All nine coordinates have tails at signed integer multiples of `1e-100`. The generating viscosity is
the nonleaf `root.sqr()`, with `root=0.3+1e-100`; the separately tracked fitted
viscosity is `0.17+2e-100`. The observations cover:

- Fields and all five jet matrices.
- Matched-viscosity residuals and deliberately mismatched-viscosity residuals.
- Residual loss, gradients to both parameter leaves, and mixed/second
  derivatives of the fitted-viscosity gradient.
- Later gradients through each of `dt`, `dx`, `dy`, `dxx` and `dyy`.
- Separate coordinate-tail, generating-viscosity-tail and fitted-viscosity
  loss-tail differences.

Every observed tensor is checked for DECIMAL512 and the selected device owner
before detached readback. All designated gradient and tail witnesses must be
nonzero, and their magnitudes are compared with independent references.

With `delta=nu_fit-nu`, `M=mean(u*u+v*v)` and
`T=mean(t*(u*u+v*v))`, the independent identities include
`loss=2*delta*delta*M`,
`d(loss)/d(nu_fit)=4*delta*M` and
`d(loss)/d(root)=2*root*(-4*delta*M-8*delta*delta*T)`.
The fitted-viscosity gradient is differentiated again with respect to both
leaves. A near-zero residual alone would not check these histories.

### Independent reference and numerical gates

`tests/big_decimal_taylor_green_mpfr.py` uses directed MPFR intervals and
closed-form analytic derivatives, rather than the production repeated-JVP
algorithm. Its energy reference uses
`(1-cos(2*x)*cos(2*y))*exp(-4*nu*t)/2`.
Trigonometric input uncertainty is bounded using the global unit Lipschitz
bound. Both endpoints must round to the same 144-digit reference at 1024 and
2048 bits; the complete exports must agree between the two runs.
Before assigning analytic zero residual references, the oracle also encloses
the directly evaluated PDE expression around zero to within `1e-280`.

The 113 observations use three distinct acceptance gates:

| Observation | Error definition | Limit |
| --- | --- | --- |
| Nonzero ordinary values and later gradients | `abs(actual-reference)/abs(reference)` | `1e-138` |
| Zero residual/divergence references | `abs(actual)` | `1e-138` |
| Nonzero paired tail differences | `abs(actual-reference)/abs(reference)` | `1e-39` |

Coordinate and parameter observations additionally require exact equality.
The reference describes the real composition, rounded once for export; the
runtime rounds intermediate operations. In particular, the exact real square
of `0.3+1e-100` includes a `1e-200` term which the stored 144-digit viscosity
does not retain. This is included in the composed-program error comparison,
not a claim that every intermediate runtime rounding has an interval proof.

The tail comparisons subtract ordinary-sized quantities differing near
`1e-100`, losing approximately 100 relative digits. Their separate relative
gate prevents complete loss of a tail from passing an absolute-only check.
There is no finite-step Taylor evaluation or finite-difference stencil here:
the jets produce derivatives at the expansion point. This qualification does
not measure PDE discretization error, time-integration accuracy or a trained
PDE solution.

```sh
python3 clumsy-tensor/tests/big_decimal_taylor_green_mpfr.py
cargo test --locked --offline -p clumsy-tensor \
  --no-default-features \
  --test big_decimal_taylor_green -- --nocapture
cargo run --locked --offline -p clumsy-tensor \
  --no-default-features --example scientific \
  -- physics-verify --dtype decimal512
```

Example source: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

The `taylor-green-kernels` Cargo feature selects the F64 workload's
native operations, including autograd and indexing:

```sh
cargo test --locked --offline -p clumsy-tensor \
  --no-default-features --features cuda,hip,taylor-green-kernels \
  --test big_decimal_taylor_green --no-run
```

CPU tests cover F64 and DECIMAL512; native tests cover F64 only. The
[feature declaration](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/Cargo.toml)
owns the selected operations. The
[native test](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/big_decimal_taylor_green.rs)
checks loaded images for unary, binary, data, reduce and indexing. In particular,
F64 `narrow` backward needs indexing support. HIP requires explicitly supplied
matching images; this feature does not export native decimal kernels.
See [selective kernel builds](../kernels/build-configuration.md#selecting-device-kernels-for-iteration)
and the [native application guide](scientific-native-gpu.md#decimal-taylor-green).

### Reference comparison

The reference exports are rounded decimal values. Account for their half-ULP
rounding allowance when assessing an independently bounded exact answer.
Keep the ordinary, zero-reference and tail gates above separate; success at
one expansion point does not establish a general PDE learning result.

## Exact DECIMAL512 time grids and ODE coefficients

The shared `scientific` application helpers now admit exact DECIMAL512 scalar
and array construction, live uniform/explicit/normalized time grids, and both
ODE coefficient engines. The focused `decimal-grid-verify` task exercises
these interfaces independently of the broader F64 training application.

### Construction and grid contract

`Execution::scalar`, `scalars` and `tensor` accept typed values directly.
Construct a decimal with `BigDecimal::<15>::from_parts(coefficient, scale)`;
there is no binary64 staging or rounding during upload. The acceptance checks
eight raw coefficient/scale pairs through both scalar and array construction,
including signed coefficient limits, a valid 145-digit coefficient, a zero
with a noncanonical scale, trailing zeros, and `1e+/-1000`.

Grid arithmetic uses the ordinary 144-digit half-even context. Exact input
construction does not make subsequent arithmetic exact or once-rounded as a
whole. In particular, a nonempty uniform grid evaluates `start + h*0` at its
first point, whereas an empty grid preserves the original start Tensor.

| Grid | Live Tensor sequence | Decimal metadata |
| --- | --- | --- |
| Uniform | Each point is `start + h*n`; `n` is an exact integer | Elapsed values use the same integer multiplication |
| Explicit intervals | Successive prefix additions of the original intervals | Separate rounded prefix sum of elapsed intervals |
| Normalized weights | `horizon = terminal-start`, left-to-right weight sum, then `horizon*(weight/sum)` and prefix addition | Exact coefficient/scale records of points, intervals, elapsed values, requested terminal and weights |

Validation retains scalar-rank controls, matching dtype/cotangent dtype, one
exact execution owner, positive controls and the 64-interval limit. Decimal
host preflight performs fallible default-context operations in the device
sequence before submitting grid arithmetic. Detached inspection values never
replace the live controls or their histories.

Elapsed metadata is typed. A nonempty decimal grid rejects the F64 elapsed
accessor used by the existing observation generator. The separate
`decimal-time-grid-v1` record preserves decimal parts; it is a focused
inspection record, not a general application checkpoint codec.

Zero-step uniform and empty explicit grids still bypass unused control/order
validation and callbacks, return the original initial-state Tensor identity,
and retain its nonleaf gradient. Empty normalized weights remain invalid.

### Both coefficient engines and independent reference

Graph-JVP extraction and the direct recurrence share one degree helper.
DECIMAL512 divides by the exact decimal integer degree. F64 retains its
existing multiplication by `1./degree as f64`. The application zero helper
also creates a zero of the input dtype on its actual owner.

The focused field is `y' = a*t*y`. Its independent local P3 polynomial has
ordinary coefficients:

```text
c0 = y
c1 = a*t*y
c2 = (a + a^2*t^2)*y/2
c3 = (3*a^2*t + a^3*t^3)*y/6
```

`tools/decimal-time-grid-reference.py` evaluates the three-step finite
polynomial with exact Python `Fraction` arithmetic. It carries the full
gradient/Hessian through the nonleaf producers and grid formulas. A separate
eight-term nilpotent algebra cross-checks three selected first derivatives
and three selected mixed second derivatives in each of six cases: 36 checks.
It independently supplies the selected mixed third derivative. References
are exported with one exact half-even rounding to 144 significant digits.
This qualifies the finite P3 map, not continuous ODE discretization error or
every supported solver order.

Each grid has plain and `1e-100`-perturbed inputs, and both engines run every
case: 12 rollouts per backend. Checks include local coefficients, every state,
the squared terminal objective, all raw-leaf gradients, a Hessian direction,
its nonleaf seed history, a mixed derivative and a mixed third derivative.
Normalized mesh gradients are explicitly nonzero even at a fixed requested
endpoint. Explicit future-interval effects on the first state are exact zero.

At `a=t=y=1`, both engines must produce `c3=2/3` and its later derivatives;
the former F64 reciprocal would introduce about `1e-17` error. At time zero,
zero first/third coefficients retain nonzero time derivatives. A two-element
state checks scalar broadcasting, actual reduction, and mixed derivatives.

### Time-grid checks

Ordinary nonzero values and derivatives use a relative `1e-139` gate;
zero endpoint-gradient identities use an absolute `1e-139` gate and structural
zeros remain exact. Differences produced by the `1e-100` tail use a separate
relative `1e-40` gate to account for cancellation between rounded outputs.
A normalized grid's computed endpoint is not forcibly corrected to the terminal
value, because that would change its derivative contract.

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example scientific -- decimal-grid-verify
python3 tools/decimal-time-grid-reference.py --check
```

Example source: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

## Exact DECIMAL512 normalization and diagnostics

The shared coordinate normalizer and residual reporting support exact decimal
inputs. Detached decimal norm and tensor records are exposed by
`scientific decimal-normalization-verify`.

### Affine normalization and live histories

`Normalize<T=f64>` retains the existing F64 payload by default. The DECIMAL512
specialization accepts exact three-element center and scale arrays and applies
`(physical-center)*scale` to `[N,3]` coordinates on their exact execution owner.
Negative and zero scales are valid affine multipliers; `[0,3]` remains valid.
Shape, dtype and active cotangent dtype are checked before arithmetic.

Detached host preflight performs fallible default-context subtraction followed
by multiplication on each logical coordinate. The actual Tensor operations
use the original input and exact typed constants; preflight does not replace
the input or its history. This catches unrepresentable normalization arithmetic
before native submission. The constants' report preserves their raw coefficient
strings and scales, including the `1e-100` perturbations in the fixture.

The consumer normalizes inside the shared physical-coordinate jet closure. Its
field is componentwise cubic, with `X=r^2`, amplitude `a=b^2`, viscosity
`nu=c^2+0.01`, and `z=(X-center)*scale`. It evaluates `F=a*z^3` with square
followed by multiply. The reference uses the closed physical derivatives
`dF_i/dX_i=3*a*scale_i*z_i^2` and
`d2F_i/dX_i2=6*a*scale_i^2*z_i`, then the actual shared PDE residual/loss.

Five exact input cases run in each of two layouts: ordinary, a jointly
`1e-100`-perturbed case, near-center subtraction, a zero-jet case and a zero
scale. Offset/transposed coordinates come from squaring `[4,2]` backing storage,
narrowing away its first row and permuting to `[2,3]`. Loss, jet-probe and mixed
coordinate gradients are mapped back to logical coordinates; the unused
padding entries must have exact-zero gradients.

The checks include all six field/jet tensors, normalized coordinates, residuals,
loss, first producer gradients, later viscosity/amplitude derivatives, mixed
jet derivatives and a third derivative. A numerical-zero witness has zero
second spatial jets and zero amplitude probe gradient, but spatial producer
gradients are `96`, mixed gradients are `192`, and the summed third derivative
is `768`. Near-center values retain `z_x=2e-100` and the nonzero field `8e-300`.

### Detached diagnostic contract

Decimal scalar and tensor records use `["signed coefficient", scale]` pairs;
tensor records also include dtype, shape and encoding. They preserve stored
parts without an F64 intermediary. Residual mean-square metrics still execute
square and mean on the selected Tensor owner, then report exact decimal parts.

The decimal L2 norm is a host diagnostic, as is the established F64 norm. It
detaches readback handles, scales before squaring, and uses fallible 144-digit
half-even arithmetic. Only temporary decimal exponents widen to I64, allowing
ratios and squared ratios across the full stored I32 scale range. The moderate
dimensionless sum uses the existing host certified square root; the final
result is narrowed exactly when representable, otherwise returned as an error.
This is a context-rounded composed norm, not a correctly rounded exact norm
or a differentiable/native-GPU Sqrt operation.

The 13 norm fixtures cover empty input, scaled zeros, `[-3,4]`, irrational
norms, a `1e-100` tail, the minimum signed coefficient, noncanonical stored
parts, `3/4/5` cases at scales `+/-1000` and `+/-1500000000`, and opposite
I32 scale limits. Additional assertions cover split and empty tuples, strided
readback, mixed/unsupported dtypes and an unrepresentable final norm. All
stored decimal inputs are finite; final-result range failure remains possible.
Inspection of produced loss gradients is followed by later differentiation
through those original handles, proving that diagnostic reads preserve them.

### Independent normalization reference

`tools/decimal-normalization-reference.py` uses exact Fraction polynomial
arithmetic, physical-coordinate jets and rational gradients/Hessians.
Independent nilpotent calculations cross-check derivatives. Norm references
sum squares exactly and certify square-root rounding using integer floor and
midpoint comparisons. The norm-tail interval must round to one result.

Decimal views use the existing supported layout path; this consumer does not
add general decimal indexing or mixed-owner transport.

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example scientific -- decimal-normalization-verify
python3 tools/decimal-normalization-reference.py --check
```

Example source: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

## Exact DECIMAL512 checkpoints and reference exports

[common/decimal_codec.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/decimal_codec.rs) is shared by the application Session,
decimal diagnostic records and fixture readers. The focused
`scientific decimal-checkpoint-verify` consumer exercises state continuation,
reference files and rebuilt scientific graphs.

### Stored representation and validation

An exact scalar record is `["coefficient", scale]`. It preserves the full
signed 480-bit coefficient and I32 scale without decimal arithmetic, binary
conversion or normalization. Representable 145-digit coefficients survive even
though ordinary arithmetic uses 144 significant digits. For example:

```json
{
  "dtype": "DECIMAL512",
  "encoding": "coefficient-string/scale",
  "shape": [2],
  "values": [["1200", 3], ["0", -37]]
}
```

[`value`, `decode_record` and `place`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/decimal_codec.rs)
own canonical integer spelling, range/shape validation and complete
prevalidation before placement. Extreme scales remain symbolic.

Restoration preserves logical shapes and stored values. It creates fresh,
untracked tensors on the caller's retained owner; strides, offsets, padding,
aliases and gradient histories are not reconstructed. Rebuild live leaves and
the objective when continuing a calculation.

### Checkpoint and export protocols

| Frontend | Envelope schema | Tensor payload |
| --- | --- | --- |
| Existing F64 Session | `clumsy-experiment-checkpoint-v1` | Ordered `index`, `shape`, `bits` blocks |
| DECIMAL512 Session | `clumsy-experiment-decimal-checkpoint-v1` | Ordered `index` plus exact decimal tensor records |
| Decimal reference file | `clumsy-decimal-tensor-export-v1` | Ordered named exact decimal tensor records |

`Session::begin` derives the domain from homogeneous parameter templates and
retains their exact owner. Checkpoints bind backend/ordinal, dtype, producer,
numerical protocol, ordered shapes, completed-update count and RNG presence,
algorithm and state. Decimal records do not enter the F64 bit decoder. A
restored invocation explicitly creates new leaves and rebuilds its objective.
The existing final target-count check remains after restoration.

Reference exports contain backend provenance, producer identity, caller
metadata and named tensors in one self-contained JSON file. Names use ASCII
letters/digits, `_` or `-`, and must be unique. Import requires an explicit
destination owner and expected name/order/shape list; the source backend is
provenance, not a checkpoint-style admission restriction. `read_export` returns
producer/metadata for caller validation; it does not enforce checkpoint-style
producer or protocol equality. The qualified runs
each import onto their selected owner. This does not qualify a new mixed-owner
Tensor transfer path.

Both file frontends retain the existing 64 MiB limit, strict keys, canonical
pretty JSON bytes and SHA-256 payload integrity. Same-directory synchronized
staging plus no-overwrite hard-link publication preserves existing files on
collision. These are value snapshots at completed-update boundaries, not an
atomic transaction covering an entire report/checkpoint pair. The existing F64
NPY exporter and its Python/JAX verifier remain unchanged.

### Real continuation and later derivatives

Two exact-input cases use ordinary values and `1e-100` tails. Their active
parameters are raw coordinates `r`, amplitude `b` and viscosity `c`; an opaque
literal corpus and empty `[0,3]` block are saved unchanged. The actual update is

```text
weight_k = 1 + (SplitMix64(state_k) % 2)
loss_k = weight_k * sum(parameter_j^2) / 2
parameter_next = parameter - (1/8) * gradient(loss_k)
```

Seed zero gives weights `2,1`, so the independent exact final state is
`(3/4)*(7/8)*p0 = (21/32)*p0`. Resetting the RNG during resume changes the second
update and fails the oracle. Qualification compares the full two-update run,
one-update save, resume to two, and evaluation-only replay. Final checkpoint
bytes agree within each backend; traces match the full prefix/suffix, parent
hashes identify the saved files, and replay executes zero updates.

The replayed state builds `X=r²`, `a=b²`, `nu=c²+0.01` and the shared normalized
cubic field `F=a*((X-center)*scale)^3`. Shared physical jets and PDE residuals
produce a residual loss and first gradients. Exporting those actual live
tensors is followed by nonzero later viscosity/amplitude derivatives on the
original gradient handles, and mixed/third derivatives through the second jets.
Import checks exact tensor records and fresh untracked destination tensors.

`tools/decimal-checkpoint-reference.py` computes sampled updates with exact
Fractions and reuses only the independent closed-form rational/nilpotent field
algebra. It supplies 24 derivative cross-checks. The standalone
`tools/verify-decimal-checkpoints.py` reads actual checkpoint/export files
without the production Rust codec, rechecks hashes/canonical bytes, literal
parts, state, RNG, lineage and numerical references, and compares backend
records. The literal corpus is never normalized through Fraction arithmetic.

### Checkpoint and reference checks

The codec corpus covers stored zeros, scale extrema, exact tails and logical
view ordering. Restoration and publication must reject invalid metadata,
values, owner bindings or incomplete output before making state available.

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example scientific -- decimal-checkpoint-verify
python3 tools/decimal-checkpoint-reference.py --check
```

Example source: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

## Exact DECIMAL512 observations and inverse fitting

`scientific decimal-inverse-verify` calls the shared constrained
matrix fit, time grid, coefficient engines, rollout, observation loss, SGD
update and Session. There is no second solver or checkpoint representation.

### Exact inputs and fixed targets

`ode::observations_at_decimal` accepts `[batch,2]` state and exact decimal elapsed
times. It reads logical values and uses fallible default-context Exp/Sin/Cos
and arithmetic for damped rotation with true damping `0.1` and rotation `1`.
All host target arithmetic completes before uploading the set to the initial
state's exact owner. The inverse adapter uses permutations around this same
formula for its `[2,batch]` layout.

Inputs never pass through F64. Outputs are 144-digit compositions of rounded
primitives; the complete transcendental expression is not promised to be
correctly rounded in one operation. Observations are fresh untracked snapshots,
held fixed while differentiating inferred parameters and initial states.
Readback preserves the original generating tensor's history.

`observations_on_grid` uses typed cached elapsed values instead of subtracting
rounded absolute points. A `1e100` origin with `1e-100` intervals leaves the
absolute endpoint unchanged while elapsed time still affects observations.
Uniform, explicit and normalized dispatch is checked. The primitive admits
signed/zero elapsed times; inverse admission separately requires 1..64 strictly
increasing timestamps after a nonnegative start.

### Real finite-map fitting

The shared model and loss are:

```text
damping = raw_damping^2 + 0.01
initial_state = raw_initial_state^2
A = [[-damping, -rotation], [rotation, -damping]]
loss = sum of squared errors / (2 * state_numel * observation_count)
parameter_next = parameter - (1/16) * gradient(loss)
```

Known initial columns come from `[[1,0.25],[0.25,1]]`. The tail case changes
only the first known entry by `1e-100`; fitting initialization stays the same.
Raw damping begins at `0.5 + 1e-100`, rotation at `0.8`, and raw initial state at
`[[0.9,0.6],[0.4,1.1]]`. These are stored coefficient/scale inputs. Training
observes `0.125,0.375` with two P3 substeps per interval. Validation uses
`0.0625,0.25`. Forecast targets at `0.5,0.75` remain relative to the known
generator's origin; prediction continues from the fitted training endpoint
over the original intervals.

Both `GraphJvp` and `Recurrence` create a fresh `PreparedField` for each fit;
recurrence prepares fresh parameter series. Damping and initial-state squares
remain in the graph. Six first
derivatives, a joint HVP, squared-direction seed history, four mixed
initial-state derivatives and a third derivative must all be nonzero. Export
precedes later differentiation of the original gradient handles. Imported
target snapshots are also consumed by the shared observation loss.

| Stored state | Observation loss |
|---|---:|
| Initial | `0.0131516241162594` |
| After update 1 | `0.0121950978289895` |
| After update 2 | `0.0113265442646306` |

Each update must reduce the fixed-data objective, and final loss must be below
90% of initial loss. The observed ratio is `0.8612277970009452`. This qualifies
bounded fitting improvement, not physical parameter recovery, identifiability
or general optimizer convergence.

### Independent references and continuation

`tools/decimal-observations-reference.py` certifies analytic targets with
directed MPFR at 1024 and 2048 bits. Each enclosure's endpoints must round to
the same 144-digit decimal, and both precisions must agree. Sine/cosine input
uncertainty uses their global unit Lipschitz bound.

The independent finite P3 reference uses the explicit scalar polynomial
`u I + v J`, with `J^2=-I`, and exact Fractions. Full gradient/Hessian rules are
cross-checked with a separate nilpotent algebra, including repeated raw-damping
and initial-state directions. For each update, the reader evaluates the
objective at actual stored parameter and target pairs, then independently
checks multiply-round followed by subtract-round SGD. Target error and solver
truncation are separate: `1e-139` concerns finite-map arithmetic and derivatives,
not continuous ODE error.

Both engines and fixed-data cases run uninterrupted, split after one update,
resumed to two updates, and replayed without updates. Final checkpoint bytes
agree within each backend/engine/case; trace segments, update counts, data
identities and parent hashes are checked. Replay restores fresh untracked
parameters and builds graphs for final derivatives, validation and forecasts.
Independent file inspection checks canonical envelopes, checksums, embedded
source identities, exact parameter blocks and exported shaped records.

Decimal numerical acceptance runs on CPU with the ordinary and isolated
known-data-tail cases for both engines. The `1e-139` ordinary and `1e-39`
tail-difference gates remain independent of primitive rounding. CUDA/HIP family
catalogues do not export the decimal kernels needed by this workload.

Primitive checks include signed/zero/tailed times and a generating tensor with
offset/transposed source storage. They do not claim direct strided
observation-input coverage after that tensor's arithmetic producer. The
[matrix owner](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific/inverse.rs)
checks decimal arithmetic before live matrix-field preparation, including
minimum-coefficient/minimum-scale negation. Accepted transforms still use the
original tensors so parameter history remains live. The boundary regression
is in [decimal_inverse.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific/decimal_inverse.rs).

### Inverse-fitting checks

Run the finite-map consumer and independently check its reference fixture:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example scientific -- decimal-inverse-verify
python3 tools/decimal-observations-reference.py --check
```

Example source: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

## Exact DECIMAL512 neural observation fitting

`scientific decimal-neural-observations-verify` connects exact observations to
shared `mlp`, `neural_loss_on_grid`, `neural_trajectory_on_grid`, typed SGD and
`experiment::Session`.
The broad `neural-ode` and `neural-dynamics` training controllers remain F64.

The fixture is a 3→1→2 accurate-Tanh MLP over two distinct two-coordinate
trajectories. Its inputs are time and state. Four raw parameter blocks contain
eight components; the hidden bias is the square of its raw parameter. Both
coefficient engines integrate two P3 steps at exact times `0.125` and `0.375`.
All data, parameters, time intervals, learning rates and reference values enter
as exact coefficient/scale pairs. Existing decimal matmul is an application
dependency; no GEMM implementation changes are involved.

Fixed observations come from checked host decimal damped-rotation Exp/Sin/Cos.
The solver's initial state is separate from the known state used to generate
targets. A paired case changes only one known-state coordinate by `1e-100`;
the initial loss and all eight parameter-gradient differences remain nonzero.
Training does not regenerate targets from the learned field or terminal state.

The fixture checks two exact SGD updates at learning rate `2` and requires
more than a 10% decrease in observation loss. Compare each stored optimizer
state with the independent finite-map reference. Bounded fitting improvement
does not establish recovery of the full damped-rotation vector field,
continuous-ODE accuracy, identifiability or training convergence.

### Independent finite map and derivative checks

`tools/decimal-neural-observations-reference.py` uses the retained directed
MPFR interval and dual machinery, together with a separate interval nilpotent
algebra. For raw hidden bias `c`, the direct scalar formula is:

```text
q = tanh(a*t + wx*x + wy*y + c*c)
s = 1 - q*q
beta = wx*vx + wy*vy
d = a + wx*bx + wy*by + beta*q
next_z = z + h*(b + v*q) + h*h*v*s*d/2
           + h*h*h*v*s*d*(beta*s - 2*q*d)/6
```

This differentiates the vector field directly and does not reproduce either
production coefficient engine. Reference generation uses 1024- and 2048-bit
precision and requires each interval's endpoints to round to one 144-digit result.
At each actual stored optimizer state, the report checker recomputes the
finite-map loss and derivatives using the actual fixed target pairs. It checks
the rounded multiply-then-subtract SGD transition, subsequent exact state,
held-out times and the forecast continued from the live training terminal.
Actual stored-state checks use 1024-bit directed intervals and certified
144-digit endpoint rounding. Binary floats only display diagnostic ratios.

Ordinary comparisons use a relative gate of `1e-138`; exact-tail comparisons
use `1e-38`. Check each backend explicitly, including numerical data,
initial/final state, training traces, checkpoint parameters and exported tensor
records for the same engine and data case. CPU checks alone do not establish
native execution or cross-backend parity.

All eight parameter gradients, all eight HVP components, tracked-seed history,
two mixed raw-bias/output-weight derivatives and the selected summed third
raw-bias derivative must remain nonzero. The direction is produced by a live seed
square with component weights `1..8`. First gradients are exported before
later derivatives use their original live handles. This checks parameter
producer history; initial-state gradients and gradients through the additional
forecast segment are not claimed by this fixture.

### Continuation and admission

Restoration produces fresh untracked raw parameters on the requested owner;
rebuild the model and its prepared coefficient field from those handles.
Detached exports preserve targets, states, loss and gradients. The independent
reader checks exact case/engine coverage, vector lengths, update counts,
checkpoint lineage and exported contents.

Admission checks order, nonempty `[batch,2]` state, positive hidden width,
parameter shapes, matching dtype/owner, cotangent dtype and target metadata
before field preparation. Empty rollout identity/history remains valid with
valid parameter blocks; recurrence still prepares its parameter series.

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example scientific -- decimal-neural-observations-verify
python3 tools/decimal-neural-observations-reference.py --check
```

Example source: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

## Exact DECIMAL512 trajectory regularization and refinement

`scientific decimal-regularization-verify` uses the shared neural trajectory
owner. It is a focused exact-input consumer; the broad neural/physics training
CLI remains F64.

### Shared regularizer and live controls

For ordinary Taylor coefficients `a[i,k] = z^(k)(t[i]) / k!`, the owner uses:

```text
Q = max(P, K)
R = sum_i (h[i] / B) * sum_state_entries (K! * a[i,K])^2
L = D + lambda * R
```

K is 3 or 4, P is the state solver order, and B is the batch size.
Coefficients are constructed through Q; the state is advanced through P.
The derivative is sampled at the left endpoint of each interval. Coordinates
are summed and batches averaged, with no extra division by duration, step
count or coordinate count. D retains the shared half coordinate-MSE and equal
observation weighting. Each objective prepares its field once; a parameter
update creates a new prepared field.

The unweighted core uses exact decimal zero, factorials 6/24 and an integer
batch divisor. The existing F64 branch retains division by batch and its
scalar-weight multiplication. Shared neural state/parameter and target
admission now runs before regularized field preparation as well as ordinary
rollout preparation. The live-weight seam checks scalar rank, dtype, owner,
cotangent and nonnegative value, then uses the original Tensor.

The fixed 3→1→2 accurate-Tanh MLP has raw parameters:

```text
[a, wx, wy, c, vx, vy, bx, by]
= [1/8, 1/4, -3/8, 2/5, -1/2, 3/4, -1/5, 3/10]
r = a*t + wx*x + wy*y + c^2
z' = [bx, by] + [vx, vy] * tanh(r)
```

The two initial rows are `[1/2,1/4]` and `[-1/4,3/4]`.
Raw mesh values `[1/4,1/2]` produce
`h[i] = eta[i]^2 + 1/16`, hence intervals `[1/8,5/16]`.
Raw weight `rho=1/2` produces `lambda=rho^2=1/4`.
Analytic damped-rotation targets remain fixed at times `[1/8,7/16]` when the
live mesh is differentiated.

Both engines run P2/K3 and P2/K4. The report includes states, local third/fourth
derivatives, D, R, L, all eleven raw-variable gradients, and nonzero selected
second/third derivatives. For the raw bias or either raw mesh scalar s:

```text
L_rho_rho = 2*R
L_rho_s = 2*rho*R_s
L_rho_rho_s = 2*R_s
```

A direct live zero weight retains derivative R. A squared raw zero weight
has zero first derivative and nonzero curvature 2R. Duplicating the batch
preserves D, R and L. Ordinary and regularized P2 states agree exactly despite
the deeper penalty coefficient prefix. A raw-bias `1e-100` perturbation
changes terminal state, penalty, total and selected penalty gradients.

One parameter-only SGD update at exact rate 2 lowers total loss by
12.4094% for K3 and 12.5941% for K4. The live mesh and weight remain fixed
during this update. This is bounded loss-descent evidence, not parameter
recovery or general optimization convergence.

### Independent finite map and continuous reference

`tools/decimal-regularization-reference.py` uses direct total derivative
formulas through order four, not the production coefficient recurrence.
With `q=tanh(r)`, `s=1-q*q`, `beta=w.v` and
`d=a+w.b+beta*q`, its factors are:

```text
F2 = s*d
F3 = s*d*(beta*s - 2*q*d)
F4 = s*d*(beta^2*s^2 - 8*beta*q*s*d + (4*q^2 - 2*s)*d^2)
z^(k) = v*Fk                 (k = 2, 3, 4)
Rk = (v.v / B) * sum_i,b h[i] * Fk(i,b)^2
```

The independent contraction differs from the runtime's coordinatewise
square/sum construction. Directed MPFR intervals at 1024 and 2048 bits
certify the same 144-digit fixture. A dual algebra supplies first gradients;
an independent three-direction nilpotent algebra checks the mixed and third
weight derivatives. The checker reconstructs each actual rounded SGD update
and independently evaluates every updated state and local derivative.

A separate autonomous subfamily sets a and b to zero while retaining
state feedback. With `beta=-13/32` and elapsed horizon `T=1/2`:

```text
r(T) = asinh(sinh(r(0)) * exp(beta*T))
z(T) = z(0) + (v/beta) * (r(T)-r(0))
A(q) = q^2/2 - 7*q^4/4 + 5*q^6/2 - 9*q^8/8
continuous R3 = (v.v/B) * beta^3 * sum_b [A(tanh(r(T))) - A(tanh(r(0)))]
```

This gives independent continuous state and penalty references. Both engines
run P2/P4 at 2/4/8 steps over the same fixed horizon, without changing the
data-observation objective.

| Solver | Steps | Maximum state error | Absolute penalty error |
|---|---:|---:|---:|
| P2 | 2 | 9.46805e-5 | 1.86151e-5 |
| P2 | 4 | 2.28807e-5 | 9.24729e-6 |
| P2 | 8 | 5.62409e-6 | 4.60742e-6 |
| P4 | 2 | 5.20609e-9 | 1.85853e-5 |
| P4 | 4 | 2.11537e-10 | 9.23663e-6 |
| P4 | 8 | 9.90403e-12 | 4.60438e-6 |

The two P2 state-error ratios are 4.1380 and 4.0683. The P4 ratios are
24.6108 and 21.3587 for this bounded sequence. Penalty ratios are approximately
2.006–2.013, reflecting the left-endpoint quadrature. The fixed gates are
state ratios greater than 3 for P2 and 12 for P4, and penalty ratios greater
than 1.5. These checks distinguish finite-map arithmetic accuracy from
continuous discretization error. They do not establish asymptotic ratios
for arbitrary models, horizons or meshes.

### Regularization checks and limits

The fixture uses relative gates `1e-138` for ordinary comparisons and `1e-38`
for tail differences. Its independent checker requires complete case/vector
coverage, canonical decimal pairs, fixed targets and grids, forward-work counts,
updated trajectories and ratios recomputed from accepted errors.

Use the current [scientific startup guide](../getting-started/scientific-examples.md)
with the CPU consumer:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example scientific -- decimal-regularization-verify
python3 tools/decimal-regularization-reference.py
```

Example source: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

Initial-state/start-time later derivatives, duplicated-batch gradients and all
parameter gradients at zero weight remain separate coverage boundaries.

## Scientific and higher-order checks

`big_decimal_scientific.rs` uses `x=1+δ` with `δ=10^-18` or `10^-100`.
It exercises a polynomial and its first three derivatives, actual high-precision
directions, retained Taylor coefficient gradients, automatic Taylor and
repeated-JVP jets. Full-width bound parameters include a high coefficient and a
unit tail to detect ABI truncation.

The Riccati checkpoint uses `y'=a*y²` with `a=h=1/10`, through degree four or six.
Its coefficients and finite polynomial step are checked against independent
integer expressions. First/second reverse derivatives use absolute error bounds
of `1e-23` and `1e-139` respectively. The comparison is with the finite
polynomial; infinite-series truncation error is not hidden in arithmetic error.

`big_decimal_higher_order.rs` covers saved-mask alias rejection, all four mask
types, strided selection, broadcasts, actual retained seeds, min/max ties,
narrow/cat assembly and coefficientwise casts. Both Jacobian algorithms and
graph variants are checked for `F(x,y)=[x³+2xy,y²]`, then differentiated again.
The same tests include a Hessian and HVP. The checkpoint case uses exact decimal
perturbations and repeated boundary ports. It checks graph VJP, graph JVP,
terminal/graph automatic Taylor through degree three, and later gradients with
respect to both the primal and supplied coefficient. The width macro exercises
both registered decimal widths on CPU.

`checkpoint_taylor.rs` separately covers frozen integer ports, multi-output and
nested replay, dependent/repeated inputs, coefficient histories, global preflight,
metadata failures, retry and structural inactivity. Its logical transfer cases
cover offset/strided views and gradients returning to the original owner.
Those transfer cases use F64; they do not qualify mixed-owner decimal transport.





## Native scope and applications

The scientific executable selects CPU/CUDA/HIP explicitly; its broader
neural/physics training modes use F64. Dedicated CPU DECIMAL512 consumers cover
the contracts described above. The [native execution guide](scientific-native-gpu.md)
explains operation-image requirements and current limits. Mixed-owner decimal
transfers remain unqualified.

## Current scientific limits

The focused consumers above qualify their stated finite maps, reference gates
and continuation workflows. They do not establish broader DECIMAL512
neural/physics training or a general convergence result. Those application modes
still use F64.

Mixed-owner decimal transfers remain unqualified, and repository CUDA/HIP
family catalogues do not export decimal kernels. Shared-memory staging and
performance tuning require their own functional and accuracy evidence.
