# Math functions

The shared math layer defines full-domain and explicitly bounded functions.
A bounded optimization requires its documented input domain; it is not a silent
replacement for a general-purpose operation.

## Usage and support

```rust
use clumsy_compute::{Simd128, ops::{Exp, Round, Sqrt, UnaryOp}};
let value = Exp.scalar(1.0f32);
let rounded = Round::default().scalar(2.5f64); // 2: ties to even, not away from zero.
let packet = Sqrt::default().vector128(Simd128::<f32>::from_buffer([1., 4., 9., 16.]));
```

Tensor execution uses `tensor.apply(Exp)?`, and captured operation identities
are registered with `clumsy_nn::ModuleRegistry::with_builtins()`.
CPU, CUDA and HIP use the existing layout, Memory, kernel argument and launch paths.
All existing unary operations also have named Tensor shortcuts such as `exp()`,
`sqrt()` and `relu()`. Configured activations expose default/custom pairs.
See [unary backward](unary-backward.md) for the complete shortcut and VJP catalogue.

The [compute capability table](../features/clumsy-compute.md#unary-operations)
lists every operation by element type, and its
[routing table](../features/clumsy-compute.md#routing) says which
implementation each target selects.

### Expansion scalars

`FloatExpansion<f32, N>` and `FloatExpansion<f64, N>` also provide a CPU-oriented,
allocation-free scalar math prototype. This is **not** Tensor, SIMD, backward or
GPU kernel registration, and does not inherit primitive-scalar ULP or
special-value guarantees.

```rust
use clumsy_compute::{FloatExpansion64, ops::{Sqrt, Nroot, Pown, UnaryOp, BinaryOp}};
type E = FloatExpansion64<4>;
let root = Sqrt::default().scalar(E::from(2.0));
let seventeenth_root = Nroot.scalar(E::from(2.0), 17u32);
let inverse_cube = Pown.scalar(E::from(2.0), -3i32);
let norm = E::from(3e200).hypot(E::from(4e200));
let angle: E = "0.1250000000000000000000000000000001".parse().unwrap();
let (sin, cos) = angle.sin_cos();
```

The surface includes powers/roots, exp/log families, trig and inverse trig,
hyperbolic and inverse hyperbolic functions, comparisons and all rounding modes,
precision-aware constants, decimal input/output, and caller-supplied random bits.
`Powi` takes a `u32` exponent and `Pown` an `i32` one. Degree/exponent inputs are
runtime operands, not configuration fields. `Nroot` and `Pown` use empty
operation configurations. The expansion adapters do not register graph
derivative identities.

The complete report-to-function inventory, domains, algorithms and reproducible
reference checks live with the numerical owner in
[the expansion math inventory](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/dtype/float_expansion/MATH.md)
and its type rustdoc. The
[compute notices](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/THIRD_PARTY_NOTICES.md)
credit the papers, generated constant formulas and validation tools for both
expansion and decimal arithmetic. More limbs
do not extend the base exponent range or guarantee correctly rounded results.
Full/Approx roots/reciprocals and Native/Accurate tanh reuse one expansion
implementation; other scalar types retain their existing evaluators.

Neg is explicitly wrapping for primitive integers and bit-preserving for
floating sign changes, rather than relying on a generic arithmetic negation.
Custom value types may implement `UnaryOp<Custom>` for `Neg` explicitly.
Identity is generic over Copy values. Other operations do not acquire unsupported
dtypes through implicit conversion.

The F32 Exp adjoint uses the actual output and preserves zero/infinity/NaN
multiplication semantics. Compute defines analytic VJPs for the supported
backward signatures, including each activation variant. CPU, CUDA and HIP
Tensor backward use those declared rules and preserve the operation configuration.
Narrow forward storage does not itself qualify a backward signature. The typed CPU
adapter and selected [precision cases](../tensors/precision-contracts.md) have their
own contracts. Higher-order graphs require an admitted operation-owned recipe;
see [unary derivatives](unary-backward.md).

## Numerical contracts

Operation documentation in `clumsy-compute/src/ops/unary.rs`, `activation.rs`,
and `backward.rs` defines the respective forward and derivative contracts.
These contracts include:

- Neg and Abs change only the stored sign bit, so NaN payloads survive them.
  Relu zeroes only negative values, so a NaN stays a NaN; Sign maps a NaN to
  positive zero.
- Round defaults to ties-to-even; `Round(RoundMode)` also selects ties-away,
  toward zero, up, or down. Integer rounding operations are identity.
- Sigmoid and SiLU use stable exponential expressions. CPU/CUDA/HIP Accurate
  evaluators retain the strong tail behavior; shaders follow native math and
  underflow. Native permits the documented ML error budget.
- GELU defaults to Native tanh approximation. Full selects erf GELU and Quick the
  1.702-sigmoid formula. For a tighter tanh-GELU, evaluate Tanh on F64 and narrow.
  Formula and variant choices are preserved through backward.
- FP8 uses the native-half path only when `FP16_NATIVE` is true. Without
  native half support, implicit arithmetic/activation/power intermediates are
  F32 and narrow directly to FP8. Explicit F16 conversions still request F16;
  Sqrt and already-F32 native activations do not acquire an extra half step.
  E5M2 mathematical-infinity exceptions and finite saturation remain distinct.
  This removes an unnecessary F16 rounding, not every possible F32 rounding.

Activation variants are operation-local; no arithmetic policy changes their
selection. `Sqrt(Policy)` and `Rsqrt(Policy)` carry explicit Full/Approx choices;
their `default()` constructors alone inherit the build policy. Tensor uses
`apply(Sqrt(policy))` and `apply(Rsqrt(policy))`. RNG, normalization and AdamW
pin Full. Sqrt/Rsqrt also retain their explicit `approx` value methods.

F16 Sqrt retains the F32 working path with the selected policy. Full F64 Sqrt
uses vendor math when enabled, otherwise the CUDA libm path and CPU intrinsic. Approx permits
documented CUDA/AMD leaves, including coarse F64 roots; see
[arithmetic policy](arithmetic-policy.md) for accuracy, execution and FTZ controls.

Accurate Sigmoid uses the defining logistic identity with `exp(-abs(x))`.
Accurate SiLU evaluates `x*sigmoid(z)`, `z=x`, with
`h=exp(-abs(z)/2)` and negative branch `((x*h)*h)/(1+h*h)`. This follows directly
from the exponential identity and preserves weighted tails. F32 results use F64
working arithmetic on CPU/CUDA/HIP. See the
[formula definitions, MPFR comparison and validation limits](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/VARIANTS.md#accuracy-checks-and-backend-limits).
CUDA F32 Exp uses the attributed SLEEF adapter below.
Shader F32 uses its native exponential in the direct formula; F64 retains
own-precision arithmetic. Shader outputs receive no positive subnormal floor.

### Portable math and vendor-reference compatibility

`vendor-math` is **opt-in and disabled by default**. Built-in math is the portable
implementation, not a bit-exact reimplementation of CUDA libdevice or HIP OCML.
Different CPU/GPU evaluators may produce different last bits for identical inputs.
An intermediate F32 difference can cross a BF16 rounding boundary, producing
adjacent BF16 outputs. Such a difference is accepted within the operation's
documented portable reference tolerance; it is not by itself a mathematical defect.

Keep mathematical accuracy and reference compatibility separate:

- **Built-in math:** retain each primitive's documented accuracy, domain and
  special-value contract. Comparisons with vendor-backed references such as ATen
  may use explicit, more relaxed operation/dtype-specific tolerances. A primitive's
  ULP target is not a universal error bound for a composite operation.
- **GPU `vendor-math`:** select the corresponding ordinary vendor primitives and
  compare identical input bits under the operation/dtype's reference budget.
  Matching a library does not guarantee bitwise equality across operation
  sequences, tile schedules, devices or SDK versions. CPU math is unchanged by the feature.
- Neither mode permits changing formulas, working dtype, special-value handling,
  FTZ or compiler fast-math merely to pass a comparison. Other tests retain their
  thresholds unless their owning contract explicitly defines another budget.
  Performance targets are independent of numerical tolerances.

The saved-input `paged_fa2` SDPA replay and captured split-combine regression use
the following finite-output comparison against ATen CUDA FlashAttention:

| Output | Acceptance in built-in and vendor-math modes |
|---|---|
| BF16 | `abs(actual-reference) <= 1e-3 + 8e-3*abs(reference)` |
| F32, including F32 output with BF16 matrix operands | The original `3e-5` absolute/relative bound |

The BF16 budget permits different tile/split schedules: rounding exponential
weights to BF16 before PV is not invariant under a change of softmax scaling.
The absolute term covers cancellation near zero, where output ULP counts are
not a useful composite-error bound. Comparison does not round the outputs again.
These finite fixtures reject NaNs and infinities in either output. Replay reports
how many values fall outside the original strict bound and saves `accuracy.json`
with output-dtype ULP distributions. Higher-precision diagnostics
on identical inputs distinguish mathematical accuracy from ATen's rounding schedule.
This budget does not change gradient checks, full-model tolerances or other dtypes.

`clumsy_compute::accuracy::ulp_report(actual, reference)` provides the shared
slice report with the `alloc` feature. It uses existing `FloatConstants` and
`CastImpl<f64>` capabilities, without imposing an acceptance policy. Error is
measured in the reference's local spacing in the slice element type, not by
counting representable values crossed. Pass BF16 slices for BF16 ULPs; F32
buffers containing widened BF16 values otherwise select F32 spacing.
The report contains fixed ULP buckets, nearest-rank p50/p90/p95/p99, the worst
ULP pair and its absolute error, maximum absolute error and scaled RMSE.
NaN and infinity pairs are counted separately and excluded from finite-pair
statistics; empty finite populations have no percentiles or error summaries.
The histogram's final bucket contains errors above its last upper bound.

Portable implementations use independently developed methods or appropriately
licensed sources. Do not extract or copy proprietary vendor implementations or
coefficient tables to force bitwise parity without permission. Numerical equality
alone is not a licensing conclusion; provenance and applicable permissions are
separate from the numerical contract. See [opt-in GPU vendor math](../backends/vendor-math.md)
for library selection and build requirements.

## Full-domain helpers versus bounded RNG helpers

`clumsy_compute::math` exports `sin_f32`, `cos_f32`, `sin_f64`, `cos_f64`,
`exp_f32`, `exp_f64`, `expm1_f32`, `expm1_f64`, `tanh_f32`, and `tanh_f64`.
The full-domain implementations are under `src/math/full/`, with their
coefficients, range reduction and license notices. CPU math and F64 use them.

CUDA F32 dispatch is in `src/math/cuda_f32.rs`. SLEEF's FMA polynomial handles
Exp on `[-87,88]`; Norbert Juffa's FMA reduction and polynomials handle F32
sine/cosine for `abs(x)<125`.
The full-domain implementation handles larger angles and exponential tails;
these are full-domain functions, not unchecked bounded approximations.
The one-output-ULP targets, signed-zero and nonfinite rules are retained.
The Exp source is pinned to SLEEF `7623d6cfa2712462880fa63a4d0f0b5f775d1a83`,
`src/libm/sleefsimdsp.c`, with the existing Boost license retained alongside it;
the sine/cosine source and its BSD license are named beside the code.
No external math-library runtime, global fast-math flag or Tensor cast is added.

CUDA F32 Tanh shares one Expm1 call across its input regions and keeps each
region's threshold and return expression; this applies to CUDA only.
CPU F32 Log processes whole 256/512-bit packets to expose libm's arithmetic to
LLVM. Other math functions use their declared packet fallbacks.

The bounded RNG sine/cosine helpers, `sin_cos_pi_f32_bounded` and
`sin_cos_pi_f64_bounded`, are separate functions. They have restricted input
domains and are not valid replacements for general Sin/Cos.
Working precision and output storage remain distinct; no temporary Tensor cast
is required to call a narrow value operation.

### Explicit bounded functions

Kernel authors with an established input range can call the math core directly:

```rust
use clumsy_compute::math::{exp_f32_bounded, sin_cos_f32_bounded, silu_f32_bounded};
let exponential = exp_f32_bounded(-2.0);
let (sine, cosine) = sin_cos_f32_bounded(1.0);
let activation = silu_f32_bounded(3.0);
```

| Function | Required finite input | Output-ULP target |
|---|---|---:|
| `exp_f32_bounded` | `-87 <= x <= 88` | 1 |
| `sin_cos_f32_bounded`, `sin_f32_bounded`, `cos_f32_bounded` | `abs(x) < 125` | 1 |
| `sigmoid_f32_bounded` | `abs(x) <= 87` | 2 |
| `silu_f32_bounded` | `abs(x) <= 87` | 3 |

These functions do not validate, clamp, or fall back for out-of-range input.
Outside the stated domain the numerical result is unspecified. This is not a
Rust memory-safety precondition and the functions do not use unchecked float-to-int
conversion. They remain callable on CPU, but are not a CPU performance policy.
An observed or statistically likely activation range is not an established bound;
use the ordinary operations when values, infinities or NaNs can exceed the domain.

The full-domain CUDA Exp/Sin/Cos implementations select the bounded cores
where valid and use full-domain fallbacks outside those bounds. Accurate
SiLU uses the shared formula evaluator directly, with no CUDA range dispatch.
Trig swaps/sign changes use predicated selections rather than four quadrant
branches. Small-value selections preserve signed zero and subnormals.

The bounded CUDA Sigmoid/SiLU cores use a hardware reciprocal and FMA residual
correction for their known `[1,2]` denominator, with an explicit sign restoration
for zero. Only this normal reciprocal uses FTZ; input/result arithmetic is not
flushed.
This private activation calculation is not a general correctly-rounded Div API.

Bounded Exp uses a single exact power-of-two scale: its exponent is in
`[-126,127]` and its output is normal throughout the documented interval.
