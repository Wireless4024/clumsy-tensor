# Scalar math coverage and limits

`FloatExpansion<T, N>` owns the numerical algorithms for both F32 and F64.
They require neither allocation nor `std`. Operation adapters forward to these
methods; they do not register Tensor kernels, graph derivatives or GPU execution.
Expansions use scalar traversal at every component count. Native functions supply
iteration seeds only. They are not a fallback for the final precision.

## QD-report inventory

This maps the scalar functionality discussed by Hida, Li and Bailey,
[*Library for Double-Double and Quad-Double Arithmetic*](https://www.davidhbailey.com/dhbpapers/qd.pdf),
May 8, 2008, sections 3–7,
to its local owner. It covers the function families, not every alternative
arithmetic algorithm or the report's C++/Fortran wrappers and platform benchmarks.
The implementation is generalized to arbitrary positive `N`, not a transcription
of fixed four-double iteration counts or tables.

The related earlier paper is
[*Algorithms for Quad-Double Precision Floating Point Arithmetic*](https://www.davidhbailey.com/dhbpapers/arith15.pdf),
preprint dated October 30, 2000. These are mathematical references; the
[package inventory](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/THIRD_PARTY_NOTICES.md#floating-expansion-methods)
also credits Shewchuk's expansion arithmetic and Payne–Hanek range reduction.

| Report surface | Public methods / traits | Algorithm and owner |
|---|---|---|
| Arithmetic and renormalization (§3) | `normalized`, `+`, `-`, `*`, `/`, `FusedMulAdd` | TwoSum grow/compress, fused product residuals, quotient corrections; `float_expansion/scratch.rs` |
| Integer powers (§4) | `sqr`, `cube`, `powi(u32)`, `pown(i32)` | Exponentiation by squaring; reciprocal first for negative exponents; `real.rs` |
| Roots (§4) | `sqrt`, `nroot(u32)`, `cbrt` | Binary-scaled square-root Newton with fused residual; other integer roots compose the shared log/exp rather than the paper's separate inverse-root Newton; `math.rs` |
| Exponential/logarithm (§5) | `exp`, `ln`, `log10` | ln(2) range reduction and Taylor; normalized logarithm Newton, with a direct near-one series to avoid cancellation; `math.rs` |
| Trigonometry (§5) | `sin`, `cos`, `sin_cos`, `tan` | Full finite-range fixed-point 2/pi reduction followed by Taylor on [-pi/4, pi/4]; `trig.rs` |
| Inverse trigonometry (§5) | `asin`, `acos`, `atan`, `atan2` | Scaled two-coordinate Newton; endpoint-stable square-root formulas; `trig.rs` |
| Hyperbolic functions (§5) | `sinh`, `cosh`, `sinh_cosh`, `tanh`, `asinh`, `acosh`, `atanh` | Stable expm1/log1p formulas, reciprocal scaling, no unscaled large squares; `math.rs` |
| Comparison and rounding (§6) | `PartialEq`, `PartialOrd`, `abs`, `signum`, `is_zero`, `round`, `floor`, `ceil`, `trunc` | Numerical sum, including unordered/overlapping limbs; all RoundMode tie/direction rules; `real.rs` |
| Decimal input/output (§6) | `FromStr`, `Display`, `LowerExp` | Fixed-stack integer rational conversion; decimal rounding from the exact limb sum; `text.rs` |
| Random values (§6) | `random(next_u64)` | Caller-owned random bits on a precision-aware binary grid; `real.rs` |
| Constants (§7) | `pi`, `frac_pi_2`, `frac_pi_4`, `e`, `ln_2` | Nonoverlapping component tables through the base's subnormal limit; `constants.rs` / `real.rs` |

Additional useful scalar functions are `recip`, `rsqrt`, `hypot`, `ldexp`,
`powf`, `exp2`, `expm1`, `log1p`, `log2`, and `ln_10`. Repeated `hypot` calls form
a scaled multi-component norm without squaring unscaled large or tiny values.
Paired outputs are exposed through inherent methods.

## Caller-provided workspace

`Add`, `Sub`, `Mul`, `Div`, and `Fma` expose `scalar_with_scratch` through their
operation traits. `Scratch` is the complete fixed workspace layout; the caller
supplies a `Memory<Scratch, Access=ReadWrite>` view by value, cloning the handle
when reusing the backing. It requires neither a Copy
owner nor initialized payload. Every scratch read follows a write, and a buffer
can be reused after a call completes. `normalized_with_scratch` accepts the same
kind of view for `[T; N]`. Accesses use Memory load/store, without a native-pointer
escape, so a backend may represent its buffer with a descriptor.

| Operation | Workspace capacity in base components |
|---|---:|
| Normalize | N |
| Add / subtract | 2N |
| Multiply | 2N² |
| FMA | 3N² |
| Divide | 7N² remainder + 3N quotient + N reusable normalization |

The ordinary operators and `scalar` adapters declare local uninitialized backing
and pass its pointer to the same core. Input/output
values remain fixed-size values; this interface does not make them runtime-sized.
FMA retains product residuals and the addend until one final compression.

```rust
use clumsy_compute::{FloatExpansion32, ops::{Fma, Policy, TernaryOp}};
use core::mem::MaybeUninit;
type E = FloatExpansion32<2>;
type Scratch = <Fma as TernaryOp<E>>::Scratch;
let mut backing = MaybeUninit::<Scratch>::uninit();
let memory = backing.as_mut_ptr();
// The local backing is live, aligned, exclusive, and covers the complete layout.
let result = unsafe {
    Fma(Policy::Full).scalar_with_scratch(
        E::from(1.5), E::from(2.0), E::from(0.5), memory)
};
assert_eq!(result.limbs, [3.5, 0.0]);
```

`FloatExpansion<T, N>` is scalar-only for every `N`. It has no `VectorElement`
registration, including for small instances that would fit a packet. Explicit
`Simd128`/`Simd256`/`Simd512` use therefore fails at compile time. A scalar batch
worker can allocate one workspace and reuse it for successive
`scalar_with_scratch` calls; workspace reuse does not require packet storage.
Generic workers must select scalar traversal before entering a packet-only path.

```compile_fail
use clumsy_compute::{FloatExpansion32, Simd128};
let _ = Simd128::splat(FloatExpansion32::<2>::from(1.0));
```

```compile_fail
use clumsy_compute::{FloatExpansion64, Simd128};
let _ = Simd128::splat(FloatExpansion64::<128>::from(1.0));
```

## Domains and numerical contract

- Inputs, intermediate results and outputs follow the type's finite-input
  prototype contract. Domain violations trigger `device_assert!` when enabled;
  disabled guards do not promise IEEE special-value semantics. Invalid-domain
  math still terminates; no caller-configurable iteration limits are needed.
- `sqrt` accepts x >= 0; `rsqrt` and `ln`/`log2`/`log10` require x > 0.
  `nroot` requires positive degree, with odd degree for negative input.
  `powf` requires a strictly positive base; use `pown` for negative bases.
  `powi(0)` and `pown(0)` return one, including for zero base.
- `asin`/`acos` require |x| <= 1, `acosh` requires x >= 1, `atanh` requires
  |x| < 1, and `log1p` requires x > -1. `atan2(y, x)` excludes the origin.
  Trigonometric angles are in radians. `atan2` returns [-pi, pi]; its first
  argument is y. Signed zero is not retained.
- There is **no correct-rounding or guaranteed-precision contract**. Iteration
  counts grow with precision, but the exponent range remains the base's range.
  Normalizing a calculation near one limits its working precision to about
  149 bits for F32 or 1074 bits for F64, even if more limbs can represent sparse
  input data. Underflow loses residuals; subsequent rescaling or division can
  amplify that absolute error. More limbs are not unlimited precision.
- Exponential overflow, nonfinite quotients and an unrepresentable norm remain
  outside the finite-range contract. Scaling avoids common intermediate
  overflows, not every possible intermediate-range failure. Very negative
  exponentials may underflow to zero. Large tanh saturates only when its tail
  is below the base's subnormal range, not at native mantissa precision.
  Exponential reduction retains the ln(2) table tail and fused product residual
  even for one output limb; a rounded constant is not an exact overflow cutoff.
  Hyperbolic functions use the same reduction with a final binary scale, rather
  than first rounding `x - ln(2)` near the finite-result boundary.
- Trigonometric reduction is not limited to small arguments. Its 2304-bit 2/pi
  table and 1152-bit fractional accumulator follow the F64 exponent range,
  independently of N. The direct small-angle path retains subnormals. This
  still does not imply correctly rounded phase or results near zeros/poles.
- `Sqrt`/`Recip` Full and Approx, and `Tanh` Native and Accurate, all reuse this
  expansion evaluator. No cheaper expansion leaf is provided. The operation's
  configuration selects its native-scalar policy independently. `Round`
  preserves its selected direction. `Powi` remains unsigned; `Pown` is separate.
  Primitive-scalar ULP and IEEE-special-value promises do not apply to expansions.

## Decimal and random interfaces

Decimal input accepts an optional sign, digits and decimal point, and optional
signed `e`/`E` exponent. It rejects whitespace, separators, NaN and infinity.
A value whose leading component is beyond the finite range returns
`ParseFloatExpansionError::Range`. So does a value just inside it whose rounded
components would normalize past the largest finite component, which the
expansion cannot hold in normalized form. Underflow may yield zero. The parser
retains 1384 significant decimal digits, enough to hold every component
rounding boundary of the F64 exponent span exactly, plus a sticky tail, and
rounds successive rational residuals into components. It is not a promise of
correctly rounded complete-expansion arithmetic or an external binary codec.

Both Display and LowerExp use scientific notation. Formatting precision is the
number of fractional decimal digits, rounded nearest-even on the **exact sum**
of the limbs. Default precision follows the nominal component precision and
trims trailing zeroes. Default text is not a lossless codec for arbitrarily
sparse limbs; request enough decimal digits to retain such tails. Formatting
uses fixed stack storage even for larger requested precision.

`random` requires independent uniform words from its caller; it owns no seed,
global state or generator. It draws `min(N * mantissa_bits, -min_subnormal_exp)`
bits and returns a uniform point on that binary grid in [0, 1). It is not a
cryptographic RNG.

## Reproducible evidence

- `tests/float_expansion.rs`: underlying arithmetic and layout across counts.
- `tests/operation_scratch.rs`: uninitialized/dirty workspace, guarded regions,
  pointerless Copy Memory, FMA cancellation, caller-owned scratch, scalar expansion loops,
  packet reuse for packet-capable types and bound operation forwarding.
- `tests/float_expansion_math.rs`: numeric comparison/rounding, typed adapters,
  policy reuse, exponent extremes, tiny increments, domains, decimal roundtrips,
  sparse tails and random-grid endpoints; also run with debug assertions (the dev profile).
- `tools/compute-probes/float_expansion_math.rs` piped into
  `tests/float_expansion_mpfr.py`: exact component sums compared with independent
  MPFR at 4096 and 8192 bits, including large-angle phase, near-one cancellation,
  root/log/hyperbolic endpoints, subnormals, large degrees, saturated precision,
  parsing and decimal rounding. This is sampled CPU evidence, not a proof of
  worst-case accuracy, correct rounding, or GPU behavior. This optional oracle
  requires Python 3 and the host MPFR shared library.
- `tests/serialization.rs`: stable empty configurations and typed operands;
  degree/exponent are runtime operands, not configuration fields.
- `cargo xtask math-constants --check` recomputes the committed constant tables
  using Clumsy integer intervals and certifies the rounding and digit extraction.
  It also checks the full Bernoulli cache with Python 3 exact-rational arithmetic.
  Regenerate the constant tables with `cargo xtask math-constants`; that command
  and normal builds need neither Python nor MPFR. The Rust library uses pinned
  libm for seeds.
