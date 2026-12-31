# Square, cube, and powers

Square/cube, floating exponentiation, and integer exponentiation use separate
operations. The exponent type and policy remain explicit. For Tensor derivatives,
see [unary derivatives](unary-backward.md).

## Public value calls

```rust
use clumsy_compute::{F16, ops::{UnaryOp, BinaryOp, Sqr, Cube, Powf, Powi}};

assert_eq!(Sqr.scalar(3.0f32), 9.0);
assert_eq!(Cube.scalar(-3.0f32), -27.0);
assert_eq!(Powf.scalar(F16::from_f32(4.0), 0.5f32).to_f32(), 2.0);
assert_eq!(Powf.scalar(-2.0f64, 3.0f64), -8.0);
assert_eq!(Powi.scalar(-1.0f32, u32::MAX), -1.0);
assert_eq!(Powi.scalar(f64::NAN, 0u32), 1.0);
```

The methods in this example are exercised by `clumsy-compute/tests/power.rs`
and the operation rustdocs. `clumsy-compute/src/ops/power.rs` owns the operations.
Powf is adapted from Candle's Pow operation; Powi is a separate integer-exponent
algorithm, not a call to Powf with a converted exponent.

| Operation | Base/value types exported | Additional operand | Output |
|---|---|---|---|
| Sqr, Cube | F32/F64/F16/BF16/E4M3FN/E5M2; U8/I8/U16/I16/U32/I32/U64/I64 | None | Same dtype |
| Sqr, Cube | BigDecimal<3>/BigDecimal<15> (`clumsy-kernels-unary`'s `bigdecimal` feature, which `clumsy-kernels` always enables; host only) | None | Same dtype |
| Powf | F32/F16/BF16/E4M3FN/E5M2 | F32 | Base dtype |
| Powf | F64 | F64 | F64 |
| Powf | DECIMAL128/DECIMAL512 (host) | Same width | Base dtype |
| Powi | F32/F64/F16/BF16/E4M3FN/E5M2; DECIMAL128/DECIMAL512 (host) | U32 only | Base dtype |

FP4 and E8M0 arithmetic is not supplied. Powi does not silently accept an I32,
U64, float, or negative exponent. An unsuffixed integer literal may infer U32;
a separately typed I32 variable does not meet the interface. There is no new
ambiguous Pow alias or automatic mixed-dtype tensor dispatch. `Tensor::apply`
accepts the subsequent UPowf/UPowi bound operations; see [Unary derivatives](unary-backward.md).

## Sqr and Cube

Sqr evaluates `x * x`; Cube evaluates `(x * x) * x`. These reuse the existing
stored-element multiplication rules. Primitive integers explicitly wrap modulo
their storage width, in debug and release builds. Other supported/custom types
retain their Mul semantics; the generic implementation requires same-type output.

For narrow floats, Cube includes the rounding/conversion after the first stored
multiplication. It is not evaluated as an F32 power with one final conversion.
Consequently, Cube on F16/BF16/FP8 need not have the same stored bits as Powi with
exponent three. The tests pin this difference instead of asserting false identity.
Sqr maps negative zero to positive zero; Cube retains negative zero for the
ordinary floating cases. Arithmetic NaNs preserve class, not payload/sign.

No transcendental call, floating exponent, or implicit FMA replaces these two
multiplications. Scalar, SIMD, and vector/scalar-tail mapping use the same rules.
The existing half/BF16/FP8 arithmetic policy remains described in
[Narrow arithmetic](narrow-arithmetic.md).

## Powf

Decimal `Powf` rounds the real power once, even at integer exponents. This
can differ from `Powi`, which rounds after each product. See the [Decimal
domain and rounding rules](../development/bigdecimal-scientific.md#real-powers-and-arcsine).

### Exponent precision is independent of storage precision

`BinaryOp<T, R = T>` permits an independently typed scalar RHS. Existing
homogeneous users retain `BinaryOp<T>`, their associated output type, and their
packet methods. Homogeneous packet methods explicitly dispatch through the
homogeneous implementation; they do not turn a half exponent into F32 after
it has already lost precision. For uniform exponents, capture the actual RHS
value in a unary map:

```rust
use clumsy_compute::{F16, Contiguous, RawTensor, ops::{BinaryOp, Powf}};

let input = [F16::from_f32(4.0); 17];
let mut result = [F16::from_f32(0.0); 17];
let exponent = 0.5f32;
let source = RawTensor::from_raw_parts(input.as_ptr(), Contiguous::new(17));
let output = RawTensor::from_raw_parts_mut(result.as_mut_ptr(), Contiguous::new(17));
unsafe { source.map(&output, &|value| Powf.scalar(value, exponent)); }
assert!(result.iter().all(|value| value.to_f32() == 2.0));
```

The closure captures one uniform exponent without allocating an exponent tensor.
For independently typed input tensors, RawTensor's deferred binary methods
accept `BinaryOp<T, R>`; see [Raw tensors](raw-tensors.md).

### Numerical policy

The software scalar/kernel implementation uses the `libm` crate
(`default-features = false`). Opt-in GPU `vendor-math` selects vendor F32/F64
power functions and their accuracy contracts. SPIR-V F32 uses native shader
power. These choices do not select the explicit `Powf::approx` composition.

The explicit F32-working `Powf::approx` evaluates `exp2(log2(base) * exponent)`.
CUDA uses generated, non-FTZ `nvvm::lg2_approx_f` and `nvvm::ex2_approx_f`;
SPIR-V uses native shader log2/exp2, and CPU/HIP use the libm
`log2f`/`exp2f` composition. F64 has no approximate
composition. `approx` is intended for positive finite bases and finite
exponents. It has no global
ULP/relative-error bound and does not preserve full Pow identities: a negative
base with an integer exponent, zero-to-zero, or one-to-infinity can produce NaN.
The exponent multiplication can amplify logarithm error near one.

F16/BF16 widen to F32, compute, and narrow nearest/even. FP8 also works in F32;
its final conversion passes through F16 only when native half support is
available, otherwise it narrows directly from F32. Finite-input overflow saturates.
E5M2 separately preserves mathematical infinite results from zero/nonfinite
inputs or nonfinite exponents, before that saturation; finite-input overflow
still saturates. E4M3 has no infinity. NaN class and rounded-zero signs follow
the reference contract. The algorithm/conversion sequence is the contract;
it does not promise universally correctly rounded real exponentiation.

```rust
use clumsy_compute::ops::{BinaryOp, Powf};
assert_eq!(Powf.scalar(-2.0f32, 3.0f32), -8.0);
assert!(Powf.approx(-2.0f32, 3.0f32).is_nan());
```

## Powi

Powi accepts the complete unsigned 32-bit exponent domain. The exponent is
never converted to F32 or reinterpreted as I32. For example, 16,777,217 and
U32::MAX are odd; `Powi(-1, exponent)` returns -1 for both. Those are native
CPU/CUDA regression cases, not merely source-level type checks.

The algorithm is left-to-right binary exponentiation. For nonzero n it starts
with the base, visits the remaining bits from high to low, squares the accumulator,
and multiplies by the original base on set bits. The maximum is 31 squares plus
31 additional products, not a loop with n iterations. Zero returns one directly,
including zero/NaN/infinity bases. Positive exponents preserve negative-base,
signed-zero, and infinity parity. Negative exponents/reciprocals are out of scope.

F32 and narrow inputs use F32 working products; F64 uses F64. Narrow conversion
occurs after the working power. FP8 uses the same conditional F16 intermediate
and finite saturation as Powf. E5M2 infinity inputs retain the mathematically signed infinite result;
finite-input overflow saturates. Powi has no approximate leaf: no
exponential/logarithmic path is selected under any policy.

Repeated working-format products have a different rounding sequence from Powf
or narrow Cube. Correctly rounded power and a universal fixed ULP bound are not
promised. Intermediate overflow/underflow is possible. Tests separately pin
product order, exact power-of-two cases, large-exponent parity, special values,
and the intended final-conversion behavior.

## Arity bindings

`clumsy_kernels_unary` binds one tensor input and an optional by-value parameter.
`clumsy-kernels/unary/src/unary/prepare.rs` normalizes host layout metadata while
preserving the logical output shape. `UnaryArgs<T, P>` in
`clumsy-kernels/unary/src/unary/arguments.rs` carries
typed storage handles, a wide element count, dense/inline/external axes, and P.
Power exponents retain their declared types and do not change the logical work count.

`clumsy-kernels/unary/src/unary_exports.rs` owns dtype, parameter, traversal-role
and backward coverage. Contiguous and strided scalar roles are available.
F32 Sqr, Cube, UPowf and UPowi also have grouped entries using shared RawTensor
traversal. `UnaryArgs::kernel_for` checks the work count and selects grouped work
when the launch size and layout/address proofs permit it; otherwise it selects
a scalar role. Launches use `TypedKernel<UnaryArgs<T, P>, MapWork>`.
See [build configuration](build-configuration.md) for export selection.

Read-only broadcasts are allowed. Output must be dense and disjoint from input
and metadata storage. Allocations and processor-local metadata must remain
valid through execution. `clumsy-kernels/unary/src/unary.rs` defines the complete
storage and execution contract.
