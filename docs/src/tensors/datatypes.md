# Datatypes and precision

`clumsy-compute::DType` describes storage identity. `Scalar` supplies value traits;
`TensorElement` combines scalar identity with the initialized, padding-free byte
contract required by Tensor storage. Storing a datatype does not guarantee that
every kernel supports it.

| Family | Storage |
| --- | --- |
| Unsigned/signed integers | U8/I8, U16/I16, U32/I32, U64/I64, and the three-byte unsigned U24 |
| Fixed-width big integers | `UBigInteger { limbs }` / `BigInteger { limbs }`, least-significant-first U32 limbs |
| Fixed-capacity decimals | `BigDecimal { limbs }`; DECIMAL128 and DECIMAL512 include coefficient limbs and an I32 decimal scale |
| Ordinary floating point | F32 and F64 |
| [Complex numbers](#complex-numbers) | C64, C128 and `ComplexDecimal { limbs }`, real component first |
| Float expansions | `FloatExpansion32 { limbs }` / `FloatExpansion64 { limbs }`: one real value stored as that many F32 or F64 components |
| Narrow floating point | F16, BF16, F8E4M3FN, F8E5M2 |
| Scale representation | F8E8M0FNU, with explicit scale/bit operations |
| Padded FP4 | F4E2M1FN uses one byte per ordinary Tensor element |

Packed values are explicit compute types, not implicit Tensor packing. Three
ordinary FP4 Tensor values occupy three bytes. Do not export that representation
as a packed safetensors F4 value. E8M0 is a scale representation and does not provide
ordinary floating arithmetic or an all-zero initializer.

The runtime descriptors for BigInteger, UBigInteger, BigDecimal and both float
expansion families store their limb count as `core::num::NonZeroU32`. Zero cannot
be constructed through the safe API and is rejected in serialized metadata.
For example, `DType::BigDecimal { limbs: NonZeroU32::new(3).unwrap() }` is
`DType::DECIMAL128` after importing `core::num::NonZeroU32`. Valid wire metadata
still stores a numeric count such as `"limbs": 3`. Scalar type parameters such
as `BigDecimal<3>` remain compile-time `usize` counts.

## Parse numeric strings

Which precisions keep `1.00000000000000000001` distinct from `1`? Run this
example and compare the second row of each matrix. Only the dtype changes.

```sh
cargo run --locked -p clumsy-tensor --no-default-features --example parse
```

```rust
{{#include ../../../clumsy-tensor/examples/parse.rs}}
```

F32 and F64 round both numbers to one. Both Decimal widths keep the difference
because `Tensor::parse` reads the original digits, not a rounded binary float.
The result is a contiguous CPU vector in input order. Use `reshape` for a
different shape; the strings themselves contain only numbers, not brackets.

The [supported dtypes](../features/clumsy-tensor.md#data) use their own scalar
parsers. No whitespace is stripped.

- Integers take base-ten digits with an optional `+` or, for signed types, `-`.
  The value must fit the type: U8 accepts `0` through `255`, not `-1`, `256` or `0.1`.
- F32 and F64 accept Rust's floating-point syntax, including exponents, `inf`
  and `NaN`. Overflow can round to infinity and underflow to zero.
- [Decimal](#bigdecimal) takes an optional sign, at least one digit and at most
  one decimal point. No exponents or rounding. The signed coefficient and I32
  scale must fit; trailing zeros may move into the scale to make the value fit.

`TensorError::Parse` reports the first failing index (starting at zero) and
the requested dtype. Unsupported dtypes fail even for an empty input.

## Complex numbers

`Complex<f32>` is one C64 element (8 bytes), and `Complex<f64>` is one C128
element (16 bytes). On CPU, use `Complex<BigDecimal<3>>` for CDECIMAL128
(32 bytes) or `Complex<BigDecimal<15>>` for CDECIMAL512 (128 bytes). The
decimal suffix names **one component**. Each component has its own scale.
All four types have the alignment of one component. Use an ordinary
`Tensor`; a two-element axis on its own is never a dtype.

```rust
use clumsy_tensor::{Complex, Device, Result, Tensor};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let z = Tensor::from_slice_on(&[Complex::new(3f32, 4.)], &[1], &device).await?;
    let pairs = z.view_as_real()?;
    assert_eq!(pairs.shape(), [1, 2]);
    assert!(pairs.view_as_complex()?.shares_storage(&z));

    let product = z.mul(&z.conj().await?).await?;
    let power = z.abs_squared().await?;
    let host = product.to_device(&Device::Cpu).await?;
    assert_eq!(host.as_slice::<Complex<f32>>()?, [Complex::new(25., 0.)]);
    assert_eq!(power.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [25.]);
    Ok(())
}
```

`real()` and `imag()` share storage and preserve the complex shape.
`view_as_real()` exposes both components on a new final axis. The reverse
`view_as_complex()` requires two adjacent F32, F64, DECIMAL128 or DECIMAL512
values on the final axis, an even starting offset and even strides on the
other axes that advance through storage. These views reject tracked inputs
and forward capture.

The example runs on CPU by default. For CUDA or HIP, enable the backend and
load matching [unary and binary images](../features/clumsy-kernels.md#native-complex-kernels).
To scale a complex tensor, use a real tensor of matching component precision.
`abs()` returns a real magnitude; `abs_squared()` computes `re² + im²` directly.
See [spectral power](spectral.md) for why the rounding difference matters
and [quantum dynamics](../getting-started/scientific-examples.md#gravity-and-a-two-state-quantum-system)
for a runnable example.

On CPU, `z.to_dtype(DType::CDECIMAL512).await?` converts both components
of C64, C128 or CDECIMAL128 without changing the shape. The reverse casts
use the [same rounding rules as real decimals](#bigdecimal). An invalid
component fails the whole cast with the first logical **complex** index.
To start from exact decimals, parse the real and imaginary parts separately
and use `Complex::new(re, im)`. To extract one part, use `real()` or `imag()`;
no numerical cast drops a component.

Complex Decimal multiplication and squared magnitude round each result
once, half-even. Magnitude takes the square root before rounding. Division
forms the numerator and norm with exact products, 86/317-digit sums and I64
scales before dividing at 28/144 digits. Even when the squared norm is out
of storage range, the magnitude and quotient can fit. Division by zero or
an unrepresentable result follows the real decimal arithmetic failure policy.
`sum` uses the real widened accumulator per component; empty sums give zero.
Complex sums and Decimal conversions reject capture. There is no complex autodiff.

## BigInteger and UBigInteger

The capacity is fixed at compile time: `N` limbs store `32 * N` bits and do not
grow automatically. `BigInteger<N>` is signed; `UBigInteger<N>` is unsigned.

`UBigInteger<N>` and signed two's-complement `BigInteger<N>` have transparent
`[u32; N]` storage and distinct dtype identities. Tensor storage and views preserve
their limbs; casts, composite byte codecs and Tensor arithmetic kernels are not
enabled, and a dense copy (so `contiguous` too), a fill and byte import or
export refuse them. The [capability page](../features/clumsy-tensor.md#element-types)
has the row for every stored type. Both bigint types support wrapping scalar `+`/`-`/`*`, quotient/remainder,
bitwise operations and shifts with `u32`/`u64` counts. `BigInteger<N>` also supports
wrapping negation and sign-extending right shifts; unsigned shifts zero-fill. Compute operations
forward these traits except remainder, which has no named compute operation. These operate on
whole values in one thread. Compute's `big_integer` module separately provides allocation-free
cooperative unsigned add/sub with carry/borrow, multiplication by one `u32` word
and comparison over caller-owned memory. This does not make Tensor allocation
itself allocation-free.

Signed division truncates toward zero, and a nonzero remainder has the dividend's
sign. Division by zero panics; the signed minimum divided by `-1` wraps to the
signed minimum. Primitive `From` conversions truncate or extend to the fixed
capacity, so they are not range checks. For signed integers, use
`"-2147483648".parse::<BigInteger<1>>()` to read decimal digits with a range
check instead. `Display` prints the decimal value; `Debug` exposes the limbs.

## BigDecimal

The concrete scalar and its arithmetic are always part of `clumsy-compute`.
Decimal Tensor kernels are host-only; CUDA/HIP catalogues omit them. See
[kernel selection](../kernels/build-configuration.md#selecting-device-kernels-for-iteration).
The `DType` decimal descriptors are format metadata independent of the arithmetic.

`BigDecimal<N>` represents the finite value `coefficient * 10^(-scale)`, using a
signed `BigInteger<N>` coefficient and an I32 scale. For example, coefficient
`123` and scale `2` represent `1.23`; negative scales represent integer multiples
of powers of ten. The coefficient capacity is fixed, while the scale determines
where the decimal point lies.

| Tensor dtype | Rust scalar | Coefficient bits | Scale bits | Total storage | Default significant digits |
| --- | --- | ---: | ---: | ---: | ---: |
| `DECIMAL128` | `BigDecimal<3>` | 96 | 32 | 16 bytes | 28 |
| `DECIMAL512` | `BigDecimal<15>` | 480 | 32 | 64 bytes | 144 |

The dtype names count total storage bits, including scale. They do not denote
IEEE decimal formats or a number of decimal digits. Other limb counts support
generic scalar arithmetic; CPU Tensor arithmetic requires explicit
registration. `BigDecimal<N, i64>` is a standalone numeric value with a wider
scale, without the I32 form's Scalar/MemoryValue registrations.

### Precision and rounding

`MathContext` selects significant digits and a rounding mode for an operation.
It is not stored in each value and does not specify fractional decimal places.
Precision must be positive and no greater than that width's `max_precision()`.
Use `rescale` when the requested contract concerns decimal places.

Ordinary `+`, `-`, `*`, `/`, their assignment forms, negation and absolute value
use the maximum significant precision with half-even rounding. Use `try_add`,
`try_sub`, `try_mul`, `try_div` and `try_neg` for the corresponding operator's
result without panicking on failure. `exact_*` arithmetic instead preserves an
exact representable result or returns an error; `*_with_context` methods use
the caller's precision and rounding mode.

`from_parts` preserves the supplied coefficient and scale. A raw coefficient can
contain more digits than the default arithmetic precision, so even adding zero
can round an explicitly constructed value. Arithmetic removes redundant trailing
coefficient zeros when the scale permits and canonicalizes zero to scale zero; explicit rescaling
preserves the requested scale. A result below the smallest scale keeps that
scale and takes the missing powers of ten into its coefficient as zeros. Those
zeros count as significant digits: when they exceed the context precision or
the coefficient capacity the operation returns `ScaleOverflow`.
Read plain decimal text directly with
`"0.125".parse::<BigDecimal<3>>()`: like `Display`, this is exact and does not
use a `MathContext`. Exponents and whitespace are not accepted. To specify
the stored scale explicitly, construct from [coefficient and scale](custom-operations.md#scientific-workloads-and-decimal-inputs).
Converting a binary float preserves only the information in that float; see
[exact and imported constants](composition.md#constants-and-grids). On CPU,
`to_dtype` widens DECIMAL128 to DECIMAL512 exactly and rounds the reverse
conversion half-even. Integer casts in either direction must be exact. See the
[conversion contract](../development/bigdecimal-scientific.md#conversion-contract)
for range errors and rounding.

### Errors and differentiation

The type has no NaN, infinity or unlimited-precision mode. Fallible operations
report division by zero, coefficient/scale overflow, inexact results where exact
arithmetic was requested, or an unsupported finite real domain. Ordinary scalar
operators panic/trap on arithmetic failure instead of wrapping the decimal
coefficient. Certified elementary functions can also report `RoundingUncertain`
when their finite guard capacity cannot certify the requested rounding.

Registered decimal derivatives use same-width decimal cotangents and differentiate
the named real operation at the stored values. They do not differentiate the
representation's rounding map. Each reachable operation still needs its own
admitted derivative/Taylor rule and backend implementation. Per-operation
rounding does not guarantee that every digit survives a composed calculation.

Decimal scientific recipes use CPU. Requesting an unavailable CUDA/HIP decimal
kernel fails through the existing native lookup; it does not fall back to CPU. See the
[BigDecimal numerical and execution contracts](../development/bigdecimal-scientific.md),
[special functions](special-functions.md), and [Taylor examples](taylor.md#decimal-li-example)
for operation coverage, numerical contracts and current limits.

## Conversion is explicit

`Cast`/`CastImpl` define rounding and supported source/destination pairs. Operations
can use wider intermediates without changing their storage dtype. Per-view Q8
reconstruction is different again: the encoded allocation remains unchanged.

Plain `F8E4M3FN` and `F8E5M2` are unscaled dense dtypes. Per-tensor scaled FP8 is
an encoded `QuantizedFormat` with a fixed header and a separate F32/F16/BF16
reconstruction policy. It does not change the meaning of plain FP8 values.
See [scaled FP8](scaled-fp8.md) for import, quantization and gradient boundaries.

See [conversions](../kernels/conversions.md),
[narrow arithmetic](../kernels/narrow-arithmetic.md),
[packed values](../kernels/packed-values.md), and
[quantized weights](quantization.md) for precise contracts.

## Support and reproducibility

CPU/native specialization, image features, and device capability determine which
operation signatures can execute. Unsupported combinations fail instead of
silently changing dtype. Floating-point tolerances must follow the selected
operation's policy; ordinary portability is not a universal bit-identity guarantee.

Source: [dtype identity](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/dtype.rs),
[BigInteger](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/dtype/big_integer.rs),
[BigDecimal](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/dtype/big_decimal.rs),
[Tensor storage](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/storage.rs), and the operation/family
descriptors.
