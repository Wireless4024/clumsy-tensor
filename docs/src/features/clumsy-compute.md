# Clumsy's Compute

What `clumsy-compute` can compute today: which operation accepts which element
type, and whether the target does the arithmetic in that type or borrows a
wider one. The [capability index](index.md#reading-a-cell) defines the cell
words. Everything on this page is available since **0.1**.

## Scope

This is the bare capability: the `UnaryOp`, `BinaryOp` and `TernaryOp`
implementations in
[`ops`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops.rs),
the math leaves behind them and the cooperative primitives. Two later gates
decide what a program can call, and neither is listed here:

- A device kernel exists only for the operation and type pairs a kernel crate
  exports.
- Tensor registers a [subset of the element types](../tensors/datatypes.md).

Shader exports are discovered from generated `#[kernel]` registrations, with
packet availability and fixed worker requirements at their source owners.
The [shader builder](../backends/spirv.md#build-the-existing-kernel-example)
records unavailable forms and lowering failures separately from runtime admission.

The compiler checks every cell. A `—` is a compile error, not a runtime
failure, and no operation converts its input to reach a supported type.

## Gates

| Gate | CUDA | HIP | CPU |
| --- | --- | --- | --- |
| `half` | `sm_70+` | A reviewed processor with 16-bit instructions, `gfx801` to `gfx1251`. A generic or unknown `target-cpu` does not count | Built with `aarch64+fp16`, `x86_64+avx512fp16` or `riscv64+zfh`. F16C and Zfhmin only convert, so they do not count |

`half` is the `FP16_NATIVE` constant: native F16 add, subtract, multiply and
fused multiply-add. It never covers F16 division, square root or the math
functions. Every other gate is written out in its cell and collected under
[instruction gates](#instruction-gates). SPIR-V has its own rules, described
[below](#spir-v).

## Element types

| Column | Types |
| --- | --- |
| Integers | `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64` |
| F32, F64 | `f32`, `f64` |
| [C64, C128](../tensors/datatypes.md#complex-numbers) | `Complex<f32>`, `Complex<f64>` |
| [CDECIMAL128, CDECIMAL512](../tensors/datatypes.md#complex-numbers) | `Complex<BigDecimal<3>>`, `Complex<BigDecimal<15>>` |
| F16, BF16 | `F16`, `BF16` |
| FP8 | `F8E4M3FN`, `F8E5M2` |
| [Multi-limb](#multi-limb-types) | `FloatExpansion32<N>`, `FloatExpansion64<N>`, `BigInteger<N>`, `UBigInteger<N>`, `BigDecimal<N>` |
| Storage only | `U24`, `F8E8M0FNU`, `F4E2M1FN` |

The storage-only types have `Identity` and the comparisons and no arithmetic.
`U24` compares only for equality. There is no boolean type: a comparison
writes `u8`.

Complex scalars support `Identity`, `Neg`, `Conj`, `Sqr`, `Cube` and the
four arithmetic operations. `Add`, `Sub`, `Mul` and `Div` also take one
matching real component type on either side and return the complex type.
`Abs` and `AbsSquared` return the real component type. `Equal` and `NotEqual`
compare the components; there is no ordering. The tables below cover the
real types.

Not tabulated on this page: `u128`, `i128`, `usize` and `isize` implement the
operations that forward to a core operator, among them `Add`, `Sub`, `Mul`,
`Div`, the bitwise operations, the shifts and the comparisons. `Interval<N>`
and the SWAR packs such as `swar::I2x16` implement operations of their own.

## Unary operations

| Operation | Integers | F32 | F64 | F16 | BF16 | FP8 |
| --- | --- | --- | --- | --- | --- | --- |
| `Identity` | Exact | Exact | Exact | Exact | Exact | Exact |
| `Neg`, `Abs` | Native | Exact | Exact | Exact | Exact | Exact |
| `Relu`, `Sign` | Exact | Exact | Exact | Exact | Exact | Exact |
| `Ceil`, `Floor`, `Round` | Exact | Native | Native | Native: HIP with `half` | Emulated | Emulated ¹ |
| `Not` | Native | — | — | — | — | — |
| `Sqr`, `Cube` | Native | Native | Native | as `Mul` | as `Mul` | as `Mul` |
| `Sqrt`, `Rsqrt`, `Recip` | — | Routed | Routed | Emulated | Emulated | Emulated ¹ |
| `Exp`, `Log` | — | Routed | Routed | Emulated | Emulated | Emulated ¹ |
| `Sin`, `Cos`, `Asin` | — | Routed | Routed | — | — | — |
| `Log1p`, `Log10` | — | Routed | — | — | — | — |
| `Tanh`, `Sigmoid`, `Silu`, `Gelu` | — | Routed | Routed | Emulated | Emulated | Emulated ¹ |
| `Erf`, `NormCdf` | — | Routed | Routed | Emulated | Emulated | — |
| `Elu` | — | Routed | Routed | Emulated ² | Emulated ² | — |
| `Clamp` | — | Exact | Exact | Exact | Exact | — |
| `Affine` | Native | as `Fma` | as `Fma` | as `Fma` | as `Fma` | — |
| `Gamma`, `LogGammaCoefficient`, `Polygamma` | — | Emulated in F64 ³ | Native ³ | — | — | — |

Integer `Neg`, `Abs`, `Sqr`, `Cube` and `Affine` wrap on overflow. An integer
is already rounded, so `Ceil`, `Floor` and `Round` return it unchanged. A
floating `Affine` is one `Fma` on the `Full` leaf, whatever the build's
default policy.

1. FP8 results are computed in F32. On a `half` target `Ceil`, `Floor`,
   `Round`, `Exp`, `Log`, `Rsqrt`, `Recip` and the `Accurate` activation
   variants round to F16 and then to FP8. `Sqrt`, `Gelu` and the default
   activation variants round straight from F32 on every target, and so does
   everything else off a `half` target.
2. `Elu` on F16 and BF16 takes its alpha as `f32`.
3. A Rust evaluator that is not built for CUDA or HIP. F32 computes in F64
   and rounds once. The one exception is order 0 of `LogGammaCoefficient`,
   which is libm's F32 `lgammaf`.

The bound-scalar adapters `UAdd`, `USub`, `UMul`, `UDiv`, `UPowf` and `UPowi`
fix the right operand of a binary operation and follow that operation's row.
F64 `UDiv` is the exception: it multiplies by the reciprocal unless the
[numerical policy](#build-settings) is `Accuracy`.

## Binary operations

| Operation | Integers | F32 | F64 | F16 | BF16 | FP8 |
| --- | --- | --- | --- | --- | --- | --- |
| `Add`, `Sub`, `Mul` | Native | Native ¹ | Native ¹ | Native: `half` | Emulated | Emulated ² |
| `Div` | Native ³ | Routed | Native | Emulated | Emulated | Emulated ⁴ |
| `BitAnd`, `BitOr`, `BitXor`, `Shl`, `Shr` | Native | — | — | — | — | — |
| `Powf` | — | Routed | Routed | Emulated ⁵ | Emulated ⁵ | Emulated ⁴ ⁵ |
| `Powi` | — | Native | Native | Emulated | Emulated | Emulated ⁴ |
| `Maximum`, `Minimum` | Exact | Exact | Exact | Exact | Exact | — |
| `Equal`, `NotEqual`, `Less`, `LessEqual`, `Greater`, `GreaterEqual` | Exact | Exact | Exact | Exact | Exact | Exact |

1. F32 and F64 `Add`, `Sub` and `Mul` are algebraic: the compiler may
   reassociate or contract them unless the build enables
   [`strict-math`](../kernels/arithmetic-policy.md#strict-math-is-opt-in).
2. No target has FP8 arithmetic. `Add` and `Sub` go through the fused
   multiply-add row below. `Mul` is an F16 product on a `half` target and an
   F32 product elsewhere.
3. Integer division rounds toward zero. `Rounding::Ceil` and `Rounding::Floor`
   select the other quotients.
4. Rounds through F16 on a `half` target and straight from F32 elsewhere.
5. The exponent of a narrow `Powf` is `f32`. An F64 base takes an F64
   exponent, and `Powi` always takes `u32`.

Integer `Add`, `Sub`, `Mul`, `Div`, `Shl` and `Shr` are the core operators.
With overflow checks on they panic on overflow and on a shift past the width,
and a division by zero panics. A floating `Maximum` or `Minimum` returns a NaN
operand as stored, the left one first, and may return either zero for `+0`
against `-0`.

`Add` also accepts a `BF16` left operand with an `f32` right operand. The
[narrow arithmetic](../kernels/narrow-arithmetic.md) chapter explains the
rounding order behind the Emulated cells.

## Fused multiply-add

`Fma` is the only ternary operation. Its `Policy` chooses the working type
where the target has no native one.

| Operation | F32, F64 | F16 | BF16 | FP8 |
| --- | --- | --- | --- | --- |
| `Fma` (`Full`) | Native | Native: `half`; elsewhere Emulated in F64 | Emulated | Emulated |
| `Fma` (`Approx`) | Native | Native: `half`; elsewhere Emulated | Emulated | Emulated in F16: `half`; elsewhere in F32 |

Integers have no `Fma`. The F32 and F64 rows call the core `mul_add`, which
always rounds once; LLVM picks an instruction or a library call for it.
For DECIMAL128 and DECIMAL512, `Full` and `Approx` both keep the exact
product through addition. `Fma` and `Affine` round only the final sum,
half-even, to 28 or 144 significant digits respectively.

Which row applies is a build setting as well as an argument:

| Call | Settings read, first one set wins | Source default |
| --- | --- | --- |
| `Fma(policy)` | None: the argument decides | — |
| `Fma::default()` | `clumsy.math.fma.policy`, `clumsy.math.policy` | `Full` |
| `F16::mul_add` | `clumsy.fp16.fma.policy`, `clumsy.math.fma.policy`, `clumsy.math.policy` | `Full` |
| FP8 `mul_add` | `clumsy.fp8.fma.policy`, `clumsy.math.fma.policy`, `clumsy.math.policy` | `Full` |

So the F64 emulation of F16 is the default, and setting any of those keys to
`Approx` trades it for F32 at the cost of a double rounding at half-way
cases. On a `half` target the setting changes nothing for F16: the native
instruction runs under either policy. FP8 is the opposite case: only there
does `Approx` move its working type from F32 to F16. `strict-math` is a
different switch and does not select a row. F16 `Add`, `Sub` and `Mul` never use F64 on a CPU without
`half`; they compute in F32.

## Multi-limb types

Every cell in this section is Software. The expansion types are a CPU-oriented
prototype with their own
[accuracy inventory](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/dtype/float_expansion/MATH.md);
`BigDecimal` operations beyond arithmetic exist for the registered widths,
`BigDecimal<3>` and `BigDecimal<15>`.

| Type | Unary | Binary |
| --- | --- | --- |
| `FloatExpansion32<N>`, `FloatExpansion64<N>` | `Identity`, `Neg`, `Abs`, `Sign`, `Ceil`, `Floor`, `Round`, `Trunc`, `Sqr`, `Cube`, `Sqrt`, `Rsqrt`, `Recip`, `Cbrt`, `Exp`, `Exp2`, `Expm1`, `Log`, `Log1p`, `Log2`, `Log10`, `Sin`, `Cos`, `Tan`, `Asin`, `Acos`, `Atan`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, `Atanh`, `Tanh` | `Add`, `Sub`, `Mul`, `Div`, `Powf`, `Powi`, `Atan2`, `Hypot`, `Ldexp`, `Nroot`, `Pown` and the comparisons; also `Fma` |
| `BigInteger<N>` | `Identity`, `Neg`, `Not`, `Sqr`, `Cube` | `Add`, `Sub`, `Mul`, `Div`, `BitAnd`, `BitOr`, `BitXor`, `Shl`, `Shr` and the comparisons |
| `UBigInteger<N>` | `Identity`, `Not`, `Sqr`, `Cube`, `Sqrt` | The same as `BigInteger<N>` |
| `BigDecimal<N>` | `Identity`, `Neg`, `Abs`, `Sign`, `Ceil`, `Floor`, `Round`, `Relu`, `Clamp`, `Affine`, `Sqr`, `Cube`, `Sqrt`, `Rsqrt`, `Recip`, `Cbrt`, `Exp`, `Exp2`, `Expm1`, `Log`, `Log1p`, `Log2`, `Log10`, `Sin`, `Cos`, `Asin`, `Tanh`, `Sigmoid`, `Silu`, `Gelu`, `Elu`, `Erf`, `NormCdf`, `Gamma`, `LogGammaCoefficient`, `Polygamma`, `ZetaCoefficient`, `TanhSlope` | `Add`, `Sub`, `Mul`, `Div`, `Powf` (same-width exponent), `Powi` (U32 exponent), `Maximum`, `Minimum` and the comparisons; also `Fma` |

`Trunc`, `Cbrt`, `Exp2`, `Expm1`, `Log2`, `Tan`, `Acos`, `Atan`, `Sinh`,
`Cosh`, the inverse hyperbolic functions, `Atan2`, `Hypot`, `Ldexp`, `Nroot`
and `Pown` exist only here. F32 and F64 do not have them. A shift takes a
`u32` or `u64` count, `Ldexp` and `Pown` take `i32`, and `Nroot` takes `u32`.
`UBigInteger`'s `Sqrt` is the exact floor root.

## Routing

Where a Routed cell goes for F32. *Built-in* is Rust code in the crate's
[`math`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/math.rs)
module, adapted from libm, SLEEF and Norbert Juffa's FMA trigonometry.
*libm* is the `libm` crate.
*Vendor* is CUDA libdevice or HIP OCML, selected by the opt-in
[`vendor-math`](../backends/vendor-math.md) feature. With
`CLUMSY_CUDA_PORTABLE_MATH=1` or `CLUMSY_CUDA_PORTABLE=1`, read the CUDA column even when the feature is
enabled; HIP still uses the vendor column. `tanh.approx.f32` names a PTX instruction.

| Operation (variant) | CPU | CUDA | HIP | CUDA or HIP with vendor math active | SPIR-V |
| --- | --- | --- | --- | --- | --- |
| `Exp` | Built-in | Built-in, SLEEF-derived | Built-in | Vendor | Shader instruction |
| `Sin`, `Cos` | Built-in | Built-in, Juffa-derived | Built-in | Vendor | Shader instruction |
| `Log`, `Log10`, `Asin`, `Powf` | libm | libm | libm | Vendor | Shader instruction |
| `Log1p`, `Elu` | Built-in | Built-in | Built-in | Vendor | Built-in |
| `Erf`, `NormCdf` | Built-in | Built-in | Built-in | Vendor | Built-in |
| `Tanh` (`Native`) | Built-in | `tanh.approx.f32`: `sm_75+`; below that built-in | Built-in | Vendor | Shader instruction |
| `Tanh` (`Accurate`) | Built-in | Built-in | Built-in | Vendor | Shader instruction |
| `Sigmoid`, `Silu` (`Native`) | Formula over built-in libm adapter | Formula over built-in libm adapter | Formula over built-in libm adapter | Formula over vendor `exp` | Formula over shader `exp` |
| `Sigmoid`, `Silu` (`Accurate`) | Formula in F64, rounded once | Formula in F64, rounded once | Formula in F64, rounded once | Formula in F64, rounded once | F32 formula over shader `exp`; F64 keeps its own precision with Float64 admission |
| `Gelu` (`Tanh`) | Cubic formula over `Tanh` (`Native`) | The same, so `tanh.approx.f32`: `sm_75+` | The same | The same over vendor `tanh` | The same over shader `tanh` |
| `Gelu` (`Full`) | Built-in `erfc` | Built-in `erfc` | Built-in `erfc` | Vendor `erfc` | Built-in `erfc` |
| `Gelu` (`Quick`) | Formula over built-in libm adapter | `ex2.approx.f32` and `rcp.approx.ftz.f32` | Formula over built-in libm adapter | Formula over vendor `exp`; CUDA keeps `rcp.approx.ftz.f32` | Formula over shader `exp` |
| `Sqrt` (`Full`) | Core `sqrt` | Core `sqrt` | Core `sqrt` | Core `sqrt` | Shader instruction |
| `Sqrt` (`Approx`) | As `Full` | `sqrt.approx.f32` | Native `sqrt` | As without the feature | Shader instruction |
| `Rsqrt` (`Full`) | `1 / sqrt` | `rsqrt.approx.f32` | `1 / sqrt` | Vendor `rsqrt` | `1 / sqrt` |
| `Rsqrt` (`Approx`) | As `Full` | `rsqrt.approx.f32` | As `Full` | CUDA: `rsqrt.approx.f32`; HIP: vendor `rsqrt` | As `Full` |
| `Recip` (`Full`) | `1 / x` | `rcp.rn.f32` | `1 / x` | As without the feature | `1 / x` |
| `Recip` (`Approx`) | As `Full` | `rcp.approx.ftz.f32` | Native `rcp` | As without the feature | As `Full` |
| `Div` (`Full`) | `/` | `div.rn.f32` | `/` | As without the feature | `/` |
| `Div` (`Approx`) | As `Full` | `div.approx.f32` | As `Full` | As without the feature | As `Full` |

The pinned libm adapters preserve returned-value arithmetic while omitting
discarded exception-forcing evaluations. This also applies to F64 Erf/Erfc,
native activation exponentials and Tanh, and software Exp2/SinCos and
FloatExpansion seed helpers. The [adapter inventory](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/math/full/README.md)
records the retained algorithms and precision-sensitive exceptions.

How to read the variants:

- `Native` and `Accurate` are the two formulas of `TanhVariant`,
  `SigmoidVariant` and `SiluVariant`. `Native` is the default and names the
  cheaper formula, not a hardware instruction; only the CUDA `Tanh` row
  happens to reach one. `GeluVariant` is `Tanh` (the default), `Full` or
  `Quick`. The [variants reference](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/VARIANTS.md)
  has the formulas and their accuracy targets.
- `Full` and `Approx` are the `Policy` of `Sqrt`, `Rsqrt`, `Recip`, `Div` and
  `Fma`. `Full` is the default unless the build's
  [arithmetic policy](../kernels/arithmetic-policy.md) says otherwise. The
  approximate `Sqrt` and `Recip` hand subnormal or out-of-range inputs back
  to `Full`. `Div` (`Approx`) does not: see [division](../kernels/division.md).
- F16, BF16 and FP8 widen to F32 and take the F32 route.

F64 follows the same split with the F64 leaves, with these differences:

- CUDA has no SLEEF- or Juffa-derived F64 leaves and uses the built-in ones.
- `tanh.approx` is F32 only, so F64 `Tanh` (`Native`) uses the built-in
  libm adapter, or vendor `tanh` when vendor math is active.
- `Gelu` (`Tanh`) is the equivalent logistic form over the built-in libm
  `exp` adapter, or vendor `exp` when vendor math is active. It is not a formula over
  `Tanh`. `Gelu` (`Quick`) on CUDA uses the same `exp` and an ordinary
  division, not the approximate instructions.
- `Sqrt` (`Full`) is libm on portable CUDA, and vendor `sqrt` on CUDA or HIP
  when vendor math is active. `Sqrt` (`Approx`) is `x * rsqrt.approx.ftz.f64` on CUDA and
  the native instruction on HIP, both coarse.
- `Rsqrt` (`Full`) is `1 / sqrt` over that `Sqrt` (`Full`) on every target,
  CUDA included, and vendor `rsqrt` when vendor math is active. `Rsqrt` (`Approx`) is
  `rsqrt.approx.ftz.f64` on CUDA.
- `Recip` and `Div` are ordinary division under either policy.

## Build settings

Compile-time settings that change what an operation computes. They are read
when the crate is built, so the host and every device image need the same
values; the [build configuration](../kernels/build-configuration.md#inline-build-time-overrides)
chapter shows how to set them. No setting adds or removes an implementation,
so the support tables above do not move. A setting only picks a default or a
leaf, and an explicit argument such as `Sqrt(Policy::Full)` or
`Tanh::new(TanhVariant::Accurate)` always wins over it.

| Setting | Values, source default first | Changes |
| --- | --- | --- |
| `clumsy.math.policy` | `Full`, `Approx` | The default `Policy` of `Sqrt`, `Rsqrt`, `Recip`, `Div` and `Fma`, and of F16 and FP8 `mul_add`, wherever no narrower setting below is set. This is the nearest thing to a fast-math switch: it selects approximate leaves and is not compiler fast-math |
| `clumsy.math.sqrt.policy`, `clumsy.math.rsqrt.policy`, `clumsy.math.recip.policy`, `clumsy.math.div.policy`, `clumsy.math.fma.policy` | `Full`, `Approx` | The default `Policy` of that one operation |
| `clumsy.fp16.fma.policy`, `clumsy.fp8.fma.policy` | `Full`, `Approx` | F16 or FP8 `mul_add`, and with it FP8 `Add` and `Sub` and the `Mul` of an FP8 pack, which go through it. `Fma` operation objects ignore these: see [fused multiply-add](#fused-multiply-add) |
| `clumsy.math.sqrt.ftz`, `clumsy.math.ftz` | `Off`, `On` | `Sqrt` (`Approx`) on a subnormal input: `Off` hands it back to `Full`, `On` lets the flushing instruction take it. The first key set wins |
| `clumsy.f64.sqrt.ftz` | `Off`, `On` | The same for F64 `Sqrt`, read before the two keys above |
| `clumsy.f64.sqrt.execution` | unset, `Software`, `Native` | F64 `Sqrt` under either policy, and F64 `Rsqrt` (`Full`) where that is `1 / sqrt`: `Software` is libm, `Native` the core intrinsic. Unset keeps the [routing](#routing) |
| `clumsy.math.tanh.variant`, `clumsy.math.sigmoid.variant`, `clumsy.math.silu.variant` | `Native`, `Accurate` | The default variant of that activation |
| `clumsy.math.gelu.variant` | `Tanh`, `Full`, `Quick` | The default `Gelu` variant |
| `clumsy.math.algebraic_on_accurate` | `Off`, `On` | `On` lets the compiler reassociate inside the `Full` and `Accurate` formulas, the activation derivatives and `Div` (`Full`). Rounding may change |
| `clumsy.numerical.policy` | `Pytorch`, `Accuracy`, `Fast` | The algorithm of participating operations. Here that is F64 `UDiv`: a multiplication by the reciprocal under `Pytorch` and `Fast`, a division under `Accuracy` |

Two Cargo features do the same kind of thing:

| Feature | Changes |
| --- | --- |
| `strict-math` | F32 and F64 `Add`, `Sub` and `Mul` and every formula the source marks algebraic, the default activation formulas among them, are evaluated as written. On HIP an F32-to-F16 conversion no longer fuses with the arithmetic before it. Forces `clumsy.math.algebraic_on_accurate` off |
| `vendor-math` | Selects the vendor column of the [routing](#routing) table on HIP and, unless `CLUMSY_CUDA_PORTABLE_MATH=1` or `CLUMSY_CUDA_PORTABLE=1`, on CUDA. The host is unchanged |

`clumsy.quantization.strategy` and `clumsy.layout.inline_rank` are compute
settings too, but they choose a scale search and a layout size, not the result of a scalar
operation. The build configuration chapter can
[generate the full catalogue](../kernels/build-configuration.md#generate-a-configuration-catalog).

## Conversions

| Conversion | Native on | Elsewhere |
| --- | --- | --- |
| F16 to and from F32 or F64 | CPU, CUDA and HIP, as Rust `f16` casts | SPIR-V: portable codec, or the device's `half` in a record built for `float16` |
| BF16 to and from F32 or F64 | CPU except `wasm32`, CUDA and HIP, as LLVM `bfloat` casts | `wasm32` and SPIR-V: portable codec |
| FP8 to and from F32 or F16, saturating | `sm_89+` with PTX 8.1; `gfx1200` and `gfx1201`, where F16 goes through F32 | Portable codec |
| FP4 encode and decode, F32 to E8M0 | `sm_100a`, `sm_101a`, `sm_120a` | Portable codec |

LLVM chooses an instruction or a runtime call for the F16 and BF16 casts. A
saturating F16 or BF16 encode takes the portable codec on every target. The
[conversions](../kernels/conversions.md) chapter owns the rounding and
saturation rules. Pair conversions of FP8 are native on the same targets as
the scalar ones, and FP4 pairs on the same targets as scalar FP4.

The registered `BigDecimal<3>` and `BigDecimal<15>` use software conversions
[directly between widths and to and from F32, F64 and 8–64-bit signed and unsigned integers](../development/bigdecimal-scientific.md#conversion-contract).
`try_conv` checks float imports, width narrowing and integer exports; the
other directions use `conv`.
Complex Decimal uses the same conversions componentwise between widths and
to and from C64/C128. A checked conversion fails if either component fails.

## Quantization catalog

`clumsy_compute::encoding::QuantizedFormat::ALL` enumerates the registered
physical codecs. Each `FormatDescriptor` exposes the serialized name, block
values and bytes, shared header size, alignments, encoder capability and decode
precisions. `is_ggml()` identifies the physical block family. These are codec
facts; they do not select a model architecture, checkpoint container or device.

A fixed codec has `fixed_format()`. An FP8 grid entry has `grid_policy()` and
does not invent matrix dimensions: policies sharing a wire name remain separate
entries. `supports_decode(dtype)` works for either kind of descriptor;
`bytes_for_shape(dims)` additionally checks the physical extent. A grid's total
storage includes its scale table and alignment, so payload bytes per value alone
do not describe the complete allocation.

The [Tensor capability page](clumsy-tensor.md#quantized-storage) lists encoding,
decoding and execution support, including consuming feature gates. The catalog
is defined in
[`encoding/format.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding/format.rs).

## Packed values

A pack holds two or four narrow elements in one integer word. Each lane
computes as its element type does, so the scalar tables above give the
working precision of every Emulated cell here.

| Pack | Lanes | `Add`, `Sub`, `Mul`, `Fma` | `Div` | `Sqr`, `Cube` |
| --- | --- | --- | --- | --- |
| `F16x2` | 2 × F16 | Native: `half` ¹ | Emulated | as `Mul` |
| `BF16x2` | 2 × BF16 | Emulated | Emulated | as `Mul` |
| `F8E4M3FNx2`, `F8E5M2x2` | 2 × FP8 | Emulated ² | Emulated | as `Mul` |
| `F8E4M3FNx4`, `F8E5M2x4` | 4 × FP8 | Emulated ², as two pairs | Emulated | as `Mul` |
| `F4E2M1FNx2`, `F4E2M1FNx4` | 2 or 4 × FP4 | — | — | — |

1. One pair instruction on CUDA and a two-half vector on HIP. `Div` stays two
   F32 divisions on every target.
2. No target has FP8 arithmetic. A pack's `Mul` goes through the fused
   multiply-add, as `Add` and `Sub` do. The `Approx` fused multiply-add
   converts a pair to `F16x2` on a `half` target.

A pack implements nothing else from the operation tables: no comparison, no
rounding and no math function. Negation is the `-` operator and the absolute
value an inherent `abs`; both only edit sign bits. The FP4 packs are storage:
`Identity` and the casts.

A `Simd128` packet of F16 takes the pair path for `Add`, `Sub` and `Mul` on
CUDA `sm_70+` and on HIP with `half`. A packet of FP8 does so only on CUDA
`sm_89+`. The [packed values](../kernels/packed-values.md) chapter lists the
cast pairs between packs, arrays and scalars.

## SIMD packets

| Packet | CPU | CUDA, HIP |
| --- | --- | --- |
| `Simd128<T>` | Yes | Yes |
| `Simd256<T>`, `Simd512<T>` | Yes | — |

An operation maps a packet lane by lane unless it has a packet override. The
[SIMD](../kernels/simd.md) chapter covers the representation and which width
`ActiveSimd` selects.

Logical SPIR-V views support `Simd128` storage transport through word lowering.
Their packet `load/store` use exact unaligned transfers. `Memory::packet_offset`
reports the grouping phase separately from physical `is_aligned_by` guarantees.

## Index and size limits

Contiguous and strided traversal uses `usize` (32 bits on `wasm32`) and has no
rank limit. Compact forms trade range for a smaller argument packet and 32-bit
index arithmetic.

| Form | Limit | Past the limit |
| --- | --- | --- |
| Contiguous and strided layouts | None beyond `usize` | A checked offset returns `None` |
| `DynLayout` inline storage | Rank ≤ 6 ¹; every dimension and stride fits `u32` | Stored on the heap instead; counts stay `usize` |
| `PreparedAxes` inline form (CPU with `alloc`) | Rank within the form's capacity; every dimension and stride fits `u32` | Falls back to 64-bit words |
| Inline and prepared kernel axes | Rank ≤ 6; element count and every dimension ≤ `i32::MAX`. The narrow form also needs every input span ≤ `i32::MAX` | Not admitted: the kernel keeps the wide decoding |
| `map2_inline_strided`, `generate_inline_strided` | Rank ≤ 6; element count ≤ `i32::MAX` | `LaunchError::InvalidWork` |
| Sort and scan | Length ≤ `u32::MAX` | `LaunchError::InvalidWork` |
| Launch-sized shared memory | End offset ≤ `u32::MAX` | Assertion |
| Shader argument encoding | 64-bit and `wasm32` hosts; each `Global` takes an eight-byte slot, including nonzero byte offsets | Other hosts expose no shader form on kernel descriptors |
| SPIR-V | Fewer than 2^31 elements and bytes, 32-bit extents and strides. Ordinary `Axes` accepts flat or inline geometry within capacity, never external addresses. `BoundAxes` requires an external read-only binding with an aligned U64 offset and all metadata planes within the byte limit. | The WGPU provider refuses packets outside the shader representation before dispatch |

1. The build setting `clumsy.layout.inline_rank`, 0 to 255, default 6.
   `DynLayout::INLINE_RANK` exposes this capacity to Tensor's temporary shape
   and stride buffers. Larger ranks spill to the heap. Kernel axes stay fixed at 6.

So a tensor past two billion elements still works on CPU, CUDA and HIP: it
takes the wide path instead of the compact one. On CUDA and HIP a strided loop
likewise counts in 32 bits only while the length and strides fit `i32::MAX`.
The [raw tensors](../kernels/raw-tensors.md) chapter describes the traversal
forms.

## SubgroupValue

| Target | `Width<32>` | `Width<64>` | Default width | Integer `reduce_*` |
| --- | --- | --- | --- | --- |
| CPU | Yes | Yes | 32 | Yes |
| CUDA | Native | — | 32 | Native: `sm_80+`; absent below |
| HIP | Native in a wave32 image | Native in a wave64 image | 64, or 32 in a wave32 image | Native broadcast sequence |
| SPIR-V | Native in the subgroup record; emulated with workgroup memory in the portable record | — | 32 | Yes |

- The CPU holds every lane's value and runs the same algorithm as a reference.
- A `—` width is a compile error. No target emulates a 64-lane subgroup
  out of two 32-lane ones.
- On HIP the width must match the compiled wave mode. A mismatch is a device
  panic when the value is constructed.
- Reductions exist for `u32` and `i32` only. There is no floating-point
  reduction.
- `shuffle_control` exists only at width 32. `match_any` and `match_all` need
  `sm_70+` on CUDA. `sync` has no shader form.

The [subgroup](../kernels/subgroup.md) chapter explains the collectives and the
shader records.

## Workgroups, shared memory and atomics

| Target | Static `shared_memory!` | Launch-sized `LaunchShared` | `workgroup::barrier()` | Atomics |
| --- | --- | --- | --- | --- |
| CPU | Compile error: use a stack array | Caller scratch, through `with_scratch` | Nothing: the phases already run in order | 32- and 64-bit; read-modify-write and compare-exchange. A floating add is a compare-exchange loop, and the scope is ignored |
| CUDA | Shared memory | Shared memory | Thread-block barrier | The same sizes and operations, with a block, device or system scope. A floating add is native |
| HIP | LDS; needs the AMD compiler plugin | LDS | `s_barrier` between a release and an acquire fence | As CUDA, except that a floating add is a compare-exchange loop |
| SPIR-V | Packed U32 words, subject to the [device grant](../backends/wgpu.md#device-limits) per shader record | `with_scratch::<CAP>` only: fixed length `CAP` at offset zero, counted as static storage | Workgroup barrier; the call must sit in uniform control flow | U32, I32 and F32: load, store and exchange. The integers also have read-modify-write |

- `WorkgroupValue` requires complete subgroups, with `W * LANES` at most
  1024. The default width is the selected HIP wave size or 32 elsewhere.
- One `shared_memory!` declaration is at most `u32::MAX` bytes, aligned to 16
  by default. Shaders use the same [byte spans](clumsy-kernels.md#shader-storage)
  as storage bindings.
- Launch validation rejects a workgroup or a shared-memory size beyond what the
  device reports, with `LaunchError::InvalidGeometry`.
- Integer atomics have add, subtract, minimum, maximum, and, or, xor and
  exchange. Floating atomics have add, subtract and exchange.
- In a shader, an 8-byte atomic value, compare-exchange, floating add or
  subtract, or an ordering fence fails the build. Signed integer minimum and
  maximum are supported in native SPIR-V; their optional WGSL translation is
  rejected because it would change the signedness.

The [subgroup](../kernels/subgroup.md) chapter and the
[SPIR-V workgroup memory](../backends/spirv.md#workgroup-memory-and-barriers)
section explain the mechanisms.

## Matrix tiles

`nn::tile` separates panel loads (`Stage`), arithmetic (`Tile`), combining
partial products (`Reduction`) and the transformation before the store (`Epilogue`).
`Accumulate` carries the same fragment across panels. [Scaled FP8](../kernels/alu-gemm.md#scaled-fp8)
starts each K32 product from zero, even when two products share a K64 panel.
The epilogue can operate across
the workgroup and then on each complete register fragment.

`nn::tile::projection` uses F32 accumulators for a single matrix with
caller-defined input strides and output conversion. It supports BF16
[pointwise convolution](clumsy-kernels.md#pointwise-convolution) on CPU,
CUDA and HIP, and TF32 [basis rotations](clumsy-kernels.md#kv-cache-and-encoded-attention)
on CPU and CUDA `sm_80+`.

On CPU, `Decimal` implements both `Tile` and `Epilogue`. `Identity` stages
DECIMAL128 or DECIMAL512 values unchanged. Each dot product keeps its
[wider coefficient and scale](../development/bigdecimal-scientific.md#portable-gemm-contract) local.

Binary [dense products](../kernels/alu-gemm.md) use `Registers` to share row
and column operands across a grid of `Atom`s. Each lane of `Fma` updates
a packet of adjacent columns, one scalar FMA per column and K term.
`mma::Mma<F16>` and `mma::Mma<BF16>` produce a 16×16 F32 tile. With
[matrix instructions](#instruction-gates), a CUDA warp uses two 16×8 MMA
instructions and a gfx12 wave32 uses one 16×16 WMMA instruction per 16 K terms.
For K-contiguous 16-bit B, `mma::Mma<T, f32, true>` reads swizzled K16
columns. `Identity` normally copies 16 bytes at a time. With a 4-byte
aligned pitch, `Identity::words` can stage pairs along K, padding missing
columns, or along N for row-major B, padding whole missing pairs.
`Identity::masked_words` can also zero the missing half of a final pair.
`Identity::masked_bt` stages K-contiguous columns even at odd element pitches.
HIP can load four K pairs together and interleaves row-major B rows for WMMA.
On gfx12 wave32, `Mma<BF16>::column_words` forms a B fragment from
word-aligned row-major pairs directly in registers, without staging.
`mma::Mma<F16, F16>` uses the same layout with half accumulators. Other
CUDA and HIP images use `Fma` with 16-bit panels and F32 or F16 register
fragments, one K term at a time. The CPU emulates the wave32 layout. On
SPIR-V the entire workgroup cooperates on one BF16 tile; F16 is not exported.

`mma::Mma<f32>` is the TF32 step, not full F32. CUDA uses two 16×8
instructions per eight K terms. SM8.x rounds both inputs to nearest with
ties away from zero unless `strict-math` is enabled. The CPU, strict builds
and later CUDA targets round ties to even. Accumulators remain F32.
For transposed B on CPU and CUDA, `mma::Mma<f32, f32, true>` and
`mma::Mma<F16, F16, true>` keep K16 groups contiguous within each column.
The TF32 matrix load preserves each 32-bit word before input rounding.

For [raw](../kernels/alu-gemm.md#raw-fp8) and scaled FP8, `mma::Mma<T, A>` consumes
32 K terms of `F8E4M3FN` or `F8E5M2` per GPU step. Each column of B is
staged in K16 packets. On CUDA and CPU, transposed B tiles that stage K64
use `mma::Mma<T, A, true>` to group four packets per column in a swizzled
row. CUDA supports F32 and F16 accumulators at the PTX levels below. HIP uses
two K16 instructions with F32 accumulators. CPU emulates the packed layout
in K16 steps with either accumulator.
Widening GEMM images stage F16 instead and use the ordinary F16 step:
`mma::Mma<F16, A>` on CUDA and HIP with matching half matrix instructions,
`Fma` otherwise. This includes F16 WMMA for raw FP8 with F16 sums on
gfx12 wave32.
Scaled E4M3FN attention keeps the bytes in shared memory. On CUDA `sm_89+`
below PTX 8.4 the K32 step widens in registers for two F16 K16 steps with
F32 accumulation. HIP without FP8 WMMA widens in registers for F32 FMA.

## Instruction gates

Every threshold the cells above cite, from
[`clumsy-rustflags`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-rustflags/src/capabilities.rs).

| Capability | CUDA | HIP |
| --- | --- | --- |
| F16 arithmetic (`half`) | `sm_70+` | Reviewed processors, `gfx801` to `gfx1251` |
| `dp4a` | `sm_70+` | No |
| `ldmatrix`, `tanh.approx.f32` | `sm_75+` | No |
| Asynchronous copy, `redux.sync`, TF32 conversion | `sm_80+` | No |
| Asynchronous copy with an L2 prefetch hint | `sm_80+` with PTX 7.4 | No |
| F16, BF16, I8 and TF32 matrix instructions | `sm_80+` | F16 and BF16: `gfx1200`, `gfx1201` in wave32. I8: a wave32 image whose LLVM assembler accepts the instruction, in the two-word (gfx12) or four-word (gfx11) operand form |
| FP8 conversion (`FP8_NATIVE_CONVERSION`) | `sm_89+` with PTX 8.1 | `gfx1200`, `gfx1201` |
| FP8 matrix instructions | `sm_89+` with PTX 8.4; an F16 accumulator needs 8.7 | `gfx1200`, `gfx1201` in wave32 |
| FP4 and E8M0 conversion | `sm_100a`, `sm_101a`, `sm_120a` | No |
| BF16 matrix operand encodings | As the matrix instructions | `gfx1100` to `gfx1103`, `gfx1150` to `gfx1154`, `gfx1200` and `gfx1201` in wave32; `gfx90a` and `gfx942` in wave64 |

"No" means the crate has no gate for that target and takes the portable
path. It is not a claim about the hardware. An explicit negative LLVM feature
override turns the matching HIP gate off.

## Allocation

The crate is `no_std` and allocates nothing by default. The `alloc` Cargo
feature changes that per target:

| Target | With `alloc` | Allocator | When memory runs out |
| --- | --- | --- | --- |
| CPU | Owned layouts (`DynLayout`), `PreparedAxes` and heap-backed workgroup state | The application's global allocator | `LayoutError::AllocationFailed` from the fallible paths |
| CUDA | Owned layouts on the device | The device heap, `malloc` and `free` | A null pointer, so an infallible collection panics |
| HIP | Owned layouts on the device | The device heap, through the OCKL allocator | The same |
| SPIR-V | Nothing: a shader has no device heap | — | Not applicable |

`alloc` also enables the `accuracy` ULP reports and `encoding::turboquant::Mse`.

The device allocator has no arena or size cap of its own; the heap is the
driver's, and its size is not set anywhere in this repository. `std` implies
`alloc` and adds host CPU detection; it changes nothing on CUDA or HIP. Packed
values, SIMD packets and every scalar operation work without `alloc`.

## SPIR-V

The operations compile for the shader target, and then the artifact builder
checks each record it emits. The tables above therefore overstate what a
shader can do:

- U32 and F32 are the baseline. The supported F32 math leaves are shader
  instructions whatever the variant, policy or `vendor-math` setting.
- A `dot4` record multiplies four signed byte pairs per packed word with
  `OpSDot` and adds the result to the I32 accumulator without saturation.
  [GGML matrix tiles](clumsy-kernels.md#ggml-shader-entries) use this path.
- F16 and BF16 are stored packed and computed in F32 through a software
  codec. A record lowered for `float16` computes F16 `Add`, `Sub` and `Mul` in
  half precision.
- A native `float64` record can keep F64 intermediates, allowing Full F16
  affine to preserve its rounding contract. Its portable record remains
  rejected. Ordinary F64 resource storage and bitcasts lower through U32 words
  without requiring Int64. Tensor admission and published runtime entries are
  separate from this [compiler support](clumsy-kernels.md#shader-storage).
- [Scaled FP8 codecs](clumsy-kernels.md#data-shader-entries) use F32 scales
  even on adapters with native F16. The shader rounds scale division to
  nearest-even and preserves tiny decode scales. See
  [Tensor quantized storage](clumsy-tensor.md#quantized-storage) for WGPU
  admission. The [pointwise builds](clumsy-kernels.md#additional-pointwise-shader-builds)
  include E4M3FN/E5M2 FMA, not general Tensor FP8 arithmetic.
- Full-width seeds and logical counters can use two U32 words in a portable
  record. [Shader storage](clumsy-kernels.md#shader-storage) lists the U64/I64
  storage and arithmetic the portable lowering supports. Ordinary packet
  dimensions and buffer views retain their existing bounds.
- FloatExpansion and BigDecimal have no published shader entry and are
  excluded from the shader profile. Use their CPU implementations.

The [SPIR-V profile](../backends/spirv.md#current-profile-and-numerical-policy)
is the authority for what a shader keeps.
