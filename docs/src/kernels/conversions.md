# Scalar conversions

`Cast` and `CastImpl` provide explicit conversion rules shared by CPU and GPU
implementations. Rounding, saturation, and special values are part of the operation
contract, not consequences of which backend happens to be selected.

## Selected types and storage

| Type | Stored bytes per scalar | Encoding | Role |
|---|---:|---|---|
| Native u8/i8/u16/i16/u32/i32/u64/i64 | 1/2/4/8 | Native integer | Existing ordinary scalar storage |
| Native f32/f64 | 4/8 | IEEE binary32/binary64 | Existing ordinary scalar storage |
| F16 | 2 | IEEE binary16 | Wrapped bits, implementation-controlled conversion |
| BF16 | 2 | Bfloat16 | Wrapped bits, implementation-controlled conversion |
| F8E4M3FN | 1 | E4M3, bias 7 | Signed zero, subnormals, NaNs; no infinity |
| F8E5M2 | 1 | E5M2, bias 15 | Signed zero, subnormals, infinities, NaNs |
| F4E2M1FN | 1 | E2M1 in low nibble | Finite-only, signed zero; upper nibble canonical zero |
| F8E8M0FNU | 1 | Unsigned exponent scale | Powers of two and a NaN code; not an arithmetic Float |

E8M0 uses an unsigned exponent-scale encoding. Signed FNUZ variants are not
part of the exposed datatype set.

FP4 has **one physical byte per scalar**, exactly like an ordinary u8-sized
Rust object. Three FP4 values occupy three bytes. DType::bit_width() reports four
meaningful bits, while size_in_bytes() reports one and storage_bytes(3) reports
Some(3). There is no packed tensor constructor, implicit nibble indexing, or
odd-length padding lane. Explicit packed values are separate (see
[packed values](packed-values.md)). Ordinary CPU Tensor storage is a dtype-erased
byte allocation, with typed access checked at the storage boundary.

The narrow/scale types are available in `clumsy-compute` without std, alloc,
or a CUDA runtime. Tensor reexports them and owns their storage separately.
Discriminants are not a serialized ABI.

## Representation traits

- Scalar supplies dtype identity only; conversion is a separate capability.
- ScalarBits supplies const-capable from_bits/to_bits. It also covers E8M0.
- FloatBits supplies const-capable classification for signed floating encodings.
- FloatConstants supplies representable ZERO, NEG_ZERO, ONE, NEG_ONE, finite
  bounds, normal/subnormal minima, and EPSILON as Self, not `Option<Self>`.
- Float adds the NaN capability. E4M3FN is included, despite lacking infinity.
- IeeeFloat adds positive/negative infinity; E4M3FN does not implement it.
- FiniteFloat is a sibling of Float, not its child; currently only FP4 implements it.

E8M0 implements neither floating family, FloatBits, nor FloatConstants. Its
inherent bit/classification/scale constants and checked conversions remain usable.
There is no zero, negative-one, default-zero, addition, or subtraction API for it.
Compile-fail documentation tests protect these capability boundaries.

## Conversion contract

`CastImpl<T>::cast_into` is the implementation point for explicit source/destination
pairs. The blanket `Cast` facade supplies `value.conv::<T>()` or an inferred
`let value: T = source.conv()`, forwarding to that implementation without another
rounding step. Generic code requires `S: CastImpl<T>`. Neither trait requires
`Scalar` or `Copy`, so downstream value/array conversions can use the same interface.
The supported scalar types have explicit identity implementations;
other source/destination pairs remain explicit. No implementation infers A->C
merely because A->B and B->C exist. `Scalar` does not supply a conversion method.

```rust
use clumsy_compute::{Cast, F16, F8E4M3FN};
let x: F16 = 1.5f32.conv();
let y = x.conv::<f32>().mul_add(2.0, 0.5).conv::<F8E4M3FN>();
assert_eq!(y.to_f32(), 3.5);
```

The fluent method is `conv`, not `cast`, to avoid the native floating-point
`cast` method name. Policy-bearing constructors and bit accessors are separate
APIs. [Packed values](packed-values.md) implement this same interface without
becoming scalars. This conversion interface does not define container arithmetic.

The current pair matrix covers 15 non-scale scalar formats in both directions,
including identity; U24 is outside it. E8M0 supports identity, F32/F64 in and out, and F16/BF16 into
scales. Unsupported scale pairs do not compile.

| Conversion | Default Cast behavior |
|---|---|
| Identity | Preserve every storage bit, including NaN payloads |
| Native -> native | Rust as semantics; no implicit reinterpretation |
| F32/F64 -> F16/BF16 | Nearest, ties to even; overflow becomes infinity |
| Integer -> narrow | Nearest, ties to even, on the exact integer; no intermediate tie. Sources of 32 bits or fewer reach F16 and BF16 through an F32 that holds them exactly, or their round-to-odd form at 24 bits, which rounds to the same bits |
| Floating -> FP8 | Nearest, ties to even, finite saturation |
| Floating -> FP4 | Nearest, ties to even, finite saturation; NaN -> positive maximum |
| Narrow -> F32/F64 | Exact finite widening; nonidentity NaNs preserve class, not payload/sign |
| Narrow -> integer | Rust saturating/truncating float-to-integer semantics after exact F32 decoding |
| Floating -> E8M0 | CUDA-style magnitude, upward rounding, finite saturation |

Explicit from_f32/from_f64 on the IEEE-like/FP8 wrappers retain their documented
non-saturating behavior; from_f32_saturating/from_f64_saturating choose saturation.
Cast to FP8 deliberately selects the latter, matching the usual CUDA constructor
policy. FP4 has no non-saturating NaN/infinity encoding.

F64 conversions quantize the original F64 significand directly; they do not
unconditionally pass through F32. Pairwise narrow conversions may pass through
F32 only where source finite decoding is exact.

E8M0's saturating constructor converts the magnitude, maps zero/tiny values to
the least positive scale, infinity to the maximum scale, and NaN to its NaN code.
Its from_f32_round_up checked constructor separately rejects non-positive and
non-finite inputs. These are different APIs, not a silent correction of one by
the other. No universal gradient or working-precision type is attached to Scalar.

## Compile-time native leaves

On CPU, CUDA and HIP, ordinary F16 conversions use Rust `f16` casts.
On `wasm32`, BF16 uses the portable codec. Other CPU targets, CUDA and HIP
use LLVM `bfloat`: `fpext` widens to F32 and `fptrunc` narrows directly from
F32 or F64. LLVM selects instructions or a compiler runtime
call for the target under the default floating-point environment. NaNs stay
NaNs; do not rely on a particular NaN payload after a cast. Use the bit
accessors when the exact stored encoding matters. Finite-saturating
constructors are separate operations.

Clumsy is **non-strict by default**. On AMDGPU, ordinary F32-to-F16 conversion
may combine with its F32 arithmetic producer, permitting direct rounding of the
combined result to F16 instead of rounding through F32. A mixed FMA with a
positive-zero addend can also lose a product's negative-zero sign. The opt-in
`clumsy-compute/strict-math` Cargo feature preserves that arithmetic boundary.
Conversion of an already stored F32 value still follows
the rules above, including signed zero. Direct F64 and integer conversions,
saturating constructors and exact native FP8 widening keep their own rules;
an integer that reaches F16 or BF16 through F32 is exact there, so its bits do
not depend on that boundary.
This permission is independent of Full/Approx; see
[arithmetic policy](arithmetic-policy.md#strict-math-is-opt-in) for enabling it
consistently in host and device builds.

For example, multiplying two F32 inputs with bits `0x3f800800` gives the exact
product `1 + 2^-11 + 2^-24`. F32 rounding followed by F16 rounding yields
`0x3c00`; direct F16 rounding yields `0x3c01`. Non-strict AMD builds permit the
combined result. Strict math preserves the first result.

The [compute capability table](../features/clumsy-compute.md#conversions)
lists the compiled targets with native FP8, FP4 and E8M0 conversions. Every
other target uses the portable conversions.

FP4 conversion instructions are Blackwell-specific, not SM90. Base sm_100 and
sm_120 or unlisted family-specific target flags conservatively use the fallback.
An SM89 image built below PTX 8.1 uses the portable FP8 conversions. Newer
instruction families do not become enabled just because the toolkit is newer.

`FP16_NATIVE` selects narrow **arithmetic** at compile time, not ordinary casts.

All architecture-specific instructions are behind cfg attributes, not merely
an if cfg!() branch. CPU runtime multi-versioning/SIMD selection remains core work.

NVPTX conversions for packed low-precision formats use generated bindings in
`clumsy-gpu-intrinsics`; their public arguments and results stay primitive.
See [GPU intrinsics](intrinsics.md) for binding generation
and [narrow arithmetic](narrow-arithmetic.md) for arithmetic selection.

## Primary references

- [PTX cvt instruction and target requirements](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt).
- [CUDA FP4 conversions](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP4__MISC.html).
- [CUDA FP8 conversions](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP8__MISC.html).
- [Rust numeric casts](https://doc.rust-lang.org/reference/expressions/operator-expr.html#type-cast-expressions).
- [Rust const-trait status](https://doc.rust-lang.org/unstable-book/language-features/const-trait-impl.html).
