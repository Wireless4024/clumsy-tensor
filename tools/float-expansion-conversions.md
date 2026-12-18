# Float expansion storage and numerical conversion

The exported numerical formats are `FloatExpansion32<2>`,
`FloatExpansion32<4>`, `FloatExpansion64<2>`, and `FloatExpansion64<4>`.
Their value is the exact unevaluated sum of their raw components. Conversion
accepts unordered and overlapping components; normalization is not a prerequisite.

## Three distinct operations

| Operation | Meaning | Shape |
| --- | --- | --- |
| `Tensor::reinterpret(dtype)` | View the same bits with another element width | Equal width preserves shape; otherwise resizes the last axis by byte extent |
| `Tensor::to_dtype(dtype)` | Convert numerical values | Preserves logical shape |
| `bytes::to_le_bytes` / `bytes::from_le_bytes` and checkpoints | Encode/decode raw component bits | Preserves logical shape; Safetensors adds a physical component axis |

None of these operations silently selects another numerical conversion to bridge
an unsupported pair. Identity `conv::<Self>()` and same-dtype `to_dtype` preserve
the raw representation, including nonfinite components.

## Scalar conversion

`expansion.conv::<f32>()` and `expansion.conv::<f64>()` round the exact component
sum once, to nearest with ties to even. They do not first sum into F64 or take the
first normalized limb. Both shortcuts can produce the wrong result near a midpoint.

Finite cancellation is evaluated without floating intermediate overflow. Finite
exact zero becomes positive zero, or negative zero when the leading component is
negative zero, so a scalar `-0` and its embedding convert into each other. A
negative nonzero value that underflows becomes negative zero. Scalar overflow
produces signed infinity. A NaN component, or both
signs of infinity, produces a canonical quiet NaN. Otherwise an infinity component
determines the result. Numerical conversion does not preserve NaN payloads.

```rust
use clumsy_compute::{Cast, FloatExpansion64};
let x = FloatExpansion64 { limbs: [1.0 + 2f64.powi(-24), 2f64.powi(-54)] };
assert_eq!(x.conv::<f32>().to_bits(), 0x3f800001);
```

The implementation decodes IEEE bits into a signed fixed-point integer sum in
units of `2^-1074`. Four finite F64 limbs require at most 2100 bits; 66 U32 words
provide 2112 bits. Integer rounding then constructs the destination bits directly,
so these conversions do not depend on floating-point flush-to-zero behavior.
This is a bounded reference conversion, not a conversion-throughput optimization.
The capacity proof applies to the explicitly exported x2/x4 pairs, not arbitrary N.

## Checked expansion conversion

F32/F64 imports and nonidentity conversions between the four expansion formats
use `Cast::try_conv`, backed by `TryCastImpl<T>`:

```rust
use clumsy_compute::{Cast, FloatExpansion32, FloatExpansion64, ExpansionCastError};
let x = FloatExpansion64 { limbs: [1.0 + 2f64.powi(-30), 0.0] };
let y = x.try_conv::<FloatExpansion32<2>>()?;
assert_eq!(y.limbs, [1.0, 2f32.powi(-30)]);
# Ok::<(), ExpansionCastError>(())
```

Each destination component is the nearest/even rounding of the current exact
residual. Its exact value is subtracted before extracting the next component.
Unused trailing components are positive zero. An exactly zero input sets only the
leading component, with the scalar rule's sign. Nonfinite source components return
`ExpansionCastError::NonFinite`; a leading component that rounds to infinity
returns `Overflow`.

**Checked means finite/range checked, not lossless.** Precision loss and underflow
are allowed. No global p-times-N-bit rounding guarantee is claimed for the sparse
expansion representation. Even a wider component base can lose a low component
when the number of destination slots decreases: `[1, 2^-70, 2^-140, 0]` in FE32x4
becomes `[1, 2^-70]` in FE64x2. A source slightly above the base's `MAX` may still
succeed when its leading component rounds to finite `MAX` and a residual fits in
the remaining slots; conversion does not manufacture an extended exponent range
by splitting an overflowing leading component into several large components.
Rounding a final component can move a retained expansion onto a scalar overflow
boundary, so a later scalar collapse has its own overflow check/rounding behavior.

There is no blanket `CastImpl` bridge, no unchecked scalar-to-expansion cast, and
no direct F16/BF16/FP8 numerical expansion pair in this batch. The existing
finite-input `FloatExpansion::from(base)` constructor is separate from checked
conversion. Arbitrary limb counts remain supported as storage descriptors, not
as default numerical kernel exports.

## Tensor execution

```rust
use clumsy_tensor::{Tensor, DType};
# async fn example() -> clumsy_tensor::Result<()> {
let x = Tensor::from_slice(&[1.0f64, 1.0 + 2f64.powi(-30)], &[2])?;
let expanded = x.to_dtype(DType::FloatExpansion32 { limbs: core::num::NonZeroU32::new(2).unwrap() }).await?;
let scalar = expanded.to_dtype(DType::F64).await?;
assert!(scalar.layout().dims().eq([2]));
# Ok(()) }
```

CPU, CUDA and HIP execute the same conversion bodies. There are eight expansion
scalar entries and twenty checked expansion entries. Strided views and nonzero
origins preserve logical order. Checked kernels write a separate U8 status for
each element and initialize every data slot, including failures. The runtime
reads the flags before publishing the numerical tensor and reports the first
failing logical index with source/destination dtypes and reason. This requires a
GPU synchronization and one status byte per element; the status allocation is
not retained in the returned tensor.

Expansion conversions are forward-only. Tracked inputs require explicit
`detach()`, including inside `no_grad`. They reject forward capture until its
storage and replay contracts are implemented.
Existing primitive cast derivatives and descriptor entries remain unchanged.

## Component byte codec and Safetensors

The byte codec supports valid nonzero FE32/FE64 limb counts. It preserves each
component's bits, including signed zeros, NaN payloads, infinities, and raw limb
order. Each F32/F64 component is little endian; endianness conversion never
reverses the whole expansion. Element indexing uses the full expansion width.

| Logical tensor | Physical Safetensors tensor |
| --- | --- |
| FE32x2 `[m,n]` | F32 `[m,n,2]` |
| FE32x4 `[m,n]` | F32 `[m,n,4]` |
| FE64x2 `[m,n]` | F64 `[m,n,2]` |
| FE64x4 `[m,n]` | F64 `[m,n,4]` |

Logical dtype and shape remain in `clumsy.state.v1`. The same mapping is checked
by archive loading, explicit plain-weight requests, placement and streaming
export. Without logical schema or an explicit expansion request, a physical
F32/F64 tensor remains an ordinary component tensor; a final axis of length two
or four does not by itself identify an expansion.

Mutable restore, `copy`, and strided `contiguous` reuse U32/U64 component copy
kernels. Streaming export orders by physical component width so FE32x3 cannot leave
a subsequent F64 payload at a misaligned offset.

To save narrower numbers, call `to_dtype(F32/F64)` before checkpointing. To save
all expansion precision, save the expansion tensor directly. `reinterpret` can
expose an explicit component array, but is not required for serialization.

## Checking conversions

`tools/expansion_conversion_oracle.py` generates the checked-in rational fixtures.
It binary-searches ordered IEEE encodings and compares exact `Fraction` distances
to neighboring representable values. It shares neither the production fixed-point
accumulator nor its rounding implementation. Fixtures cover conversion pairs,
cancellation, exponent gaps, midpoints, subnormals, overflow, nonfinite inputs
and raw overlapping limbs.

`clumsy-compute/tests/expansion_conversion.rs` checks scalar APIs;
`clumsy-tensor/tests/expansion_conversion.rs` runs the oracle through tensor kernels
on CPU and the opt-in native GPUs, with copy/layout/error-policy tests;
`clumsy-nn/tests/expansion_codec.rs` checks physical and logical schemas, restore,
raw access, and streamed export alignment.

Native tests require freshly rebuilt DATA images in `CLUMSY_EXPANSION_IMAGES`.
Passing CPU tests alone is not evidence for native device execution. This work
does not qualify expansion GEMM accuracy or conversion performance.
