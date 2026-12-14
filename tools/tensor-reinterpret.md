# Tensor numerical conversion and bit views

`Tensor::to_dtype(dtype).await` converts numbers using the existing compute cast
rules. `Tensor::reinterpret(dtype)` is a checked, synchronous, zero-copy bitcast.
It does not launch a kernel, change byte order, round, sum, or normalize limbs.

```rust
let words = Tensor::from_slice(&[0x3f80_0000u32], &[1])?;
let number = words.to_dtype(DType::F32).await?; // 1065353216.0
let bits = words.reinterpret(DType::F32)?;     // 1.0, same bytes
let restored = bits.reinterpret(DType::U32)?; // original integer bits
```

## Automatic and explicit shapes

Equal-width views preserve shape and strides. A width change requires contiguous
input and resizes only the last axis by its byte extent. Other axes and rank are
preserved. A rank-zero scalar is treated as `[1]` when its element width changes.

| Source | Target | Result shape |
|---|---|---|
| F32 `[4]` | FloatExpansion32 with 4 limbs | `[1]` |
| FloatExpansion32 with 4 limbs `[1]` | U64 | `[2]` |
| U64 `[2]` | U8 | `[16]` |
| F32 `[m,n,4]` | FloatExpansion32 with 4 limbs | `[m,n,1]` |
| U8 `[7]` | F32 | Error |
| U8 `[2,3]` | U16 | Error, even though the total has six bytes |

Every row must contain whole destination elements. Empty tensors follow the
same shape rule: U8 `[0,7]` to F32 fails, while U8 `[2,0]` becomes F32 `[2,0]`.
Checked arithmetic rejects invalid zero-limb descriptors and shape overflow.

`reinterpret_with_shape(dtype, dims)` requires contiguous input and exactly the
same logical byte extent, and supports a deliberate rank change:

```rust
// Expansion-valued [m,n] -> ordinary F32 components [m,n,4].
let components = expansion.reinterpret_with_shape(DType::F32, &[m,n,4])?;
let restored = components.reinterpret_with_shape(
    DType::FloatExpansion32 { limbs: core::num::NonZeroU32::new(4).unwrap() }, &[m,n])?;
```

The dtype determines the width: FE32x2/x4 use 8/16 bytes; FE64x2/x4 use 16/32
bytes. Generic nonzero expansion limb counts also work as views without adding
compiled arithmetic kernels. The raw component order is preserved exactly.
This API does not add FloatExpansion numerical cast pairs, GEMM exports, or a
checkpoint container codec. A raw FE32x2-to-F64 bitcast does not evaluate the
expansion's sum even though both elements occupy eight bytes.

## Storage and alignment

All aliases retain the same storage owner and borrow state. `shares_storage`
continues to identify them. Keeping a typed read guard blocks writes through the
original `TensorMut`; after releasing it, later writes are visible through the
view. Pool returns follow the final shared owner. The original
allocation layout is retained for deallocation.

The absolute byte origin must be divisible by the target element width because
tensor offsets are expressed in elements. The view address must also satisfy
the target type's ABI alignment. Width and alignment differ: FE32x4 is 16 bytes
wide but needs only F32 alignment; U64 needs U64 alignment. CPU validation uses
the actual stable address, without changing its allocator layout. Device views
use the backend's guaranteed alignment and are rechecked after transfer.

An aligned four-byte subview of a seven-byte backing can become one F32. Typed
borrows cover the checked view span, never a fictitious whole-allocation F32
slice. Equal-width noncontiguous views work; call `contiguous().await?` explicitly
before changing the width of a noncontiguous value.

`Tensor::dtype()` and `Tensor::format()` describe the view. `Storage::dtype()`
and `Storage::format()` retain the original backing identity. Numerical kernels,
CPU typed reads, display, copies, and casts consume the view interpretation.

Admitted targets are the integer/floating primitive representations except
padded FP4, plus FloatExpansion32/64. `MemoryValue` alone does not prove every bit
pattern valid. Padded FP4 and unreviewed large-type targets are rejected; a
one-time scan cannot keep them valid if another alias later changes the bytes.
Encoded quantized storage requires its existing representation-aware APIs.

## Autograd and capture

A dtype-changing bitcast requires an untracked input. A tracked input returns
`BackwardNotSupported { operation: "reinterpret" }`, including inside `no_grad`.
Use `tensor.detach().reinterpret(dtype)?` explicitly. The API never silently
discards an existing graph or invents a bitcast derivative.

A same-dtype request is an identity and retains history; a same-dtype explicit
shape uses the existing differentiable reshape. A supported floating result may
start a new independent graph with `with_grad()`. That graph differentiates
subsequent numerical operations, with no derivative edge across the bitcast.

Dtype-changing reinterpretation currently rejects active forward capture, which
also invalidates the capture if the immediate error is caught. Replay support
must be added explicitly before capturing this operation.
