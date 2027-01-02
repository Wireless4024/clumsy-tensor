# Clumsy's Tensor

What `clumsy-tensor` supports today: which element types it stores and
computes, on which backend, which operations it can differentiate and how far,
and what the runtime around them offers. Everything on this page is available
since **0.1**. The page is written by hand.

## Reading this page

Tensor support has three axes: the operation, the element type and the
backend. A backend column answers "does this call work on a tensor that lives
there?".

| Cell | Meaning |
| --- | --- |
| Yes | Implemented. |
| No | Not implemented. On CPU, CUDA and HIP the call returns an error and nothing else happens. On WGPU the call returns an error unless the [last resort](../runtime/transfers.md#automatic-input-transfers) takes it. |
| A list of element types | Implemented for those types. Any other type is a "No". |
| Constant | The result carries no derivative, by design, and no error is raised. |
| Records, Rejects | In a Capture column: a capture session records the forward, or refuses it. |
| Through `apply`, through `map_binary` | In a vmap column: there is no named `BatchedTensor` method, and the generic one lifts the operation. |

| Column | Device |
| --- | --- |
| CPU | `Device::Cpu` |
| CUDA | `Device::cuda`, with the `cuda` feature |
| HIP | `Device::hip`, with the `hip` feature |
| WGPU | `Device::dynamic` with the WGPU provider, with the `wgpu` feature |

These columns describe native hosts. The [browser CPU example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/README.md#run-on-the-browser-cpu)
on `wasm32-unknown-unknown` checks F32 construction, multiplication, sum and
readback with asynchronous inputs. It runs in one Web Worker without shared
memory or, with atomics and cross-origin isolation, with two additional Rayon
workers. The example uses no dynamic provider and nothing of
[`mesh`](#distributed-values).
Separately, `Device::webgpu().await?` opens a [browser WebGPU](../backends/wgpu.md#browser-webgpu)
owner with the `wgpu` feature. For tested cases in the browser rather than
native backend capabilities, see [browser operation coverage](#browser-operation-coverage).

Tensor has no WGPU-specific dispatch. A dynamic device runs the entries its
provider publishes, so the WGPU column is the WGPU provider's list seen through
Tensor, and [another provider](../backends/dynamic.md) fills that column
differently. The provider's own table is on the [WGPU page](../backends/wgpu.md).

**A missing kernel is an error on CPU, CUDA and HIP.** Those backends never
move work to another device. The one exception on the page is the last resort
of a dynamic device such as WGPU, and it is off until `set_auto_transfer(true)`
or `CLUMSY_AUTO_TRANSFER=1` turns implicit transfers on. With it on, the CPU
computes an operation the device has no entry for and moves the result back,
logging a warning the first time, when the [transfers chapter](../runtime/transfers.md#automatic-input-transfers)
lists that operation. It lists most operations that return one fresh tensor and
names the ones that keep their refusal. So a WGPU cell on this page says what
runs on the device, and that list says which of the rest the CPU can pick up.
The last resort never runs for a tracked input, inside a capture session, or
for a format this build cannot decode.

A cell says what the source admits. It is not a record of what was run on
every card: the chapter that owns an operation says where it was checked, and
several derivative modes have only been checked on the CPU. The CPU runs the
same algorithms as the devices, as a
[correctness oracle](https://github.com/Wireless4024/clumsy-tensor/blob/main/STATUS.md#backends),
so "Yes" in the CPU column is not a performance claim.

## Native Metal operation coverage

These cases passed on an **Apple M4, macOS 27.2.1 (26B131)**, using
[WGPU on Metal](../backends/wgpu.md#check-metal-operation-coverage) with
embedded WGSL. The adapter reported no separate driver version. Automatic
CPU transfers were off for the device checks. Refusals and separate opt-in
fallback checks do not count as Metal execution.

| Operation | What ran on Metal |
| --- | --- |
| Unary operations and gradients | F32, BF16 and F16 including GELU, SiLU, log and powers; F32 `log1p`; both raw FP8 types for square, cube and powers. Offset 1, length 73, strides 1 and 2. The [unary matrix](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/wgpu_backend/unary.rs) checked 266 case/layout combinations, 262 also with two gradient contributions. |
| Pointwise and data movement | Arithmetic, selection, FMA, broadcast and packed views, aliased inputs, fill, copy and byte guards. All 72 nonidentity casts among U8/I8, U16/I16, U32/I32, F16, BF16 and F32. Random fills and dropout replay. |
| Reductions | F32 sums, means, extrema and softmax, including empty axes, strided inputs, gradients and softmax rows up to 9,217 columns. BF16 maximum indices select the first tie or NaN. |
| Normalization | F32 LayerNorm with independent statistics, misaligned and transposed inputs, a 513-column tail and affine gradients. F32 and BF16 RMSNorm including 4,099 columns and 70,000 rows; F32 input and weight gradients. |
| Matrix and spatial operations | F32, BF16, F16 and raw FP8 matrix products and gradients; F32 unit-lower solve; cached BF16 rotary with F32 input gradients. Grouped causal BF16 `conv1d` on an offset, transposed view checked forward and gradient admission, not backward execution. |
| [Scaled FP8](#quantized-storage) | Encoding from F32, BF16 and F16, including 129-column views, block, group and row scales, import and decode. A separate E5M2 → E4M3FN conversion check covered all 248 finite source codes, strided origins and a subnormal scale. This does not qualify attention. |

The unary matrix allowed `abs(error) / max(1, abs(reference))` up to `1e-3`
for F32 values and `3e-6` for F32 gradients. F16 and BF16 had to be within
one representable step or meet the `1e-3` bound. Raw FP8 outputs and scaled
FP8 encodings matched byte for byte. In the separate wide RMSNorm checks,
the maximum differences from the CPU were two F32 steps for the scale,
four for the F32 result and two for the BF16 result.

Metal's default fast math is not a general guarantee about special values.
The M4 propagated NaN in F32 maximum, returned signed infinities for empty
extrema and rejected NaN and infinity during FP8 encoding. Narrow add,
subtract and multiply checks compared NaNs by class, not payload, and
excluded BF16 pairs with an F32 subnormal operand or result. F64 arithmetic
and Full F16 affine require optional SPIR-V features and have no WGSL path.

## Browser operation coverage

Run the [Tensor worker](../backends/wgpu.md#browser-webgpu) on WebGPU or add
`?cpu` to run it without an adapter. The table records Chrome 145 on
`wasm32-unknown-unknown`: one CPU worker with WebGPU disabled, and WebGPU on
a non-fallback NVIDIA Lovelace adapter. It does not extend the native WGPU
column to the browser. Untested cases are not refusals.

| Operation | Input dtype and layout | Browser CPU | Browser WebGPU |
| --- | --- | --- | --- |
| Square | F32 and BF16, length 3, offset 1 element, strides 1 and 2 | Forward and F32 gradients | Forward and F32 gradients |
| Accurate SiLU | F32, same two views | Forward and F32 gradient | Forward and F32 gradient |
| Native and Accurate SiLU, guarded output and numerical limits | F32, 22,289 contiguous elements, offset 1 | Not run | Forward only |
| Multiply and add, broadcasting a `[3]` bias | F32, transposed `[2,3]` times bias, dense product plus bias | Forward and both gradients | Forward and both gradients |
| Sum, mean and vector add | F32, axis 0 of dense and transposed `[2,3]` respectively, then add the two `[3]` results | Forward and accumulated gradients | Forward and accumulated gradients |
| Matrix product | F32, dense `[2,3]` times transposed `[3,2]` | Forward and both gradients | Forward and both gradients |
| Index validation | 65 U32 IDs, masked except two out of range, F32 source | First error at 31 | First error at 31 |
| Square | F64, two contiguous elements | Forward and F64 gradient | Unsupported; CPU fallback only for an untracked input with transfers enabled |
| [Tiny SmolLM3](../backends/wgpu.md#smollm3-in-a-browser-worker) inference | F32 `[32,16]` embedding, U32 IDs; four query and two KV heads of width 4, dense `[tokens,2,4]` KV per layer | Prefill 3, then 3 cached steps | Prefill 3, then 3 cached steps |
| SmolLM3 training | Same weights, F32 `[6,32]` logits and U32 targets, three supervised rows | Loss, 38 gradients and SGD updates, post-step logits and loss | Loss, 38 gradients and SGD updates, post-step logits and loss |

The [checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/browser_webgpu/operations.rs)
use nonuniform seeds and detached first-order backward. For unary views the
seed has the same offset and stride. The transposed views are leaves. One
graph combines the bias, both reductions and the vector add, so each leaf must
accumulate two contributions. Checks cover the result and gradient owners,
shapes, dtypes and values. The small cases use exact values except Accurate
SiLU, which uses an independent F64 formula with absolute error at most
`3e-6 * max(1, abs(reference))` for both value and seeded derivative.

The model runs checked embedding lookup, RMSNorm, split-half rotary on three
of four layers, broadcast batched matrix products, causal softmax, residual
adds, a SiLU-gated MLP and a tied output projection. Both devices ran the
full graph, including mean cross-entropy and detached backward for training.
The gradient comparisons are at the parameters, not individual activations.

Automatic transfers are off for all device coverage. For F64 square the
worker checks the WGPU refusal, enables transfers in a scope and checks that
a tracked input is still refused. Only the untracked result takes the CPU
round trip back to the same WebGPU device. Readback for comparison is explicit.

## Element types

Two sets matter. A type is **storable** when it implements `Scalar` and
`MemoryValue`: a tensor of it can be allocated on any device, viewed and moved.
Unary and binary dispatch recognize 20 registered runtime scalars. Each
operation still needs an implementation for the requested types and backend.

| Element type | Registered | Store, view, move | Copy | Fill | Compute on CPU | Compute on CUDA and HIP | Compute on WGPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F32 | Yes | Yes | Yes | Yes | Every operation | The widest set | The widest shader set |
| [C64, C128](../tensors/datatypes.md#complex-numbers) | Yes | Yes | Yes | No | [Complex scalar operations](clumsy-compute.md), `sum` and [fractional histories](#fractional-calculus) | Arithmetic, `neg`, `conj`, `abs`, `abs_squared`, equality and `sum` | No complex shaders |
| [CDECIMAL128, CDECIMAL512](../tensors/datatypes.md#complex-numbers) | Yes | Yes | Yes | No | Complex scalar operations, `sum`, [casts](#casts) and [fractional histories](#fractional-calculus) | No | No |
| F64 | Yes | Yes | Yes | Yes | Every operation | As F32, without `log1p` and `log10` | Unary operations without `log1p` and `log10`, arithmetic, comparisons, `max`, `min`, `where` values, `Fma`, casts, [indexing and cross-entropy](#sorting-indexing-and-loss), [reductions and normalization](#reductions-and-normalization), [convolution, pooling, columns and resize](#convolution-family), [random fills and dropout](#random-numbers). An entry that computes in F64 needs a device that grants 64-bit floats |
| BF16 | Yes | Yes | Yes | Yes | Every operation | 30 unary operations, arithmetic, comparisons, and `Add` with an F32 operand | 30 unary operations, arithmetic, comparisons, `max`, `min`, `Add` with an F32 operand, casts, `where` values, sorting, indexing, `argmin`, `argmax`, matmul, [softmax and normalization](#reductions-and-normalization), [convolution, pooling, columns and resize](#convolution-family), [random fills and dropout](#random-numbers), and as a decode target |
| F16 | Yes | Yes | Yes | Yes | Every operation | 30 unary operations with F32 gradients; forward arithmetic and comparisons | 30 unary operations, arithmetic, comparisons, `max`, `min`, casts, `where` values, sorting, indexing, [convolution, pooling, columns and resize](#convolution-family), [dropout](#random-numbers) and [matmul with F32 accumulation](#matmul-routes) |
| F8E4M3FN, F8E5M2 | Yes | Yes | Yes | Yes | Every operation | `sqr`, `cube`, `powf`, `powi`, matmul inputs and casts | `sqr`, `cube`, `powf`, `powi`, `Fma`, casts and [dense matmul with F32 accumulation](#matmul-routes) |
| F8E8M0FNU, F4E2M1FN | Yes | Yes | Yes | Yes | `identity` and the comparisons | Casts only | Casts only |
| U8, U16, U32, I64 | Yes | Yes | Yes | Yes | Every operation | Comparisons, `max`, `min`, `where`, sort, indexing, the convolution family, a unary subset. U8 also has `BitAnd` and `BitOr`. No `add`, `sub`, `mul` or `div` | Comparisons, `max`, `min`, `where` masks and values, casts, sorting, indexing, [convolution, pooling, columns and resize](#convolution-family), class labels and the integer unary subset. U8 also has `BitAnd` and `BitOr` |
| I8, I16, I32, U64 | Yes | Yes | Yes | Yes | Every operation | The integer unary subset and casts | The integer unary subset and casts |
| DECIMAL128, DECIMAL512 | Yes | Yes | Yes | CPU only | Arithmetic, comparisons, unary including the decimal-only functions, both forms of `clamp`, matmul, [ordinary Conv1D](#convolution-family), [fractional histories](#fractional-calculus), [sums, means, extrema, extreme indices and softmax](#reductions-and-normalization), `where`, Newton-CG | No | No |
| U24 | No | Yes | Yes | By copy | As an index or label type only | As an index or label type only | As an index or label type only |
| `FloatExpansion32`, `FloatExpansion64`, two and four components | No | Yes | Yes | No | Casts to and from F32 and F64, and between expansions | Casts to and from F32 and F64, and between expansions | No |
| `BigInteger`, `UBigInteger` | No | Yes | No | No | No | No | No |
| `BigDecimal` of another width | No | Yes | Yes | No | No | No | No |

"Every operation" means every `clumsy-compute` operation that type implements:
the [compute page](clumsy-compute.md) has that table. The CPU runs it without
a kernel entry. CUDA and HIP run only the rows their kernel families export,
and WGPU only the entries in its shader lists, so the device columns are the
short ones. The integer unary subset is `abs`, `ceil`, `cube`, `floor`,
`identity`, `neg`, `relu`, `round`, `sign` and `sqr`, with `affine` for U8,
U16, U32 and I64.

The Copy and Fill columns are for CPU, CUDA and HIP. On WGPU both take
primitive dense scalars of 8, 16, 24, 32 or 64 bits, including both words of
a 64-bit fill value. A nonempty complex, `FloatExpansion` or decimal tensor
is not copied there.

For complex values use `Tensor::from_slice_on` or a checked pair view, not a
scalar `Literal` or `full`. All four types support dense and strided inputs
on CPU. `abs` and `abs_squared` return the real component type. Only C64
and C128 compute on CUDA and HIP; see [native kernel selection](clumsy-kernels.md#native-complex-kernels)
for the required images. There is no complex matrix product, gradient or
optimizer support.

Decimal tensors can be allocated on a GPU and moved to and from it. They
cannot be computed there: no device image holds a decimal entry. The Tensor
layer does not check for that first, so the call fails when the kernel entry
is looked up. On CUDA a decimal `log` ends like this:

```text
resolve unary::clumsy_log_decimal128_contiguous
CUDA driver error 500: CUDA_ERROR_NOT_FOUND: named symbol not found
unary has no entry clumsy_log_decimal128_contiguous
```

HIP takes the same lookup path. Use the CPU for decimals; no feature flag is
needed.

`BigInteger` and `UBigInteger` tensors keep their limbs in storage and views.
A dense copy, and therefore `contiguous`, refuses them, and so do fill and byte
import and export.

## Operations by backend

The CPU column is what Tensor admits. The CPU executes every admitted element
type. CUDA and HIP share one export table per kernel family, so they share a
column except where a row says otherwise. WGPU runs what its shader lists
hold: its column says what runs on the device, not what the last resort adds.

### Elementwise

| Operation | CPU | CUDA and HIP | WGPU |
| --- | --- | --- | --- |
| Unary | Any compute unary operation on a registered type | F32: 36 operations. F64: those without `log1p` and `log10`. F16 and BF16: 30, without `sin`, `cos`, `log1p`, `log10` and the two derivative helpers. F8E4M3FN and F8E5M2: `sqr`, `cube`, `powf`, `powi`. Integers: the subset above. C64 and C128: `neg`, `conj`, `abs`, `abs_squared` | As CUDA and HIP except for complex types. An entry that computes in F64, including F16 `affine`, needs a device that grants 64-bit floats |
| `Add`, `Sub`, `Mul`, `Div` | Same-type pairs with arithmetic, including all registered complex types | F16, BF16, F32, F64, C64, C128 | F16, BF16, F32, F64 |
| `map_binary` with `Powf` | Same-width F32, F64, DECIMAL128 and DECIMAL512; BF16 with F32 exponents | No | No |
| `Max`, `Min`, the six comparisons | Same-type pairs implementing the operation. For complex types only `eq` and `ne` | F16, BF16, F32, F64, U8, U16, U32, I64. For C64 and C128 only `eq` and `ne` | F16, BF16, F32, F64, U8, U16, U32, I64 |
| `BitAnd`, `BitOr` | Same-type integer pairs | U8 | U8 |
| Mixed operands | `Add` of BF16 and F32, giving BF16. `Add`, `Sub`, `Mul`, `Div` of a registered complex type with its real component type in either order, giving the complex type | Same as CPU except Decimal | `Add` of BF16 and F32, giving BF16 |
| `where_cond` | Masks U8, U16, U32, I64. Values F32, F64, DECIMAL128, DECIMAL512, F16, BF16, U8, U16, U32, I64 | The same without the decimals | The same without the decimals |
| `Fma` | F32, F64, DECIMAL128, DECIMAL512, F8E4M3FN, F8E5M2 | F32, F64 | F32, F64, F8E4M3FN, F8E5M2 |
| `clamp` with tensor bounds | BF16, F16, F32, F64, DECIMAL128, DECIMAL512 | The same without the decimals | The same without the decimals |

On WGPU an entry runs where the device grants one of its [records](../backends/spirv.md#entry-records); one that computes in F64 needs 64-bit floats.

### Reductions and normalization

Use `..` for all axes and `keepdim` to retain selected axes at size one.
Target-shape reductions, sums of squares, weighted sums, `extreme_index`,
`extreme_index_on_owner` and `max_with_index` live in
[`operation::reduction`](../tensors/operations.md#reductions-and-row-access).

| Operation | Element types on CPU, CUDA and HIP | WGPU |
| --- | --- | --- |
| `sum`, `mean`, `sum_to_shape`, `mean_to_shape` | F32, F64. DECIMAL128 and DECIMAL512 on CPU | F32 and F64 full and axis reductions, including backward and reduction of broadcast gradients. F64 requires Float64 and the record's float controls |
| Complex `sum`, `sum_to_shape` | C64, C128; CDECIMAL128 and CDECIMAL512 on CPU. Reduce both components through a real view, preserving the complex dtype | Untested |
| `sum_squares_f64` | Scalar F64 from a supported cast to F64, square and full sum. CUDA/HIP fuse contiguous, nonempty, untracked F32/BF16 inputs outside capture; other cases use the composition | Cast, square and full sum, including first-order gradients for F32 and BF16 inputs |
| `sum_squares_to_shape` | Those of `sqr` followed by `sum_to_shape`, in the input's type | F32 and F64, including backward |
| `weighted_sum_to_shape`, `weighted_mean_to_shape` | Those of `mul`, `sum_to_shape` and `div`. The weights have the input's shape | As the composition |
| `max_with_index` | F32, F64, BF16. The value is gathered at the strict index | Same, including first-order value gradients; requires both `reduce` and `indexing` |
| `min`, `max`, `min_to_shape`, `max_to_shape` | F32, F64. DECIMAL128 and DECIMAL512 on CPU; empty buckets are a domain error | F32 and F64, including backward. See [shader limits](../backends/wgpu.md#supported-execution) |
| `argmin`, `argmax`, `extreme_index`, `extreme_index_on_owner` | F32, F64, BF16. DECIMAL128 and DECIMAL512 on CPU. All return U32 | F32, F64 and BF16 to U32. The explicit async operation takes a strictness flag. Synchronous `extreme_index` is unavailable |
| `softmax` | F32, F64, and BF16 computed in F32. Decimals on CPU | F32, F64 and BF16 including backward from stored probabilities. Non-last axes require a supported dense copy; see [layout and workgroup limits](../backends/wgpu.md#supported-execution) |
| `layer_norm`, `rms_norm` | BF16, F32, F64 | BF16, F32 and F64 including input and parameter gradients. See [row and workgroup limits](../backends/wgpu.md#supported-execution) |
| `rms_norm_unit_offset` | Cast both operands to F32, apply `rms_norm` with `weight + 1`, then cast to the input dtype | Same composition. Contiguous, untracked BF16 operands can [fuse into one pass](../backends/wgpu.md#supported-execution) outside capture |
| `cumsum` | F32 | F32 forward and first-order backward; 512 invocations per workgroup |

### Sorting, indexing and loss

| Operation | Element types | WGPU |
| --- | --- | --- |
| [`operation::sorting::{sort, sort_values, argsort}`](../tensors/sorting.md) | U8, U16, U32, I64, F16, BF16, F32, F64 | U8, U16, U32, I64, F16 and BF16. Sorted values use checked gather except for untracked U32/I64 `sort_values`. BF16 value gradients use the saved permutation. |
| `index_select`, `gather`, `scatter`, `scatter_add`, `index_add` | Values F32, F64, F16, BF16, U8, U16, U32, I64. Indices U8, U16, U24, U32, I64 | Same forward types with matching [indexing shaders](clumsy-kernels.md#indexing-shader-builds). First-order value gradients for F32, F64 and BF16 (F32 or BF16 cotangents), including repeated IDs. F64 arithmetic requires Float64. No index gradients or capture |
| [`operation::loss::cross_entropy`](../training/normalization-and-loss.md#cross-entropy-from-logits) | Logits F32, F64. Labels U8, U16, U24, U32, I64 | Same types on Vulkan SPIR-V, all reductions and first-order logits gradients. Mean also requires `indexing`. No capture |

First-order vector selection backward on CPU/CUDA/HIP uses bounded membership
bitmaps above the loaded full-list shared capacity when at least 32 off-axis
values share each index and source/output extents fit I32. It preserves ordered
accumulation, including BF16's F32 accumulator and final narrowing, and requires
matching indexing images on native devices. See [value gradients](../tensors/indexing.md#value-gradients).

### Matmul

| Path | Element types | Backends |
| --- | --- | --- |
| Dense | F16, BF16, F8E4M3FN, F8E5M2, F32, F64 | CPU, CUDA, HIP |
| Decimal | DECIMAL128, DECIMAL512 | CPU |
| WGPU | F32, BF16, F16, F8E4M3FN, F8E5M2. See [products with decoded weights](#matmul-routes) for the separate activation limits. | WGPU |

### Convolution family

| Operation | Forward | Backward |
| --- | --- | --- |
| `conv`, `conv_transpose`, max pooling | F32, F64, F16, BF16, U8, U16, U32, I64 | F32, F64; F16 with F32 gradients; BF16 with BF16 or F32 gradients |
| Columns, average pooling, nearest resize | The same eight | F32, F64 |
| Bilinear resize | F32, F64, F16, BF16, U8, U32 | F32, F64 |
| Antialiased bicubic resize | F32, F64, U8 | F32, F64 |
| Ordinary `conv1d` on CPU only | DECIMAL128, DECIMAL512 | Matching Decimal |

Unless marked CPU only, the table covers CPU, CUDA, HIP and WGPU on Vulkan SPIR-V. Keep both inputs of
[ordinary and transposed convolution](../tensors/convolution.md) on one owner;
both input and weight are differentiable. [Pooling](../tensors/pooling.md),
[columns](../tensors/image-columns.md) and [resize](../tensors/resizing.md)
also support F32/F64 JVPs. Vulkan needs Float64 and its float controls for
F64 arithmetic and U8/U32 bilinear interpolation, but not for bitwise copies.
For the underlying kernels see the
generated [convolution entries](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/conv/CAPABILITIES.md).

### Data

| Operation | Element types | WGPU |
| --- | --- | --- |
| [`Tensor::parse`](../tensors/datatypes.md#parse-numeric-strings) (CPU only) | U8, I8, U16, I16, U32, I32, U64, I64, F32, F64, DECIMAL128, DECIMAL512 | No |
| Copy | Every storable type except `BigInteger` and `UBigInteger` | Every dense scalar of 8, 16, 24, 32 or 64 bits. [External axes and pointwise packing](../backends/wgpu.md#supported-execution) for wide views |
| Fill | Registered non-complex types. Decimals on CPU only | Every dense scalar of 8, 16, 24, 32 or 64 bits |
| `Rng::uniform`, `Rng::normal` | F32, F64, BF16 | [Random numbers](#random-numbers) |
| Dropout | F32, F64, F16, BF16 | [Forward, replay and first-order gradients](#random-numbers) |

`creation::eye` and `creation::arange` build both Decimal widths on CPU.
`scalar_like` and `full_like` accept integers, F32, F64 or either Decimal
width for F32, F64 and Decimal inputs. See [constant construction](../tensors/composition.md#constants-and-grids).

### Casts

| Pairs | CPU | CUDA and HIP | WGPU |
| --- | --- | --- | --- |
| Any ordered pair among U8, I8, U16, I16, U32, I32, U64, I64, F32, F64, F16, BF16, F8E4M3FN, F8E5M2, F4E2M1FN | Yes | Yes | Yes. F64 arithmetic requires Float64. F16 to F64 also needs independent 16- and 64-bit denormal modes. Strided sources pack on the device |
| F32, F64, F16, BF16 to F8E8M0FNU. F8E8M0FNU to F32, F64 | Yes | Yes | Yes. A pair whose entry computes in F64 needs a device that grants 64-bit floats |
| `FloatExpansion` to and from F32 and F64, and between expansions | Yes | Yes | No |
| F32 and F64 to and from DECIMAL128 and DECIMAL512 | Yes | No | No |
| DECIMAL128 to and from DECIMAL512 | Yes | No | No |
| C64 and C128 to and from CDECIMAL128 and CDECIMAL512; CDECIMAL128 to and from CDECIMAL512 | Yes | No | No |
| U8, I8, U16, I16, U32, I32, U64, I64 to and from DECIMAL128 and DECIMAL512 | Yes | No | No |
| U24, `BigInteger`, `UBigInteger`, other decimal widths | No | No | No |

## Differentiation

There is no registry of derivative rules. Each operation decides when its
forward is recorded, from the element type and the cotangent type, which
transforms it can serve. The tables below are those decisions.
`autograd::recording()` reports the current future's recording policy, including
`no_grad` scopes. It does not say whether an individual tensor is tracked.

| Column | Transforms |
| --- | --- |
| First order | `backward` with `BackwardMode::Detached`, `GradStore::accumulate`, `grad`, `vjp` |
| Graph and JVP | The graph-building reverse transforms (`backward` with `BackwardMode::Recorded`, `grad_graph`, `vjp_graph`, `hvp`), and forward mode (`jvp`, `jvp_graph`, `jet`). Every rule here has both or neither |
| Taylor | Automatic `taylor` and `taylor_graph` |
| vmap | A `BatchedTensor` method exists |
| Capture | Whether the forward can be recorded inside `with_capture`. Every derivative transform refuses to run under capture, whatever the operation |

| Class | Values | Cotangent | Reach |
| --- | --- | --- | --- |
| R | F32, F64 | The value type | Every transform the rule has |
| D | DECIMAL128, DECIMAL512 | The value type | Every transform the rule has, on the CPU |
| BF16 | BF16 | BF16 or F32 | First order |
| Narrow | F16, BF16, F8E4M3FN, F8E5M2 | F32 | First order. On CUDA and HIP raw FP8 unary support is limited to `sqr`, `cube`, `powf` and `powi` |

Graph, JVP and Taylor exist only for R and D with a cotangent of the value's
own type. Differentiable narrow, mixed or encoded paths are first order. The functional
transforms (`grad`, `vjp`, `hvp`, `jvp`, `taylor`, `jet`, the Jacobians) take
dense R and D inputs only, so a BF16 or narrow leaf supports only detached
backward and accumulation.

### Leaves

| Leaf type | Default cotangent | Accepted override |
| --- | --- | --- |
| F32, F64 | The same type | F32, F64, BF16 |
| DECIMAL128, DECIMAL512 | The same type | None |
| F16, BF16, F8E4M3FN, F8E5M2 | F32 | F32, F64, BF16 |
| Encoded or quantized storage | BF16 | BF16, F32 |
| Integers, F8E8M0FNU, F4E2M1FN | Not a gradient leaf | |

### Elementwise

| Operation | First order | Graph and JVP | Taylor | vmap | Capture |
| --- | --- | --- | --- | --- | --- |
| `add`, `sub`, `mul`, `div` and their `_same_shape` forms, `maximum`, `minimum` | R, D, BF16. BF16 `add` with an F32 operand | R, D | R, D | Yes. The `_same_shape` forms through `map_binary` | Records |
| `map_binary` | As the operation it carries, if that is one of the six above | The same | The same | Yes | Records |
| Comparisons | Constant: the U8 result is never recorded | | | Yes | Records |
| `identity`, `neg`, `abs`, `sqr`, `cube`, `exp`, `log` | R, D, Narrow, BF16 | R, D | R, D | Yes | Records |
| `add_scalar`, `sub_scalar`, `mul_scalar`, `div_scalar` | R, D, Narrow, BF16 | R, D | R, D | Through `apply` | Requires `LiteralValue`; rejects D |
| `sqrt`, `rsqrt`, `recip` | R, D, Narrow, BF16 | R, D | D. R with the full-accuracy policy | Yes | Records |
| `tanh` | R, D, Narrow, BF16 | R, D | D. R with the accurate variant | Yes | Records |
| `apply(TanhSlope)` | D | D | D | `tanh_slope` | Records |
| `sin`, `cos` | R, D | R, D | R, D | Yes | Records |
| `log1p` | F32, D | F32, D | F32, D | Yes | Records |
| `exp2`, `cbrt`, `expm1`, `log2`, `log10` | D | D | D | Yes | Records |
| `relu`, `sign`, `ceil`, `floor`, `round`, `round_with`, `powi` | R, D, Narrow, BF16 | R, D | No | Through `apply` | Records |
| `powf` with a fixed exponent | R, D, Narrow, BF16 | R, D | No | Through `apply` | Records except for D |
| `apply(Asin)`, `map_binary` with `Powf` | No | No | No | Through `apply` or `map_binary` | Records |
| `gelu`, `gelu_erf`, `sigmoid`, `silu` | R, D, Narrow, BF16 | R, D | No | Through `apply` | Records |
| `affine`, `elu` | R, D, F16, BF16 | R, D | No | Through `apply` | Records except for D |
| `erf`, `normcdf` | R, D, F16, BF16 | R, D | No | Through `apply` | Records |
| `gamma`, `log_gamma`, `log_gamma_coefficient`, `digamma`, `polygamma` | D. R on the CPU only | The same | The same | Yes | Records |
| `zeta`, `deflated_zeta`, `zeta_coefficient` | D | D | D | Yes | Records |
| `operation::special::log_gamma_coefficients` | D. R on the CPU only | The same | The same | No | Rejects |
| `operation::special::zeta_coefficients` | D | D | D | No | Rejects |
| `apply` with an operation that has no rule | No | | | Yes | Needs an `OperationConfig` |
| `where_cond` | R, D, BF16. The mask is a constant | R, D | R, D | Yes | Rejects |
| `clamp` with tensor bounds | R, D, BF16 | No | No | No | Rejects |
| `apply(Clamp::new(min, max)?)` | R, D, F16, BF16 | R, D | No | Through `apply` | Records except for D |
| `Fma` | R, D. F8E4M3FN and F8E5M2 with F32 cotangents on CPU and WGPU | R, D | R, D | No | Records |

The piecewise operations use a zero gradient where they are flat, not a
straight-through estimate. `maximum`, `minimum` and the `min` and `max`
reductions split a tie equally; `max_with_index` gives it to the lowest index.
The float special functions stop at order 16
and `polygamma` at orders 0 to 15; the decimal ones go to 128, and decimal
`polygamma` to order 127. `exp2`, `cbrt`,
`expm1` and `log2` exist for decimals only. `log10` also runs on F32, without
a gradient.

### Shape, movement and casts

| Operation | First order | Graph and JVP | Taylor | vmap | Capture |
| --- | --- | --- | --- | --- | --- |
| `reshape`, `broadcast_as`, `permute`, `movedim`, `transpose`, `squeeze`, `unsqueeze`, `flatten` and the other views | Yes | Yes | Yes | `reshape`, `broadcast_as`, `permute` | Records. A strided view of a non-contiguous tensor rejects |
| `contiguous`, `copy` | Yes | Yes | Yes | `contiguous` | Records |
| `to_device` | Yes | Yes | Yes | No | Rejects across devices |
| `to_dtype` | To R and D. To BF16 from F32 | R and D sources, not to BF16 | The same | Yes | Records. Decimal and expansion casts reject |
| `narrow`, `shape::cat`, `shape::stack`, `shape::split`, `shape::chunk` | R, D, BF16 | R, D | R, D | `narrow`, `cat` | Rejects |
| `shape::gather_rows` | R | R | R | No | Rejects |
| `detach`, `no_grad` | Constant by design | | | `detach` | |
| `creation::scalar_like`, `creation::ones_like`, `creation::full_like` | Constant by design | | | `ones_like` | Rejects |
| `view`, `reinterpret`, `with_dequant_dtype`, `set_rows` | No. A tracked input is refused | | | | |
| `view_as_complex`, `view_as_real`, `real`, `imag` | No. A tracked input is refused | No | No | No | Rejects |

### Reductions, normalization and loss

| Operation | First order | Graph and JVP | Taylor | vmap | Capture |
| --- | --- | --- | --- | --- | --- |
| `sum` and `mean`, every form | R, D | R, D | R, D | `BatchedTensor` full and target-shape forms | Records except for complex `sum` |
| `sum_squares_f64` | As `to_dtype(F64).sqr().sum(.., false)` | As the composition | As the composition | As the composition | Records the composition unless the cast rejects capture |
| `sum_squares_to_shape` | R, D. One rule keeps the input and no squared copy | R, D | No | No | Records square and sum, which replay with their own rules |
| `weighted_sum_to_shape`, `weighted_mean_to_shape` | As `mul`, `sum_to_shape` and `div`, for the input and the weights | As the composition | As the composition | No | As the composition |
| `max_with_index` | As `gather` at the selected index. The index is constant | As `gather` | No | No | Rejects, as `gather` does |
| `min` and `max`, every form | R, D | R, D | No | No | Records |
| `argmin`, `argmax`, `extreme_index`, `extreme_index_on_owner` | Constant: the index is untracked | | | | Records axis and strictness |
| `argsort` | Constant: the index is untracked | | | | Rejects |
| `softmax` | R, D, BF16 | R, D | R, D | No | Records |
| `cumsum` | F32 | No | No | No | Rejects |
| `layer_norm`, `rms_norm` | R, BF16 | R | No | No | Records |
| `rms_norm_unit_offset` | As the casts, scalar add and F32 `rms_norm` | As the composition | No | No | Records the composition |
| Cross-entropy, all reductions | R | R | No | No | Rejects |
| `Rng::dropout` | R. F16 and BF16 with F32 cotangents | R | No | No | Rejects |

`sum_squares_f64` adds no differentiation or capture rule. Tracked inputs,
including inside `no_grad`, and forward/native graph capture use the existing
cast, square and full-sum composition. Its BF16 reverse-mode support and
graph/JVP restrictions remain those of that composition.

### Indexing and sorting

| Operation | First order | Graph and JVP | Taylor | vmap | Capture |
| --- | --- | --- | --- | --- | --- |
| `index_select`, `gather`, `scatter`, `scatter_add`, `index_add` | R, BF16 | R | No | No | Rejects |
| `sort` and `sort_values` | R, BF16, for the values | R | No | No | Rejects |

### Matrix products

| Operation | First order | Graph and JVP | Taylor | vmap | Capture |
| --- | --- | --- | --- | --- | --- |
| `matmul` on F32, F64 and decimals | Yes | Yes | Yes | Yes | Records |
| `matmul` on narrow types, and the narrow and device TF32 modes of `operation::linalg::gemm` | BF16, F32 or F64 cotangents | No | No | Yes | Narrow modes reject. TF32 rejects on dynamic devices, including WGPU. On CPU, CUDA and HIP it records plain F32 |
| `matmul` with an encoded right operand | Straight-through, BF16 or F32 cotangents. The packed weight gets no gradient | No | No | No | Records |
| dense BF16 `matmul` with bias, `operation::linalg::scaled_mm` | Yes | No | No | No | Rejects |
| `operation::linalg::solve_lower_unit` | F32 | No | No | No | Rejects |
| `ProjectionInput::rms_norm` (`ggml`) | Ordinary RMS and cast rules when tracked | As for RMS and casts | As for RMS and casts | No | Uses the ordinary operations |

`ProjectionInput::rms_norm` can pack an untracked dense BF16 `[1,K]` row and
F32 `[K]` scale, both contiguous on one CPU, CUDA or HIP device. `K` must
be at least 128 and divisible by four. Use `ProjectionInput::project` in
the same forward: eligible GGML vector products share the Q8_1 pack of that
exact BF16 row. Other products use the ordinary matmul route. If packing is unavailable,
the group uses ordinary F32 normalization and a cast back to the input dtype.

First-order dense and biased adjoints use full F32 or F64 products at the saved
storage values. During required widening, eligible CUDA/HIP F32 adjoints with a
contiguous working cotangent and enough useful output work transpose the saved
operand before conversion. This gives existing tiled GEMM entries a contiguous operand
without adding a conversion or full-tensor allocation. Genuine BF16/F16 batches
also use this preparation for portable CUDA/HIP products, including full-row dX,
when their output work before broadcast reduction meets the native boundary.
On HIP, dX preparation that turns a contiguous saved operand into a strided
cast also requires at least 64 contraction elements to amortize its layout upload.
This batch route excludes CUDA with `cublaslt` and HIP with `hipblaslt`; the
singleton-prefix route retains its existing vendor behavior. Smaller products,
identity casts, F64 work and dynamic providers retain the established conversion
order. The [preparation owner](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/nn/backward.rs)
defines the native work boundary.

Eligible first-order portable F32 activation adjoints with a shared contiguous
weight fold their contiguous batch rows into one product, including prepared
BF16/F16 and biased products. Folding requires fewer padded output tiles. The
matrix owner bounds this to complete K32 panels and a partial M64 tile so
nonbatched selection retains the same contraction sequence. Recorded backward
keeps the batch axes, and weight adjoints retain
their existing per-batch products and broadcast reduction.

Ordinary F32 right-operand adjoints can separately allocate a contiguous copy of
the saved left operand's transpose, including eligible genuine batches. This
preparation applies on CUDA without `cublaslt` and HIP without `hipblaslt`, when
the saved operand and working cotangent have row-major matrix axes and enough
useful output work for the queried device. The activation-sized temporary opens
the row-major GEMM path; its recorded Tensor copy preserves graph-gradient
dependencies. Batch reductions and retained-gradient publication remain with
their existing owners. The same preparation owner defines the layout and work
boundary.

Eligible rank-two FP8 weight adjoints decode the actual saved rounded activation
directly into its transposed F32 layout. This portable CUDA/HIP path requires a
contiguous F32 cotangent, complete 32-value contraction panels and enough output
work to amortize preparation. Its local uncached heuristic uses unsplit F32
products, preserving the scalar contraction order without dense projection
autocast. Scale coordinates remain tied to encoded physical storage. Partial
contraction panels, batched products and smaller work retain the established
encoded-entry or decoded fallback and final cotangent conversion.

F32 contractions with dense row-major A and dense row-major or transposed B
can use [batched GEMM](../kernels/alu-gemm.md#launch-packet),
including eligible activation adjoints. Their existing batch metadata supplies
distinct or broadcast operand origins and preserves the logical batch shape.

### Split-half rotary

Use `clumsy_tensor::operation::rotary_split_half` or the same export from
`clumsy_nn`. Pass `cached_decode = false` for prompt rows, even for one token.

| Operation | First order | Graph and JVP | Taylor | vmap | Capture |
| --- | --- | --- | --- | --- | --- |
| `rotary_split_half` | Ordinary operations, including tracked factors. BF16 decode kernel: F32 input cotangents, frozen factors | Ordinary operations only | No | No | Rejects |

[`rotary_split_half`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/nn/rotary.rs)
rotates a prefix and preserves the suffix. For cached decode, CUDA, HIP and
WGPU can rotate contiguous BF16 `[1,H,256]` rows with `[1,1,32]` factors.
A missing NN entry or a declined WGPU offer uses ordinary operations. A
missing native NN module, corrupt image or launch failure is an error.
For model-specific recurrence and cache behavior see
[Qwen3.5 decode](../models/transformers.md#qwen35-native-decode-paths).

### Spatial

Use `clumsy_tensor::operation::spatial` for convolutions, windows, resizing and
patches. Fourier transforms live in `clumsy_tensor::spectral`.

| Operation | First order | Graph and JVP | Taylor | vmap | Capture |
| --- | --- | --- | --- | --- | --- |
| `conv1d` | R, D on CPU, F16 with F32 cotangents, BF16 | R, D on CPU | No | No | Rejects |
| `conv2d`, `conv_transpose1d`, `conv_transpose2d`, `max_pool2d` | R, F16 with F32 cotangents, BF16 | R | No | No | Rejects |
| `avg_pool2d` | R | R | No | No | Rejects |
| `upsample_nearest2d`, `upsample_bilinear2d`, `resize_bicubic2d_aa` | R | R | No | No | Rejects |
| `unfold1d`, `unfold2d` (im2col), `fold1d`, `fold2d` (col2im) | R | R | No | No | Rejects |
| `rfft`, `stft`, `magnitude`, `power` | No. Forward only, F32 | | | No | Rejects |

### Quantization and attention

| Operation | First order | Graph and JVP | Taylor |
| --- | --- | --- | --- |
| `quantize_weight_training`, the scaled FP8 `quantize_with`, the FP8 block, group and row quantizers | Straight-through | No | No |
| `quantize` to any other format | No. Detach first | | |
| `dequantize`, `with_fp8_scale`, `with_fp8_block_scales` | No. A tracked input is refused | | |
| `sdpa` and its masked and non-causal forms | BF16 queries | No | No |
| `PagedKvCache` attention | BF16 projections and cache | No | No |
| `sdpa_fp8` and the FP8 cache | Yes | No | No |
| Q8 and TurboQuant caches | No. A tracked input is refused | | |

### Your own operations

| Entry | First order | Graph and JVP | Taylor | Capture |
| --- | --- | --- | --- | --- |
| `operation::invoke` with a `TensorOperation` | If it implements `Vjp` | Graph if `Vjp::supports_graph`. JVP if it implements `Jvp` | If it implements `Taylor` and has one output | Needs an `OperationConfig` |
| `checkpoint::region`, `inferred_region` | Yes | R, D | R, D | Rejects |
| A raw kernel launch | No. A tracked input is refused: wrap the launch in an operation with a `Vjp`, or use `no_grad` | | | |

In-place writes through `TensorMut` and optimizer steps record nothing. There
is no version counter: reusing a retained gradient as a forward operand is
caught by the aliased-mutation guard.

### Backends

| Path | CPU | CUDA and HIP | WGPU |
| --- | --- | --- | --- |
| R unary | Yes | Yes, through native backward entries | First order for 34 F32 and 33 F64 rules, subject to [shader requirements](clumsy-kernels.md#additional-pointwise-shader-builds) |
| BF16 unary | Yes | Yes, where a BF16 backward entry exists | 30 operations with BF16 or F32 gradients |
| F16 and raw FP8 unary | Yes, with F32 cotangents | F32 cotangents for all 30 F16 and four raw FP8 operations per format | Same as CUDA and HIP |
| Arithmetic, `maximum`, `minimum`, `where_cond`, tensor-bound `clamp` | R, D, BF16 | R, BF16 | First order for F32, F64 and BF16, including BF16 + F32. Broadcast adjoints use F32 or F64 reductions |
| `Fma` | R, D, raw FP8 | R | First order for F32, F64 and raw FP8. FP8 gradients use F32 |
| Decimals | Yes | No | No |
| Tracked `matmul` | Yes | Yes | [Dense products with F32 or BF16 gradients](#matmul-routes) |
| Ordinary and transposed 1D and 2D convolution | R, F16 and BF16; D for ordinary 1D | R, F16 and BF16 | [First order for the same non-Decimal types](#convolution-family) |
| Average and max pooling | R, plus F16 and BF16 for max pooling | The same | [First order for the same types, JVPs for R](../tensors/pooling.md#gradients) |
| Resize, columns | R | The same | [First order and JVPs for R](#convolution-family) |

Narrow unary entries write F32 gradients directly on CPU, CUDA, HIP and WGPU.
BF16 values also support direct BF16 gradients; see
[gradient storage](../tensors/autograd.md#graph-and-backward-apis).
Equal-shape multiplication also writes first-order F32/F64 and BF16/F32
cotangents directly into gradient destinations on CPU, CUDA, HIP and WGPU. Each requested
parent receives a separately rounded contribution, including repeated inputs;
broadcast reductions and graph-producing derivatives keep their composed rules.
Equal-shape division also writes its right-hand contribution directly on those
backends when Full division is ordered. BF16 saved values use F32 quotient work,
then convert to the declared destination before addition. The left-hand rule,
relaxed Full, broadcasts and graph-producing division retain their compositions.

For equal-shaped first-order `maximum`, `minimum` and `where_cond` with F32/F64
gradient destinations, the final existing selection can overwrite the destination
directly. BF16 primals retain their F32 preparation; BF16 destinations retain the
selection and conversion boundary. Add still selects a contribution before
destination addition. Ties, unordered extrema, integer mask truth, requested
parent order and graph-producing expressions keep their existing rules.

Equal-shaped tensor-bound `clamp` fuses its predicates, selection and gradient
publication on CPU, CUDA, HIP and WGPU for F32/F64 and BF16 with BF16/F32 cotangents.
Each requested contribution converts before Add, and rejected branches publish
positive zero. Broadcast reductions and decimals use the composed rule. Tensor-bound
clamp's retained-derivative, JVP, Taylor and capture restrictions are unchanged;
see the [kernel contract](clumsy-kernels.md#clamp-gradient-destinations).

On WGPU, F32 `neg`, `div_scalar` and `rsqrt` retain their composed derivatives.
Other tracked unary operations require a matching backward entry for the value and
gradient types. Tensor packs strided saved inputs and upstream gradients on the
device for that flat, first-order pass. `Log10` and `DerivativeSign` are forward
only there. F32/F64 sums, means, extrema and cross-entropy record there, as do
F32 `cumsum`, `where_cond`, F32 `Fma` and F32/F64/BF16 softmax, LayerNorm and RMSNorm.
These BF16 row operations accept BF16 or F32 first-order cotangents and
return each gradient in the dtype its leaf requested. F32 `narrow` restores its
gradient by padding the sliced axis with zeros.
`backward` runs each gradient operation on the device, within the limits the
[WGPU page](../backends/wgpu.md) gives for that operation. No tracked input
takes the CPU last resort. The derivative code makes no difference between CUDA and HIP. Whether
a rule builds a graph, has a JVP or has a Taylor rule does not depend on the
device either: those modes are composed from ordinary Tensor operations and run
wherever the operations do.

## Feature areas

### Mixed precision

| Item | State |
| --- | --- |
| `amp::autocast_bf16` | A task-local scope. Inside it `matmul` with or without bias and `clumsy-nn`'s `Linear` cast F32 and BF16 operands to BF16 |
| Other element types | Keep their own path: F16, F64, FP8, decimals and quantized operands are not cast |
| `operation::linalg::gemm` | Not affected. An explicit GEMM policy keeps its precision |
| Backends | Any. The scope adds a cast in front of the normal route |
| Gradients | The casts are recorded operations and the leaf's cotangent type does not change. Run `backward` outside the scope |
| Loss scaling | None. There is no gradient scaler |

### Optimizers

| Update | Working type | Parameter storage | State | CPU | CUDA and HIP | WGPU |
| --- | --- | --- | --- | --- | --- | --- |
| `AdamWUpdate` | F32 | F32 | Dense F32 moments | Yes | Yes | Vulkan steps on [classifier parameters](../backends/wgpu.md#first-order-training) and [F32 masters for BF16 SmolLM3](../backends/wgpu.md#one-bf16-smollm3-step) |
| `TypedAdamWUpdate`, `AdamWOptimizer` | F32, F64, DECIMAL128, DECIMAL512 | Any type whose working type is accepted | Dense moments in the working type | Yes | Yes, without decimals | F32 on F32: Yes. Other pairs follow the elementwise rows |
| `SgdUpdate` | The same | The same | Dense velocity | Yes | Yes, without decimals | Follows the elementwise rows |
| `Bnb8AdamWUpdate` | F32 | F32, BF16 | U8 codes with one F32 scale per 256 values | Yes | Yes | Vulkan SPIR-V, nine storage bindings |
| Newton-CG and Gauss-Newton steps | F32, F64, DECIMAL128, DECIMAL512 | Blocks in the working type | None | Yes | No | No |

F16, BF16, F8E4M3FN and F8E5M2 parameters default to an F32 working type.
Integers, F8E8M0FNU and F4E2M1FN have none. A decimal parameter needs its own
decimal as the working type. Dense AdamW fuses F32 on F32: every other dense
pair is composed from Tensor operations and rounds per operation. SGD has
momentum and coupled weight decay, without dampening or Nesterov. The
optimizers with schedules and parameter groups live in `clumsy-nn`. The kernel
entries are in the generated
[optimizer entries](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/optim/CAPABILITIES.md).

The Newton–CG and Gauss–Newton solvers take Tensor blocks and return detached
values. [`clumsy_nn::NewtonCg`](../training/optimizers.md#named-module-steps)
uses the same CPU solvers with whole, named module parameters and writes back
only accepted steps. A [`SequentialConfig`](../models/modules.md#sequential-models)
can bind the same chain to a training store or the solver's trial tensors.
[`LinearConfig::builder`](../models/initialization.md#per-layer-linear-initialization)
selects per-layer weight and bias initializers and supports `[in, out]`
weights for dense resident projections.

The fused [AdamW steps on Vulkan](../backends/wgpu.md#first-order-training)
accept disjoint contiguous buffers on one owner. Only the gradient may start
at a nonzero offset. BNB8 accepts F32 or BF16 gradients and an optional F32
master. Both updates mutate state in place without recording gradients.

### Loss

`operation::loss::cross_entropy` is the only classification loss. Choose a
class axis and `Reduction::{None, Mean, Sum}`. The label type's maximum value means
"ignore". There are no class weights, label smoothing or probability targets.
For residual fitting, `optim::newton_cg::least_squares_loss` computes
`0.5 * sum(r^2)` over F32, F64, DECIMAL128 or DECIMAL512 residual blocks; see
[optimizers](../training/optimizers.md#residual-based-gaussnewton).

### Matmul routes

| Call | Element types | CPU | CUDA | HIP | WGPU |
| --- | --- | --- | --- | --- | --- |
| `matmul` | F32, F64. F16, BF16, F8E4M3FN and F8E5M2 through the default GEMM policy | Yes | Yes | Yes | F32, BF16, F16, F8E4M3FN, F8E5M2 |
| `matmul` | DECIMAL128, DECIMAL512 | Yes | No | No | No |
| `operation::linalg::gemm` | F32 as F32 or TF32. F64. F16 accumulating in F32 or F16. BF16 accumulating in F32. FP8 accumulating in F32 or F16 | Yes | Yes. TF32 matrix instructions need `sm_80` or newer | Yes | Same inputs as `matmul` with F32 accumulation only; TF32 permission keeps full F32 |
| dense BF16 `matmul` with bias | BF16 | Yes | Yes | Yes | No |
| `operation::linalg::scaled_mm` | F32, F16 or BF16 activations on scaled FP8 weights | Yes | Yes | Yes | No |
| `matmul` with an encoded right operand | F32, F16 or BF16 activations | Yes | Yes | Yes | Packed GGML via SPIR-V or WGSL under `Fast`; GGML, scaled or block-scaled FP8 decoded to F32, BF16 or F16 |
| `operation::linalg::solve_lower_unit` | F32 | Yes | Yes | Yes | F32 forward and first-order gradients; 256 invocations and 16 KiB per workgroup |

`x.matmul(&weight, Some(&bias))` takes a dense `[N]` bias. For the dense
BF16 path the epilogue adds bias before output conversion. Otherwise the
[ordinary product and addition](../tensors/operations.md#matrix-multiplication)
contracts both apply. Encoding, decoding and packed byte I/O live in
`clumsy_tensor::quantized`.

On CUDA and HIP, dense BF16 `matmul` and `gemm` can use
[`Fast` split K](../kernels/alu-gemm.md#split-k-for-bf16) when not using a
vendor library. The device retains F32 workspace on its stream. Regrouping
can change the result, with or without bias. Warm the product before native
graph capture to reuse that workspace on replay.

[`Linear::with_activation`](../models/modules.md#sequential-models) uses
`operation::Projection`, which applies the activation after the matrix
product and any bias, with the usual support limits of each operation.

WGPU reads batch sizes and strides from a separate buffer, so alternating
broadcasts do not need to fit an inline axis list. Under `Fast`, BF16
products with an even output width and word-aligned output can use
[Vulkan cooperative matrices](../backends/spirv.md#bf16-cooperative-matrices)
instead of the portable product. For one unbatched row against dense transposed
weights, that route prefers [paired GEMV](clumsy-kernels.md#additional-nn-matrix-shader-builds)
when the packet and device admit it. Either optimization can change summation order.
WGPU records dense products when the required casts, transposed
products and batch reductions fit the device. Gradients default to F32.
An explicit BF16 gradient rounds **after** the F32 product and batch reduction.
Only a BF16 product whose tracked inputs all request BF16 takes a BF16 seed.
Ordinary F32 `matmul` with F32 gradients supports retained derivatives;
F16, BF16 or FP8 operands, BF16 gradients and TF32 permission are first-order only.

Encoded products are forward only on WGPU. With `ggml` and `Fast`, SPIR-V
and WGSL can multiply all thirteen GGML formats without a dense weight copy.
Use F32 reconstruction, F32 or BF16 activations on the same device, unit K
strides and whole, block-aligned weight rows. Outside capture, Tensor packs
the activation for [MMVQ or MMQ](clumsy-kernels.md#ggml-shader-entries).
This changes the arithmetic: expect differences from a decoded product.
Both shaders must be present and fit the device, including workgroup storage.

Otherwise allow for the decoded weight and any casts. Mixed activation and
reconstruction types widen to F32 and the result converts back to the activation
type. The [layout limits](../backends/wgpu.md#supported-execution) apply to
the dense product after decoding.

| Cargo feature | Tried for | Otherwise |
| --- | --- | --- |
| `cublaslt` | `matmul` on F32 and F64, the narrow `operation::linalg::gemm` modes, dense BF16 `matmul` with a packed bias, scaled FP8 | Clumsy's own kernels, also for a layout the library cannot express |
| `hipblaslt` | The same without the bias epilogue | The same |

On CPU, CUDA, HIP and Vulkan SPIR-V, `operation::linalg::solve_lower_unit` has first-order F32 gradients for both inputs. Its adjoint
reuses the unit-lower solve after reversing the row order. The reverse indices
are generated locally with a checked integer extent, so these four internal
selections omit device-to-host bounds readbacks. Input packing, the solve
recurrence and the zero gradient for diagonal/upper matrix entries are preserved.
On Vulkan, tracking either input needs I64 index selection. Only a matrix gradient
also needs an F32 matrix product, negation and U8 mask selection.

### Fractional calculus

[`operation::fractional`](../tensors/caputo.md) supports dense F32 and F64
histories, plus DECIMAL128 and DECIMAL512 on CPU, including strided views.
`caputo_l1` uses adjacent differences; `riemann_liouville` uses left endpoints
and may pack strided histories. Both accept the corresponding complex histories
without gradients. They use [`conv1d`](#spatial) with one weight vector shared
across the batch and components, or an empty sum for one sample. Real gradients
are with respect to samples, not order or spacing. The backend must support
the component operations and, for backward, their adjoints. No capture or
Taylor rule for the quadrature itself.

`caputo_from_taylor` consumes existing real [Taylor rows](../tensors/taylor.md)
before quadrature. Exact integer orders need only the corresponding ordinary
derivative. Parameter gradients require retained rows and differentiable operations.

### Spectral

| Operation | Element type | Limits |
| --- | --- | --- |
| `RfftPlan::new` | F32 | `n_fft` from 2 to 1024 with no prime factor but 2 and 5 |
| `rfft` | F32 | Rank 1 or 2. Unnormalized |
| `stft` | F32 | Reflect or constant padding when centred |
| `spectral::magnitude`, `spectral::power` | F32 | |
| `spectral::hann_window` | F32 | Length up to 1024 |

CPU, CUDA, HIP and Vulkan SPIR-V. On Vulkan, [RFFT and STFT](../tensors/spectral.md)
need 128 invocations and 16 KiB per workgroup. Magnitude and power need shader
Float64 with its float controls. Forward only: there is no gradient or inverse
transform. `view_as_complex()` exposes the F32 output pairs as C64 bins.

### Random numbers

| Operation | Element types | CPU, CUDA, HIP | WGPU |
| --- | --- | --- | --- |
| `Rng::uniform`, `Rng::normal` | F32, F64, BF16 | Yes | F32, BF16; optional F64 |
| `Rng::dropout`, `DropoutReplay::apply` | F32, F64, F16, BF16 | Yes | F32, F16, BF16; optional F64. First-order backward replays in F32 or F64 |

On CPU, CUDA and HIP, dropout and replay read strided inputs and cotangents
directly, packing only views outside the [kernel's indexing bounds](clumsy-kernels.md#dropout-gradient-destinations).
Detached backward writes directly into gradient storage. F16 and BF16 inputs
use F32 gradients. Recorded backward retains the seed's history.

On WGPU, F64 needs the [Data shaders](clumsy-kernels.md#data-shader-entries)
with native Float64 and their required float controls. A zero-standard-deviation
normal uses ordinary [fill](#data), not a random shader. Dropout at `p = 0` is
the identity. Tracked F16/BF16 inputs otherwise require the F32 replay entry.
For `0 < p < 1` a noncontiguous input or cotangent also needs a [copy](#data)
into logical order. A declined random or dropout kernel has no CPU fallback.

`Rng` is not `Send`, and the default generator is per thread. There is no
Bernoulli, integer, multinomial or permutation sampler.

### Quantized storage

| Formats | Encode | Decode |
| --- | --- | --- |
| GGML Q8_0, IQ4_XS, Q4_K, Q5_K, Q6_K | Yes | Yes |
| GGML IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K | No | Yes |
| ScaledF8E4M3FN, ScaledF8E5M2 | `quantize_with` and an `Fp8Scale` | Yes |
| BlockScaledF8E4M3FN | `quantize_fp8_blockwise`, `quantize_fp8_groupwise` or `quantize_fp8_rowwise` | Yes |

Sources and decode targets are F32, F16 and BF16. The GGML formats need the
`ggml` feature. TurboQuant is not a Tensor format: it exists as a paged cache
codec only.

| Operation | CPU, CUDA, HIP | WGPU |
| --- | --- | --- |
| `quantize`, `quantize_direct` | Yes | GGML Q8_0, detached inputs only |
| `quantize_weight_training` | Yes | GGML Q8_0, BF16 or F32 master weights |
| `quantize_with` | Yes | Q8_0 with `Direct`; tensor-scaled E4M3FN and E5M2 with `Fp8Scale::Value` or `Fp8Scale::AbsMax` |
| `quantize_fp8_blockwise`, `quantize_fp8_groupwise`, `quantize_fp8_rowwise` | Yes | E4M3FN: 128 by 128 cells, groups of 128 columns or full rows |
| `with_fp8_scale`, `with_fp8_block_scales` | Yes | Import existing codes without requantizing |
| `dequantize` | Yes | Scaled and block-scaled FP8 or GGML to F32, F16 or BF16 |
| `matmul` on an encoded weight | Yes | [Packed GGML or dense reconstruction of GGML and scaled or block-scaled FP8](#matmul-routes) |

WGPU encoding needs the corresponding [Data shaders](clumsy-kernels.md#data-shader-entries).
For Q8_0 also load the [GGML shaders](clumsy-kernels.md#ggml-shader-entries).
Encode complete blocks of 32 values. To pass a weight gradient straight through
to the dense master, use `quantize_weight_training`, not `quantize`. This does
not enable tracked [encoded products](#matmul-routes) on WGPU.
For nonempty inputs, `AbsMax` also needs the F32 maximum reduction from
`reduce` and 512 invocations per workgroup. The built-in encoders keep the
payload on the device and read back a status word. Importing a block-scale grid
reads that grid for validation, not the codes. FP8 encoding supports a first-order
straight-through gradient. Encoding does not support capture. Import requires detached inputs.
To decode a tracked weight, detach it first or run `dequantize` under `no_grad`.

### Inspecting formats and checkpoint compatibility

The format list comes from
[`QuantizedFormat::ALL`](clumsy-compute.md#quantization-catalog), also re-exported
by Tensor. `QuantizedType::has_descriptor_decoder(descriptor, dtype)` reports
whether the consuming Tensor build includes the codec for the requested decode
precision. It accepts a grid policy without requiring matrix dimensions.
`has_decoder(format, dtype)` delegates to the same check for concrete formats.
Neither query validates a tensor shape or promises a particular device's
packed matmul path.

With `clumsy-nn/ggml`, `GgufArchive::quantization_type(format)` returns the GGML
tensor type accepted by the GGUF reader, or `None` when there is no mapping.
The reader supports little-endian GGUF v3 and keeps accepted encoded tensors in
their original physical representation. It also knows the byte extents of some
wire types without a decoder; those types still fail import. The mapping is
owned by the [GGUF reader](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/model/archive/gguf.rs).

The inference dashboard publishes these owner facts through `/api/discovery`.
Its quantization catalog keeps codec encoding capability, compiled decoder
availability and GGUF import availability separate. A recognized filename label,
a downloaded file or a listed codec does not establish that a whole model can
load: every stored tensor type, model architecture and required asset must also
be accepted. See [model loading](../models/loading.md) and
[quantized checkpoints](../models/quantized-models.md).

### Paged attention

| Entry | Element types | CPU, CUDA, HIP | WGPU | Training |
| --- | --- | --- | --- | --- |
| `Bf16PagedKv` | BF16 or F32 projections and queries | Yes | BF16 or F32 append to BF16 storage; streaming with optional window | First order for BF16 projections, including Vulkan SPIR-V |
| `F32PagedKv` | F32 | Yes | F32 append and QK → softmax → AV forward, no sliding window | No |
| `Fp8PagedKv`, `sdpa_fp8` | BF16 or F32 projections, scaled FP8 storage | Yes; CUDA needs [SM89 or later](../tensors/paged-attention.md#scaled-fp8-attention) | No | First order, straight-through |
| `TurboQuantPagedKv` | BF16 projections, 1 to 8 bits each for keys and values | Yes | No | No |
| `Q8PagedKv`, with `ggml` | BF16 projections | Yes | Q8_0 append and streaming inference with optional window, SPIR-V or WGSL | No |
| `sdpa`, `sdpa_masked_window`, `sdpa_noncausal` | BF16 keys and values, BF16 or F32 queries | Yes | Vulkan SPIR-V | First order with BF16 Q/K/V |
| `sdpa_padded_prefix` | Real rows only; ordinary noncausal inference, BF16 masked rounding when recording gradients for any Q, K or V | Yes | Vulkan SPIR-V | First order with BF16 Q/K/V |
| `sdpa_masked_noncausal` | BF16 queries, keys and values | Yes | Vulkan SPIR-V | First order |

The head dimension is at most 512 for every entry except `F32PagedKv`, which
has no such cap. On WGPU, BF16 attention streams keys through a fixed workgroup
buffer instead of allocating a score matrix. The [NN shaders](clumsy-kernels.md#attention-and-recurrent-shader-builds)
accept independently strided K and V. KV append, both BF16 streaming
forward entries and Q8_0 streaming have WGSL translations. Q8_0 uses
[34 bytes per 32 channels](../tensors/turboquant.md) per head and operand,
padding the last block without allocating a dense history. F32 paged attention needs a separate
score tensor and a matching softmax shader from `reduce`. Check the
[workgroup and WGSL limits](clumsy-kernels.md#reduction-shader-builds) for the row width.
The F32 cache and F32 queries are forward only. Tracked Vulkan calls need the
streaming training and backward entries, eleven storage bindings per shader
stage (including the packet), and the finalization entry for the groups below.
Keep the batch, cache and projections on one initialized owner.

BF16 attention backward prepares raw Q, K and V gradient buffers together.
On CPU, CUDA and HIP the [FlashAttention entries](clumsy-kernels.md#bf16-flashattention)
use the requested gradient mask. The dense causal specialization requires all
three gradients. Frozen inputs remain saved numerical dependencies.

K/V gradients round to BF16 per query head before grouped-head reduction.
On Vulkan, groups below 128 use one NN finalization pass per requested K/V
gradient, except when reducing to a single element. A group of one always
uses the pass without a reduction. Larger groups and single-element reductions
use separate conversion and reduction operations. The grouped result rounds
to BF16 before widening for an F32 cotangent request.

### Distributed values

`clumsy_tensor::mesh` computes [values spread over a mesh](../tensors/mesh.md):
a region runs once per coordinate on local tensors. Input ports are a fixed
array or a boxed slice, as in [Qwen3.5 text training](../training/mesh-training.md#qwen35-text-on-slices).
Along one mesh axis a
value is a replica, a shard of one tensor axis, a partial (a contribution to a
reduction that has not happened yet), or pinned to one index. A shard's
`PieceMap` takes explicit cuts or [relative shares](../training/mesh-training.md#set-replica-shares)
(`PieceMap::from_shares`, one nonempty piece per holder). The operands of
a built-in step have one dense element type, except that the choice of a
maximum takes the U32 indices of its candidates beside their values. `silu`, `add`, `mul`
and `linear` take element types that have a cotangent, so not an index.

On `wasm32-unknown-unknown`, `World::enter` runs every coordinate through
`LocalExchange` in one worker. `World::pair` uses `PeerExchange` for two
replicas in separate workers. The [browser CPU check](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/browser_mesh/README.md)
compares an F32 forward and backward pass, a veto and a ZeRO-1 AdamW commit
against native, including gradient all-reduce, gathered weights and sharded
moments. It uses transferable buffers on one page and a binary WebSocket relay
between browsers. Gang routing, supervision and recovery are native only.

| Operation | Operands along a mesh axis | Result there |
| --- | --- | --- |
| [`mesh::local`](../tensors/mesh.md#declaring-a-local-operation) | Dense inputs or frozen Q8_0 matrices held by whole rows, replicated or cut into matching complete units; shared inputs are replicas on that axis | Replica when uncut or summed, shard of the declared output axis when kept. One all-reduce per cut of a summed family |
| `silu` | Replica, shard or pinned | As the operand |
| `add`, `mul` | Two replicas | Replica |
| `add`, `mul` | Two shards with the same pieces of the tensor axes that broadcasting aligns | Shard |
| `add`, `mul` | A shard and a replica that broadcasts over the cut tensor axis | Shard |
| `linear` | Replica input and replica weight | Replica |
| `linear` | Replica input and a weight cut by output row | Shard of the last tensor axis |
| `linear` | Input cut along a tensor axis other than its last, and a replica weight with no entries along that axis | Shard of that axis |
| `linear_partial` | Input cut along its last tensor axis and weight cut by input column, with the same pieces | Partial |
| `sum_squares` | A shard of a tensor axis it contracts, F32 or F64 | Partial of the kind `SumOfSquares`, the contracted axes kept with extent one |
| `sum_squares` | Replica, pinned, or a shard of a tensor axis it keeps | As the operand |
| `weighted_mean` | A value and weights of one shape, F32 or F64, cut into the same pieces of a tensor axis it contracts | `MeshMean`: a partial of the kind `WeightedMean` whose last tensor axis holds the pair of `Σ w·x` and `Σ w` |
| `weighted_mean` | Two replicas, or two shards with the same pieces of a tensor axis it keeps | As the operands |
| `MeshMean::all_reduce`, `MeshMean::reduce_scatter` | A weighted mean | The transition on the pair in one exchange, then the sum divided by the weight where the result lives |
| `max_with_index` | A shard of the tensor axis it selects along, F32, F64 or BF16 | `MeshMax`: two partials of the kind `MaxWithIndex`, each coordinate's candidate and the U32 index of that element in the whole axis |
| `MeshMax::all_reduce` | A maximum | Every candidate collected, in one exchange for the values and one for the indices, then the maximum and its U32 index chosen where they live: a NaN first, then the greater value, then the lowest index |
| `MeshMax::reduce_scatter` | A maximum | The same collection and choice, then each coordinate's pieces of both results |
| `MeshPartial::add` | Two partials of one kind | Partial of that kind |
| `MeshPartial::mul`, `MeshPartial::linear` | A partial and a replica | Partial of the same kind |
| Any of these | A pinned value with a replica or a value pinned to the same index | Pinned |

Every other pairing is refused in the dry run, and the refusal names the
transition that repairs it when one does. `MeshPartial` has no activation,
its `add` takes another partial only and its `mul` a whole value only, so an
activation on a partial, a partial plus a whole value and a product of two
partials do not compile.

| Transition | Changes | Each coordinate sends | Its cotangent |
| --- | --- | --- | --- |
| `all_reduce` | Partial to replica | Its contribution, to every peer along the axis | Stays where it is |
| `reduce_scatter` | Partial to shard | To each peer, that peer's pieces of its contribution | Is gathered from every peer |
| `all_gather` | Shard to replica | Its pieces, to every peer | Each coordinate keeps its own pieces |
| `take_shard` | Replica to shard | Nothing | Is gathered from every peer |
| `broadcast_from` | Pinned to replica | The root sends the value to every peer | The root keeps what it holds |

When `all_reduce` or `reduce_scatter` sums terms from multiple coordinates,
the element type must support Tensor addition with the same result type.
This does not apply to collecting maximum candidates or to a sum computed
entirely inside a local operation.

Named [mesh inputs](../tensors/mesh.md#going-backward) can use separate
storage, gradient and compute layouts. Changing layouts uses the transitions
above; it can require a full replica. On an axis longer than one the row
cannot introduce or move a pin. A pin at the only index is a replica.
For [AdamW in `clumsy-nn`](../training/optimizers.md#values-held-in-parts),
BNB8 blocks must stay intact in storage but can span compute slices.

The row derives the backward exchanges for each group of uses that contribute
in the same layout. Each changed axis takes one all-reduce, all-gather or
broadcast. A replica shared across both sample and head cuts gets the sum
across both axes, slices before replicas. The [ZeRO MLP](../training/mesh-training.md#shard-weights-across-replicas)
and [Qwen3.5 decoder](../training/mesh-training.md#qwen35-text-on-slices)
support unequal update pieces. Stage 1 keeps the all-reduced
gradient on each replica. Stages 2 and 3 reduce-scatter each use's partial
cotangent to the owners. Stages 1 and 2 keep weights replicated and gather
updates on commit. Stage 3 gathers named weight shards per use.
One `local` step can take several such weights. It replays once for the
derivative, not once per weight.
`Run::backward_with` delivers completed input gradients during backward;
`Run::backward` collects them all.

| Capability | Supported |
| --- | --- |
| Reduction kind of a partial | `Sum`, `SumOfSquares`, `WeightedMean` and `MaxWithIndex`. The single-owner operations are under [reductions](#reductions-and-normalization) |
| `mesh::uniform`, `mesh::normal` | F32, F64, BF16, as a replica, a shard or a pinned value. Never tracked |
| Hand-off between coordinates | `LocalExchange`: tasks of one thread, bytes copied through host memory. `GangExchange`: the members of a `clumsy_runtime::gang` attempt, one coordinate per slot and one ordered pass at a time, little-endian host bytes over the [route](../runtime/gangs.md#how-a-payload-crosses) between two members: memory they share on one address, and bytes otherwise, over framed TCP or, where the program is built for it, a libfabric provider; two members whose cards lend each other memory are the row on card to card below. Between gangs: named input broadcasts from gang 0, all-gathers of named shards, and input cotangent all-reduces or reduce-scatters in gang order by [corresponding slots](../tensors/mesh.md#replicas-in-gangs) |
| Ordered hand-offs in one pass | `Underway` protects transfers and runs: cancellation or failure poisons the exchange. [1F1B](../training/mesh-training.md#qwen35-text-on-stages) combines stage hand-offs with replica and slice exchanges inside each stage. DualPipeV uses one replica and one slice. Both use one coordinate per process |
| Split stage backward | For local rows with whole weights, `Run::backward_input` returns the activation gradient and `WeightGradients::finish` delivers named gradients. The latter retains the required activations and seeds until use |
| Where a program's coordinates run | `World::enter`: every coordinate in a process started on its own, one coordinate in each process that takes the invitation of [`clumsy-gang`](../runtime/gangs.md), which has run on one machine, where the gangs of a job of several are the [replicas of the mesh](../tensors/mesh.md#replicas-in-gangs) |
| Card to card between two members | Linux, CUDA and HIP. `World::enter(mesh, &device)` names the card; a dense, contiguous tensor on it lands in a tensor on the other member's card through memory the two cards lend each other, a chunk of 1 MiB or more at a time, and through host memory otherwise. Where its card lends [memory for it](../runtime/gangs.md#how-a-payload-crosses), a tensor of 4 MiB or more lands there with one copy and keeps that memory lent while it lives. Run with two members on one card of each vendor and between two CUDA cards; HIP links one card only. `World::card_bytes` counts what crossed so and `World::block_bytes` what landed with one copy |
| Payload accounting | `World::payload_bytes` counts this process's sends and receives inside its gang, including `card_bytes` and host routes. Both ends count each transfer; no framing, control messages or inter-gang traffic |
| Windows of a state that changes in steps | `World::open` and `close` locally or on both browser peers (replica 0 decides). Native jobs also use `opened`; slot 0 of gang 0 decides. With several gangs, `asking` and `admit` take back a gang that was lost |
| Differentiation | First order, through `Run::backward`. The cotangent of a BF16 value is F32 |
| Element types run | F64, F32 and BF16 on the CPU. F32 in a gang with CUDA at slot 0 and HIP at slot 1, within the F32 reference bound of the CPU. F32 and F64 with one card per replica. Small BF16 Qwen3.5 windows ran with [two slices or two replicas](../training/mesh-training.md#two-card-decoder-window) and with [replicas, stages and slices together](../training/mesh-training.md#replicas-stages-and-slices) on CPU and shared CUDA and HIP cards. No region has run on WGPU |

## Runtime

### Devices

| Capability | CPU | CUDA and HIP | WGPU |
| --- | --- | --- | --- |
| Text selector | `cpu` | `cuda`, `cuda:N`, `cuda(N)`, `hip`, `hip:N`, `hip(N)` | `name(arguments)` |
| Ordered startup selection | Explicit `cpu` candidate | `Device::from_env()` tries a quoted semicolon-separated list until an owner opens | Provider candidates use the same ordered list |
| `Device::list()` | Listed; no device-memory capacity | Name, target and total memory without opening an execution owner | Not listed |
| `DeviceInfo::sensor` | None | Optional [device-wide activity](clumsy-gpu-driver.md) readings on Linux, without opening an execution owner | Not listed |
| `Device::synchronize` | Already complete | Await a stream event | Await queue completion |
| `Device::drain` for [blocking cleanup](../models/streaming.md#completion-and-failures) | Already complete | Synchronize the stream | Native only; browser WebGPU needs the event loop |
| `Device::retain_until_complete` | Return immediately | Retain the value through a stream event, including cancellation | No |
| Development device lock | Not taken | Optional, off by default | Optional, off by default |
| `memory_info()` | Returns `None` | Free and total bytes | Returns `None` |
| `take_allocation_peak()` | Returns `None` | [Peak live allocation bytes](clumsy-gpu-driver.md#cuda-and-hip) on this owner; starts a new interval at the current live total | Returns `None` |
| [Memory preflight](../models/resource-preflight.md#allocator-aware-gpu-capacity) | Unmeasured or explicit budget | Measured, with eligible driver pool credit, or explicit budget | Unmeasured or explicit budget. Shared per reported PCI address, otherwise per owner |
| `preload`, raw `launch` and `plan`, `with_module` | No | Yes | No. `DynamicDevice::load_module` instead |
| Transfer staging cache | None | [Configurable per execution owner](../kernels/build-configuration.md#ordinary-gpu-transfer-cache), 32 MiB by default, up to half per request | None |
| Vendor GEMM | No | cuBLASLt, hipBLASLt | No |

`Tensor` is neither `Send` nor `Sync`, and a device owner belongs to its
thread. Opening the same ordinal twice gives two independent owners: tensors of
one are foreign to the other. Every numerical operation is `async`.

### Transfers

`to_device` works between every pair of backends. There is no device-to-device
or peer copy: anything that is not host to device or device to host goes
through host memory. CUDA to HIP and back use one registered host allocation.

| Capability | CPU | CUDA and HIP | WGPU |
| --- | --- | --- | --- |
| `to_device` | Yes | Yes | Yes |
| Implicit transfer of a foreign operand | Off by default. `set_auto_transfer(true)` or `CLUMSY_AUTO_TRANSFER=1` | The same | The same |
| `TransferQueue`, `UploadStream`, `HostBuffers` | Unregistered slots | Registered host slots | No |
| [`HostBuffer<u8>` as `IoBuf` / `IoBufMut`](../runtime/transfers.md#direct-producer-uploads) | Yes | Yes, host memory only | No |
| [`HipAllocation::export_dma_buf`](../runtime/index.md#tagged-host-messages) | No | HIP on Linux only, exclusive write lease | No |
| `PinnedTensor::from_tensor` | Source only | Registers an immutable CPU snapshot for upload | No |
| `HostBuffers::download`, `HostBuffer::upload` | No | Yes | No |
| `HostBuffers::transfer` | No | Between CUDA and HIP | No |
| `upload_many` | Yes | One staged packet and one launch | One write per destination |

### Pools

| Capability | CPU | CUDA and HIP | WGPU |
| --- | --- | --- | --- |
| `TensorPool::acquire` | Yes | Yes. Refused while a native graph is being captured | No |
| `TensorPool::scope` for unary and binary pointwise, F32/F64 sum, fill and copy outputs | Yes | Yes. Implicit selection bypasses native resource recording and capture | Direct allocation |
| `TensorPool::scope` for [wide-row sorting](../tensors/sorting.md#layouts-and-execution-costs) scratch | Yes | Yes, on the same stream | No merge scratch |
| `GradStore::with_pool` for detached intermediates and ordinary derivative outputs | Yes | Yes | No pooled backing |
| Return to the pool on release | Yes | Yes | Not pooled |
| `load_bytes` | Pooled | Pooled | A fresh allocation |
| File import | Little-endian hosts | The same | No |

A `TensorPool` keeps at most 128 idle blocks under its byte budget, keyed by
exact size and owner. The small header caches hold 512 slots per thread each.

### Views and mutation

| Capability | State |
| --- | --- |
| Rank | No limit in Tensor. Individual kernel families have their own |
| Strided, broadcast and overlapping read-only views | Yes |
| Raw `view` | Not on a tracked tensor and not inside capture |
| `as_slice`, `get` | CPU only. `as_slice` needs a contiguous tensor |
| `Display`, `Debug` | Values on the CPU. Metadata only on a device, with no readback |
| `TensorMut::add_assign` | BF16/F32/F64 update initialized storage directly on CPU/CUDA/HIP and for disjoint flat or inline sources on WGPU. Otherwise dynamic devices use Add plus copy, including exact self-add. DECIMAL128/DECIMAL512 on CPU |
| Overlapping source and destination | `AliasedMutation`, except exact self-assignment |
| Version counters, copy on write | None |

### Capture and replay

| Mechanism | Records | CPU | CUDA and HIP | WGPU |
| --- | --- | --- | --- | --- |
| `capture::with_capture` | A metadata trace of the forward. `clumsy-nn` replays it | Yes | Yes | Yes |
| `NativeGraphCapture`, `NativeGraph` | A native launch graph with fixed addresses | No | Yes | No |
| `Prepared::time` | Repetitions of one prepared kernel, timed on the device | No | Yes | [With pass timestamps](../backends/wgpu.md#prepared-kernel-timing) |
| [`fastrace`](../development/profiling.md#fastrace-host-spans-and-gpu-durations) | Host spans and sampled GPU intervals | Host only | Yes | [Host and optional pass timestamps](../development/profiling.md#wgpu-passes) |
| [Perfetto export](../development/profiling.md#open-a-trace-in-perfetto) with `fastrace` | Timeline from live spans or saved JSON Lines | Host slices and events | Also mapped activity and device counters when recorded | Host slices and events; pass durations as arguments |

A capture session refuses anything it cannot replay: every derivative
transform, every `TensorMut` write and optimizer step, random number
generation, transfers, host reads, quantizing and dequantizing, raw views and
raw kernel launches. It also refuses the forwards marked "Rejects" in the
differentiation tables. A refusal poisons the session even when the error is
caught.

### vmap

`vmap` lifts one batch axis through an explicit callback and lowers to ordinary
Tensor operations, so backend, element type and derivative support are the
underlying operation's. The differentiation tables mark the lifted operations.
There is no nested `vmap` and no `vmap` over an arbitrary closure.

### Tuning

| Family | CPU | CUDA and HIP | WGPU |
| --- | --- | --- | --- |
| Binary maps | Not tuned | Tuned | Not tuned |
| [Dense matmul](../kernels/alu-gemm.md) | Not tuned | [F16, BF16, raw FP8, opt-in TF32 when available](../kernels/autotune.md#dense-matrix-products), after vendor routing | Not tuned |
| Packed GGML matmul, with `ggml` | Not tuned | Tuned | Not tuned |
| BF16 RMSNorm | Not tuned | Not tuned | [Multirow SPIR-V with pass timestamps](../backends/wgpu.md#bf16-rmsnorm-tuning) |
| Everything else | Not tuned | Not tuned | Not tuned |

The default effort is the heuristic: nothing is measured unless a `do_tuning`
scope asks for it, and a capture session lowers any request to the heuristic.
Records stay in memory per thread unless `CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR`
names a directory. The [autotuning chapter](../kernels/autotune.md) has the
levels and the cache layout.

## Cargo features

| Feature | Adds |
| --- | --- |
| `built-in`, on by default | The built-in kernel families for every enabled backend |
| `bundle` | `built-in`, with the CUDA images assembled per target and embedded at build time |
| `download-kernels` | [Verified release archives](../getting-started/installation.md#gpu-kernels-for-a-registry-package) embedded for the enabled CUDA and HIP backends |
| `cuda`, `hip` | The native backends, pinned tensors, native graphs and tuning |
| `cublaslt`, `hipblaslt` | The backend, and the vendor GEMM route |
| `dynamic` | `Device::dynamic` and registered providers |
| `wgpu` | `dynamic`, and the WGPU provider |
| `ggml` | The GGML formats, their decoders, the packed matmul and `Q8PagedKv` |
| `vendor-header`, `vendor-library`, `vendor-math`, `fast-cpu-compile`, `fastrace` | Passed down to the crates that own them |
| `taylor-green-kernels`, `hamiltonian-kernels` | Narrow kernel selections for two examples, for use without `built-in` |

The [feature guide](../getting-started/features.md) describes each one, and what
`built-in` and `bundle` leave out of a registry package.
