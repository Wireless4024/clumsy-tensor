# Tensor operations

Use the `clumsy_tensor::Tensor` rustdoc to find public method signatures and
examples. For a tracked operation, check [backward coverage](backward-coverage.md)
for its derivative rule and supported dtypes; this page groups common operations
by use rather than listing every method.

Ordinary `add`, `sub`, `mul`, and `div` broadcast compatible shapes. Their
`*_same_shape` variants require identical ranks and dimensions before using the
same arithmetic. Neither form silently casts or swaps operands. For example,
`bf16_base.add(&f32_update)` adds in F32 and stores BF16; `f32_update.add(&bf16_base)`
is unsupported. To keep an F32 result, widen the BF16 operand before calling `add`.

```rust
use clumsy_tensor::{Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2])?;
    let bias = Tensor::from_slice(&[10.0f32, 20.0], &[2])?;
    assert_eq!(x.add(&bias).await?.as_slice::<f32>()?, [11.0, 22.0, 13.0, 24.0]);
    assert!(x.add_same_shape(&bias).await.is_err());
    Ok(())
}
```

## Operator syntax and scalars

`&a + &b`, `&a - 2.0f32`, `2.0f32 * &a` and `-&a` build a `Pending` future that
runs the matching named method (`add`, `sub_scalar`, `mul_scalar`, `neg`) when
awaited. Operators clone handles, not values, and add one boxed future per
expression; broadcasting, dtype, owner and derivative behavior are those of the
named method. A scalar on the left of `-` or `/` becomes a same-owner scalar
tensor so the arithmetic order is preserved. Scalar left operands exist for
`f32` and `f64`; scalar right operands accept any element type the operation
admits, and must match the tensor dtype. A `Pending` is itself an operand, so
`2.0f32 * &x - 1.0f32` awaits the product and then subtracts.

For Decimal arithmetic inside forward capture, supply a rank-zero Tensor as an
input (`x.add(&c)`), not a bound Decimal literal (`x.add_scalar(c)`). See the
[capture limits](../development/bigdecimal-scientific.md#differentiation-and-capture).

```rust
use clumsy_tensor::{Result, Tensor};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1.0f32, 2.0, 4.0, 8.0], &[2, 2])?;
    let y = (2.0f32 * &x - 1.0f32).await?;
    let z = (&y / &x).await?;
    assert_eq!(z.as_slice::<f32>()?, [1.0, 1.5, 1.75, 1.875]);
    Ok(())
}
```

## Comparisons and selection

`eq`, `ne`, `lt`, `le`, `gt`, and `ge` broadcast like binary arithmetic and
produce U8 masks containing zero or one. Combine these with U8 `bitand` and
`bitor` without moving masks off device. NaN compares false except for `ne`.
`maximum` and `minimum` retain the operand dtype and return NaN if either
operand is NaN. Equal signed zeros have no guaranteed result sign.

Use `x.clamp(&lo, &hi).await?` for broadcast tensor bounds of the input dtype,
including bounds that need gradients. It propagates NaNs and passes the full
input gradient at either endpoint rather than splitting a tie. For fixed scalar
bounds, use `x.apply(Clamp::new(lo, hi)?).await?` with `clumsy_tensor::Clamp`;
this avoids allocating scalar tensors. Both forms work on CPU with DECIMAL128
and DECIMAL512. Fixed bounds must be ordered and allow retained derivatives;
tensor bounds select the upper bound on a reversed interval and support only
first-order backward. Only non-decimal scalar bounds support capture.

`mask.where_cond(&on_true, &on_false)` broadcasts all three shapes. U8/U16/U32/I64
masks select false for zero and true for every other value, including negative
I64 values. Both branches have one dtype; selection preserves their exact bits.
Selection executes on the true branch's owner. Other inputs, including the mask,
need explicit transfer or permission for automatic transfer.

```rust
use clumsy_tensor::{Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[-2.0f32, 1.0, 3.0], &[3])?;
    let zero = Tensor::from_slice(&[0.0f32], &[])?;
    let selected = x.gt(&zero).await?.where_cond(&x, &zero).await?;
    assert_eq!(selected.as_slice::<f32>()?, [0.0, 1.0, 3.0]);
    Ok(())
}
```

CUDA/HIP exports cover F16, BF16, F32, F64, U8, U16, U32 and I64 values.
BF16, F32, F64 and both CPU Decimal widths support first-order gradients for
extrema and selection. F32, F64 and CPU Decimal also support retained gradients
and JVPs (see [backward coverage](backward-coverage.md)). For ordered operands, extrema route
the cotangent to the winner and split it equally on a tie. If either operand is
NaN, each tracked operand receives the full cotangent. Comparisons produce
untracked integer masks, including when their operands are tracked. Conditional
capture is not implemented.

## Elementwise functions

For F64 and both CPU Decimal widths, use `sign()`, `relu()`, `floor()`,
`ceil()` and `round()` on the same Tensor. `round()` breaks ties to even;
`round_with(mode)` accepts any `clumsy_compute::ops::RoundMode`. For a
nonnegative integer power use `x.powi(n).await?` with a scalar `u32`.
Decimal products round half-even at each multiplication.

For a real power, use `x.powf(p).await?` with a same-width scalar, or
`x.map_binary(&p, &Powf).await?` for broadcast tensor exponents. The Decimal
result rounds only once. For arcsine in radians, use `x.apply(Asin).await?`.
Import both operations from `clumsy_compute::ops`. Only the fixed-exponent
form supports gradients. See [domains and capture](../development/bigdecimal-scientific.md#real-powers-and-arcsine).

`erf()`, `normcdf()` and `elu(alpha)` support F32/F64, F16/BF16 and both CPU
Decimal widths. F16/BF16 use F32 working arithmetic and an F32 ELU parameter;
F64 and Decimal take an alpha of the input dtype. ELU is x for x >= 0 and
`alpha * expm1(x)` otherwise. For small probabilities use `normcdf()` directly
instead of adding one to a rounded `erf` result.

On CPU, Decimal `sigmoid()`, `silu()` and all three GELU variants keep the gate
in Decimal. See [activations and statistics](../development/bigdecimal-scientific.md#activations-and-statistics)
for rounding, gradients and capture.

`affine(mul, add)` takes constants matching the input dtype. Floating values use
one full fused multiply-add; integers wrap, and CUDA and HIP export the integer
form for U8, U16, U32 and I64 only. It is not two separately rounded
Tensor operations. `affine`, `erf`, `normcdf` and `elu` have F32/F64 first-order
gradients on CPU/CUDA/HIP and Decimal gradients on CPU. ELU chooses derivative
one at zero; affine differentiates only the input, not its scalar constants.
See [backward coverage](backward-coverage.md).

On CPU, DECIMAL128 and DECIMAL512 support `x.affine(mul, add).await?` and
`operation::invoke(Fma(policy), &[x, w, b]).await?` for broadcast tensors.
Both round once after addition. Use `Fma` for trainable parameters, automatic
Taylor coefficients or capture; see [Decimal arithmetic](../development/bigdecimal-scientific.md#execution-and-operation-surface).

`gelu_erf()` selects the existing `GeluVariant::Full` forward and backward paths.
It neither changes the default `gelu()` variant nor adds a duplicate kernel.
Floating special-value behavior follows the selected operation; arithmetic does
not promise to preserve NaN payloads. See the [Rust float contract](https://doc.rust-lang.org/std/primitive.f32.html#method.max).

## Matrix multiplication

`x.matmul(&weight, None)` accepts `[..., M, K] @ [..., K, N]` and broadcasts batch axes, not the
contracted axes. Dense F32/F64 paths support checked strided inputs. A Linear layer
stores `[out_features, in_features]` and transposes its weight for forward use.
For a projection followed by an activation, configure
[`Linear::with_activation`](../models/modules.md#sequential-models).
Q8 uses a separate encoded-right operand contract described in
[quantization](quantization.md).

Pass `Some(&bias)` for a dense vector of shape `[N]`. Dense BF16 uses the
bias rounding described below. Other products, including encoded weights,
add the vector to the stored result with the usual broadcast rules. A zero
contraction dimension gives zeros without bias and broadcasts the bias otherwise.

### BF16 matrix product with bias

`x.matmul(rhs, Some(bias))` computes dense BF16
`[..., M, K] @ [..., K, N] + bias[N]`. Matrix products accumulate in F32,
and the final epilogue adds bias before converting the output to BF16.
Inputs share one execution owner; matrix batch axes broadcast, and readable
strides and offsets are supported for both matrices and the bias. A zero
contraction dimension broadcasts the bias into the output.

CUDA with `cublaslt` prefers the vendor bias epilogue, with the bias address
rebound on every call and a 1 MiB heuristic workspace budget. As with ordinary
BF16 matmul, the vendor may round partial reductions through BF16. CPU, HIP,
and unsupported CUDA layouts use the shared ordered F32 fallback, which adds
bias after its complete dot product. These reduction schedules do not promise
identical rounding across backends. `Linear` uses this bias rounding under
[BF16 autocast](precision-contracts.md#opt-in-bf16-projection-autocast).
Outside autocast, a dense BF16 `Linear` adds bias to the rounded product by
default. Select `with_bf16_bias_before_rounding()` to use the biased matmul
order without autocast. Encoded products keep their own bias order.

First-order gradients follow configurable BF16 matrix multiplication's declared
cotangent dtypes and reduce broadcast dimensions, including the bias gradient.
Graph backward, JVP, Taylor propagation, and capture are unsupported. The owning
implementation is `clumsy-tensor/src/nn/bias.rs`; focused checks are in
`clumsy-tensor/tests/matmul_bias.rs`.

### Explicit GEMM numerical policy

`operation::linalg::gemm(lhs, rhs, Gemm { reduced_precision, reduced_accumulator_precision })`
selects one numerical specialization before launch. Ordinary `matmul`
defaults to full-precision F32/F64 reference execution. The two
flags describe plain dense inputs and are independent.

Scaled encoded FP8 weights use the separate explicit
`operation::linalg::scaled_mm(lhs, rhs, Fp8Scale)` API. It quantizes dense F32/F16/BF16
activations to the weight's FP8 format, uses F32 matrix accumulators and keeps
the activation dtype for the output. Its activation-scale policy is separate
from these `Gemm` flags. See [FP8 weight computation](scaled-fp8.md#fp8-weight-computation)
for backend selection, numerical behavior and inference boundaries.

| Input | `reduced_precision` | `reduced_accumulator_precision` |
| --- | --- | --- |
| F32 | Enables TF32 inputs for eligible SM80+ native MMA, retaining FP32 accumulation | No effect |
| F64 | No effect | No effect |
| F16 | No effect | Selects F16 rather than F32 accumulation |
| Plain E4M3FN/E5M2 FP8 | No effect | Selects F16 rather than F32 accumulation |
| BF16 | No effect | No effect |

The dense FP16/plain-FP8 `linalg::gemm` modes are dispatched on CPU, CUDA and HIP;
[ALU GEMM](../kernels/alu-gemm.md#native-mma-policy-and-launch-tuning) owns the
accumulator policy.
Custom F32 TF32 uses `cvt.rn.tf32.f32` with `mma.sync.m16n8k8...f32` and FP32 output,
not an IEEE-exact or TF32x3 GEMM. Vendor TF32 uses its native conversion. Eligible dense rank-two CUDA shapes are
routed to one statically specialized 64x64 or 64x128 tiled kernel; other
shapes/backends use the original full-F32 reference. Tile shape is chosen on
the host from a measured SM89 policy, not inside the per-K MMA loop. The same
MMA atom has a CPU oracle. The optimized Tensor path records a first-order
gradient for tracked inputs; inside a capture session the product takes the
full-F32 route instead.

```rust
use clumsy_tensor::{Gemm, Result, Tensor};
fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let a = Tensor::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?;
    let b = Tensor::from_slice(&[5f32, 6., 7., 8.], &[2, 2])?;
    let policy = Gemm { reduced_precision: true, reduced_accumulator_precision: false };
    let y = clumsy_tensor::operation::linalg::gemm(&a, &b, policy).await?;
    assert_eq!(y.as_slice::<f32>()?, [19., 22., 43., 50.]);
    Ok(())
}
```

## Reductions and row access

`sum`, `mean`, `min` and `max` take axes and a `keepdim` flag. For `[2, 3]`
input, `x.sum(-1, true)` returns `[2, 1]` and `x.sum(-1, false)` returns `[2]`.
Use `x.sum(.., false)` for a scalar total. `x.sum((), false)` selects **no**
axes and preserves the input shape.

For a right-aligned, broadcast-compatible **target shape**, use
`clumsy_tensor::operation::reduction::{sum_to_shape, mean_to_shape, min_to_shape, max_to_shape}`.
For example, `sum_to_shape(&x, &[3])` contracts the leading axis; `&[]` requests
a scalar. A sum follows the backend's reduction tree. Empty sums produce zero.
Means divide by the count, so an empty mean gives NaN where floating-point
division preserves NaNs, and an error for finite-only decimals.

Three more reductions in the same module return what a later combination needs.
`sum_squares_to_shape(&x, &[3])` is the sum of the squared input, with one
derivative rule of its own in place of a square followed by a sum.
Use this form to keep Decimal precision. `sum_squares_f64` explicitly converts
to F64 **before** squaring.
`weighted_sum_to_shape(&x, &w, &[3])` returns the pair `(Σ w·x, Σ w)` for weights
of the input's shape, and `weighted_mean_to_shape` divides it. Pairs taken over
separate parts add up before the division, which gives the mean over all of
them.

`max_with_index(&x, axis)` returns the maximum and its U32 index and keeps
the axis with extent one. It selects the lowest index on a tie whatever the
strict-math setting, and its gradient goes to that element alone. It needs
`gather`, so it does not support Decimal. Use `max` for the value or `argmax`
for the index.

For F32/F64, empty minima and maxima give positive and negative infinity
respectively. A NaN makes its output bucket NaN. On CPU, DECIMAL128 and
DECIMAL512 select a stored value without rounding. An empty bucket returns
`DecimalError::Domain`; a result with no buckets is a valid empty tensor.
Both value reductions share gradients equally among tied winners.

`argmin(axis)` and `argmax(axis)` return an untracked U32 position and keep
the axis with extent one. An empty axis gives zero. CPU decimals choose the
first logical tie. For floating-point inputs under
[strict math](../kernels/arithmetic-policy.md#strict-math-is-opt-in), the
first NaN wins over other values and, without NaNs, ties select the first
extreme's logical position, including identity infinities. The default relaxed
build may return any tied extreme and leaves NaN selection unspecified;
`reduction::extreme_index(&x, axis, reduction::Extremum::Max, true)` explicitly
requests a strict maximum index on CPU, CUDA or HIP. Use
`reduction::extreme_index_on_owner(&x, axis, reduction::Extremum::Max, true).await?`
to request the same policy on those devices or WGPU without a CPU fallback.

`x.softmax(-1)`,
`normalization::layer_norm(&x, &weight, &bias, eps)` and
`normalization::rms_norm(&x, &weight, eps)` run over a dense copy's last
dimension in the input dtype: F32, F64 or BF16, with per-column parameters of
that same dtype.
Softmax, LayerNorm and RMSNorm support first-order gradients on CPU/CUDA/HIP.
BF16 softmax computes probabilities in F32 and stores them in BF16. Its
first-order backward uses those stored probabilities and accepts BF16 or F32
gradients; casting the logits to F32 before calling softmax is not equivalent
when differentiating.

See [normalization and loss](../training/normalization-and-loss.md) for class-index
cross-entropy, replayable dropout, gradient limits and examples, and
`clumsy-kernels/reduce/README.md` for the numerical contracts.

`operation::shape::gather_rows(&matrix, &indices)` packs independent rows, preserving index
order and duplicates. `TensorMut::set_rows` writes to an existing matrix, with
last-write-wins semantics for repeated destination indices. It rejects shared
source/destination backing. Row gathering has first-order F32/F64 cotangents;
row mutation remains nondifferentiable and neither API is capturable. Semantic
`narrow` and `operation::shape::cat` are described in [slicing and joining](composition.md).

## Indexing

For arbitrary-axis `index_select`, `gather`, `scatter`, `scatter_add` and
`index_add`, see [indexing tensors](indexing.md). These use device index tensors,
apply duplicates by [each operation's rule](indexing.md#dtypes-duplicate-indices-and-sentinels),
and return fresh output storage.

## Sorting

For argsort along an axis, stable/unstable ordering, and sorting values without an
index temporary, see [sorting tensor rows](sorting.md).

## Convolution

Import `clumsy_tensor::operation::spatial` for convolution, pooling, resizing
and [patch extraction and folding](image-columns.md).
For grouped/dilated `spatial::conv1d`, `spatial::conv2d` and their transposed forms, including asymmetric
padding/cropping, see [convolution](convolution.md). These read strided input/weights directly
through the CPU/CUDA/HIP reference family. F32/F64 support input and weight
gradients, including [higher derivatives](convolution.md#direct-tangents-and-higher-derivatives).
Ordinary CPU `conv1d` supports the same rules for both Decimal widths.
BF16 supports first-order gradients with BF16 or F32 cotangents.

## Pooling

For rectangular average/maximum image windows, see [pooling](pooling.md).
Both operators use the CPU/CUDA/HIP reference family with F32/F64 first-order gradients.

## Resizing

Nearest, bilinear and antialiased bicubic image sampling are described in [resizing images](resizing.md).

## Dtype conversion

`to_dtype(dtype)` returns a dense copy converted with compute's `Cast` rules: round
to nearest even into narrower floats, saturating FP8 and FP4 encodings, and Rust `as`
semantics between primitives, so float to integer truncates and saturates. The same
dtype returns the existing handle; a pair compute does not convert fails with
`UnsupportedCast`. Supported tracked casts to F32/F64, including widening narrow
floating inputs, return gradients in the input's declared cotangent dtype, not
necessarily its forward storage dtype. [Tracked F32 to BF16](precision-contracts.md)
also supports first-order gradients. Other conversions to a different integer
or narrow dtype reject tracked inputs.

On CPU, casts between F32/F64 and either Decimal width, and between the two
Decimal widths, support VJP, JVP and coefficientwise Taylor. They reject
forward capture. Decimal imports of nonfinite floats and inexact integer
exports return an [indexed conversion error](../development/bigdecimal-scientific.md#conversion-contract).

## Configured arithmetic

`apply(op)` takes an owned unary operation, including bound scalar arguments and
numerical options. Stock shortcuts use the same operation implementations.
`map_binary(&rhs, &op)` supports custom untracked binary operations; arbitrary
callbacks do not automatically acquire a backward rule.
On CPU, a `Copy + Send + Sync + 'static` operation can run concurrently on
Rayon workers. Custom callbacks are never replayed for calibration; see
[forked CPU arithmetic](../design/async-execution.md#forked-cpu-arithmetic).

See [scalar operations](../kernels/scalar-operations.md),
[unary derivatives](../kernels/unary-backward.md), and
[numerical policy](../kernels/arithmetic-policy.md) for exact dtype, rounding,
nonfinite, and derivative conventions. Unsupported operations fail explicitly;
a dtype being storable is not a guarantee that every operation exists for it.
