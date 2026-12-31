# Convolution

`spatial::conv1d(&input, &weight, config)` and `spatial::conv2d(&input, &weight, config)` perform
forward cross-correlation on CPU, CUDA, HIP or Vulkan SPIR-V. Each returns a fresh dense tensor
on the input owner and does not modify either operand. Kernel taps are not reversed.
`spatial::conv_transpose1d(&input, &weight, config)` and `spatial::conv_transpose2d(&input, &weight, config)`
supply transposed operations with the same ownership and arithmetic policies.

On [WGPU](../features/clumsy-tensor.md#convolution-family), put both operands
on the same device. Dimensions, strides and padded spatial extents must fit
in 32 bits. For transpose, count the expanded extent **before** cropping.
Tracked calls require the input or weight gradient entry for each trainable
operand. Freezing one operand removes the need for its adjoint, not its values.

## One-dimensional shapes and configuration

Input shape is `[batch, input_channels, input_length]` (NCL). Weight shape is
`[output_channels, input_channels / groups, kernel_length]` (OIK).
Both operands must have rank three and the same dtype. Mixed owners require
auto-transfer permission or explicit weight preparation; execution follows the input owner.
Groups must divide both channel counts. Depthwise convolution uses one group
per input channel; its output channel count can be a multiple of that count.

`Conv1dConfig::default()` uses stride one, dilation one, one group and no padding.
Stride, dilation, groups and kernel length must be positive. Padding is explicit:

| Setting | Meaning |
| --- | --- |
| `Conv1dPadding::Explicit([left, right])` | Virtual zero padding on each side; `[p, p]` is symmetric padding. |
| `Conv1dPadding::Causal` | Left padding is `dilation * (kernel_length - 1)`; right padding is zero. |

For effective kernel length `E = dilation * (kernel_length - 1) + 1` and padded
length `P = input_length + left + right`, output length is zero when `P < E`,
otherwise `(P - E) / stride + 1` with integer division. Every sum/product used
for shape preparation and output allocation is checked. The sampled input
coordinate is `output_position * stride + tap * dilation - left`.

Causal output position `t` cannot read input later than `t * stride`; with unit
stride it preserves the input length. Padding is not a materialized tensor.
There is no automatic `same` padding mode, negative padding, or unbatched shortcut.

## Example

```rust
use clumsy_tensor::{operation::spatial, Conv1dConfig, Conv1dPadding, Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let input = Tensor::from_slice(
        &[1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0], &[1, 2, 4],
    )?;
    let weight = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 1, 2])?;
    let config = Conv1dConfig {
        groups: 2,
        padding: Conv1dPadding::Causal,
        ..Default::default()
    };
    let output = spatial::conv1d(&input, &weight, config).await?;
    assert_eq!(output.as_slice::<f32>()?, [2.0, 5.0, 8.0, 11.0, 40.0, 110.0, 180.0, 250.0]);
    Ok(())
}
```

Bias is a separate operation: add a tensor shaped `[1, output_channels, 1]` to
the result. [convolution.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/convolution.rs) is a complete device-selectable
consumer that checks both the convolution and this bias composition.

```sh
cargo run --locked -p clumsy-tensor --example convolution
cargo xtask amdgpu --family conv --gfx gfx1201
CLUMSY_DEVICE='hip(0)' cargo run --locked -p clumsy-tensor --features hip --example convolution
CLUMSY_DEVICE='cuda(0)' cargo run --locked -p clumsy-tensor --features cuda --example convolution
```

The `hip` host build embeds every family's image: `--family conv` rebuilds one of a set that `--all-families` [published first](../backends/hip.md#build-images-for-your-gpu).

Use the actual AMD processor when building an image. CUDA follows the normal
built-in artifact configuration; see [CUDA](../backends/cuda.md).

## Two-dimensional shapes and configuration

`spatial::conv2d(&input, &weight, Conv2dConfig { .. })` accepts NCHW input
`[batch, input_channels, height, width]` and OIHW weights
`[output_channels, input_channels / groups, kernel_height, kernel_width]`.
Both have rank four and the same dtype, with the same input-owner transfer rule. Groups divide both
channel counts; depthwise multipliers work as in Conv1D.

`Conv2dConfig::default()` has no padding, unit strides/dilations and one group.
The arrays are explicit and support rectangular kernels and different spatial settings:

| Field | Axis order |
| --- | --- |
| `stride: [usize; 2]` | `[height, width]`, both positive |
| `dilation: [usize; 2]` | `[height, width]`, both positive |
| `padding: [[usize; 2]; 2]` | `[[top, bottom], [left, right]]` |

Each axis independently uses Conv1D's checked output-window formula above.
The source coordinate is `(output_y * stride_h + kernel_y * dilation_h - top,
output_x * stride_w + kernel_x * dilation_w - left)`. No valid windows along an
axis make that output dimension zero, without changing the other dimension.
Only virtual zero padding is implemented; there is no automatic `same`, causal,
reflection, circular, or negative-padding mode for Conv2D.

```rust
use clumsy_tensor::{operation::spatial, Conv2dConfig, Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let image = Tensor::from_slice(
        &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        &[1, 1, 3, 4],
    )?;
    let filter = Tensor::from_slice(&[1.0f32, 0.0, -1.0, 1.0, 0.0, -1.0], &[1, 1, 2, 3])?;
    let output = spatial::conv2d(&image, &filter, Conv2dConfig::default()).await?;
    assert!(output.layout().dims().eq([1, 1, 2, 2]));
    assert_eq!(output.as_slice::<f32>()?, [-4.0; 4]);
    Ok(())
}
```

Conv2D accumulates in increasing kernel-height, kernel-width, then input-channel
order. The dtype, padding, alias and empty-contraction rules below apply to both
convolutions. Bias stays separate, shaped `[1, output_channels, 1, 1]` for Conv2D.
The `convolution` example exercises grouped Conv1D and Conv2D with this bias
composition on the selected device. Conv2D reads strided/broadcast inputs and
weights directly, with inline four-axis strides; it allocates no im2col matrix.

## Transposed one-dimensional convolution

`spatial::conv_transpose1d(&input, &weight, ConvTranspose1dConfig { .. })` accepts NCL input
`[batch, input_channels, input_length]` and **IOK weights**
`[input_channels, output_channels / groups, kernel_length]`. The weight channel
axes differ from ordinary Conv1D. The first weight dimension must equal the input
channel count, which must divide into `groups`; output channels are the second
weight dimension times `groups`. Grouped and depthwise-multiplier cases do not
split into separate allocations or launches.

Defaults are stride/dilation/groups one, `padding: [0, 0]`, and `output_padding: 0`.
Stride, dilation, groups and kernel length must be positive. Output padding must
be smaller than **at least one** of stride and dilation; being at least both is
an error, including for empty input.

For positive input length, the checked shape calculation is:

```text
expanded = (input_length - 1) * stride + dilation * (kernel_length - 1) + 1 + output_padding
output_length = max(0, expanded - padding_left - padding_right)
```

Here `padding: [left, right]` crops the expanded domain, unlike forward Conv1D's
virtual input padding. Output padding selects a longer right boundary before
cropping. It can restore nonzero contributions, not just append zeros. Each input
position `i` contributes through tap `k` to `i * stride + k * dilation - left`
when that position lies in the selected output domain. The implementation gathers
these terms for each output without allocating the expanded array.

```rust
use clumsy_tensor::{operation::spatial, ConvTranspose1dConfig, Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[1, 1, 3])?;
    let weight = Tensor::from_slice(&[1.0f32, 10.0, 100.0], &[1, 1, 3])?;
    let config = ConvTranspose1dConfig {
        stride: 2, padding: [1, 1], output_padding: 1, ..Default::default()
    };
    let output = spatial::conv_transpose1d(&input, &weight, config).await?;
    assert!(output.layout().dims().eq([1, 1, 6]));
    assert_eq!(output.as_slice::<f32>()?, [10.0, 102.0, 20.0, 203.0, 30.0, 300.0]);
    Ok(())
}
```

Without output padding, that example omits the final `300.0`. Positions with no
contributing tap are initialized to positive zero. Structurally absent taps do
not read weights, but real numerical zeros still multiply nonfinite weights.
Accumulation uses increasing tap order, then increasing input-channel order.
The same eight dtypes, direct strided/broadcast access, and separate bias addition
as Conv1D apply. No scatter atomics, inserted-zero array or col2im scratch is used.

Empty spatial input explicitly produces zero output length regardless of output
padding. Cropping the entire expanded domain also gives zero length. These are
Clumsy's empty-domain rules, not a promise that other frameworks accept them.
Parameter/channel checks, effective-kernel arithmetic and the crop sum still
validate before returning an empty result. Zero input channels with positive
spatial length can produce nonempty all-zero output, which needs initialization.

This operation implements a matrix transpose of convolution for matching shapes,
not an inverse and not an autograd rule. The guide's `convolution` example checks
a grouped transposed operation and separate bias addition on the selected device.

## Transposed two-dimensional convolution

`conv_transpose2d` accepts NCHW input and IOHW weights shaped
`[input_channels, output_channels / groups, kernel_height, kernel_width]`.
`ConvTranspose2dConfig` has `[height,width]` stride, dilation and output-padding
arrays, `[[top,bottom],[left,right]]` cropping, and a group count. Defaults use
unit stride/dilation, one group, zero cropping and zero output padding.

Each spatial axis independently uses the transposed 1D expansion/cropping
formula above. Output padding must be smaller than stride or dilation on that
axis. An empty spatial axis stays empty; fully cropped axes saturate to zero
length. Shape arithmetic is checked even for empty batches. Zero input channels
may instead produce nonempty outputs that need zero initialization.

The kernel gathers contributors for each output, visiting kernel height, kernel
width, then input channels in increasing order. Both coordinate numerators must
be nonnegative, divisible by their stride, and within the input dimensions.
No inserted-zero image, scatter atomics, im2col buffer or implicit input copy is
used. Output padding selects bottom/right boundaries and can restore nonzero
contributions; it does not force those output elements to zero.

```rust
use clumsy_tensor::{operation::spatial, ConvTranspose2dConfig, Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let input = Tensor::from_slice(&[2.0f32], &[1, 1, 1, 1])?;
    let weight = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 1, 2, 2])?;
    let config = ConvTranspose2dConfig {
        stride: [2, 2], padding: [[0, 1], [0, 1]], output_padding: [1, 1],
        ..Default::default()
    };
    let output = spatial::conv_transpose2d(&input, &weight, config).await?;
    assert_eq!(output.as_slice::<f32>()?, [2.0, 4.0, 6.0, 8.0]);
    Ok(())
}
```

The [transposed_image.rs example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/transposed_image.rs) demonstrates groups and device selection:
`cargo run --locked -p clumsy-tensor --example transposed_image`.
The [PyTorch ConvTranspose2d reference](https://docs.pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html)
describes the conventional transpose/shape relationship; Clumsy's explicit empty
and arithmetic contracts apply here. Transpose-dot identities are numerical
checks, not convolution autograd support.

## Arithmetic, layouts, and forward-convolution empty work

All four operations accept F32, F64, F16, BF16, U8, U16, U32 and I64. F32/F64 products
and accumulation use their input dtype. F16/BF16 widen to F32 and round once at
the output. Integer multiplication and accumulation wrap at their stored width.
On CPU, ordinary Conv1D also accepts matching DECIMAL128 or DECIMAL512 inputs
and weights. Products and sums round in that dtype on the ordered direct path,
including under Fast. This is the convolution used by [fractional histories](caputo.md).
Conv1D sums in increasing tap order, then increasing input-channel order;
Conv2D uses the spatial order above. Both start at positive zero. This is not Tensor Core execution or quantized-weight
convolution.

Out-of-range padding taps are omitted, including their unused weights. Actual
numerical zero inputs are still multiplied, so a real zero times infinity can
produce NaN. This specifies the nonfinite boundary rather than promising identical
special-value behavior to every external convolution implementation.

Input and weights can have supported strides, zero-stride broadcast views, and
nonzero start offsets; neither needs a contiguous copy. They may share backing
because output storage is independent. Grouping does not split inputs into
separate allocations or launches.

Empty batch/output-channel dimensions or no valid windows produce empty output
without a numerical launch. CPU/CUDA/HIP do not require an image for this.
Unlike some framework APIs, an oversized kernel does not make the request
invalid: it produces zero windows. Zero input channels, or an empty input length
with sufficient padding, can produce nonempty output; those outputs must be
initialized to zero and need the convolution kernel on a GPU. Invalid parameters
and owner/dtype mismatches still fail for empty requests.

## Costs and limits

The ordered direct path schedules one serial dot product per output element.
With `clumsy.numerical.policy=Fast`, eligible pointwise Conv1D/Conv2D operations
instead use cooperative row reductions or shared BF16 matrix tiles. The matrix
path keeps F32 accumulators and narrows once at output. Fast can change reduction
rounding and intermediate-overflow behavior; default policies retain the ordered
path. The [kernel contract](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/conv/README.md#numerical-reference)
describes layout and execution limits.

Nonempty work uses one numerical kernel and a final output allocation, without
atomics, an im2col matrix, or intermediate packing allocations. Shape and stride
metadata travel in its argument record. General spatial and transposed
convolutions still use the direct schedule.

All four convolutions support F32/F64 gradients, graph VJP and both direct JVP
modes with matching primal/cotangent dtypes. CPU Conv1D supports these same modes
for both Decimal widths. First-order backward also accepts
F16 values with F32 cotangents and BF16 values with BF16 or F32 cotangents.
The higher-order fixture, `jvp_convolution`, runs
on the CPU; CUDA/HIP share the rules. Capture and
encoded tensors remain unsupported. Mixed CPU/CUDA/HIP operands can use the
existing automatic-transfer permission; execution follows the input owner and
recorded transfers return gradients to the original owners. Explicit transfers
do not require that permission. A failure on a CPU, CUDA or HIP owner never
triggers a CPU fallback; a WGPU owner has the opt-in
[last resort](../runtime/transfers.md#automatic-input-transfers).

Average/max [pooling](pooling.md) and [image resizing](resizing.md) are available
separately. [Image patches and overlap sums](image-columns.md) describe explicit
im2col/col2im operations; direct convolution does not switch to that path. The low-level contract is in
`clumsy-kernels/conv/README.md`. External shape conventions are described by
[PyTorch Conv1d](https://docs.pytorch.org/docs/main/generated/torch.nn.Conv1d.html)
and [Candle Conv1D](https://docs.rs/candle-core/latest/candle_core/struct.Tensor.html#method.conv1d);
see also [PyTorch Conv2d](https://docs.pytorch.org/docs/main/generated/torch.nn.Conv2d.html)
and [Candle Conv2D](https://docs.rs/candle-core/latest/candle_core/struct.Tensor.html#method.conv2d).
Transposed shape conventions are described by
[PyTorch ConvTranspose1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.ConvTranspose1d.html)
and [Candle ConvTranspose1D](https://docs.rs/candle-core/latest/candle_core/struct.Tensor.html#method.conv_transpose1d).
The explicit empty and arithmetic rules above define Clumsy's API.

## Input and weight gradients

With tracked inputs, `conv1d`, `conv2d`, `conv_transpose1d` and `conv_transpose2d`
record their original F32/F64 operands and configuration. Detached `backward` or
`GradStore::accumulate` computes only requested input/weight contributions on the same
owner. Frozen weights still permit input gradients. Bias addition remains an
ordinary broadcast operation with its existing derivative.

Input gradients gather contributions in kernel-row, kernel-column, then channel
order; weight gradients sum batch and spatial positions in order. One reference
worker owns each gradient value, with no atomics or im2col workspace. Gradients
are dense logical values even for strided leaves. Broadcasts, permutations,
repeated operands and persistent `GradStore` accumulation retain their normal
semantics. A nonempty gradient with no contributing forward terms is initialized
to positive zero. Structural padding contributes nothing; real zero cotangents
still participate in multiplication.

Do not mutate saved input/weight values between forward and derivative reuse.
There is no snapshot. Encoded operands, other mixed cotangent signatures and
captured backward remain unsupported. The
finite-difference and lifetime/accumulation consumer is
`clumsy-tensor/tests/conv_backward.rs`.

## Direct tangents and higher derivatives

For the original configured convolution `C(X,W)`, the direct tangent is
`C(dX,W) + C(X,dW)`. An absent operand tangent omits that term; a supplied
numerical zero still executes and retains its actual history in graph mode.
One active operand uses one existing convolution kernel. Two active operands use
two kernels and an addition, with no column matrix or convolution scratch.

The recorded input adjoint `A(W,G)` and weight adjoint `B(X,G)` retain the
actual opposite operand and seed `G`. Their JVPs apply the same bilinear rule:
`A(dW,G) + A(W,dG)` and `B(dX,G) + B(X,dG)`. Reverse differentiation of
`A` returns `B(H,G)` and `C(H,W)`; reversing `B` returns `A(K,G)`
and `C(X,K)`. These rules close under repeated forward/reverse transforms and
include the mixed input/weight Hessian terms.

Every map keeps the original ordinary/transposed kind, groups, stride, dilation,
causal/asymmetric padding and output padding. The missing target shape comes
from the adjoint's output; its values are unused and do not create graph edges.
There is no attempt to infer a differently configured transposed convolution.
Existing input/weight adjoint kernels keep their accumulation order. Empty
domains retain actual seed/opposite-operand history even when all results are
zero. Graph cotangents must also declare matching cotangent dtypes.

`clumsy-tensor/tests/jvp_convolution.rs` checks an independent logical-product
oracle, finite differences, both operand tangents, private adjoint closure,
nonleaf/zero-valued seeds and directions, shared-storage identities, grouped
strided geometry, empty contractions and nonlinear mixed Hessians.
