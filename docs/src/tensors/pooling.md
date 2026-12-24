# Pooling images

`spatial::avg_pool2d` and `spatial::max_pool2d` read full rectangular windows from NCHW tensors and
return independent dense outputs on the same CPU, CUDA, HIP or
[WGPU/Vulkan SPIR-V](../backends/wgpu.md#supported-execution) owner. These
kernels read input strides, broadcast views and nonzero offsets directly.

## Windows and shapes

`Pool2dConfig::new([height, width])` sets both kernel and stride to that size.
Set `stride` explicitly for overlapping windows. Both arrays must be positive.
For each input extent `I`, kernel `K` and stride `S`, the output extent is zero
when `I < K`, otherwise `(I - K) / S + 1`. Only complete windows are included.

```rust
use clumsy_tensor::{operation::spatial, Pool2dConfig, Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let input = Tensor::from_slice(
        &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
          13.0, 14.0, 15.0, 16.0], &[1, 1, 4, 4],
    )?;
    let config = Pool2dConfig::new([2, 2]);
    assert_eq!(spatial::avg_pool2d(&input, config).await?.as_slice::<f32>()?, [3.5, 5.5, 11.5, 13.5]);
    assert_eq!(spatial::max_pool2d(&input, config).await?.as_slice::<f32>()?, [6.0, 8.0, 14.0, 16.0]);
    Ok(())
}
```

The device-selectable [pooling.rs example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/pooling.rs) runs with
`cargo run --locked -p clumsy-tensor --example pooling`.

This interface does not yet include padding, dilation, ceiling-mode windows,
adaptive pooling, returned argmax indices or a divisor override. It never silently
ignores those settings: they are not exposed. See the conventional
[average](https://docs.pytorch.org/docs/stable/generated/torch.nn.AvgPool2d.html)
and [maximum](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html)
pooling descriptions for comparison; the narrower Clumsy contract here is explicit.

## Numerical policy

Both operations support F32/F64/F16/BF16/U8/U16/U32/I64. Each output visits rows
then columns of its window in increasing order. Average pooling sums and divides
in F32/F64 for those types; F16/BF16 use F32 and narrow only once. Integer sums
use a 32-bit register for U8, U16 and U32 and a 64-bit one for I64, and wrap
there; the integer quotient then truncates toward zero. U8 values `[250, 10]`
average to `130`, and a window of up to 16,843,009 U8 or 65,537 U16 elements
cannot wrap. Cast to a supported floating dtype to request a floating mean.

Maximum retains the original value bits. Equal values keep the first occurrence,
including signed-zero ties. A NaN wins over non-NaNs; the last NaN in a window
is selected, including for an all-NaN window.
Average pooling propagates NaNs through ordinary arithmetic. Neither operation
substitutes zero for a negative maximum or skips numerical zeros in summation.

## Empty work and execution limits

Empty batch/channel/spatial dimensions and oversized windows produce an empty
output without a numerical launch. CPU/CUDA/HIP need no image for empty work.
Invalid dimensions/configuration and byte-size overflow still fail before
allocation, including on empty requests.

Each nonempty forward runs one kernel. A tracked maximum over 2–256
elements saves one byte per output for backward: the winner's offset within
its window. Other forwards allocate only the result. No indices are returned.
Capture and encoded tensors remain unsupported.

On Vulkan, each nonempty forward needs input height and width that fit U32.
F64 needs Float64 and its float controls. A tracked call checks for the
matching backward entry before running, even for an empty output when the
input still needs a nonempty zero gradient. Only untracked calls can use
the opt-in [CPU fallback](../runtime/transfers.md#automatic-input-transfers).

## Gradients

On CPU, CUDA, HIP and Vulkan SPIR-V, both operations accept matching F32 or F64 gradients.
Max pooling also supports first-order F16 with F32 gradients and BF16 with
F32 or explicit BF16 gradients. Both narrow cases sum overlaps in F32 and
convert once per input element.

Average pooling divides each output cotangent by the window area and sums its
overlapping contributions to each input. Maximum pooling follows the forward's
selection: first equal maximum, including signed-zero ties, or the last NaN in
the window. It does not split ties like an extreme-value reduction.

Each input gradient gathers contributions in output-row then output-column
order, without atomics. It reads the saved winner when available. Other max
windows, JVP and further derivatives can reselect from the original values,
so keep those values unchanged until all derivative evaluations finish.
No-window forwards yield zero gradients for nonempty inputs.

Average pooling supports graph VJP and both direct JVP modes for matching F32/F64
cotangents. Its JVP pools the actual direction; its recorded adjoint retains only
the actual seed and geometry. The adjoint's JVP redistributes the new direction,
and its VJP pools the new cotangent. This closes further derivative compositions,
including empty/no-window cases and nonleaf seed history. The numerical kernels
retain their existing order: forward sums then divides, while backward divides
each seed before summing overlaps.

Maximum pooling also supports graph VJP and both direct JVP modes for matching
F32/F64 cotangents. Its JVP copies the actual direction at each primal window's
selected winner. Losing direction values are not read, so their NaNs/infinities do
not contaminate the result; selected negative zero is copied unchanged. The
adjoint uses the same ordered gather as first-order backward.

Both selected maps retain the actual seed/direction history and the original
source as detached decision data. Reverse differentiation swaps selection and
its adjoint; JVP reapplies the same map to the incoming direction. This supports
repeated and mixed derivatives, numerical-zero history and empty/no-window
domains. Winner decisions are fixed for differentiation, including at ties and
all-NaN windows; this is the declared winner convention, not a claim of
classical differentiability there. Detachment shares the original values.
See [backward coverage](backward-coverage.md).
