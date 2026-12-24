# Extracting and folding image patches

`spatial::unfold1d` and `spatial::unfold2d` (im2col) copy sliding patches into an independent dense column
tensor. `spatial::fold1d` and `spatial::fold2d` (col2im) sum those patches into an image of an explicit
size. Overlapping patches are **summed, not averaged**. Both operations retain
the input's dtype and execution owner.

| Function | Input | Output |
| --- | --- | --- |
| `spatial::unfold1d(&image, config)` | `[N,C,L]` | `[N,C*K,windows]` |
| `spatial::unfold2d(&image, config)` | `[N,C,H,W]` | `[N,C*KH*KW,GH*GW]` |
| `spatial::fold1d(&columns, length, config)` | `[N,C*K,windows]` | `[N,C,length]` |
| `spatial::fold2d(&columns, [height,width], config)` | `[N,C*KH*KW,GH*GW]` | `[N,C,height,width]` |

The middle column axis enumerates channels, kernel rows, then kernel columns.
The last axis enumerates window rows then window columns. `GH` and `GW` are the
number of valid windows after virtual padding; kernel taps use dilation.

`Patch1dConfig::new(kernel)` and `Patch2dConfig::new([kh,kw])` start with unit
stride/dilation and no padding. One-dimensional padding is `[left,right]`;
two-dimensional padding is `[[top,bottom],[left,right]]`. Two-dimensional stride
and dilation use `[height,width]`. Kernel/stride/dilation dimensions must be
positive, and all shape/offset arithmetic is checked. No valid windows give a
zero-size column axis. Fold checks both the channel-times-kernel dimension and
the complete window count against the requested image size; it does not infer
that image size from the columns.

```rust
use clumsy_tensor::{operation::spatial, Patch1dConfig, Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 1, 4])?;
    let config = Patch1dConfig::new(3);
    let columns = spatial::unfold1d(&input, config).await?;
    assert_eq!(columns.as_slice::<f32>()?, [1.0, 2.0, 2.0, 3.0, 3.0, 4.0]);
    let sums = spatial::fold1d(&columns, 4, config).await?;
    assert_eq!(sums.as_slice::<f32>()?, [1.0, 4.0, 6.0, 4.0]);
    Ok(())
}
```

## Copies, overlap, and empty work

Extraction preserves source bits, including signed zeros and NaN payloads.
Virtual padding writes positive zero. Both image and column inputs may have
supported strides, broadcast views, and nonzero origins; no preliminary contiguous
copy is required. Their storage remains unchanged, and output storage is independent.

Fold visits kernel rows and columns in increasing order for each output scalar.
F32/F64 sum in their own type; F16/BF16 sum in F32 and round once; U8/U16/U32/I64
sums wrap. There are no scatter atomics, numerical-zero shortcuts, or hidden
normalization. Empty output needs no numerical launch. Zero windows with a
nonempty fold image still initialize every output to zero and require a GPU
kernel.
An empty source image with padding can likewise produce nonempty zero columns.
Parameter, shape, and unsupported-operation checks are not bypassed for empties.

In exact arithmetic, folding extracted patches multiplies each image element by
its coverage count. To reconstruct, divide by the folded extraction of an all-ones
image **only where coverage is nonzero**. Some stride/dilation settings leave holes,
so unconditional division is not valid in general. Floating summation and narrow
rounding still apply. The complete [image_columns.rs example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/image_columns.rs) checks a fully covered
case in both dimensions:

```sh
cargo run --locked -p clumsy-tensor --example image_columns
```

## Execution and limits

Each nonempty operation uses one output allocation and one reference kernel, with
inline metadata and no additional device scratch. Extraction explicitly expands
the payload to `N*C*KH*KW*GH*GW` values; it is not a zero-copy view or a memory-saving
substitute for direct convolution. The existing `conv1d`/`conv2d` implementations
do not automatically switch to im2col plus matmul.

F32, F64, F16, BF16, U8, U16, U32, and I64 forward values are supported; F32/F64
add graph VJP and direct JVP with matching cotangents. Capture and encoded storage
remain unsupported and fail explicitly.
CPU, CUDA, HIP and [Vulkan SPIR-V](../backends/wgpu.md) use the same pair of
operations for both ranks. Vulkan requires U32 window coordinates, tap offsets
and flattened column indices. F64 extraction copies bits; folding needs
Float64 arithmetic. Tracking checks the opposite entry before launch, even
when an empty window grid has a nonempty input gradient.
The low-level contracts are in `clumsy-kernels/conv/src/columns.rs`.

For external terminology, see [PyTorch Unfold](https://docs.pytorch.org/docs/stable/generated/torch.nn.Unfold.html)
and [Fold](https://docs.pytorch.org/docs/stable/generated/torch.nn.Fold.html). Clumsy's
explicit layouts, dtype arithmetic, and empty-domain rules above define this API.

## Gradients

Extraction backward is overlap folding into the original input shape. Folding
backward is patch extraction from its incoming cotangent with the saved window
configuration. These are transposes, not inverses: do not divide the gradient by
coverage counts. The existing checked kernels are reused in both spatial ranks;
no new numerical kernel or atomic scatter is introduced. Strided leaves receive
dense logical gradients, including zero initialization for uncovered regions.
Both direct JVP modes apply the same extraction/folding map to the actual
direction. Graph VJPs retain the actual seed, so the transpose pair closes under
further forward and reverse derivatives. Folding retains its explicit output
extent; a window count alone cannot recover uncovered trailing positions.
Narrow/encoded and mixed-cotangent gradients remain unsupported.
