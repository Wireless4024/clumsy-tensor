# Resizing images

`spatial::upsample_nearest2d(&image, [height, width])` and
`spatial::upsample_bilinear2d(&image, [height, width], align_corners)` resize rank-four NCHW tensors
on their current CPU, CUDA, HIP or [WGPU/Vulkan SPIR-V](../backends/wgpu.md) owner.
Both shrinking and enlarging are allowed.
The result is independent dense storage; strided/broadcast inputs and nonzero
offsets are sampled directly, with no intermediate image or host transfer.
For a separable antialiased filter, use
[`resize_bicubic2d_aa`](#antialiased-bicubic), described below.

## Choosing a coordinate convention

Nearest sampling selects `floor(output_index * input_extent / output_extent)`
independently along each axis. Integer arithmetic avoids a floating-point boundary
rounding step, and selected value bits are copied without numerical conversion.
This floor-based rule is not the center-aligned `nearest-exact` convention used
by some image libraries; nearest rules can produce different pixels when ratios
are not integers.

Bilinear sampling has an explicit `align_corners` boolean. For an axis with input
extent `I`, output extent `O` and output index `p`:

| Setting | Input coordinate before clamping |
| --- | --- |
| `true` | `p * (I - 1) / (O - 1)`; zero when `O == 1` |
| `false` | `(p + 0.5) * I / O - 0.5` |

Coordinates use the interpolation working type (F32 for F32/narrow, F64 otherwise),
with neighbor indices clamped to `[0, I - 1]`. Neighboring columns
are blended first, then rows. Corner alignment preserves corner locations; the
half-pixel rule uses edge clamping. These are the size-based conventions described
by [PyTorch interpolation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html).
Bilinear does not antialias; antialiased bicubic has its own operation below.
Explicit scale factors, non-antialiased bicubic, area and nearest-exact modes
are not exposed. No supplied option is silently ignored.

```rust
use clumsy_tensor::{operation::spatial, Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let image = Tensor::from_slice(&[1.0f32, 3.0, 5.0, 7.0], &[1, 1, 2, 2])?;
    let nearest = spatial::upsample_nearest2d(&image, [3, 3]).await?;
    let linear = spatial::upsample_bilinear2d(&image, [3, 3], true).await?;
    assert_eq!(nearest.as_slice::<f32>()?, [1.0, 1.0, 3.0, 1.0, 1.0, 3.0, 5.0, 5.0, 7.0]);
    assert_eq!(linear.as_slice::<f32>()?, [1.0, 2.0, 3.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0]);
    assert_eq!(spatial::upsample_bilinear2d(&image, [1, 1], false).await?.as_slice::<f32>()?, [4.0]);
    assert_eq!(spatial::upsample_bilinear2d(&image, [1, 1], true).await?.as_slice::<f32>()?, [1.0]);
    Ok(())
}
```

The device-selectable [resizing.rs consumer](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/resizing.rs) runs with
`cargo run --locked -p clumsy-tensor --example resizing`.

## Dtypes and arithmetic

Nearest supports F32/F64/F16/BF16/U8/U16/U32/I64, retaining NaN payloads, signed
zeros and large integer bits. Bilinear supports F32/F64/F16/BF16 plus U8/U32.
F32 interpolation uses F32 weights/arithmetic; F64 uses F64. Narrow floating
values are converted to F32 and narrowed once after both spatial blends.
U8/U32 use F64 arithmetic then a truncating, saturating integer conversion, so
large U32 values are not first rounded to F32. Integer bilinear is not a promise
of Pillow's rounding policy. Unsupported dtypes return an error.

Floating blends evaluate both weighted products, including zero-weight NaNs and
infinities, using fused multiply-add for the left product. CPU duplicates the
neighbor index on an unchanged axis; CUDA, HIP and Vulkan copy values for a full spatial
identity. These reference-backend distinctions can affect nonfinite results.
Integer blends retain direct endpoint selection at weights zero and one.
Bilinear does not promise NaN-payload preservation or bit equality across every
backend or PyTorch kernel variant.

## Validation and empty work

Nonempty output needs positive input spatial extents. An empty output may have
zero batch, channels or spatial dimensions and requires no numerical launch.
Shapes, output bytes and nearest coordinate products are checked; nonempty
bilinear spatial dimensions retain the `2^53` limit. Coordinates round in their
working type; this limit does not promise exact F32 integer representation.
Empty unused strides are not evaluated. These checks happen before allocation.

On Vulkan, dimensions and nearest coordinate products must fit U32. F64
nearest sampling copies bits without Float64 arithmetic. Its gradient, F64
interpolation and U8/U32 bilinear sampling require Float64 and its float
controls. Tracking checks the gradient path before returning a result.

Each nonempty nearest/bilinear operation uses one kernel and its final output allocation, without
atomics, scratch or hidden format conversion. It is a reference sampler, not a
tuned image-processing kernel. Matching F32/F64 graph VJP and direct JVP are supported;
capture and encoded values remain unsupported.
No failed operation silently falls back to CPU: the one CPU route is a WGPU
owner's opt-in [last resort](../runtime/transfers.md#automatic-input-transfers),
which logs a warning.

## Gradients

Nearest backward sums cotangents for every output selecting an input position.
Bilinear backward reuses the forward's working-type coordinates, fractions and
edge clamping. Spatial weights are multiplied before the cotangent, including
zero-weight products; a zero weight does not mask a NaN cotangent. Contributions
to clamped duplicate neighbors are summed. CUDA, HIP and Vulkan full identity resizes
copy the cotangent.

Each input gradient gathers output contributions in row-major order without
atomics or a gradient scratch image. This is a serial correctness reference,
not a large-image throughput implementation. Empty output yields explicit zero
input gradients.

Both direct JVP modes resize the actual direction using the saved output size
and alignment. Graph VJP records the actual seed and geometry, retaining nonleaf
history without a dependency on the original pixel values. Its JVP applies the
same adjoint to the new direction; its VJP applies the original forward resize
to the new cotangent. Swapping input/output sizes is not a resize adjoint.
These rules close under further derivatives, with unchanged fraction rounding
and endpoint branches. Integer/narrow, mixed-cotangent and coordinate/size
derivatives remain unsupported. See [backward coverage](backward-coverage.md).

## Antialiased bicubic

`spatial::resize_bicubic2d_aa(&image, [height, width]).await` accepts NCHW F32, F64 and U8 tensors
and returns independent dense storage on their current owner. Its convention
is fixed: half-pixel coordinates (`align_corners=false`), Keys cubic `a=-0.5`,
antialiasing enabled, and truncated/renormalized support at image boundaries.
Floating output is not clamped; cubic negative lobes can overshoot the input
range. Narrow floating and encoded inputs, capture and coordinate derivatives
are rejected.

The implementation prepares sparse coefficients for each axis on the host,
uploads this metadata to the selected owner, and runs width then height passes.
Pixel payloads remain on their owner. The intermediate has shape
`[N, C, input_height, output_width]` when both dimensions change. Unchanged
axes are skipped; a full identity still copies the image. Empty outputs avoid
coefficient preparation and numerical launches.

| Input | Arithmetic |
| --- | --- |
| F32/F64 | Working-type weights and sequential FMA accumulation on CPU, CUDA, HIP and Vulkan |
| U8 | F64 coefficient preparation, per-axis I16 quantization, checked I32 accumulation, rounding and saturation after **each** axis |

U8 intentionally keeps ATen CPU-style fixed-point semantics on all four backends.
Torchvision CUDA instead resizes converted floating pixels and rounds once at
the end; those two integer contracts are not interchangeable.

F32/F64 graph VJP gathers with the sparse transpose of the same coefficients,
in reverse axis order, without atomics. Direct/recorded JVP applies the forward
linear map. Retained adjoints close under further derivatives, and empty-output
VJP returns a connected zero gradient. U8 has no floating derivative.

The original ATen reference driver can prepare CPU and CUDA answers:

```sh
.venv-test-references/bin/python clumsy-tensor/tests/bicubic_reference.py \
  clumsy-tensor/tests/fixtures/generated/bicubic
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-tensor \
  --no-default-features --test bicubic -- --include-ignored --nocapture
.venv-test-references/bin/python clumsy-tensor/tests/bicubic_reference.py \
  clumsy-tensor/tests/fixtures/generated/bicubic --device cuda:0
source tools/cuda-env.sh
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-tensor \
  --features cuda --test bicubic -- --ignored cuda_reference --nocapture
```

CUDA floating references are device-matched except where the upstream AA
kernel explicitly rejects a downscale because it exceeds shared memory. The
recipe reports that limitation and records a CPU oracle for that case; it does
not claim a CUDA reference pass. U8 always uses the canonical CPU oracle.
The tests cover finite forward values, gradients, JVP, retained adjoints,
strided inputs, empty work, bounds and independent storage. HIP follows the
shared implementation but has not been qualified by this reference recipe.
