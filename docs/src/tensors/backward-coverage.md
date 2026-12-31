# Backward coverage

Create F32/F64 leaves with `with_grad()`. The expanded
reference operations below preserve their value gradients on CPU, CUDA and HIP.
They use detached `backward` or `GradStore::accumulate`; unsupported graph-building backward
fails before gradient accumulation. Full integer/narrow/encoded family training
and captured backward are not implied. Floating leaf contracts and the typed CPU
unary extension are described separately in
[autograd](autograd.md#cotangent-precision). The selected
[FP8 FMA/F32 and frozen-Q8 input-gradient paths](precision-contracts.md) have
their own explicit precision contracts; they do not train packed codes.

These operations use the same producer and gradient sink as downstream custom VJPs
and checkpoint replay. Their local rules declare derivative-mode support; there is
no separate spatial or indexing backward engine. A common protocol does not widen
the numerical signatures or higher-order coverage listed here. This chapter
explains what each rule computes; the
[capability page](../features/clumsy-tensor.md#differentiation) tabulates the
element types and derivative modes every operation admits.

Deterministic same-owner checkpoint regions support graph VJP, both direct JVP
modes and automatic Taylor replay over matching dense domains. Replay uses distinct port identities and
the ordinary walkers with local cut points; original nonleaf, seed and direction
histories survive for later derivatives. Every reachable region is prepared once
for strict mode preflight, including inactive interiors. First-order replay
keeps its mixed-cotangent contracts; automatic RNG/state replay remains
separate. See
[checkpointing](checkpointing.md) for the full contract and memory tradeoff.

## Elementwise values and reductions

BF16 Tensor add, subtract, multiply, divide, maximum, minimum, `clamp` and `where_cond` support
first-order BF16 or F32 gradients. Mixed parents receive their own declared
gradient dtype after broadcast reduction. For native BF16 scalar operations,
see [unary derivatives](../kernels/unary-backward.md).

| Operation | Local rule |
| --- | --- |
| `abs` | Multiply the seed by a fixed sign: -1 below zero, +1 above zero, +0 at signed zero or NaN. |
| `relu` | Select +0 for input <= 0; otherwise return the actual seed, including for NaN input. |
| `sign`, `ceil`, `floor`, all `round` modes | Return constant +0, independent of input/seed values and history. |
| `erf` | Multiply by `2 / sqrt(pi) * exp(-x*x)`. |
| `normcdf` | Multiply by the standard normal density. |
| `elu(alpha)` | Multiply by one for `x >= 0`, otherwise `alpha * exp(x)`. Alpha is a fixed scalar. |
| `affine(mul, add)` | Multiply by the saved scalar multiplier; no scalar-parameter gradient. |
| `where_cond` | Route the cotangent to the selected value branch, then reduce its broadcast axes. |
| `clamp(&min, &max)` | First-order only. Route endpoint ties to the input, crossings to the active bound, and reduce to each operand shape. See `Tensor::clamp` for equal and reversed intervals. |
| `maximum`, `minimum` | Route to the winning value; split equally between equal Tensor arguments. |
| `min`, `max` and their `operation::reduction` target-shape forms | Divide the cotangent equally among values matching the selected extreme. |
| Real `to_dtype` | Convert the cotangent to the input's declared gradient dtype. This differentiates the real cast, not discrete rounding. |

The six piecewise unary operations support matching F32/F64 and CPU
DECIMAL128/DECIMAL512 graph VJP and both JVP modes. Abs and ReLU keep their fixed input decision and
the applicable seed/direction history; sign and rounding have no seed dependence.
Abs still multiplies by its numeric factor, so a zero factor with a nonfinite
seed produces NaN and a negative finite seed can produce -0. ReLU's inactive
branch and the constant-zero rules instead select +0. Promoted narrow terminal
rules remain first-order. The [shared numerical rule owners](autograd.md#shared-numerical-derivative-rules)
define these conventions and their continuation.

Floating-point extrema propagate NaNs. Reduction VJPs divide by the number of equal
winners, then multiply by the numeric equality mask; a NaN output has zero equal
winners and produces NaN gradients throughout its bucket. Equal signed zeros and equal
infinities share a gradient just like equal finite winners. A constant Tensor
argument still participates in the joint tie rule; its gradient is simply not
requested. Empty gradient domains stay empty.

On CPU, F32, F64, DECIMAL128 and DECIMAL512 support graph-producing VJPs
and direct JVPs for same-type extrema and real casts between these types.
Extrema retain fixed winner masks and equal tie shares.
Reduction JVPs select winning directions, sum them, then divide by the count,
matching PyTorch's operation order rather than dividing before summation.
NaN buckets have NaN tangents but zero derivatives with respect to their masked
directions. Empty F32/F64 reductions have zero tangents and derivatives.
Decimal min/max [reject empty buckets](operations.md#reductions-and-row-access).
Same-shape reductions retain the sum
API's identity behavior, including a selected negative-zero direction.
Actual seeds and directions retain their history; masks and tie decisions do not.
The cast extension applies to F32, F64, DECIMAL128 and DECIMAL512 primals with
matching cotangents; existing narrow/mixed first-order casts do not acquire higher-order admission.

Selection uses the mask rather than multiplication by a numeric zero. A nonfinite
cotangent in an inactive branch therefore does not contaminate that branch's
gradient. This does not erase an invalid earlier operation elsewhere in the graph.
Comparisons, argmin and argmax return untracked integer results; they define no
gradient for the discrete mask/index decision. Casting a tracked float to an
integer, narrow float or encoded value still requires a separate explicit policy.

```rust
use clumsy_tensor::{Result, Tensor};
use clumsy_tensor::autograd::{backward, BackwardMode};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[-2.0f32, 1.0, 3.0], &[3])?.with_grad()?;
    let zero = Tensor::from_slice(&[0.0f32], &[])?;
    let loss = x.gt(&zero).await?.where_cond(&x, &zero).await?.sum(.., false).await?;
    let gradients = backward(&loss, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f32>()?, [0.0, 1.0, 1.0]);
    Ok(())
}
```

## Indexed and sorted values

`index_select` and `gather` sum repeated-read cotangents. `scatter_add` and
`index_add` differentiate all non-sentinel source occurrences and preserve the
base contribution. Overwrite `scatter` differentiates only the last write to
each selected destination; it zeros those positions in the base gradient.
Sentinels contribute zero and indices receive no gradient. All accumulation
is deterministic and atomics-free, including gather with a smaller off-axis domain.

All five indexing operations additionally support matching F32/F64
graph-producing VJPs, qualified on CPU. The vector-index pair reverses to one
another; gather and overwrite scatter record their existing linear adjoints and
transpose through checked gather/scatter. Additive updates retain the actual
seed as the base contribution. Smaller gather domains, scatter last writers and
saved index revalidation remain intact through later reverse orders.

Sorted values use the saved permutation: F32/F64 support retained graphs, and
BF16 supports first-order reverse mode only. Index outputs are untracked.
Matching F32/F64 sorted-value graph VJPs inherit gather's recorded adjoint.
See [sorting](sorting.md#gradients-and-unsupported-paths) for cotangent
precision, tie behavior and supported derivative modes.

```rust
use clumsy_tensor::{Result, Tensor};
use clumsy_tensor::autograd::{backward, BackwardMode};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let base = Tensor::from_slice(&[10.0f32, 20.0, 30.0], &[3])?.with_grad()?;
    let source = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3])?.with_grad()?;
    let indices = Tensor::from_slice(&[2u32, 0, 2], &[3])?;
    let output = base.scatter(&indices, &source, 0).await?;
    let gradients = backward(&output, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&source)?.unwrap().as_slice::<f32>()?, [0.0, 1.0, 1.0]);
    assert_eq!(gradients.get(&base)?.unwrap().as_slice::<f32>()?, [0.0, 1.0, 0.0]);
    Ok(())
}
```

## Convolution and spatial values

| Operation | First-order rule |
| --- | --- |
| Conv1D/Conv2D and both transposed convolutions | Input and weight adjoints of the saved grouped, padded, strided/dilated geometry; frozen weights still permit input gradients. |
| Average Pool2D | Distribute each cotangent by window area; sum overlapping contributions. |
| Maximum Pool2D | Route to the forward winner: first equal maximum, or last NaN in the window. |
| Nearest resizing | Sum output cotangents selecting each input pixel. |
| Bilinear resizing | Distribute through the actual coordinate/fraction/endpoint branches. |
| Antialiased bicubic resizing | Gather with the sparse transpose of the prepared axis coefficients, in reverse pass order. |
| 1D/2D im2col and col2im | Apply the saved configuration's transpose operation; no coverage-count normalization. |

The [capability page](../features/clumsy-tensor.md#spatial) lists the element
types each rule admits. Checkpoint compositions retain the
[region contract](checkpointing.md#region-contract).
Original strided operands are retained;
returned gradients are dense logical values. Broadcasts and semantic permutations
use their existing adjoints. Max-pool ties select one winner rather than sharing
as extrema reductions do. Sizes, integer indices/masks, and configuration scalars
are not trainable values. Matching F32/F64 image columns, average/maximum pooling and all three
resize modes support graph VJP, direct JVP and graph-producing JVP, including
their recorded adjoints. Actual seed/direction history survives zero values and
empty domains; coordinates, window geometry, winner decisions and interpolation
branches are fixed. Max-pool's selected map copies the chosen direction while its
adjoint preserves ordered overlap sums. Retained detached source values are not
snapshots and must remain unchanged throughout derivative reuse.
All four convolutions also support matching F32/F64 graph VJP and both JVP modes.
Ordinary CPU Conv1D supports the same rules for DECIMAL128 and DECIMAL512.
Their input/weight adjoints form a closed bilinear family with the original
configuration. Actual opposite-operand and seed histories preserve mixed Hessian
terms; target geometry alone introduces no graph edge.
Convolution and max pooling also support first-order F16 with F32 cotangents
and BF16 with BF16 or F32 cotangents. Encoded/QAT/STE and captured backward
remain separate.

CPU F32/F64 derivative compositions are covered by `jvp_spatial`, `jvp_maxpool`
and `jvp_convolution`. CUDA/HIP reuse the shared rules.

The native backward kernels use deterministic per-destination gathers/sums without
atomics. Resize backward examines output pixels for each input pixel; this is
reference coverage, not a performance-tuned large-image algorithm. Columns reuse
existing extraction/folding kernels rather than adding duplicate numerical bodies.

The complete [spatial_training.rs example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/spatial_training.rs) trains a convolution through ELU, bilinear resizing,
extraction/folding, average pooling and class loss using explicit gradient steps:

```sh
cargo run --locked -p clumsy-tensor --example spatial_training
```

Select CUDA/HIP with the corresponding Cargo feature and `CLUMSY_DEVICE` after
building the matching images. This example does not add an optimizer API.

## Saved values and costs

Saved operands and configurations use the existing local Tensor owners. Do not
mutate them between forward and backward. Repeated operand positions accumulate
separately, and `GradStore::reset()` retains its reusable leaf buffers.

The unary rules above write through the existing shared unary VJP traversal.
Selection, extrema and casts compose existing native operations; this is not a
promise of one fused gradient kernel or zero temporary allocations. No numerical
payload is silently downloaded for a CPU backward fallback. See [autograd](autograd.md)
for graph lifetimes, mutation obligations and the distinction between zero and
unrequested gradients.

The nonsmooth conventions are explicit API choices, not a claim that every
framework chooses identical edge behavior. See the external
[autograd mechanics reference](https://docs.pytorch.org/docs/stable/notes/autograd.html#gradients-for-non-differentiable-functions).
