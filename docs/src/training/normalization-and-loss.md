# Normalization, class loss, and dropout

These resident Tensor operations run on CPU, CUDA and HIP. Cross-entropy uses
F32 or F64 throughout, including its first-order gradients. Softmax, LayerNorm
and RMSNorm take F32, F64 or BF16; BF16 is first order only.
Track inputs or parameters with `with_grad()`; inference does not need tracking.

## Normalize the last axis

| Operation | Per-row calculation |
| --- | --- |
| `x.softmax(-1)` | Subtract the maximum, exponentiate, and divide by the sum. |
| `normalization::layer_norm(&x, &weight, &bias, eps)` | Normalize by the row mean and population variance, then apply per-column weight and bias. |
| `normalization::rms_norm(&x, &weight, eps)` | Multiply by `rsqrt(mean(x*x) + eps)`, then apply per-column weight. |

Import `clumsy_tensor::operation::normalization`. Normalization is not a method on
`Tensor`: `RmsNorm { eps }` and `LayerNorm { eps }` implement the public
`TensorOperation` interface and execute through `operation::invoke`. Their inputs
explicitly include the weight and, for LayerNorm, bias. The convenience functions
above prepare inputs using the existing transfer policy before invoking that same
operation. Kernels, numerical policy and derivative formulas are shared, not
reimplemented by a second dispatcher.

`x.softmax(dim)` accepts positive and negative axes through `Dim`. Use `-1` or
`D::Minus1` for the last axis. A non-last axis is packed for the same row kernel,
then restored to its original position.

For a model, use parameter-owning `clumsy_nn` modules instead:

```rust
let input_norm = clumsy_nn::rms_norm(hidden_size, eps, variables.pp("input_layernorm")).await?;
let post_norm = clumsy_nn::layer_norm(hidden_size, eps, variables.pp("post_norm")).await?;
let tokens = clumsy_nn::embedding(vocab_size, hidden_size, variables.pp("embed_tokens")).await?;
let hidden = tokens.forward_single(&token_ids).await?;
let hidden = input_norm.forward_single(&hidden).await?;
```

With `clumsy_nn::Module` in scope, these have the same typed forward interface as
`Linear`. Factories own `"weight"`/`"bias"`, shapes and initialization; `VarBuilder`
only supplies named state. Norm scale defaults to one, LayerNorm bias to zero, and
embedding tables to standard-normal initialization. Explicit builder overrides
win, and checkpoint-backed builders never initialize missing state. `NormConfig`
and `EmbeddingConfig` describe construction for registered model recipes.

`Embedding` appends its feature dimension to the integer input shape and delegates
lookup to `index_select`, including its maximum-integer zero sentinel and
duplicate-read gradients. It does not add padding, sparse gradients or indexing
capture. Constructors retain shared parameter identity and the existing residency
group interface. The generic `clumsy_nn::builtin::TensorOp<Op, N>` adapter also
binds parameter-explicit custom operations to module recipes without adding a
Tensor method; normalization capture replays through this adapter.

Inputs need a last axis; parameters are vectors of that axis length and have the
same dtype and concrete owner. Supported strided inputs/parameters are made dense;
their copy, permutation and broadcast adjoints remain connected. There is no
implicit dtype conversion; cross-owner transfer requires explicit opt-in, and
direct `operation::invoke` requires a single owner. Choose finite nonnegative epsilon
for ordinary use. Epsilon is converted to the input dtype; singular/nonfinite
arithmetic follows the existing floating-point formulas, not an automatic clamp.
For example, softmax of an all-negative-infinity row produces NaNs, not zeros.

Softmax differentiates its saved output. LayerNorm retains the forward mean and
reciprocal stddev as two scalars per row; RMSNorm recomputes its row statistics.
Both calculate input gradients by row and weight gradients by column. Bias
gradients use the existing sum reduction.
Only unrequested operand gradients are omitted; a numerical zero does not bypass
arithmetic. Repeated tracked operands receive all their contributions.
CPU/CUDA/HIP LayerNorm uses one-pass Welford statistics. Vector loads and physical
row/block partitions select execution schedules; the scalar numerical-policy
setting does not select another normalization algorithm. Backward and forward
AD consume the saved forward statistics, preserving the affine derivatives even
when physical partitions round differently. LayerNorm's final affine multiply-add
is fused.

Direct `jvp` and `jvp_graph` support matching F32/F64 inputs. Softmax uses its
saved probability output. For normalization, the input direction passes through
the normalization Jacobian before multiplication by the weight; weight and bias
directions add their own terms. A bias-only direction does not read input or
weight values, and a weight-only direction does not read the primal weight.
LayerNorm graph tangents attach live analytic derivatives to the saved forward
statistics. Its forward-AD rule explicitly centers the input direction before
differentiating variance, following PyTorch's operation sequence rather than
assuming the rounded centered inputs sum to zero. RMSNorm rebuilds its mean-square
and rsqrt graph. Both retain input/weight cross derivatives and direction history.

An empty input has an empty input gradient. With no rows and a nonempty parameter
vector, parameter gradients are initialized to zero. These nonempty gradient
outputs still need an executable kernel; they are not an empty-dispatch shortcut.

## Cross-entropy from logits

Call `cross_entropy(&logits, &targets, dim, reduction)` with the class axis
`dim` and raw logits. Targets have the logits' shape without that axis. For
`[N, C]` logits use `-1` and `[N]` targets; for `[N, C, H, W]` use `1` and
`[N, H, W]` targets. Rank-one logits take a scalar target.

- `Reduction::None` returns one loss per target, with the targets' shape.
- `Reduction::Mean` returns the scalar mean over supervised targets.
- `Reduction::Sum` returns their scalar sum.

```rust
use clumsy_tensor::operation::loss::{cross_entropy, Reduction};
use clumsy_tensor::{Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let logits = Tensor::from_slice(&[2.0f32, 0.0, -1.0, 0.0, 1.0, 2.0], &[2, 3])?;
    let labels = Tensor::from_slice(&[0u32, 2], &[2])?;
    let loss = cross_entropy(&logits, &labels, -1, Reduction::Mean).await?;
    assert!(loss.as_slice::<f32>()?[0].is_finite());
    Ok(())
}
```

Targets can be U8/U16/U24/U32/I64. They must share the logits' execution owner
unless implicit transfer is explicitly enabled. The target dtype's maximum is
ignored, producing zero loss and gradient and excluded from the mean divisor.
Other targets must be nonnegative and less than the class count. There are no
class weights, smoothing, probability targets, or automatic softmax before this
operation. Pass raw logits, not probabilities.

The loss uses `(maximum - selected_logit) + log(sum(exp(logit - maximum)))`.
The shifted expression avoids losing the log term when all logits share a large
common offset. Backward multiplies `softmax - one_hot(target)` by each row's
cotangent. Labels are not differentiable. Empty and fully ignored batches have
a zero sum, a NaN mean and zero logits gradients. Nonempty batches require at
least one class.

On Vulkan SPIR-V, keep logits and targets on one device. All three reductions
support first-order logits gradients; see the [device limits](../backends/wgpu.md#supported-execution).
The class validator scans nonempty labels on their owner. On CUDA, HIP and
Vulkan it waits for one eight-byte status, not the labels or logits. Mean
also uses checked indexing to count supervised targets.

On CPU, CUDA and HIP with matching F32/F64 gradients, all three reductions support graph-building
backward, joint Hessian-vector products and repeated differentiation. The first
backward still uses the fused class kernel. Its recorded derivative reuses the
shared softmax rule and a unit-seed class gradient, retaining the original
cotangent's history and later seed/logit cross terms. Mean loss keeps full scalar
division by the supervised row count. These graphs use ordinary operations; they do not
promise a single launch for a whole derivative or finite higher derivatives for
nonfinite logits. Fixed-replay dropout can compose with these loss graphs.

Direct JVP contracts the unit-seed class gradient with the logits direction.
The recorded fused backward also has a joint logits/seed tangent, so graph
gradients continue through forward-over-reverse HVPs and repeated JVP/VJP.
A seed-only tangent uses the incoming seed direction without reading the old
seed value, including when that old value is zero or nonfinite. Labels remain
nondifferentiable. An empty mean tangent follows the same `0/0` arithmetic as
the empty mean value; its input derivatives are empty.

## Dropout with explicit replay

`Rng::dropout(&input, probability)` returns `(output, DropoutReplay)`. It uses
inverted dropout: retained values are multiplied by `1 / (1 - probability)`.
F32/F64 retain their arithmetic dtype. F16/BF16 multiply in F32 and round once
to the input dtype. Their cotangents use F32; F64 inputs use F64 cotangents.
On [WGPU](../features/clumsy-tensor.md#random-numbers), first-order backward
replays the saved stream on the cotangent. F16/BF16 training needs the F32
dropout entry as well as the input's entry. F64 needs native shader support.

```rust
use clumsy_tensor::{Result, Rng, Tensor, bytes::to_le_bytes};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2])?;
    let rng = Rng::new(42);
    let (output, replay) = rng.dropout(&input, 0.25).await?;
    assert_eq!(rng.position(), 1);
    assert_eq!(to_le_bytes(&output).await?, to_le_bytes(&replay.apply(&input).await?).await?);
    assert_eq!(rng.position(), 1);
    Ok(())
}
```

The descriptor retains the seed, stream, element count and probability, not a mask
Tensor or device pointer. `replay.apply(&tensor)` accepts the same element count
in any shape and consumes no random stream. Backward applies that exact mask and
scale to its cotangent without advancing the RNG. On CPU, CUDA and HIP, detached
backward writes directly into [gradient storage](../features/clumsy-tensor.md#random-numbers).
Application-managed recomputation can keep the descriptor and replay it directly.

Matching F32/F64 dropout on those three backends supports graph-building backward.
The saved mask and scale are fixed; the actual cotangent retains its history for seed
derivatives and later chain-rule terms. Each reverse order replays the mask,
so discarded NaN/infinite cotangents still contribute positive zero and no
new random stream is reserved. An isolated replay has a constant derivative;
use the explicit constant-output policy to continue its zero higher derivatives.
Nonlinear compositions support nonzero Hessians, including joint training-loss
HVPs and further seeded derivatives. This does not differentiate the probability
or sampling decision, or promise one kernel launch for a whole derivative.

Direct `jvp` and `jvp_graph` apply the saved replay to the actual input direction.
This also supports tangents of recorded dropout adjoints. Every order preserves
the saved stream and discarded-lane positive-zero branch; no RNG reservation is
made by differentiation. Input-dependent and numerical-zero directions retain
their history in graph mode, under the functional JVP fixed-direction convention.

The mask uses Clumsy's indexed Philox4x32-10, with four words per counter for all
dtypes. For logical element `i`, the counter is `i / 4` and lane is `i % 4`.
Drop a word when `word / 2^32 < probability`; the implemented integer threshold is
`ceil(probability * 2^32)`. Thus probability is represented on a 32-bit grid and the
mask is independent of launch geometry and dtype. This is **not** a claim of
cuRAND/PyTorch mask compatibility. Arithmetic follows each dtype's own rounding.

Probability must be finite and in `[0, 1]`. Zero returns an identity handle.
One returns positive zeros without reading input values, including NaNs/infinities.
Neither endpoint nor an empty input advances RNG state. A nonempty interior
probability reserves one stream after validation and allocation; a failed kernel
submission may consume that reservation. Cloned RNGs share reservation order.
Dropout has no hidden training flag: evaluation should skip the call.

## Gradient and execution limits

Softmax, LayerNorm and RMSNorm support matching F32/F64 graph-producing backward,
including second-order input/weight derivatives and repeated differentiation
through supported compositions. The shared reverse row expressions preserve the
scalar reciprocal stddev and full-division policy for means. LayerNorm graph mode
uses the retained forward statistics and records their analytic mean/variance
derivatives; it does not differentiate the Welford implementation's
rounded intermediate operations. RMSNorm statistics use ordinary primitive
operations. The terminal first-order path retains its two-scalar row statistics.
Graph paths create additional intermediate values, without a launch-fusion promise.

BF16 affine LayerNorm promotes values, scale and bias to F32, performs the
shared affine LayerNorm operation, then rounds the result once to BF16. Its
first-order reverse pass supports independently declared BF16 or F32 input,
scale and bias cotangents. BF16 normalization does not support graph-producing
backward or JVP. RMSNorm retains its separate rounding boundary before the
learned scale multiply.

Class-index cross-entropy supports graph-building backward
with matching F32/F64 gradients, including joint model Hessians. Dropout also
supports matching F32/F64 graph-building backward and retains reusable terminal
`GradStore` accumulation. Nontrivial F16/BF16 dropout keeps F32 first-order
cotangents; graph-building backward rejects those narrow nodes before accumulation.
Saved inputs, parameters and labels
retain the existing [forward/backward mutation contract](../tensors/autograd.md#caller-managed-update-ordering):
do not mutate them until backward finishes. No snapshot is created.

The direct row, loss and dropout JVP fixtures qualify CPU F32/F64. They cover
analytic joint derivatives, finite differences, adjoint identities,
forward-over-reverse HVPs, and fourth-order normalization/dropout/loss
composition. Functional JVP still requires dense matching F32/F64 and rejects
execution inside capture.

LayerNorm and RMSNorm capture one typed operation with epsilon configuration and
explicit parameter inputs. Their replay factories are registered by
`ModuleRegistry::with_builtins`. Cross-entropy and dropout still reject capture.
Forward capture, including softmax, does not imply captured backward.
Dropout replay here is ordinary explicit mask recomputation, **not a
CUDA graph seed table**. Encoded tensors remain unsupported. Dropout replay does
not enable automatic RNG-preserving checkpointing.

CPU/CUDA/HIP reductions use the shared cooperative row tree. This is not
model-level fusion.
Backward creates temporary gradients in addition to persistent GradStore storage;
the two-scalar row statistics are not an allocation-free claim.

Run the complete classifier with normalization, dropout, loss and parameter updates:

```sh
cargo run --locked -p clumsy-tensor --example normalized_classifier
CLUMSY_DEVICE='cuda(0)' cargo run --locked -p clumsy-tensor --features cuda --example normalized_classifier
CLUMSY_DEVICE='hip(0)' cargo run --locked -p clumsy-tensor --features hip --example normalized_classifier
```

Source: [normalized_classifier.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/normalized_classifier.rs).

Native owners need current data, reduction and arithmetic images. See
[HIP image generation](../backends/hip.md) and [CUDA](../backends/cuda.md).
Source contracts: `clumsy-kernels/reduce/src/backward.rs`,
`clumsy-kernels/reduce/src/cross_entropy.rs`, `clumsy-kernels/data/src/dropout.rs`,
and the [indexed RNG](../models/initialization.md). External operation references:
[LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html),
[cross-entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html),
and [dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html).
