# Scaled FP8 storage

Scaled FP8 stores raw FP8 codes with F32 decode multipliers. Weight scales are
positive and finite; full-row activation scales also permit zero. Tensorwide
E4M3FN/E5M2 and shape-aware E4M3FN share the encoded Tensor, Linear and
[persistence contracts](quantization.md). Plain dense FP8 dtypes remain unscaled.

## Per-tensor storage

Plain `F8E4M3FN` and `F8E5M2` tensors remain unscaled. `quantized::with_fp8_scale(&plain, scale)`
copies their bits into one allocation containing a fixed 16-byte header: a
little-endian F32 decode scale followed by 12 reserved bytes, zeroed by writers.
The allocation and FP8 payload base are both at least 16-byte aligned. It handles
strided/nonzero-origin inputs without dequantizing or reading their payload back
to the host.
Scale 1 preserves ordinary FP8 values; checkpoint adapters must explicitly
convert reciprocal-scale conventions to this decode multiplier.

```rust
use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_tensor::{quantized, Tensor,F8E4M3FN,Fp8Scale,Result};
# clumsy_runtime::block_on(async {
let plain=Tensor::from_slice(&[F8E4M3FN::ONE;15],&[3,5])?;
let imported=quantized::with_fp8_scale(&plain, 0.5).await?;
assert_eq!(imported.storage().num_bytes(),16+15);
let source=Tensor::from_slice(&[0.5f32;15],&[3,5])?;
let encoded=quantized::quantize_with::<ScaledF8E4M3FN>(&source, Fp8Scale::AbsMax).await?;
# Ok::<(),clumsy_tensor::Error>(())
# })?;
# Ok::<(),clumsy_tensor::Error>(())
```

`ScaledF8E4M3FN` and `ScaledF8E5M2` use one-byte payload blocks and a positive
finite F32 scale. Reconstruction is `scale * decode_fp8(code)` in F32 before
rounding to the selected F32/F16/BF16 working dtype. Import preserves all payload
bits, including signed zeros and nonfinite FP8 codes. Encoding rejects nonfinite
source values and uses round-to-nearest-even with finite saturation.
`Fp8Scale::Value(scale)` selects an explicit scale; `AbsMax` fits it through the
existing device reduction and prepares the header on the same execution owner,
without reading the peak back to the host. Zero/empty tensors use
scale 1. The header's size never varies with the scale or shape. Payload lengths
are not padded; wide loads must still respect view/row alignment and tail bounds.
Bounded checkpoint export aligns each shard's payload base (including the file's
length prefix) and starts another shard when needed to preserve payload alignment.
Save/reload copies encoded bytes into aligned storage.

Ordinary quantized MMVQ/MMQ consumers read this representation without a full
dequantized weight allocation and preserve dense activation precision. Explicit
FP8 matrix computation is available separately, as described below. Native
storage need not match NVIDIA BLAS layouts; vendor repacking is not required by
the custom kernel. NVFP4 is not implemented.
Encoded NN save/load preserves header and payload together through the existing
U8 checkpoint representation.

## Block-scaled E4M3FN

`QuantizedFormat::BlockScaledF8E4M3FN(Fp8BlockLayout)` uses the native identity
`fp8.e4m3fn.block-f32.v1`. Its descriptor retains the original physical rows,
columns and row/column grouping across logical views. One allocation contains a
32-byte geometry header, row-major FP8 codes, zero alignment padding and a
16-byte-aligned F32 scale grid. Weight cells cover 128 rows by 128 columns, or
one row by 32 columns for imported MXFP8 weights. K128 activation cells cover
one row by 128 columns. Decoding selects the scale from the original physical
coordinates, including after transpose or slicing.

`quantized::quantize_fp8_blockwise(&weight).await?` encodes a dense rank-two matrix.
`quantized::quantize_fp8_groupwise(&activation).await?` groups the last dimension of a
dense tensor with matrix rank. Weight fitting evaluates `(1.0 / amax) * 448.0`,
multiplies values by that multiplier, and stores its reciprocal. Activation
fitting evaluates `amax / 448.0` and divides values by that scale. These F32
operation sequences are intentionally distinct. A weight cell whose multiplier
is not finite, which is a peak under `448 / f32::MAX` (about `1.3e-36`), uses
the activation sequence for that cell. Both use nearest-even,
finite-saturating E4M3FN conversion. Zero cells use scale one and preserve the
input zero's sign; nonfinite inputs or unrepresentable positive scales are
rejected. Native encoding supports tail cells.

`quantized::with_fp8_block_scales(&plain, &scales).await?` imports detached rank-two E4M3FN
codes and a same-owner F32 grid of shape `[ceil(N/128), ceil(K/128)]` without
requantization. Supplied scales are decode multipliers. `quantized::fp8_block_parts(&weight).await?`
returns the original code bytes and F32 grid for a complete original matrix.
The supported external checkpoint schema is described in
[HF block-scaled FP8 loading](../models/quantized-models.md#load-hf-block-scaled-fp8-weights).
See the [model numerical qualification](../models/quantized-models.md#numerical-parity-and-perplexity)
for the current strict HF logit-parity failure and the much smaller measured
perplexity difference. Kernel arithmetic and model-quality results are separate
contracts.

### Imported 1x32 weights

`Fp8BlockLayout::new(rows, columns, Fp8Grid::Row32)` describes one F32 decode scale
for each group of 32 consecutive codes in a physical weight row. The
[compressed-tensors MXFP8 adapter](../models/quantized-models.md#load-compressed-tensors-mxfp8-weights)
preserves E4M3FN payload bytes and expands E8M0 exponent bytes exactly to F32.
The native layout also supports tail groups; the external checkpoint contract
requires K divisible by 32. `Fp8Grid::Row128` selects K128 activation groups;
`Fp8Grid::Cell128` selects 128×128 weight cells.

These weights use ordinary encoded `matmul`: activations remain dense, and
decoded weights use the selected BF16/F16/F32 working dtype. BF16/F16 execution
therefore retains W8A16 semantics. BF16 activations with BF16 weight
reconstruction select fused decode and BF16 matrix tiles when M is at least 16,
K is at least 64, and both operand K strides are one. The shared CPU/CUDA/HIP
body rounds decoded weights to BF16 before matrix multiplication, accumulates
in F32 and narrows the output to BF16 once. Native matrix reduction order can
differ from the subgroup and dense reductions. Other dtype combinations and small
M use the MMVQ and MMQ entries, which also consume the codes and scale grid
without a dense weight copy. A contraction shorter than 64 values, or with a
nonunit K stride in either operand, has no entry: the weight decodes once and
the dense product multiplies its values, and that copy lives only for the
product. Neither the native grid encoder nor `linalg::scaled_mm` accepts 1x32 weights,
and `QuantizedFormat::supports_encode()` is `false` for that layout:
Clumsy does not provide an MXFP8 quantizer or native MXFP8 W8A8 acceleration.

For complete groups, E8M0 checkpoint storage uses 1.03125 bytes per weight before
file metadata. Native storage uses 1.125 bytes per weight, plus the 32-byte
geometry header and alignment padding, because each group scale expands from
one byte to four. Native tail groups retain a complete F32 scale.
Native save/load retains the 1x32 geometry and its weight-only Linear policy.

### Full-row activation scales

`quantized::quantize_fp8_rowwise(&activation).await?` encodes each complete last-dimension
row of a dense F32/F16/BF16 tensor with matrix rank. It uses the same shape-aware
storage with `Fp8Grid::FullRow`: the archive and native header store row group
one and column group zero for one F32 scale per complete physical row. The explicit zero
column group distinguishes this policy from K128 grouping even when K is 128.
Legacy descriptors that omit the column group still mean 128.

The fitted scale evaluates `amax / 448` in F32, including zero. Quantization divides by
`max(scale, 1e-12)`, converts through F16 with round toward zero, then rounds to
E4M3FN with finite saturation. The original fitted scale is retained for decoding;
the denominator clamp does not replace it. Input values must be finite. Logical
views are copied contiguously before encoding, and subsequent decode views use
the original physical row coordinates. This policy supports tensorwide E4M3FN
weights from [HF tensorwide exports](../models/quantized-models.md#tensorwide-hf-weights).

## FP8 weight computation

`operation::linalg::scaled_mm(&activation, &weight, Fp8Scale::AbsMax)` explicitly quantizes dense
F32/F16/BF16 activations at the matrix boundary into the weight's E4M3FN or E5M2
format. `Fp8Scale::Value(scale)` supplies a positive finite decode multiplier.
The output keeps the activation dtype. Residual values and weights are not
mutated, and no full dense weight copy is created.

Tensorwide E4M3FN/E5M2 weights accept `Fp8Scale::AbsMax` or `Value(scale)`.
E4M3FN additionally accepts `DynamicRows`, which prepares the full-row activation
scales above. The 128x128 weight layout requires `Fp8Scale::DynamicGroups`, which
prepares independent activation groups of 128 columns. Imported 1x32 weights
use ordinary `matmul`; explicit FP8 activation policies for them are rejected.

```rust
use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_tensor::{quantized, Fp8Scale, Tensor};
# clumsy_runtime::block_on(async {
let input = Tensor::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?;
let dense = Tensor::from_slice(&[0.5f32, 1., -1., 2.], &[2, 2])?;
let weight = quantized::quantize_with::<ScaledF8E4M3FN>(&dense, Fp8Scale::AbsMax).await?;
let output = clumsy_tensor::operation::linalg::scaled_mm(&input, &weight.permute(&[1, 0])?, Fp8Scale::AbsMax).await?;
assert_eq!(output.dtype(), input.dtype());
# Ok::<(), clumsy_tensor::Error>(())
# })?;
# Ok::<(), clumsy_tensor::Error>(())
```

The shared kernel keeps operands as raw FP8 bytes through staging and matrix
loads. Each K32 product starts from zero. Scalar and full-row computation adds
those partials in F32 and applies `(sum * activation_scale) * weight_scale` once
at the end, selecting the activation row's scale for DynamicRows. Block
computation first folds up to four K32 partials into each K128
raw sum, applies that output element's activation and weight group scales, then
adds the scaled contribution to the F32 total. Output narrowing occurs once.
Native instruction reduction may differ from a scalar F32 dot product. The RHS
working decode dtype does not insert F16/BF16 weight rounding. Intermediate F32
overflow/underflow remains possible; scales are not multiplied together first.

The optional `cublaslt`/`hipblaslt` features prefer vendor GEMM when the matrix
layout, alignment, hardware and dtype combination qualify. The current adapter
accepts scalar scales on both operands; DynamicRows and 128x128 weight operands
use the shared kernel. Payload
and scale pointers are separate, and logical view offsets move only the payload
cursor. Unsupported cases use the custom kernel. Vendor F32 accumulation and scaling have their own
reduction/rounding behavior and need not be bit-identical to the custom K32
schedule. A vendor may combine the two scale multipliers: extreme scales can
underflow or overflow differently from the ordered custom epilogue. cuBLASLt
E5M2-by-E5M2 is unsupported and uses that fallback.

This arithmetic differs from ordinary `matmul`, which retains dense activations
and the selected weight reconstruction dtype. Tensorwide view and broadcast
support is unchanged. Block FP8 forward requires W.T physical matrix strides,
K-contiguous rows and a physical K origin aligned to 128 that remains within
its original row; batched offsets preserve whole physical rows. Dense activation
views are encoded contiguously. Ordinary decoding and the decoded-weight matmuls
used by backward retain arbitrary validated logical views. FP8 compute requires
one execution owner. CUDA SM89+ uses native FP8 matrix instructions when the
image's [PTX level](../kernels/alu-gemm.md#native-mma-policy-and-launch-tuning)
has them. HIP code objects compiled for gfx1200/gfx1201 wave32 with WMMA enabled
use native E4M3FN or E5M2 matrix operations with F32 accumulators. CPU, CUDA
images for an older processor or level, and other HIP targets/wave
configurations use the shared software matrix adapter. The HIP
native gate concerns the accumulator; F16/BF16 Tensor outputs still use the
F32 sum and final epilogue conversion. See the
[HIP matrix adapter](../backends/hip.md#fp8-matrix-adapter).

## Linear execution policies

`clumsy_nn::Linear` selects its default activation policy from the encoded weight
format. Native tensorwide E4M3FN/E5M2 weights use per-forward AbsMax on supported
owners and retain their weight-only fallback on CUDA devices below SM89, where
the FP8 path would run software atoms. A Placement
builder for an imported HF tensorwide checkpoint automatically selects
DynamicRows, including when used by `from_pretrained`. The 128x128 E4M3FN
weight layout uses DynamicGroups and requires the FP8 execution path; unsupported
owners fail rather than changing the activation arithmetic. DynamicRows and
DynamicGroups have no weight-only fallback, so on a CUDA device below SM89 they
run software atoms. Imported 1x32
weights select ordinary matmul with dense activations, including after native
state reload. Dense and other quantized weights retain their existing paths,
including a dense tied output head.
`layer.with_fp8_compute(scale)?` overrides the automatic activation scale for one
scaled-FP8 layer; `VarBuilder::with_fp8_compute(scale)?` applies the override to
scaled-FP8 Linear weights throughout a model without changing other weights.
Explicit FP8 policies require an FP8-capable execution owner; they do not fall back.

For training with dense canonical parameters, select
`with_fp8_training(format, activation_scale, weight_scale)` on the Linear or
VarBuilder. `format` must be `QuantizedFormat::ScaledF8E4M3FN` or
`QuantizedFormat::ScaledF8E5M2`. Every selected Linear weight must be dense BF16 or
F32; encoded weights and other dtypes fail construction. Each forward encodes the
current dense weight into a temporary FP8 operand, then calls `linalg::scaled_mm` with
the selected activation scale. The existing quantizer's identity straight-through
rule connects that temporary operand to the canonical dense weight. An optimizer
step updates the same dense parameter; the next forward prepares fresh FP8 bytes
and scale from its current value. Tied parameters retain their shared identity.

`Linear::with_fp8_block_training()` and `VarBuilder::with_fp8_block_training()`
select E4M3FN 128x128 weight cells and DynamicGroups activations. Each selected
weight must be a dense BF16/F32 canonical parameter. Every forward prepares a
temporary block-scaled weight from its current value; the existing identity STE
and optimizer retain the original parameter and tied aliases. The scalar
`with_fp8_training` API accepts AbsMax/Value and rejects DynamicGroups and
DynamicRows. Scale grids
are metadata, not trainable parameters.

Bias remains a separate operation in the output dtype. Explicit scale overrides
and dense-parameter training are construction-time choices, inherited by derived
builders and separate from serialized state and layer geometry. Selecting one
replaces the other; reapply an explicit override after loading. Automatic
encoded-weight dispatch and imported HF configuration need no caller override.
Imported HF tensorwide sources support `Placement::export` with `ExportRequest::HfFp8`, which retains
the configuration and physical tensors. Native Placement export and training
materialization reject these sources because native state does not preserve the
full-row activation policy. The training policy prepares FP8 operands
on every forward, including evaluation, and does not switch automatically with a
training flag. See [model construction and training](../models/quantized-models.md#fp8-model-execution)
for complete `from_variables` examples.

## Attention input conversion

`paged::sdpa_fp8` selects E4M3FN attention for any mixture of dense BF16/F32 and
tensor-scaled E4M3FN/E5M2 Q/K/V. It also selects this computation when every input
is dense. `paged::sdpa` routes to the same FP8 path when any operand is encoded;
its all-dense calls retain their existing BF16 behavior. Q must have BF16 or F32
logical dtype. The output uses that original Q dtype after BF16 output rounding.

Each dense input receives its own E4M3FN AbsMax encoding. An existing scaled
E4M3FN view keeps its payload, header, logical origin and strides. A scaled E5M2
view is read directly as `decode_e5m2(code) * source_scale` in F32; AbsMax and the
E4M3FN encoder consume those F32 values. The working decode dtype does not add
F16/BF16 rounding to this conversion. It uses partial maxima and a fresh E4M3FN
allocation instead of materializing a full dense reconstruction, and runs on
the source execution owner.

`Fp8PagedKv::attention` accepts the same query representations. Cache append
accepts mixed dense or scaled E4M3FN/E5M2 K/V and applies its independent
page-scale policy. See [scaled FP8 attention](paged-attention.md#scaled-fp8-attention)
for shapes, dtype constraints and page behavior.

## Logical gradients

Scaled-FP8 quantization supplies an identity straight-through
rule for logical values. BF16/F32 source gradients pass through the quantizer;
scale selection, scale growth and header bytes are stop-gradient metadata.
This does not supply a packed optimizer or gradients of code bits.
Plain-FP8 `with_fp8_scale` import requires detached inputs.

Ordinary encoded `matmul`, including imported 1x32 weights, has its separate
first-order logical-weight rule,
described in [quantized gradients](quantization.md#gradients-through-quantized-weights).
Explicit `linalg::scaled_mm` also supports first-order backward. Its graph parents are
the original dense activation and the original encoded RHS. It saves the actual
FP8 activation produced at the forward boundary as a primal value; it does not
replace the original activation's gradient parent with that detached copy.

For matrix inputs, let `A_fp8` and `W_fp8` denote the saved activation and encoded
weight reconstructed in F32 with their decode scales, and let `G` be the F32
output cotangent. The rule computes `dA = G @ W_fp8.T` and
`dW = A_fp8.T @ G`, then reduces broadcast dimensions to each original input's
shape. Both products use the existing encoded-weight consumer, without a full
dense reconstruction of either FP8 operand. Their reconstruction is F32 regardless
of an encoded Tensor's working decode dtype. Input cotangents may be BF16 or F32;
the output cotangent is F32. Empty outputs and zero-length contractions contribute
structural zero gradients.

This is an identity straight-through rule for logical values at the operands
used by the forward computation. Scale fitting, header bytes, FP8 code selection
and native accumulation/rounding have no separate derivative. Higher-order
derivatives are unsupported. `no_grad` avoids retaining the encoded activation
for backward.

The 128x128 block operands accepted by `linalg::scaled_mm` use the same saved-value rule
and F32 reconstruction. Transposing
a directionally scaled activation is supported by ordinary decoding; this does
not select an all-FP8 gradient GEMM. Both dense-parameter training policies retain
the original parameter producers through their temporary encoded operands.

The [paged FP8 path](paged-attention.md#scaled-fp8-attention) also has a
first-order logical Q/K/V rule. It retains the prepared E4M3FN operands for
backward and sends dense logical gradients to the original inputs through an
identity straight-through estimator, including when those inputs were dense or
E5M2. Scale fitting and input encoding have no separate gradient.

The dense-parameter `with_fp8_training` policy composes these existing rules with
the existing optimizer. It preserves dense BF16/F32 parameter ownership and uses
temporary FP8 operands; it does not introduce a separate QAT algorithm. Loaded
encoded checkpoint weights retain immutable storage. A tracked encoded
leaf can receive a dense logical gradient, but it is excluded from mutable
`VarStore::parameters()` and has no persistent packed-master/update path.

## Capture and backend boundaries

CPU, CUDA and HIP support the storage/codec surface.
Native graph capture can retain scalar AbsMax/Value FP8 scale preparation and encoding, with device
status reset and validation on every replay. A failed launch may still write
provisional output; callers must publish only after success.

SmolLM3's explicit `with_native_replay()` can retain the native scalar encoded-weight FP8
forward on CUDA/HIP, including activation scale preparation on each replay.
Its one-step inference graph updates tokens, positions and cache tables; it does
not capture backward or optimizer updates. See the
[model replay contract](../models/quantized-models.md#fp8-model-execution).
Block-scaled and DynamicRows native replay have not been qualified.

Forward-recipe capture records a separate logical recipe and still
rejects quantization, quantized matmul and explicit `linalg::scaled_mm`. Native inference
replay support does not change that boundary or provide a captured training step.
See [graph ownership](../design/graphs.md).

Paged FP8 attention and explicit FP8 matrix computation share the FP8 matrix
adapter. It selects native instructions on CUDA SM89+ images whose PTX level
has them and, for F32 accumulators, HIP gfx1200/gfx1201 wave32. An SM89+ image
at an older PTX level, other HIP configurations and CPU retain software
execution of the same matrix interface. A CUDA image for a processor below SM89
[exports neither paged FP8 attention nor the larger FP8 matrix tiles](../kernels/alu-gemm.md#native-mma-policy-and-launch-tuning).
Scalar and 128x128 FP8 Linear weights automatically select the activation
conversion boundary above. Imported 1x32 and other encoded Linear weights retain
their weight-only consumers. Dense Linear
weights use temporary FP8 operands with `with_fp8_training` or
`with_fp8_block_training`.
See [paged attention](paged-attention.md#scaled-fp8-attention) and
[model conversion and evaluation](../models/quantized-models.md).

## Focused checks

The CPU tests need no model checkpoint or native images:

```sh
cargo test --locked -p clumsy-tensor --no-default-features \
  --test scaled_fp8
cargo test --locked --release -p clumsy-tensor --no-default-features \
  --test fp8_matmul
cargo test --locked --release -p clumsy-tensor --no-default-features \
  --test fp8_training
cargo test --locked --release -p clumsy-nn --no-default-features \
  --test fp8_linear
cargo test --locked --release -p clumsy-transformer --no-default-features \
  --test fp8_model --test fp8_model_training
```

These files contain explicitly ignored CUDA/HIP cases for native execution;
the storage tests also cover encoder replay. The model tests use checked-in tiny
SmolLM3 fixtures. Native cases require the corresponding host feature and current
device images; a CPU pass does not qualify those paths.

`clumsy-nn/tests/fp8_vendor_training.rs` selects aligned FP8 Linear workloads and
requires a successful Lt enqueue around each isolated forward. It covers plan
reuse with fresh scale allocations, dense F32 canonical parameters, two AdamW
updates, and checked native inference replay. Select `cublaslt,vendor-math`
or `hipblaslt,vendor-math` on `clumsy-nn`, run the ignored native test,
and set `CLUMSY_DEVICE` and `CLUMSY_KERNEL_IMAGES`. The image set also needs
OPTIM's `clumsy_adamw_f32`. CUDA covers E4M3FN; HIP covers both formats on a
supported device. Enabling an Lt feature alone does not prove a shape reached Lt.

### Independent numerical reference

`clumsy-tensor/tests/fixture.py` generates bounded forward and first-order gradient
fixtures with PyTorch 2.13.0+cu130 and safetensors 0.8.0. It checks finite source
values, divides by the F32 decode scale, clamps to the format's finite range,
and casts to PyTorch's FP8 dtype. TF32 is disabled. F32 raw-codepoint products,
ordered scale multiplication and saved-rounded-operand F32 VJPs are recorded
with the exact versions, input values, code bytes and scale policies.

Install the [reference environment](../development/testing.md#generated-binary-fixtures)
once. The registered ignored test reads a fixed saved fixture; it never runs Python.

```sh
.venv-test-references/bin/python clumsy-tensor/tests/fixture.py
CLUMSY_DEVICE=cpu \
  cargo test --locked --release -p clumsy-tensor --no-default-features \
  --test fp8_reference -- --ignored --exact pytorch_cuda_fp8_reference --nocapture
```

The consumer checks exact encodings and the existing forward/gradient bounds
across both formats, fixed/AbsMax scaling, aligned/tail matrices and broadcast
batches. Native runs need the corresponding backend feature and current images.
The CUDA forward check uses the same condition-aware native accumulation bound
as `fp8_matmul`; F32-reference agreement is not a promise of bit-identical native
FP8 accumulation. The [model reference](../models/quantized-models.md#independent-model-reference)
keeps its different BF16 intermediate-cotangent contract explicit.

The `fp8_matmul_bench` example accepts a final `cuda` or `hip` backend argument
(default `cuda`). It measures prepared custom kernels and optional vendor GEMM
with hardware events, and reports full public-API timing separately. See the
[HIP invocation and timing boundaries](../backends/hip.md#fp8-matrix-benchmark).

## Execution performance

Checkpoint compatibility does not establish a speedup. Use
[`fp8_execution_bench`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/fp8_execution_bench.rs)
to compare synthetic BF16-input/output paths. Its modes are `absmax`
(tensorwide FP8), `rows` (HF tensorwide weights with activation-row scales),
`block` (128x128 weights with K128 activation groups), `mx` (1x32 weight-only
MXFP8), and `bf16` (dense BF16). Weights are prepared before timing.

Build with the example's documented features and select current matching
NN/DATA/REDUCE/UNARY images. Replace the image directory below with your build:

```sh
CLUMSY_GPU_COMPLETION=cooperative \
CLUMSY_TEST_KERNEL_IMAGES=path/to/current/images \
  target/release/examples/fp8_execution_bench cuda block 512 6144 2048 10 contiguous
```

Use `hip` for the HIP backend. The final numeric argument is the repetition
count; each sample reports elapsed time per call. The example owns input
limits, warmup/sample counts and output fields.

Read the timing boundaries separately:

- Complete public wall time includes activation preparation, allocation,
  validation, dispatch and completion.
- Prepared stream-event intervals can include host submission gaps; use native
  profiling to establish individual kernel durations.
- Vendor enqueue counters identify actual dispatch. A forced custom interval
  cannot be subtracted from a public vendor interval to infer API overhead.

Optional `fastrace` scopes distinguish matrix work and activation encoding;
see [profiling](../development/profiling.md#fastrace-host-spans-and-gpu-durations).
MXFP8 uses dense activations and the ordinary matrix scope. Its
[current dispatch limits](#imported-1x32-weights) remain distinct from
activation-quantizing paths.

For `mx`, `CLUMSY_FP8_BENCH_DUMP` may name a new directory beneath an existing
parent. The example saves actual input bits, encoded weights, public/prepared
outputs and layout metadata after timing, for independent full-output comparison.

The benchmark's sampled smoke checks do not qualify an entire operator or
model. Loading, training-weight quantization, attention, KV cache, perplexity
and generation throughput are outside its scope. Consult the
[producer qualification](../models/quantized-models.md#load-compressed-tensors-mxfp8-weights)
for the retained strict F16 one-ULP failures and the separate
[model-parity limits](../models/quantized-models.md#numerical-parity-and-perplexity).
