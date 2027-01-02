# Quantized weights

Weight quantization changes parameter representation. [KV encoding](turboquant.md)
changes retained sequence history, while [packed uploads](../models/streaming.md)
change allocation and transfer organization. Their features, budgets and
validation are independent.

An encoded tensor keeps its physical bytes separate from its logical shape and
decode dtype. For example, per-tensor scaled FP8 stores one byte per value
and a shared 16-byte header. Changing the decode dtype does not copy the weights.

```rust
use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_tensor::{quantized, DType, Device, Fp8Scale, Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let input = Tensor::from_slice(&[0.5f32; 32], &[1, 32])?;
    let encoded = quantized::quantize_with::<ScaledF8E4M3FN>(&input, Fp8Scale::Value(1.)).await?;
    assert_eq!(encoded.storage().num_bytes(), 48);
    let narrow = encoded.with_dequant_dtype(DType::BF16)?;
    assert!(encoded.shares_storage(&narrow));
    let decoded = quantized::dequantize::<f32>(&narrow).await?;
    assert_eq!(decoded.numel(), 32);
    let bytes = quantized::encoded_bytes(&encoded).await?;
    let restored = quantized::from_encoded::<ScaledF8E4M3FN>(&bytes, &Device::Cpu).await?.reshape(&[1, 32])?;
    assert_eq!(quantized::encoded_bytes(&restored).await?, bytes);
    Ok(())
}
```

## Optional tensor-wide quantization preparation

`quantized::quantize::<B>(&input)` selects the `Direct` strategy for a supported headerless
encoder, such as `Q8_0` with the `ggml` feature. Use `quantized::quantize_with::<B>(&input, strategy)`
when a format needs preparation, such as initializing the shared FP8 scale above.
Both APIs publish an encoded tensor on the source device.

A custom strategy has three entrypoints: `plan(&Tensor)->QuantizePlan`,
`prepare(&Tensor,&mut QuantizeBuffers<B>)->Prepared`, and
`encode(&Tensor,&Prepared,&mut QuantizeBuffers<B>)`. The immutable plan reports
physical header, payload, total output, alignment and separate workspace
bytes. `quantize_with` allocates both output and U8 workspace **before**
calling prepare, retains `Prepared` until final encoding, and publishes the
encoded Tensor only after full header/payload initialization.

The final encoding stage may call `encode_direct` to reuse the existing
per-block `Encode` kernel, or copy a prepared U8 payload with
`write_payload_validated`. For a custom device-resident packer, unsafe
`write_payload` avoids a full host readback but requires the caller to have
validated all physical code/scale/index invariants. `write_header` accepts a
same-device U8 Tensor and validates the small shared header before copying it.
Basic formats use `Parameter=()` and an empty header, so the kernel's parameter
pointer stays null. Tensor-wide preparation is independent of per-block scale selection.

For header-bearing formats, the full stored byte stream contains the shared
header exactly once. `quantized::encoded_bytes(&input)` requires the **complete logical tensor**
when `header_bytes()!=0` and rejects partial-view exports to avoid detached
payloads without their shared metadata. Device decode uses a payload pointer after the
header and an independent read-only parameter pointer to its beginning;
format import and streaming loading validate each format's full physical
representation, including geometry, padding and appended scale grids where present.

## Per-tensor scaled FP8

Scaled-FP8 `Linear` weights automatically select FP8 activation/weight computation
with dense F32/F16/BF16 output and AbsMax activation scaling on supported execution
owners; older CUDA devices retain weight-only matmul. Use
`operation::linalg::scaled_mm` directly or `VarBuilder::with_fp8_compute` to override the scale. See the
[FP8 computation contract](scaled-fp8.md#fp8-weight-computation); ordinary
FP8-weight matmul retains the dense activation precision.

`ScaledF8E4M3FN` and `ScaledF8E5M2` add a fixed 16-byte scale header to one-byte
payload values. Plain FP8 tensors remain unscaled. The [scaled-FP8 guide](scaled-fp8.md)
covers bit-preserving import, device-side scale preparation, logical gradients,
alignment and native replay boundaries.

## Block-scaled FP8

`BlockScaledF8E4M3FN(Fp8BlockLayout)` stores E4M3FN codes with a geometry-aware
F32 grid. Use `quantize_fp8_blockwise` for 128x128 weights and
`quantize_fp8_groupwise` for 1x128 activations. Its fixed 32-byte header is
followed by payload, zero alignment padding and aligned scales; it is separate
from the generic tensorwide `QuantizationStrategy<B>` representation.
`IndexedDecode` preserves physical scale coordinates while existing `Decode`
implementations keep their block-local contract. See
[scaled FP8](scaled-fp8.md#block-scaled-e4m3fn).

## Representation and execution

`quantize_with` encodes on the source owner. `quantized::dequantize::<T>(&input)` materializes
on that owner. Quantizing a noncontiguous view may first create a compact temporary.
Import validates the physical extent and finite scales before publishing storage.

`with_dequant_dtype` changes a view's reconstruction policy without changing its
encoded allocation. F32, F16, and BF16 activation/reconstruction combinations
accumulate in F32 in quantized matmul. The result follows the
activation dtype. Bias addition remains a separate operation.

### WGPU GGML inference

With `wgpu,ggml`, use the `Fast` numerical policy to keep the weight compressed
when the SPIR-V or WGSL shaders fit the device. For `[N, K]` weights, call
`x.matmul(&weight.permute(&[1, 0])?, None)`. The [packed route](../features/clumsy-tensor.md#matmul-routes)
quantizes the activation once per product. It does not share a pack across
projections or tune the recipe. A frozen BF16 GGUF `Linear` uses the original
block scales when both stages qualify and keeps logical BF16 reconstruction
otherwise. A direct `matmul` with an explicit BF16 weight view always uses
the decoded weight. Neither route supports WGPU gradients.

### Shared CPU/CUDA/HIP quantized products

For weights stored as `[N, K]`, use `x.matmul(&weight.permute(&[1, 0])?, None)`;
`Linear` performs the transpose for you. Offsets and strides count logical
values, not encoded bytes. The output follows the activation dtype. Tensor
supports three scaled-FP8 weight formats and, with `ggml`, thirteen GGML formats.
The selector depends on the format, activation dtype, layout and device.
When no optimized quantized product is eligible, Tensor dequantizes the weight
view on its device, at the view's reconstruction dtype, and multiplies the
values with the ordinary dense `matmul`. An activation and a reconstruction of
one dtype multiply at that dtype, under the default GEMM policy; two dtypes
widen to F32 and the product narrows to the activation dtype. The sums follow
the dense kernel's order. The dense copy of the weight view lives only for that
product. A GGML weight needs its device's `ggml` image, which holds the
decoders. This applies to forward products and input gradients.

- **Scaled FP8 with ordinary `matmul`:** activations remain dense. With unit K
  strides and `K ≥ 64`, small products use a subgroup reduction (MMVQ) and products
  with at least 16 activation rows use tiled multiplication (MMQ). Eligible BF16
  products with 1×32 E4M3FN scales use a BF16 matrix tile. Other layouts use the
  dequantized dense product. [`linalg::scaled_mm`](scaled-fp8.md#fp8-weight-computation) explicitly
  selects FP8 activation computation instead.
- **GGML:** on CPU or with a 32-lane CUDA or HIP GGML image, eligible F32 or BF16 activations are
  packed into temporary Q8_1 blocks. Both K strides must be one and the weight
  view must expose whole, block-aligned rows with F32 reconstruction. Unbatched
  contiguous F32 vector packing can map rows directly to the GPU grid without
  changing the Q8_1 bytes. The untuned heuristic lets BF16 and `IQ1_M` vector
  products span multiple activation-row tiles.
  With at least eight activation rows, it prefers the native 32-lane integer
  matrix kernel. Q2_K uses D2S6 activation panels; Q4_K, Q5_K and IQ1_S use DS4;
  the others use D4. The tiled kernels require the last output index and packed
  batch/token base to fit in 32 bits; the ordinary matrix path falls back to
  the dequantized dense product outside those bounds.
  For whole tiles on CUDA, all thirteen formats use 64 output channels per tile for `K ≤ 1024`
  when the grid has at most twice as many blocks as SMs, counting all token tiles
  and batches. For prompts of at least 64 rows, Q5_K and Q6_K use a 64-channel,
  64-token whole-K tile if that grid has at least two blocks per SM. IQ2_S,
  IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS and IQ4_XS do the same only when the
  32-token tiles pair evenly, so widening adds no padding. Otherwise, outside the short-dot range,
  Q8_0, Q4_K, Q5_K and IQ4_XS use 128 channels;
  the others stay at 64. For long dots with too few independent
  output tiles, the default can instead distribute 128-value K panels across workers
  on 64-channel tiles. It does not benchmark the operation. Only tiles shared by
  workers need a final reduction. Their F32 partial sums are added before the output cast, so the result need
  not be bit-identical to a whole-K dot. A frozen GGUF `Linear` with a BF16
  logical weight in these formats can use a physical-scale view of the same
  storage for native MMQ or, with one to seven rows, any MMVQ product whose
  pack and multiply stages are available. If the image lacks a required split
  stage, the selector tries whole-K MMQ before falling back. Without eligible
  packed stages, inference `Linear` keeps its logical BF16 reconstruction. Other F32 vector products
  pack up to eight rows (four for `Q2_K`). Wave64 images, narrower weight views, F16 activations and
  ineligible layouts use the dequantized dense product instead. The packed
  paths never allocate a dense weight matrix.

`ProjectionInput::from(input).project(async |row| { ... }).await` lets unbatched
MMVQ projections of the same untracked, contiguous BF16 `[1, K]` tensor
share one Q8_1 pack, even across weight formats. Qwen3.5 uses this for
DeltaNet QKV/Z, full attention Q/K/V and MLP gate/up. Use the supplied `row` for each product. The input stays
read-only for the group; a later token gets a fresh pack. This shares
neither weights nor projection outputs. See [packing and reuse](../kernels/packed-ggml.md#packing-timing-and-reuse).

Eligible native GGML products participate in the shared `do_tuning` scope.
Explicit recipes separate kernel legality from the heuristic above, allowing
MMVQ, whole MMQ, static split-K and Stream-K to compete where each is valid.
Every trial includes its own activation packing and final reduction; each
recipe preserves its format-specific packing and arithmetic. Effort 0 can reuse
a saved exact-shape winner, while `without_tuning` always selects the ordinary
heuristic. See [packed GGML selection](../kernels/packed-ggml.md) for levels,
numerical distinctions, capture and persistence.

[gguf_weight_bench.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/gguf_weight_bench.rs)
inventories an actual GGUF archive or measures a selected weight matrix through
the public Tensor API. It preserves imported packed weights, supports
BF16/F16/F32 reconstruction and CPU/CUDA/HIP, and accepts cropped weight rows and
K-strided activations. Public wall timing includes output allocation, dispatch
and completion; loading, transfers and verification are outside the samples.
Operands remain warm across repeated calls. This is an operator benchmark;
it does not construct a model or report generation throughput.

```sh
cargo build --locked --release -p clumsy-nn --no-default-features \
  --features ggml,cuda --example gguf_weight_bench
target/release/examples/gguf_weight_bench inventory /path/to/weights.gguf
CLUMSY_TEST_KERNEL_IMAGES=/path/to/images \
CLUMSY_GPU_COMPLETION=cooperative \
  target/release/examples/gguf_weight_bench run \
  /path/to/weights.gguf blk.0.ffn_up.weight cuda bf16 128 5 \
  --rows 2048 --samples 5 --warmup 3 --dump target/weight-operator-dump
```

Choose a tensor name from the inventory. The optional dump directory must be
new, with an existing parent. It contains the exact imported weight payload,
logical input/output bytes and source offsets for independent comparisons.
The benchmark's sampled F64 dots use Clumsy's CPU decoder and are diagnostics;
they do not replace an independent codec oracle or a complete output comparison.
Image filenames follow the loader convention, such as `ggml.sm_89.cubin` for
packed products and codecs and `nn.sm_89.cubin` for the dense product.

Encoded weights keep their physical layout through transfer and persistence. A reshape
must preserve the number of logical values; a valid logical view need not coincide
with the stronger row/block constraints of an optimized kernel or canonical export.
Do not interpret encoded storage as a raw dense pointer.

## Model state

`VarStore::insert_quantized_parameter` keeps a parameter role but excludes the
encoded value from mutable optimizer enumeration. A `VarStore::for_training()`
can retain an explicitly tracked encoded weight, including its identity through
aliases and `VarBuilder`/`Linear`. Inserting an untracked encoded weight keeps it
frozen. Checkpoints carry representation and logical decode metadata while using
physical U8 payloads. Quantization is not selected implicitly by a placement profile.

Gradients of packed fields and quantized optimizer updates are not implemented.
Ordinary scaled-FP8 quantization has a logical straight-through rule.
`quantized::pointwise_weight(&weight, format)` passes the gradient to the dense BF16 master
while the convolution uses the encoded and decoded weight. An already-packed
weight needs only its decoder. The `[out, in, 1]` or `[out, in, 1, 1]` kernel
keeps its shape; each output channel's row must fit whole blocks of its format.
Packed views must be contiguous and start on a block boundary.
This does not change GGUF's innermost-dimension block rule.
Native FP8 encoder/cache replay is separate from forward-recipe capture,
which rejects quantization and quantized matmul. Encoded-weight model
replay remains unqualified. Ordinary dense LoRA does not imply QLoRA support.
Arbitrary downstream Tensor codec registration is also unsupported.

Run `cargo run -p clumsy-nn --example quantized_linear` for a
[Linear weight round trip](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/quantized_linear.rs).
The compute-level codec and workspace APIs are in [storage blocks](../kernels/encoding.md).

## Gradients through quantized weights

Tracked leaves give first-order activation and effective-weight gradients through
the registered quantized matmul formats. Dense F32/F16/BF16 activation leaves default to
F32 cotangents, with `with_grad_dtype(DType::BF16)` available for this operation.
The matmul output keeps its F32 cotangent contract independently of forward storage.
Tracking gradients does not change [forward product selection](#shared-cpucudahip-quantized-products).
Backward uses a first-order
straight-through rule, not the derivative of rounding: `dX = g @ rhsᵀ`
uses the original F32 cotangent and the weight view's selected reconstruction;
`dW = xᵀ @ g` uses the original, **unpacked** activation. Broadcast contributions
are summed back to each input shape. No gradient is attached to codes or scales.

For a 2-D GGML projection on CUDA/HIP with contiguous stored rows in `W`,
the input gradient uses **decode, then dense GEMM**. It decodes a slab of `W`
on the same device at the weight view's selected precision, widens it to F32
if needed, and multiplies the matching columns of `dY` by that slab. The
partials are added in F32; `dY` is never packed. The slab budget is 64 MiB for
decoded weights including widening, not a cap on total backward memory. No
dense weight is retained between calls. Ineligible layouts use the existing quantized product
selection, including its [GPU fallback policy](#shared-cpucudahip-quantized-products).

```rust
use clumsy_compute::encoding::Q8_0;
use clumsy_tensor::{quantized, BF16, Device, F16, Result, Tensor};
use clumsy_tensor::autograd::{backward, BackwardMode};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let weight = quantized::from_blocks(&[Q8_0 {
        scale: F16::from_f32(0.5), codes: [2; 32],
    }], &Device::Cpu).await?.reshape(&[1, 32])?;
    let x = Tensor::from_slice(&[BF16::from_f32(1.); 32], &[1, 32])?.with_grad()?;
    let y = x.matmul(&weight.permute(&[1, 0])?, None).await?;
    let gradients = backward(&y, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f32>()?, [1.0; 32]);
    assert!(gradients.get(&weight)?.is_none());
    Ok(())
}
```

The example requires the `ggml` feature. A separate bias addition uses its
ordinary dense rule. Cast a narrow output explicitly to F32 before subsequent
operations that only provide same-dtype F32/F64 backward; narrow leaf admission is
not general narrow-model training. Root backward can directly seed narrow Q8 results
in F32. F64 input cotangents are unsupported by this Q8 path and fail
before execution or implicit transfers.

Weights without `with_grad` remain untracked. Saved views retain their blocks,
logical offsets and decode policy. Explicit and permitted automatic owner transfers
return gradients to original owners. Graph-producing backward, JVP/Taylor rules for
quantized matmul, full QLoRA and
backward-time streamed weight residency remain separate capabilities.

### Packed weights with dense BF16 or F32 gradients

An encoded leaf's `with_grad()` selects a **dense BF16 logical-weight gradient**.
Use `with_grad_dtype(DType::F32)` for F32 gradient storage. This is independent of
both the encoded format and the decoded computation dtype. Choose the decode dtype
before tracking; changing it on a tracked value is rejected instead of losing history.
Likewise, explicit dequantization of a tracked encoded value is rejected while
recording. Detach it or enter a no-grad scope for diagnostic materialization.

```rust
use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_tensor::{quantized, BF16, DType, Fp8Scale, Result, Tensor};
use clumsy_tensor::autograd::{backward, BackwardMode};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let dense = Tensor::from_slice(&[0.25f32; 64], &[2, 32])?;
    let packed = quantized::quantize_with::<ScaledF8E4M3FN>(&dense, Fp8Scale::Value(1.)).await?;
    let weight = packed.with_dequant_dtype(DType::BF16)?.with_grad()?;
    let input = Tensor::from_slice(&[0.5f32; 96], &[3, 32])?;
    let output = input.matmul(&weight.permute(&[1, 0])?, None).await?;
    let gradients = backward(&output, None, BackwardMode::Detached).await?;
    let dw = gradients.get(&weight)?.unwrap();
    assert_eq!(dw.dtype(), DType::BF16);
    assert_eq!(dw.as_slice::<BF16>()?[0].to_f32(), 1.5);
    assert_eq!(weight.storage().num_bytes(), 80); // 64 FP8 codes and a 16-byte header.
    assert_eq!(dw.storage().num_bytes(), 128);   // 64 dense BF16 gradients.

    let f32_weight = packed.with_grad_dtype(DType::F32)?;
    assert_eq!(f32_weight.gradient_spec().unwrap().dtype(), DType::F32);
    Ok(())
}
```

For `Y = X @ R`, the rule computes `dX = G @ transpose(R)` using packed weights,
and `dR = transpose(X_f32) @ G`. The saved activation values are widened to F32;
matrix products and implicit broadcast reductions finish in F32 before the
contribution is converted to its recorded gradient dtype. Shape/transpose/narrow
views return gradients to the original leaf. A BF16 broadcast-view adjoint widens
its incoming BF16 cotangent for reduction, then returns BF16.

BF16 GradStore slots round each stored contribution and each subsequent addition,
including accumulation across backward calls. Select F32 when those rounding
boundaries matter. Reusing/resetting GradStore preserves its allocated gradient
buffers and leaves encoded bytes untouched.

The gradient is with respect to **effective decoded values**, not integer codes,
shared scales, LUT entries or quantization decisions. The scaled-FP8 quantizer
has its own identity STE on logical values; other quantizers require untracked
sources. Imported GGML weights can expose this logical
gradient independently of whether their format has a source encoder.

No persistent dense master weight is created. A product that dequantizes its
weight holds the dense values only until it returns, in slabs where the rule
above applies and as the whole weight view otherwise.
The current rule does allocate a temporary F32 weight-gradient matrix before
conversion, so BF16 reduces retained gradient size rather than all peak memory.
For ordinary `[N,K]` packed weights, dX dequantizes the weight: its reduction
axis is strided, so forward MMVQ/MMQ eligibility does not imply an optimized dX
schedule.

A packed master and its dense logical gradient occupy separate storage.
A packed-master training loop needs a compatible update operation:
decode a block temporarily, apply the optimizer update, then re-encode once.
Nearest rounding can discard sub-grid updates; a deliberate stochastic-rounding
or error-compensation policy needs separate numerical and training validation.
Existing dense optimizer updates must not be used as packed-weight updates.

## GGML blocks and GGUF imports

Enable `ggml` on `clumsy-nn`, `clumsy-transformer` or `clumsy-tensor`.
It is opt-in for Tensor/NN and enabled by default in the transformer and inference
crates. For device image selection, see [building the optional entries](#building-and-checking-the-optional-entries).
Q8_0, Q4_K, Q5_K, Q6_K and
IQ4_XS support `quantized::quantize::<B>(&input)` for F32/F16/BF16 sources; the other
registered GGML formats remain decode-only. BF16 → IQ4_XS on CUDA/HIP fits
candidate scales cooperatively within each block, without calibration or a
change to the packed format. When a Q8_0 block's F16 scale
underflows to zero, encoding emits a zero block before computing its reciprocal;
nonfinite input and overflowing stored scales are still rejected.
`QuantizedFormat::supports_encode()` reports that capability;
[walk the format descriptors](../kernels/encoding.md#format-selection) to discover encoders at runtime. All registered
formats can be saved losslessly in native-state safetensors or streamed export:
the physical payload is U8, and the manifest retains the logical shape, decode
dtype and encoding. Saving does not require an encoder or change the packed bytes.

`clumsy_nn::GgufArchive::open(path).await?` validates a little-endian GGUF v3
header with bounded read-ahead, retains typed metadata and lists checked tensor
ranges. Read a namespace directly into a Serde struct, without translating the
header through JSON. For example:

```rust,ignore
#[derive(serde::Deserialize)]
struct Geometry {
    #[serde(alias = "attention.head_count")]
    num_attention_heads: u32,
}
let geometry: Geometry = archive.deserialize_metadata("qwen35")?;
```

Here `attention.head_count` is one literal key after removing `qwen35.`.
A `u32` field requires UINT32 even if a narrower integer would fit;
`Option<u32>` accepts a missing field, not a malformed one. The same read works
on the `SourceArchive` returned by `into_inference_weight_source`. Only the importer
combines these fields with tensor shapes to derive the full model config.
For fields like Gemma's `feed_forward_length`, declare `clumsy_nn::MetadataSizes`
and call `widths.or_repeat(layers)?`: a scalar repeats, but an explicit array
must match the layer count. To keep the values as supplied instead, use
`let widths: Box<[usize]> = widths.into();` (a scalar gives one entry).
`load_tensor(name, &device).await?` reads only the selected tensor.
The reader rejects unsupported types, malformed block rows, duplicate names,
overlapping ranges, invalid alignment and arithmetic overflow. It has no writer.
The caller must keep an opened file immutable; length/mtime checks detect common
changes but do not provide a snapshot. `into_inference_weight_source()` hands
the same checked ranges and opened source generation to `Placement::from_archive`.
It preserves wire formats (including Q8_0), stored shapes and physical names.
Encoded weights have a BF16 logical dtype; eligible Linear projections use
the physical blocks and packed activations.
For `qwen35`, `gemma4` and `smollm3`, archive-backed builders accept the HF decoder prefix
`model.` or `model.language_model.` for the token embedding, final norm, and numbered
decoder weights: gated MLP projections, attention Q/K/V/O projections, Q/K norms,
input layer norm and post-attention layer norm. For `qwen35` both prefixes also
cover DeltaNet projections, convolution, `A_log`, `dt_bias` and norm. A separate output head is
`lm_head.weight`, outside either decoder prefix. Only weights present in the
archive get a binding. Qwen3-Embedding uses bare text names and Qwen3-VL uses
`model.language_model.` for its text tower. For example, `vb.pp("model.layers.12.mlp").get_weight(&shape, "up_proj.weight", Default::default())`
requests `blk.12.ffn_up.weight` in GGUF and the exact HF key in safetensors.
This is a name lookup, not a layout conversion: it does not recreate vocabulary
padding trimmed by Gemma's converter or reorder projections. Inspect a weight
with `archive.weight_tensor("model.embed_tokens.weight")?` or resolve its name
after conversion with `SourceArchive::weight_name`. Both use the archive alias
when present, otherwise the exact key. A stored key shadowing an alias is an
error; raw tensor and range lookups stay exact. Use `SourceArchive::saved_weight`
for logical dtype, shape and encoding in either the GGUF weight source or its
full native QAT export. The latter carries the bindings as explicit state aliases.

An opened archive also supplies a lazy construction backend for the ordinary
`VarBuilder`, retaining loaded tensors in an existing `VarStore`:

```rust,ignore
let store = VarStore::new(); // Or clone the model's existing store.
let archive = GgufArchive::open(path).await?;
let backend = archive.into_backend(store.clone(), device.clone())?;
let vb = VarBuilder::new(backend, DType::F32, device);
let projection = linear(256, 256, vb.pp("projection")).await?;
```

`VarBuilder` uses an explicit module binding first. Otherwise an exact weight or
alias in the supplied store takes precedence over an inferred archive name.
Newly requested tensors load once and retain their
identity in that same store. Missing names never initialize, even when a layer
supplies an initializer. Dense dtype/shape requests must match the archive.
For compressed tensors, the first shaped lookup selects F32/F16/BF16 decode
precision while retaining encoded storage; later lookups must match that
stored interpretation. Shape-free first lookup uses the format's default F32.
Dense buffer requests remain mutable; encoded buffers are rejected. Prefixes,
explicit name bindings, parameter policies and residency groups use the usual
builder/store contracts. GGUF metadata remains typed archive metadata; builder
metadata reads/writes use the caller's store.

For direct `load_tensor` imports, select `with_io_options` before the first
payload read. `GgufArchive::stats()` reports requested and completed bytes,
including partial progress on error. Conversion to a weight source carries the
I/O policy but starts fresh payload counters. For placed loads, use
`placement.stats()?.source` for both byte counts and provider diagnostics.

| GGML format | Values per block | Bytes per block |
|---|---:|---:|
| IQ1_S | 256 | 50 |
| IQ1_M | 256 | 56 |
| IQ2_XXS | 256 | 66 |
| IQ2_XS | 256 | 74 |
| IQ2_S | 256 | 82 |
| IQ3_XXS | 256 | 98 |
| IQ3_S | 256 | 110 |
| IQ4_XS | 256 | 136 |
| Q2_K | 256 | 84 |
| Q4_K | 256 | 144 |
| Q5_K | 256 | 176 |
| Q6_K | 256 | 210 |
| Q8_0 | 32 | 34 |

`Q4_K_M` is a model quantization preset, not a tensor type: each tensor is
loaded according to its own GGML type. Dense F32, F16,
BF16, F64 and signed integer tensors are also readable. `load_tensor`,
`into_backend` and `into_inference_weight_source` retain the file's packed bytes,
including both the signed codes and the binary16 scales of Q8_0.

To smoke-test the Qwen3.5-9B `Q4_K_M` mix without loading the whole model,
set `CLUMSY_MIXED_GGUF` to its file and run:

```sh
cargo test --release --locked -p clumsy-nn --features ggml --test ggml_weights \
  mixed_gguf_projection_blocks_reencode_in_their_source_format -- --ignored --exact --nocapture
```

This decodes and re-encodes three blocks per packed tensor on CPU in the tensor's
own format. It is a codec check, not a full-model training run.

For eligible products, Tensor packs the activations, **not** the GGUF weights;
[product selection](#shared-cpucudahip-quantized-products) also describes when the
weights are dequantized for a dense product. Neither path keeps a dense weight cache.

Codec/codebook source: [llama.cpp at 4e910a86](https://github.com/ggml-org/llama.cpp/tree/4e910a86e8e8818e3619738ae372563a4e0cb42b/ggml/src).
Its MIT notice is retained next to the ported codebooks.
Streamed export orders mixed native formats by their storage alignment. Independently serialized
U8 payloads, including ordinary safetensors output, can be unaligned for a
particular block type; owned loading copies them into aligned storage.

### Convert and evaluate model weights

Use the [model conversion and evaluation guide](../models/quantized-models.md)
for runnable SmolLM3, Qwen3.5 and Gemma4 recipes. It separates encoded weights,
KV selection, candidate residency and the evaluation/tokenization protocol.

### Building and checking the optional entries

Host features and device images must agree. Select the `ggml` family for GGML
weight codecs and packed products. Build `nn` with `--ggml` too: the host build
expects an nn image built with the same feature. FP8 codecs stay in `data`, which does not require a GGML feature.
For example, for SM89 and gfx1201:

```sh
cargo xtask cuda --family ggml --sm 89 --ptx 8.8 --release
cargo xtask cuda --family nn --sm 89 --ptx 8.8 --release --ggml
cargo xtask amdgpu --family ggml --gfx gfx1201 --wave 32
cargo xtask amdgpu --family nn --gfx gfx1201 --wave 32 --ggml
```

The checked-in `clumsy-compute/tests/fixtures/ggml-reference.bin` contains
104 cases generated by the pinned upstream C decoders (SHA256
`e96b47b81e0155f202d48dfdc07c7c05535fed8ffad116c00d807b31c15cf23c`).
`clumsy-compute/tests/fixture.py` downloads the two pinned upstream source files,
checks their hashes, compiles the actual C codecs, and saves the decode cases and
48 source-F32/packed-byte encode pairs. Python needs only its standard library
and a C compiler with `_Float16`. Setup reuses completed fixtures; no model
inventory or download is required:

```sh
python3 clumsy-compute/tests/fixture.py
cargo test --locked -p clumsy-compute --features alloc --test ggml -- --include-ignored
cargo test -p clumsy-tensor --features ggml --test ggml
cargo test -p clumsy-nn --features ggml --test gguf
```

The tensor suite also has ignored `cuda_ggml_decode_and_matmul` and
`hip_ggml_decode_and_matmul` cases, enabled with the respective backend feature.
The optional `external_` GGUF test inventories the GSQ/RCO IQ2_S and IQ3_S files
and loads a representative tensor of each format without executing the model.
Prepare them with `python clumsy-nn/tests/fixture.py
https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`, or pass their existing
local directory instead; see [reference setup](../development/testing.md#generated-binary-fixtures).
