# Qwen-Image 2.1 RGBA encoding and decoding

`qwen::image2_1::vae::Decoder` converts one normalized BF16 latent grid
`[64,H,W]` into an owned BF16 RGBA tensor `[4,16H,16W]` with values in `[0,1]`.
It accepts the original residual decoder topology, preserves alpha and performs
a full untiled decode. Odd or rectangular latent sides are supported.

```rust,ignore
use clumsy_transformer::qwen::image2_1::vae::Decoder;

// Prepare the original F32 checkpoint once, choosing a new output file.
Decoder::prepare(
    "/models/Qwen-Image-2.1/vae",
    "/models/qwen-image21-vae-bf16.safetensors",
    1024 * 1024,
).await?;
let decoder = Decoder::load("/models/qwen-image21-vae-bf16.safetensors", device).await?;
let rgba = decoder.decode(&normalized_latents, Default::default()).await?;
drop(decoder); // rgba owns its storage independently
```

The input can come from the [denoising session](image-denoising.md). The decoder
applies the checkpoint's per-channel latent means and standard deviations,
post-quant projection, residual blocks and upsampling, then the output range
conversion. It retains all four channels; compositing onto a background belongs
to the application. Video and tiled decoding are unsupported. The same module's
independent `Encoder` supplies reference latents for image editing.

## Encode a reference

`vae::Encoder` loads only the first-frame encoder and quantization projection
from a complete dense BF16 VAE source. Its `prepare`, `load`, `load_with_options`
and `from_archive` entry points mirror the decoder's component ownership. An
encoder-only prepared artifact is separate from a decoder-only artifact.

```rust,ignore
use clumsy_transformer::qwen::image2_1::vae::{Encoder, AttentionOptions};

let encoder = Encoder::load(complete_bf16_vae_directory, device).await?;
let reference_latents = encoder.encode(&rgba_f32, AttentionOptions {
    max_attention_score_bytes: 64 * 1024 * 1024,
}).await?;
drop(encoder);
```

Input is a dense F32 tensor `[4,H,W]` on the encoder's device; it may be tracked
for a loss through the [uncached edit path](image-velocity.md). Supply pixels with
finite values in `[0,1]` and positive sides divisible by 16. It normalizes in F32
before one BF16 cast. The encoder preserves the donor's first-frame temporal
zero padding, residual downsampling and middle attention. It selects the
posterior mean after the full quantization projection, then applies BF16
channel mean/std normalization. The owned BF16 output has shape
`[64,H/16,W/16]`. There is no posterior sampling, implicit resize or alpha
compositing. The original encoder attention has one head of width 768;
`AttentionOptions` bounds individual F32 score tensors using the same query
chunking policy as decoding.

## Train on a still-image reconstruction

Use `Encoder::load_for_training(path, device, None)` and the corresponding
decoder loader to train the complete dense BF16 VAE, or load each from its
respective prepared component. To keep the base weights frozen, pass
`Some(LoraConfig)` targeting any of that half's 1×1 channel projections:
`quant_conv` on the encoder or `post_quant_conv` on the decoder (despite their
names, dense projections rather than quantized weights), the mid-block
`attentions.0.to_qkv` and `attentions.0.proj`, and the `conv_shortcut` of each
residual block that changes its channel count. Scopes carry the checkpoint
prefix, as in `decoder.mid_block.attentions.0.proj` or
`encoder.down_blocks.1.resnets.0.conv_shortcut`. The 3×3 convolutions are not
adapter targets.
Pass `encoder.encode(&rgba, Default::default()).await?` directly to the decoder. Convert the
reconstruction to F32 and compute its mean squared error against the original
F32 RGBA image. Do not detach the latents: the same loss trains both halves.

`encoder.parameters()?` and `decoder.parameters()?` select disjoint weights
(only the F32 A and B factors for an adapted component);
combine them with `Parameters::extend` for one optimizer step. This objective
uses the posterior mean only. It does not train a sampled posterior or the
unused temporal convolutions. The ordinary loaders and image pipeline keep
their weights frozen.

To use a trained decoder adapter without merging it, snapshot its matrix factors
with `LoraFactors::from_parameters` and write them with `clumsy_nn::peft::save`.
Open that directory with `clumsy_nn::peft::AdapterFile::open`, then call
`Decoder::load_with_adapter(base, device, &adapter)` on the original decoder.
Only the factor names declared by that decoder's pointwise projections fit.
This saves LoRA factors separately from the dense base. To train and export
the full post-quantization kernel instead, use the Q8_0 path below.

## Loading and arithmetic

The released VAE stores its weights as F32. `Decoder::prepare` converts its
first-frame decoder weights to dense BF16 in a new native safetensors file,
rounding each weight once. Required source weights must uniformly be F32 or
BF16; already-BF16 weights are copied. Configuration is embedded in the prepared
file, which can be passed directly to `Decoder::load`. Preparation uses the
shared [bounded immutable exporter](saving.md#bounded-immutable-export), with
no resident model allocation or whole-model conversion buffer. It preserves
the source files and rejects an existing destination. Encoder and unused
temporal convolution weights are omitted from the prepared artifact.

`Decoder::load` also accepts a BF16 `vae/` component directory with `config.json`
and a standard Diffusers safetensors file/index. `Decoder::from_archive` accepts
an explicit config and archive. The resident loader materializes only
first-frame decoder weights, even when given a full BF16 archive. The shared
[`LoadOptions`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/qwen/qwen3_vl.rs) controls
weight admission, loading and packing; its budget excludes execution tensors.

With `ggml`, `Decoder::load_for_post_quant_qat(directory, device, format)` trains just the
BF16 `post_quant_conv.weight` from a dense checkpoint. Each row of the `[64,64,1,1]`
kernel has 64 input channels: Q8_0's 32-value blocks fit, but Q4_K's 256-value
blocks do not. Both training and deployment decode those blocks to BF16 before the
ordinary convolution and bias; this is not a packed convolution speedup.
`decoder.save_weight_qat(path)` writes a decoder-only artifact with its config
for `Decoder::load`. All other decoder weights, including bias, stay dense.
The [DiT's Q8_0 path](image-velocity.md) is separate.

CPU, CUDA and HIP share convolution and addition operations, with the
reference's dtype boundary selected by the execution adapter. CPU keeps
convolution and bias addition in F32 before narrowing the layer output to BF16.
CUDA and HIP materialize the BF16 convolution output before BF16 bias addition.
F32 inputs retain F32 convolution and bias arithmetic. Attention scores, softmax
and value accumulation remain F32. Channel normalization preserves the model's
explicit normalization/scaling dtype boundaries and L2-norm clamp; it does not
alter the shared RMSNorm kernel. See the
[owning implementation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/qwen/image2_1/vae.rs)
for operation order and supported configuration.

The original middle attention has one noncausal head of width 1152. Every query
attends to the complete spatial key sequence. `AttentionOptions` bounds each F32
score allocation, using query chunks when needed:

```rust,ignore
use clumsy_transformer::qwen::image2_1::vae::AttentionOptions;

let rgba = decoder.decode(&normalized_latents, AttentionOptions {
    max_attention_score_bytes: 64 * 1024 * 1024,
}).await?;
```

The default is 64 MiB, and the limit must fit one complete key row. Native work
finishes for each chunk before the next is submitted. The cap applies to an
individual score tensor: probabilities, query/key/value tensors, convolution
working tensors and output storage also require memory. This is neither a
total activation budget nor spatial tiling.

## Write an RGBA PNG

```sh
cargo run --release --locked -p clumsy-transformer \
  --no-default-features --features image-io --example qwen_image_decode -- \
  prepare /models/Qwen-Image-2.1/vae /models/qwen-image21-vae-bf16.safetensors

CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-transformer \
  --no-default-features --features image-io --example qwen_image_decode -- \
  /models/qwen-image21-vae-bf16.safetensors inputs.safetensors normalized_latents output.png
```

For CUDA, select `CLUMSY_DEVICE=cuda` and the documented native features and
environment from the [CUDA guide](../backends/cuda.md). The example preserves
alpha when converting the tensor to an 8-bit RGBA PNG.

## Qualification scope

The [fixture recipe](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/image2_1.md#qwen-image-21-vae-decoder)
uses the actual pinned Diffusers decoder with locally seeded weights, all five
decoder stages, including four spatial upsamples, and original latent statistics.
Separate fixtures retain the true 1152-channel attention width, near-zero channel
normalization and exact residual channel/pixel rearrangements. `decode_observed`
exposes intermediates, including the unclamped output, so clipping cannot hide
numerical differences.

Independent BF16/F32 reference comparisons use the
[non-text numerical policy](../development/testing.md#non-text-bf16-and-f32-references).
Exact convolution-boundary and shortcut controls, plus same-implementation
query-chunk checks, retain their separate contracts. The encoder and decoder
primitive tests both pass on CPU, CUDA and HIP with the backend-specific bias
boundary above.

On CUDA and HIP the full seeded encoder and decoder both fail the nominal-tail
limit at later convolutions, despite relative L2 below 1%. The wide encoder
passes the independent comparisons on both GPUs but fails the wrapper's
stricter query-chunk consistency check. Changing how a query is split is not
the same comparison as changing the reference implementation.

See the [first failing layers and counts](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#current-bounded-qualification)
and the [manual recipe](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/image2_1.md#qwen-image-21-vae-decoder)
for reference comparisons, complete diagnostics and exact controls.

Seeded component checks do not qualify a pretrained checkpoint's image quality,
production resolution, latency or peak memory. The shared direct convolution
path is used; full-size optimization requires actual-shape measurements.
Full pretrained generation requires its own qualification.
