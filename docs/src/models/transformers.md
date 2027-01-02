# Transformer loading and generation

Use `clumsy-transformer` to [load a checkpoint and append tokens](#local-auto-api)
inside your application. The library reuses `SourceArchive`, placement and
Tensor execution. It does not start a server or install a runtime or logger.
For a conversation in the dashboard, start with the
[`clumsy-inference` CPU chat recipe](../inference/serving.md) instead.

## Run a local numerical model

The tiny SmolLM3 example uses synthetic token IDs. It needs no pretrained
weights, tokenizer or GPU. **Generating the fixture requires Python**; running
Rust against the prepared directory does not.

From the repository root, follow the [Python 3.12+ prerequisites and pinned
packages](../development/testing.md#generated-binary-fixtures). For a new CPU
environment, run `bash tools/install-test-references.sh cpu` once. This downloads
packages, not a model. If you already have the reference environment, use its
Python instead of reinstalling. Generate the tiny checkpoints if needed:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py
```

The CPU checkpoints suffice; this run does not use CUDA reference answers.
Run [smollm3_decode.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/examples/smollm3_decode.rs):

```sh
CLUMSY_DEVICE=cpu CLUMSY_KV_CACHE_TYPE=bf16 \
cargo run --locked --release -p clumsy-transformer --no-default-features \
  --example smollm3_decode -- \
  clumsy-transformer/tests/fixtures/generated/smollm3 eager 1 2 1 4
```

Look for JSON with `batch: 1`, `prompt_tokens: 4`, `steps: 2`, two timing
samples and one ID in `final_tokens`. This is one eager run: prefill a lane
with four tokens, then append one new token twice. The example reports greedy
choices but feeds fixed IDs, not the previous prediction. For generated text,
use [auto_decode](#model-neutral-runnable-examples) with a chat checkpoint.

## Local Auto API

The directory contains config and ordinary or sharded Safetensors weights.
The supported HF E4M3FN weight/scale layout loads through the same API; see
[block-scaled FP8 import](quantized-models.md#load-hf-block-scaled-fp8-weights).

Local and Hub loaders limit each external model, processor, generation,
scheduler or adapter configuration to 1 MiB. `tokenizer_config.json` may be
up to 4 MiB; `tokenizer.json`, `vocab.json` and `merges.txt` up to 32 MiB
each (16 MiB for Whisper's `tokenizer.json`). Oversized files fail before
parsing, even for optional assets. These limits do not apply to weights,
shard indexes or embedded records.

Model-only loading does not need chat assets. Inside your async application,
use the same tiny fixture to compare a full forward with a cached session:

```rust,ignore
use clumsy_nn::{Device, no_grad};
use clumsy_transformer::{AutoTransformerModel, Logits, U24};
use clumsy_transformer::decoder::DecoderConfig;

let config = DecoderConfig {
    lane_count: 1, max_seq_len: 6, ..Default::default()
};
let path = "clumsy-transformer/tests/fixtures/generated/smollm3";
let mut model = AutoTransformerModel::load(path, Device::Cpu, config).await?;
let tokens = [1, 2, 3, 4, 5, 6].map(U24::new);
let all = no_grad(model.forward(&tokens, Logits::All)).await?;
assert_eq!(all.shape(), [6, 32]);

let mut session = model.session(0)?;
session.forward(&tokens[..4]).await?; // Prefill once.
for token in tokens[4..].chunks(1) {
    let last = session.forward(token).await?;
    assert_eq!(last.shape(), [1, 32]);
}
assert_eq!(session.len(), 6);
session.reset();
assert!(session.is_empty());
```

This fixture has 32 vocabulary entries. Full `forward` uses independent fresh
state. `Logits::All` returns
`[tokens, vocabulary]`; `Logits::Last` processes all tokens but projects only
the last row and returns `[1, vocabulary]`. Cached session forward, Auto or
direct (`smollm3`, `qwen3_5` or `gemma4` `Model::session`), appends new token
IDs and returns a `[1, vocabulary]` row. **Send only the new IDs**: resending
the prompt appends it again. Reset before starting an unrelated request.
Dropping an Auto session borrow does not reset its lane. See the
[session contract](decoding.md#append-and-commit) in decoder state.

## Model-neutral runnable examples

The `auto_decode`, `auto_ppl` and `auto_sft` examples show `AutoTransformerModel`
with the same local-directory interface. Change the checkpoint directory, not
the Rust code:

| Use case | SmolLM3 | Qwen3.5 text | Gemma4 text |
| --- | --- | --- | --- |
| `auto_decode`: greedy chat, cached generation, checkpoint EOS | Yes | Yes | Yes |
| `auto_ppl --bf16`: original weights, BF16 KV, teacher-forced scoring | Yes | Yes | Yes |
| First-order plain-text training through Auto | Yes | Yes | Yes (tiny CPU fixture) |

For the CPU example, supply a small local **chat** checkpoint with its
tokenizer and chat template, not the generated numerical fixture:

```sh
CLUMSY_DEVICE=cpu cargo run --locked --release -p clumsy-transformer \
  --no-default-features --example auto_decode -- \
  /path/to/model "Say hello briefly." "$(LC_ALL=C date '+%d %B %Y')" 32
```

The generator prints decoded text, the generated token count and the finish
reason. Chat decoding keeps the loader's automatic native-replay policy;
`CLUMSY_GRAPH_CAPTURE=0` opts out. For throughput, `auto_bench` uses
deterministic token IDs instead; see the
[prefill and decode commands](../machines/development-machine.md).

`auto_ppl` needs a tokenizer, a text-column Parquet split and the `parquet` feature; `--bf16`
evaluates once without a quantized checkpoint. Other PPL modes reuse the
[weight/KV comparison](quantized-models.md) and [ragged-window](decoding.md#ragged-quality-check)
paths, subject to model capabilities.

`auto_sft` requires GPU-resident parameters. It runs 20 updates of
128 tokens with separate training and validation inputs; it neither formats
instruction conversations nor exports a checkpoint. `--prepare-only` checks
input tokenization without loading weights. Text training does not imply
backward support for a paired image encoder.

The `smollm3` chat example loads the concrete SmolLM3 model instead of going
through Auto.

## Model loading options

`load_with_options` and `from_archive` require `options.lanes = Some(...)`
for inference. Training can omit lanes and use independent full forward.
`LoadMode::Training` admits SmolLM3, Qwen3.5 and Gemma4 text. Gemma4's
per-layer output scalars are checkpoint constants, not optimizer parameters.
By default training keeps mutable individual parameters and ignores inference
weight packing. Set `ModelLoadOptions::full_rank` to [train selected layers or
matrices](../training/resident-models.md#select-full-rank-weights) instead of all
dense weights. Select `ModelLoadOptions::lora` for a frozen resident checkpoint
and [trainable Linear factors](../training/lora.md#resident-adapters-through-auto-or-placement). These are first-order training
paths, not a guarantee of higher-order differentiation or training quality.
To train Qwen3.5 across slices, use the [mesh binding](../training/mesh-training.md#qwen35-text-on-slices)
instead of a resident Auto load.
A SmolLM3, Qwen3.5 or Gemma 4 text inference load takes the same selection with `ModelLoadOptions::lora_factors`
and [applies the saved factors](../training/lora.md#apply-saved-factors-without-training) unmerged.
`ModelLoadOptions::adapter` supplies both from a [PEFT adapter](../training/lora.md#load-a-peft-adapter)
named like a model source.
Select the generator's drafter through `ModelLoadOptions::drafting`; see
[drafted rounds](decoding.md#drafted-rounds). Select initial KV format through
`ModelLoadOptions::kv_format`. Between independent
cached runs, `reset_kv_cache(format).await` changes lane format without reloading
weights, but discards all previous context. Read the
[reset caution](decoding.md#changing-kv-format-without-reloading-weights) before use. See
[BF16, FP8, Q8_0 and TurboQuant](../tensors/turboquant.md).

`ModelLoadOptions::tuning_profile` optionally attaches a retained
`clumsy_nn::tuning::ModelProfile` during construction. Auto forwards, sessions and
generator steps keep that context; loading does not request measured search.
Use [inference preparation](decoding.md#prepare-inference-before-serving) for
representative prefill and actual generated feedback before serving, and
[input-coordinate profiles](../kernels/autotune.md#model-input-coordinate-profiles)
for explicit native axis sweeps and sparse packed selection.

## Architecture routing

Local Auto loading selects a registered architecture from the configuration.
[`TransformerConfig::from_json`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/model/registry.rs)
owns root/nested precedence, empty-list fallback and unsupported-name errors.
The chosen model parses the complete configuration into its typed settings.
Admission happens when the model is constructed: the constructor refuses what
the model does not implement and what its components cannot compute with. A
pretrained load makes the first kind of refusal before it acquires weights.

| Model | Registered architecture names | Legacy model type |
| --- | --- | --- |
| SmolLM3 | `SmolLM3ForCausalLM` | `smollm3` |
| Qwen3.5 text | `Qwen3_5ForCausalLM`, `Qwen3_5ForConditionalGeneration` | `qwen3_5_text` |
| Gemma 4 text | `Gemma4ForCausalLM`, `Gemma4ForConditionalGeneration` | `gemma4_text` |

Conditional-generation names select supported decoder towers. Qwen3.5 and causal
Gemma4 E2B also accept projected image features through the library boundary below.
Their standalone vision encoders read the wrapper's `config.json` and check the
directory's image processor against the tower geometry before opening weights. Auto loading can instead
load the paired processor, encoder and projector through `ModelLoadOptions::images`;
the default remains text-only and acquires only the decoder.
The registered owner parses its complete config.
`TransformerConfig` is an immutable wrapper with metadata/capabilities and
typed `downcast_ref`. Model implementations own their registration and loader;
each family's `mod.rs` supplies its registration slice to the central registry.
Adding a model version changes its family, not the central family list or
matches throughout serving and loading.

Concrete APIs live under `gemma::gemma4`, `qwen::qwen3_5` and `smollm::smollm3`.

### Image and speech components outside Auto

[Qwen-Image conditioning](conditioning.md) has a dedicated
`qwen::qwen3_vl::TextEncoder` and `qwen::image2_1::TextConditioner`. These expose
pre-final-norm features through local component loading, outside the causal-LM
Auto registry and generation runtime. Single-image conditioning adds an
independent Qwen3-VL visual owner and DeepStack features; the
[image pipeline](image-pipeline.md) exposes serial generation and reference editing.

[Whisper](whisper.md) has a separate F32 audio encoder/decoder and bounded
English transcriber. It shares archive/loading/device owners while retaining
explicit encoder conditioning and audio-specific decoding controls.
[Qwen3-TTS](qwen3-tts.md) likewise owns its BF16 CustomVoice, VoiceDesign and Base
generator, Base speaker encoder and paired F32 codec outside Auto/TokenModel, with
bounded native 24 kHz synthesis. [Qwen3-ASR](qwen3-asr.md) has its own transcription
owner outside Auto as well.

### Qwen3.5 native decode paths

For resident Qwen3.5-0.8B BF16 text generation on Vulkan, use the
[WGPU example and cached-state check](../backends/wgpu.md#qwen35-text-inference).
Select individual weights. The example uses BF16 KV; applications with `ggml`
can also select [Q8_0 KV](../features/clumsy-tensor.md#paged-attention) for inference.
Under `Fast`, WGPU can use the untracked
DeltaNet forward kernels below. It does not use paired-slot replay or fused
gradients.

On CUDA or HIP, Qwen3.5 single-token decode can rotate and assemble each BF16 query
or key in one launch for 256-channel heads with a 64-channel rotary prefix
regardless of head count. The generator selects this path when it feeds
back an emitted token, not when it appends the last token of a chunked prompt.
See [split-half rotary](../features/clumsy-tensor.md#split-half-rotary)
for gradient, capture and missing-image behavior.

For generated GGML tokens, the mixer, MLP and final output projections can
use [one RMSNorm and Q8_1 pack](../features/clumsy-tensor.md#matrix-products)
per input row. Dense projections still see the rounded BF16 row. This does not
change the attention Q/K norms or DeltaNet's gated output norm. Eligible
[native replay](decoding.md#native-decode-replay) also writes the next
DeltaNet state directly into the decoder's inactive slots. Both slot entries
must be present before capture. They require untracked, dense operands and
initialized writable rows; only the decoder publishes the new state.

The model uses the private
[`gated_delta` module](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/gated_delta.rs)
for one lane at a time. Missing native images or individual entries select
ordinary operations. A missing WGPU module, corrupt images and execution
failures are errors.

For Qwen DeltaNet prefill and cached decode, `gated_delta::conv` can
produce the token-major convolution output and the next four history rows
together on CPU, CUDA, HIP or Fast WGPU. It rounds dense F32 weights to BF16 before
accumulating in F32. Tracked inputs, speculative blocks that retain each
prefix, other kernel widths or weight types, and missing native entries
use the ordinary convolution path.

For untracked BF16 rows with SiLU activation, `gated_delta::split_qkv`
writes the three token-major tensors directly. HF repeats each query and
key head individually; GGML repeats the whole sequence of heads. Value
heads stay in file order.

On those same backends, `gated_delta::gates` can prepare both recurrent
gates from untracked BF16 projections, a BF16 or F32 per-head bias and a decay
parameter. HF rounds `A_log` through BF16 before computing `-exp(A_log)` in F32.
GGML supplies the signed rate directly. The bias rounds through BF16 in both
cases. Other inputs use the ordinary sigmoid and thresholded softplus operations.

For 128-wide BF16 DeltaNet output heads with F32 weights, `gated_delta::gated_norm` can
combine RMS normalization, scaling and the SiLU gate in one operation.
The normalized values and affine product still round to BF16 before gating.
Tracked inputs use the original differentiable operations.

On CUDA, HIP or Fast WGPU, `gated_delta::normalize` can normalize a BF16 query or key
block of sixteen or more 128-wide rows in one launch. `gated_delta::step`
can update a cached lane with dense F32 state matrices of size 128×128.
Tracked calls use these kernels only when the native reduction plan matches
eager execution. Untracked state and readout can round differently when the
two paths sum in a different order.
The normalization kernel supports a first-order F32 input gradient. The
recurrent step supports graph-producing gradients, JVP and Taylor propagation:
the readout consumes the exact next state returned to the caller. See
[dependent outputs of a fused kernel](../tensors/custom-operations.md#dependent-outputs-of-a-fused-kernel).
Tensor capture uses the ordinary operations for normalization and recurrence.
None of these specializations changes the KV format.

## Native image processing

`qwen3_5::ImageProcessor` and `gemma4::ImageProcessor` prepare still RGB8 images
on an explicit CPU/CUDA/HIP owner. They share checked pixel ownership,
[antialiased bicubic resizing](../tensors/resizing.md#antialiased-bicubic),
normalization and output planning. Each family owns its resize policy and patch
layout. The family vision encoders below consume these prepared inputs and
produce features in the language model's hidden width.

| Processor | Checkpoint asset | Prepared outputs |
| --- | --- | --- |
| Qwen3.5 | `preprocessor_config.json` | F32 patches in merge-block order, with temporal pixel repetition; the plan records each patch grid |
| Gemma4 | `image_processor` inside `processor_config.json` | F32 raster patches, zero-padded to the patch budget; `num_soft_tokens_per_image()` gives the unpadded counts |

Load the checkpoint's processor assets rather than assuming class defaults.
For example, Qwen3.5's patch size and normalization differ from the generic
Qwen2VL class. Typed processor fields permit deliberate budget overrides;
`plan` and `prepare` revalidate them.

```rust,ignore
use clumsy_transformer::{image::RgbImage, qwen::qwen3_5};

let image = RgbImage::new([height, width], interleaved_rgb_bytes)?;
let processor = qwen3_5::ImageProcessor::load(model_directory)?;
let plan = processor.plan(&[image.size()])?;
println!("{} visual rows, {} output bytes",
    plan.images()[0].visual_rows, plan.output_bytes());
let patches = processor.prepare(&[image], &device, 64 * 1024 * 1024).await?;
```

Planning allocates no pixel tensors. Preparation validates every image and the
caller-supplied output-byte limit before uploading pixels. The plan counts F32
patch pixels only. The towers derive positions from the plan's patch grids.
**The byte count excludes temporary resize/normalization buffers, vision
activations, weights and KV caches**, so it is not a total GPU memory reservation.
Actual visual rows are separate from padded patch rows.

RGB8 input fixes channel order and range. The optional `image-io` Cargo feature
provides `RgbImage::decode(bytes, DecodeOptions::default())` and the blocking
`RgbImage::open(path, options)` helper for PNG, JPEG and WebP. Decoding applies
EXIF orientation and expands grayscale. RGB8 drops alpha without compositing;
`options.decode_rgba8(bytes, expected_format)` retains it for image editing.
Pass `None` to detect the format or `Some(format)` to require a matching signature.
Only 8-bit decoded representations are accepted. The encoded-byte, dimension
and decoded-buffer limits are admission checks, not peak-memory reservations;
codec scratch and conversion copies can coexist. See
[`DecodeOptions`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/image/io.rs)
for the full contract, including initial-image behavior for animated formats.
No ICC transformation or byte-identical lossy Pillow decode is promised.
Video remains unsupported. The ordinary [service image path](../inference/images.md)
uses these same RGB8 processors through its loaded image owner.
Set resize, rescale and normalization on `processor.transform` in Rust. Checkpoint
JSON keeps these fields at the processor level. Missing fields use the family's
defaults: Qwen uses CLIP normalization, while Gemma rescales without normalizing.
Bicubic uses ATen CPU-style fixed-point rounding on every execution device.
This matches the selected CPU Torchvision processor recipe, including per-axis
rounding, and deliberately differs from torchvision's CUDA U8 conversion path.
PIL processor types and non-bicubic filters are rejected. All patch outputs are
F32, including when both rescale and normalization are disabled.

The [processor reference checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#native-image-processor-checks)
use the actual upstream processors on synthetic RGB8 inputs. They establish
pixel/layout compatibility, not trained image understanding or throughput.

## Native vision encoders

`qwen3_5::VisionEncoder` and `gemma4::VisionEncoder` load dense BF16 still-image
towers and their language projectors. `encode(&prepared).await` returns one BF16
`[visual_rows, language_hidden_width]` tensor per input image, in input order,
on the encoder's device. Image boundaries remain separate during attention;
Gemma padding is excluded from attention and zeroed before pooling.

[Weight QAT](quantized-models.md#training-and-export) can target a Qwen3.5 visual
Linear or Gemma 4's language projector. The deployed Linear retains its packed
weight; image inputs and returned features remain dense.

Qwen3.5 and Qwen3-VL use the same `qwen::vision::Geometry`. For example,
`config.tower.block.hidden_size` is the patch and block width;
`config.tower.merger.out_hidden_size` is the projected text width. Both remain
flat fields in the checkpoint’s `vision_config`. Qwen3.5 admits only the final
projection; Qwen3-VL can also return intermediate DeepStack projections.

For Gemma 4, `config.block.head_dim` is the checkpoint’s explicit attention
head width. The tower owns patch geometry and 3×3 pooling; the language
projector takes its output width from `text_config.hidden_size`.

| Encoder | Family-owned operations |
| --- | --- |
| Qwen3.5 | Temporally repeated patch projection, interpolated learned positions, axial RoPE, full visual attention, LayerNorm and spatial merger |
| Gemma4 E2B | Raster patch projection, learned XY positions, axial RoPE, clipped linears with immutable bounds, head RMSNorm, full visual attention, 3×3 pooling, optional standardization and language projection |

They share noncausal SDPA, normalization, checked input geometry, dense weight
ownership and immutable checkpoint constants. `load(directory, device).await`
reads the composite configuration and validates its processor geometry. A lower
level `from_archive(config, source, device, weight_budget).await` accepts a
`SourceArchive` and a resident-weight byte budget. Validate a separately loaded or
modified processor with `encoder.config().validate_processor(&processor)`.
Reading a visual config does not qualify its weights. The vision loader checks
the tower it constructs; pairing vision with a text model checks projector width.
Before execution the tower checks the plan's geometry against its own and checks
the pixel tensor's shape (including padding), dtype and device.
Gemma batches containing padding select the memory-efficient attention schedule
and require head dimensions at most 64; unpadded batches retain Flash attention.
Gemma pooling preserves the padded F32 contraction before BF16 rounding. Its
weight matrix is limited to 64 MiB per image, checked before execution; all
standard processor budgets fit. This is activation scratch, separate from the
processor output and resident-weight budgets.

For example, with `image-io` enabled and a matching Qwen checkpoint:

```rust,ignore
use clumsy_transformer::{ImageFeatures, image::{DecodeOptions, RgbImage}, qwen::qwen3_5};

let image = RgbImage::open(image_path, DecodeOptions::default())?;
let processor = qwen3_5::ImageProcessor::load(model_directory)?;
let encoder = qwen3_5::VisionEncoder::load(model_directory, device.clone()).await?;
let prepared = processor.prepare(&[image], &device, 64 * 1024 * 1024).await?;
let grid = prepared.plan().images()[0].patch_grid;
let projected = encoder.encode(&prepared).await?.remove(0);
let prompt = text_model.config().prepare_prompt(tokens, vec![qwen3_5::Image {
    features: ImageFeatures::new(image_start, projected).await?,
    grid_thw: [1, grid[0], grid[1]],
}])?;
```

Here `text_model` is a concrete `qwen3_5::Model`; the token sequence must contain
the checkpoint's image start/end markers and exactly the planned number of image
placeholders at `image_start`. Gemma uses the same processor/encoder sequence and
passes `Vec<ImageFeatures>` directly to its text configuration's `prepare_prompt`.
Raw `RgbImage::new` callers need no codec feature.

Each standalone encoder uses the existing resident placement/loading preflight
and declares only its visual weights, even when the source also contains a
decoder. Its explicit weight budget bounds that owner. A separately loaded
encoder does not coordinate a combined text-plus-vision admission transaction.
The Auto image-enabled load below declares both components together. Neither
path reserves vision activation memory; the processor's output limit also
excludes activations. Account for temporary execution memory when selecting
image sizes.
`placement()` exposes the shared residency statistics. `encode_observed` exposes
named intermediate tensors for diagnostics; retaining them retains their memory.

Standalone encoders load resident inference weights. With the paired Auto load,
resident dense BF16 Qwen3.5 and Gemma 4 E2B also admit [answer-only still-image training](../training/datasets.md#pull-a-labeled-image-from-the-hub).
Encode pixels again after each optimizer update; cached features would reflect
old vision weights. Gemma keeps its BF16/F32 constants immutable. Training
starts from dense weights; streamed towers and video remain unsupported. The [ordinary service and dashboard](../inference/images.md)
can explicitly load this paired component for an initial still image and later
text turns.
The [native encoder checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#native-vision-encoder-checks)
use actual upstream towers and full conditional-generation wrappers on seeded
tiny models, including cached continuation. They qualify architecture and
numerics; trained image understanding and native HIP execution remain unqualified.

### Paired image ownership through Auto

Set `ModelLoadOptions::images = Some(ImageLoadOptions::default())` when loading a
supported composite checkpoint. This loads its exact processor assets and
declares language weights, visual weights, projector and immutable constants in
one placement registry, using the combined resident capacity preflight. The
ordinary text-only path does not declare or acquire the visual component.

`AutoTransformerModel::image_input()` and `AutoGenerator::image_input()` return
the optional loaded `ImageInput` owner. `plan(tokens, image_sizes, limits)` checks
checkpoint markers, expands placeholders to planned feature rows and validates
patch/output/context bounds before pixel execution. `encode(plan, images)`
produces immutable `EncodedImage` features; `prepare(plan, features)` binds those
features to the current logical token positions and creates a `PreparedPrompt`.
Plans and encoded features are tied to that loaded owner, preventing accidental
reuse across model instances. The paired processor, tower and decoder retain
their model-specific geometry; this API does not silently lower processor budgets.

`ChatTokenizer::render_structured` preserves ordered text/image markers using
the checkpoint's template. Before rendering image chat, library callers must
call `image_input.validate_tokenizer(&tokenizer)` to verify its special-token
mapping. Serving and export perform this validation automatically.
Structured rendering handles no pixels. A later text turn can render
and plan the complete history again, then reuse encoded features with the new
plan. The [retained generator API](decoding.md#retained-generation-contexts) can
also skip compatible committed numerical state. Feature reuse alone avoids a
vision pass but still requires full language prefill and reports zero KV reuse.
For CLI/API input policy and bounds, use the [still-image guide](../inference/images.md).

## Projected image input

`PreparedPrompt` carries logical token IDs, checked image-feature spans and
family-owned preparation context. Qwen3.5 and causal Gemma4 E2B consume it through
the same full-forward, lane, session and continuous-generation APIs. This is a
decoder boundary: native processors and encoders above produce these features.
Low-level callers can construct prompts themselves; the paired Auto image owner
and ordinary service path perform the same checked preparation for attachments.

Features must be BF16 `[visual_rows, language_hidden_width]` tensors on the
decoder's execution device, already projected and scaled by the matching
checkpoint's image path. Every logical image placeholder must belong to exactly
one ordered span; overlaps, missing rows, wrong widths and invalid grids fail
before lane mutation. Configuration compatibility is checked, but a feature
tensor cannot prove which encoder weights produced it.

`ImageFeatures::new(...).await` copies the feature values into independent storage
on the same device. The projector may then reuse its writable output buffer;
cloning `ImageFeatures` or `PreparedPrompt` shares the snapshot without another
copy. The snapshot uses `2 * visual_rows * language_hidden_width` bytes per image,
in addition to any source buffer the caller retains.

| Family | Preparation | Composition and positions |
| --- | --- | --- |
| Qwen3.5 | `config.prepare_prompt(tokens, Vec<qwen3_5::Image>)`; each image has `ImageFeatures` and raw `[1, H, W]` grid | Replace token embeddings, apply interleaved temporal/height/width RoPE, retain continuation position per lane |
| Gemma4 E2B causal | `config.prepare_prompt(tokens, Vec<ImageFeatures>)` | Use PAD for visual lookup/identity PLE, insert features after text embedding scaling, then project merged embeddings into context PLE |

For example, after loading an Auto model with inference lanes and obtaining
projected Qwen features:

```rust,ignore
use anyhow::Context;
use clumsy_transformer::{ImageFeatures, decoder::Submission, qwen::qwen3_5};

let config = model.config().downcast_ref::<qwen3_5::Config>()
    .context("expected Qwen3.5")?;
let prompt = config.prepare_prompt(tokens, vec![qwen3_5::Image {
    features: ImageFeatures::new(image_start, projected_features).await?,
    grid_thw: [1, patch_grid_height, patch_grid_width],
}])?;
let mut generator = model.into_generator(std::num::NonZeroUsize::new(64).unwrap())?;
let request = generator.submit(Submission::prepared(prompt, 128))?;
// Drive generator.step().await? as for a text request.
```

With `clumsy_transformer::TransformerModel` in scope, `model.forward_prepared(&prompt, logits)`
evaluates a fresh sequence. For manual cached
execution, pass `PreparedLaneInput { lane, input: prompt.chunk(range)? }` to
`append_prepared`; `prompt.full()` selects the whole prompt. Both concrete and
Auto sessions return final-token logits from `append_prepared(chunk)`. On a
concrete session, use `append_prepared_with(chunk, Logits::All)` for every row.
Later ordinary text appends keep the lane's prepared
position context. See [prepared lane ownership](decoding.md#prepared-prompt-ownership)
for reset, fork, cancellation and memory accounting.

Native decoder exports retain the interpreted image/PAD/grid/MRoPE configuration.
An export from a text-only load contains the declared decoder weights and does
not create a complete vision checkpoint. Exporting an image-enabled Auto model
also includes its visual component and exact processor assets as described under
[portable bundles](#portable-single-file-chat-bundles). Text-only imports with
missing image metadata keep text execution and reject image preparation. The
Qwen GGUF importer remains text-only. Larger
Gemma variants with bidirectional visual attention are outside this causal path.

The [multimodal reference recipe](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#projected-image-decoder-checks) uses
tiny seeded full Transformers wrappers with saved projected features, including
split-image prefill and ordinary cached text continuation. It does not measure
trained image understanding or pixel preprocessing quality.

## Self-describing native checkpoints

Native checkpoints can carry versioned transformer construction data alongside
their weights. They use the existing Safetensors state format, not another
container. `clumsy.state.v1` host metadata contains a `clumsy.transformer.v1`
JSON record with `format_version: 1`, normalized model configuration and an
optional generation EOS override. The selected architecture name, including a
supported text-tower alias, survives the round trip. Tensor shape/dtype/codec
descriptors and tied aliases remain in the native state schema.
Inference exports keep a loaded [Gemma assistant](decoding.md#gemma-4-assisted-decoding)
or [DSpark head](decoding.md#dspark-draft-scoring) with its named configuration
document. `Drafter::Auto` can activate it on reload for Gemma 4 and Qwen3.5.

To get a config and its weights without constructing a model, open a local
HF directory, native checkpoint file/index, or (with `ggml`) a supported GGUF:

```rust,ignore
use clumsy_transformer::{gemma::gemma4, open_archive, TransformerConfig};
let (gemma, weights) = open_archive::<gemma4::Config>(path).await?;
// Or let the checkpoint select its registered model family.
let (config, weights) = open_archive::<TransformerConfig>(path).await?;
```

`ArchiveConfig` requires only `from_archive(&SourceArchive)`. Its GGUF constructor
is optional; explicitly requesting a family checks the header before interpreting
its geometry. The opener does not fetch from the Hub, read tensor payloads, or
load generation settings. Use `PretrainedSource` for those additional source
assets or to inspect HF config before acquiring weights. Pass a directory to use
stock `config.json`; an explicit safetensors file/index uses embedded metadata.

The direct Whisper, Qwen3-ASR and Qwen3-TTS component loaders instead read
`config.json` beside an explicit safetensors file or shard index. The parent
directory supplies the config; the loader opens the weights you named even
if the directory also contains `model.safetensors`.

The direct `Model::load` methods for Gemma 4, Qwen3.5 and SmolLM3 use the
same typed opener, as does Qwen3.5 `Model::load_rolling`. All three accept
text GGUF with `ggml`. For SmolLM3, use unscaled full-context RoPE,
a tied token table (dense BF16 or packed, including Q8_0) and F32 norm weights.
Packed tables decode only the input rows requested and serve as the logits
projection without a second dense copy. The GGUF loader preserves the layer
RoPE/NoPE pattern and the converter's Q/K channel order.

For a SmolLM3 **HF checkpoint**, `rope_parameters` (or `rope_scaling`) can select
`rope_type: "yarn"`. It changes both the frequencies and the scale of the rotary
coefficients, but only in layers marked `1` in `no_rope_layers`. Layers marked
`0` pass queries and keys to attention without rotation. `max_position_embeddings`
is still the limit for both full and cached execution; the YaRN factor does not
multiply that limit.

`smollm3::Config::from_json` reads the rotary keys as Transformers 5.20.1 does.
A non-empty `rope_scaling` replaces `rope_parameters` whole. The base is the
rule's `rope_theta`, else the root one, else the class default of 2,000,000. For
YaRN, a root `original_max_position_embeddings` overrides the rule's. The config then
holds and exports one spelling: the rule under `rope_parameters`. Any kind
Transformers names parses and exports; loading a model refuses the kinds
SmolLM3 does not run, which is everything except `default` and `yarn`. The
export keeps only the members `rotary::Rope` models, so an exported `llama3` or
`longrope` rule lacks members Transformers requires of it.

Qwen3.5 text uses the same replacement and base precedence within its text
config, with a default base of 10,000. By default it rotates a quarter of
each head. A root `partial_rotary_factor: null` instead selects the whole
head and is exported as an explicit fraction of `1`. For images, missing
MRoPE sections default to `[11, 11, 10]`; sections extending past the last
rotated pair are clamped to that pair count.

Gemma 4 HF text checkpoints select `rope_type` separately under
`rope_parameters.sliding_attention` and `rope_parameters.full_attention`.
Omitting the map selects unscaled sliding attention (base 10,000) and
quarter-head proportional full attention (base 1,000,000). A supplied
`rope_scaling` replaces the whole map: `null` and `{}` leave no rules, so
model construction fails rather than silently choosing the defaults.
Either kind can use `"yarn"` with `factor` and `original_max_position_embeddings`
when it rotates its whole head. The other kind keeps its own head width, base,
and rotary rule: for example, a sliding YaRN layer can coexist with proportional
partial rotation in full attention. A fractional rotary width on the YaRN
kind is rejected. Gemma GGUF global frequency tables are not a YaRN setting.

To pair stock safetensors with a sidecar yourself, attach the complete JSON
document in memory. The same typed read works on a native checkpoint without
the attachment:

```rust,ignore
let mut source = clumsy_nn::SourceArchive::open("model.safetensors").await?;
let key = clumsy_transformer::TransformerConfig::MODEL_CONFIG;
source.attach_metadata(key, serde_json::from_slice(&std::fs::read("config.json")?)?)?;
let config: clumsy_transformer::TransformerConfig = source.deserialize_metadata(key)?;
```

Attachment never rewrites the checkpoint or merges fields. Unrelated native
metadata is preserved; an embedded model config blocks attaching another one. `MetadataError`
distinguishes a missing document, a conflict, and an invalid document.
Generation EOS is separate from the model config's EOS.

For an inference model, reuse bounded immutable export:

```rust,ignore
use clumsy_nn::{Device, ExportOptions};
use clumsy_transformer::{AutoTransformerModel, TransformerExport, decoder::DecoderConfig};

let lanes = DecoderConfig { max_seq_len: 1024, ..Default::default() };
let model = AutoTransformerModel::load("./models/smollm3", Device::Cpu, lanes).await?;
let saved = model.export("./checkpoints/smollm3", TransformerExport::Shards(ExportOptions::default())).await?;
let reloaded = AutoTransformerModel::load(saved.index, Device::Cpu, lanes).await?;
```

The index is part of the checkpoint: keep it with its generated shards. Opening
only the part files does not recover index metadata. No `config.json` sidecar is
needed. A directory that **does** contain `config.json` selects HF-directory
resolution; opening weights that also embed a model config reports a conflict.
Pass the exported index explicitly to use its embedded config and ignore sidecars.

A full-parameter training load saves itself as one file. LoRA and QAT loads
are refused: their state contains the trained factors or projections only, not
the frozen base needed to reload the model. To keep a trained adapter as a
standalone checkpoint, use
[`TransformerExport::Merge`](../training/lora.md#merge-an-adapter-into-its-base-weights);
QAT projections are saved with `TransformerExport::Qat`.

```rust,ignore
training_model.save_training_state("./trained.safetensors").await?;
let reloaded = AutoTransformerModel::load("./trained.safetensors", Device::Cpu, lanes).await?;
```

`save_training_state` installs the transformer record in the training state's
host metadata: the model's configuration and EOS override, including the visual
component for a load with images. Such a load also gets the image-processor
record, so the file reloads with `ModelLoadOptions::images`. Other metadata
keys are preserved. It uses `VarStore::save`, which snapshots values in
host memory; this is not the bounded immutable export path.
`TransformerConfig::save_with_state(store, path)` writes a caller's own store
with the text configuration only.
`model.export` rejects full-parameter training models rather than saving stale
source weights. On a LoRA load, `Shards` and `Bundle` write the frozen base without the adapters.
For in-memory data, use
`AutoTransformerModel::from_checkpoint(SourceArchive::from_bytes(&bytes)?, device, options)`.
The caller still selects load mode, devices, placement and lanes through the
ordinary validated options. Missing/malformed metadata and unsupported versions
fail before model construction; a configuration the model cannot use fails in
its constructor.

Native serialization records interpreted model geometry, not HF import
`quantization_config` hints; native codec descriptors prevent a second HF
reinterpretation. Imported tensorwide HF FP8 models cannot use native export:
the native scalar FP8 format does not preserve their dynamic row activation
policy. Use `ExportRequest::HfFp8` on the placement instead. Block-scaled FP8 and
MXFP8 retain their scale geometry through native export.

Inference export preserves a loaded generation EOS override,
including an explicitly empty stop list. Saving a configuration with a VarStore
uses that model configuration's EOS. These weights/configuration APIs do not
collect chat assets. The
[inference server](../inference/serving.md#local-checkpoints-and-options) accepts
native archives with separate chat assets. Plain weights and HF model directories remain
supported through the existing explicit-config and directory APIs.

### Portable single-file chat bundles

`TransformerExport::Bundle` adds exact
chat assets and writes one new Safetensors file through the same bounded
immutable exporter. No index, source directory or sidecars are needed to move
and serve the result:

```rust,ignore
use clumsy_transformer::{TransformerExport, chat::ChatAssets};

let assets = ChatAssets::load("./models/smollm3")?;
let saved = model.export("./smollm3.safetensors", TransformerExport::Bundle {
    assets: &assets, buffer_bytes: 1 << 20, encoding: None, observer: None,
}).await?;
let source = clumsy_transformer::PretrainedSource::resolve(
    saved.index.to_str().unwrap(), Default::default(),
).await?;
let tokenizer = source.load_chat_tokenizer().await?;
```

For newly quantized weights, pass `Some(&encoding)` with `ggml` enabled.
The same writer preserves aliases, configuration, EOS and exact assets, encoding
one selected BF16 projection matrix at a time without mutating source or resident
weights. Protected consumers remain unchanged; incompatible selected matrices
and already-encoded selections fail. Per-tensor CPU input/output and encoder
scratch are additional to `buffer_bytes`. See the
[selection policy and CLI recipe](../inference/serving.md#export-a-portable-model).
Use `EncodingPreset::Uniform` for a single codec, or `Balanced` for progressive
tiers. Progress and cancellation work with or without an encoding recipe:

```rust,ignore
use clumsy_nn::ExportControl;
use clumsy_transformer::{EncodingFormat, EncodingOptions, EncodingPreset};

let control = ExportControl::new();
let encoding = EncodingOptions {
    format: EncodingFormat::IQ4_XS,
    preset: EncodingPreset::Balanced,
    layers: None,
    tier_formats: None,
};
let saved = model.export("./balanced.safetensors", TransformerExport::Bundle {
    assets: &assets, buffer_bytes: 1 << 20,
    encoding: Some(&encoding), observer: Some(&control),
}).await?;
let status = control.snapshot();
```

`EncodingFormat` enumerates the five current direct export codecs;
`EncodingPreset` owns the independent uniform/balanced layer policy. Their
descriptions and the model-owned `TransformerConfig::projection_encoding` policy
drive callers without reproducing tensor-name rules in applications.
The observer plan lists canonical tensors, aliases, roles, original layer
indices, input/output encodings and byte counts. Progress reports completed
tensors and payload bytes. `ExportControl` can be cloned across threads because
it holds only owned metadata and cancellation state. Cancellation is cooperative
between tensors and immediately before atomic publication. After publication,
the status is `published` and a late cancellation does not invalidate the bundle.
The exporter still holds one selected tensor's input/output and encoder scratch;
its copy-buffer limit is not a total RAM limit.

On an image-enabled model, visual weights and immutable constants remain
unchanged; quantization selects only eligible text projections. Mixed-precision
image quality still needs separate trained-checkpoint qualification.

`PretrainedSource::load_chat_assets()` also acquires assets from a resolved Hub
snapshot or reads an existing bundle for re-export. `ChatTokenizer::from_assets`
and directory loading share the same parsing and rendering implementation.
The original tokenizer JSON, optional tokenizer-config JSON and chat template
are stored in a separate `clumsy.chat.v1` host-metadata record with
`format_version: 1`. The exact template is retained. At render time, HF
`generation` blocks preserve their whitespace controls; tag-like text inside raw
blocks and quoted literals stays literal. Chat tokenization and
`PretrainedSource::load_text_tokenizer()` ignore saved padding and truncation
for HF, GGUF and embedded tokenizers.
Embedded assets take precedence over sidecars; malformed embedded records fail
instead of silently falling back. Explicit server `--chat-assets` still overrides them.

When loaded with `ModelLoadOptions::images`, the bundle also contains declared
visual weights/projector, immutable constants and composite configuration. Exact
processor JSON is stored in `clumsy.image.v1` metadata. Embedded processor assets
are authoritative when loading the bundle with images enabled. A text-only export
includes only its declared text component. The CLI exposes this distinction as
`export --images`; see [portable image bundles](../inference/images.md#portable-image-bundles).

The selected `config.architectures` constructs the model through the existing
registry, with the ordinary legacy `model_type` fallback. There is no captured
graph or executable model code. Graph definitions can be a future versioned
extension; graph-only models are not supported. Runtime profiles, device settings,
conversations, KV caches and optimizer state are not included.

Output paths must be new; publication never replaces an existing file. Use a
`.safetensors` filename, not the `.json` or `.gguf` suffixes reserved for other readers.
`ExportReport.index` is the published file for this API and `shards` is one.
The weight-copy buffer is bounded, but header/host metadata is separate and must
fit the 100 MB Safetensors header limit. Single-file encoded offsets may be
unaligned; staged loading supports them.
Native export restrictions, including tensorwide HF FP8 rejection, are unchanged.
The [export CLI](../inference/serving.md#export-a-portable-model) uses the existing
CPU model loader, so it needs model-sized RAM despite bounded output copying.

## Hub resolution

With `ggml`, `PretrainedSource::resolve` uses `ArchiveConfig::from_gguf_archive`
to select a text importer by the file's `general.architecture`, not its name
or Hub repository. A `gemma4` file with supported dense PLE geometry uses the
Gemma decoder. Its token and per-layer embedding tables stay packed when
encoded, and its global attention uses the file's rotary frequency divisors.
Gemma GGUF accepts token IDs for eager text generation,
[resident text LoRA](../training/lora.md#resident-adapters-through-auto-or-placement)
on a frozen base and [full-rank QAT on selected projections](quantized-models.md#training-and-export).
Vision and native graph replay are not supported on this path.

A `qwen35` file uses the Qwen3.5 decoder. Its importer validates the
full-attention interval against the layer inventory. [Embedded tokenizers](#embedded-gguf-tokenizers)
are checked separately from weights.

Qwen3.5 and Gemma4 use the [shared archive lookup](../tensors/quantization.md#ggml-blocks-and-gguf-imports)
for their standard text weights, including the attention projections and norms.
The model still decides whether a layer needs K/V weights or reuses them. Both text decoders use
the same bias-free MLP with the layer's configured width and activation. Resolving
a name does not cast a weight: the layer still requires a supported dtype, shape and encoding.

`load_model` on a Qwen source binds
module names to GGUF ranges, retains compressed projections and output weights,
and decodes only the selected embedding rows. In inference, eligible small-row BF16 projections
with Q8_0, Q4_K, Q5_K or Q6_K weights use Clumsy's Rust MMVQ: it packs the activation to Q8_1 and
uses the original weight block scales. This can change logits relative to
rounding each weight to BF16. Eligible prefill projections in those formats can use the
[tiled integer product](../tensors/quantization.md#shared-cpucudahip-quantized-products);
it also consumes compressed weights directly. Ordinary norms consume stored
affine scales; DeltaNet uses its stored negative decay rate and tiled value
head order. No intermediate checkpoint is written. This path supports BF16
or supported packed projection matrices, F32 ordinary norm scales and F32
convolution weights. Qwen3.5 text supports [resident LoRA on a frozen GGUF](../training/lora.md#resident-adapters-through-auto-or-placement)
or [full-rank QAT on selected projections](quantized-models.md#training-and-export).
QAT can export packed replacements or a standalone native checkpoint; it does
not make every base-model weight trainable.
The fixed-token CPU comparison covers a small mixed attention/DeltaNet model
with Q4_K and Q2_K weights, not full-size native GPU inference.

`AutoTransformerModel::from_pretrained` accepts a local HF directory,
self-describing native file/index/configless directory, local supported GGUF,
or Hub ID. With `hf-hub` and `ggml`, `organization/repository/path/to/file.gguf`
selects one supported GGUF from a Hub repository instead of resolving `config.json`.
Existing local paths take precedence over bare IDs. A copied Hugging Face URL
always selects the Hub, even if a local path matches the repository or file.
A numbered member of a standard GGUF split
selects the complete set for supported architectures and weight formats. When opening
files directly, pass the ordered paths to `GgufArchive::open_split`; `GgufArchive::open`
refuses a single member even if it was renamed. The loader combines the inventory and
first-part metadata while retaining each file's tensor offsets and opened source for reloads. For **file acquisition only**,
`clumsy_transformer::pretrained::GgufSplit::select(part)` recognizes a numbered
part; `acquire(options).await?` returns the ordered local or cached paths, validating
known on-disk layouts independently of model architecture or decoder support.
For copied file URLs, including `?download=true`, use
`pretrained::Source::parse(url, options)?.acquire_split().await?` so the URL
is decoded before matching the numbered filename.
See [server file preparation](../inference/serving.md#split-gguf-files) for an example.
For sharded HF safetensors, pass
the model directory or Hub ID: the loader resolves all files referenced by
`model.safetensors.index.json` at the same revision.
Use `/` between repository path components. Shard names and repository paths
cannot contain empty, `.` or `..` components, backslashes or control characters.
Hub revisions may include slashes (such as `refs/pr/42`) but must also obey
these component rules and fit in 256 bytes.
Repository IDs require the optional `hf-hub` feature, not a workspace patch.
For ordinary HTTP downloads with Hub metadata, Clumsy requests the resolved
commit and checks the advertised nonzero size before sharing new cache entries.
The Hub client handles offline lookups. Xet transfers and fallback downloads
where a redirect hides Hub metadata rely on the client's own checks. The default
`HubRuntime::Owned` creates a download thread that owns its Tokio runtime,
client and repository. The application can keep using Clumsy's owned local runtime:

```rust,ignore
use clumsy_transformer::decoder::Submission;

let model = AutoTransformerModel::from_pretrained(
    "Qwen/Qwen3.5-0.8B",
    Device::Cpu,
    DecoderConfig { lane_count: 1, max_seq_len: 1024, ..Default::default() },
).await?;
let mut generator = model.into_generator(std::num::NonZeroUsize::new(32).unwrap())?;
let request_id = generator.submit(Submission::new(prompt_token_ids, 128))?;
while !generator.is_idle() {
    let step = generator.step().await?;
    for token in step.tokens {
        // Route each token using its request ID.
    }
}
```

Pretrained resolution supports SmolLM3, Qwen3.5 and Gemma4 through the
same config registry and model loader as local Auto loading. All three use the
same continuous generation adapter and `serve <MODEL>` command.
Qwen3.5 and causal Gemma4 E2B can explicitly load the paired visual component
through `ModelLoadOptions::images`; default loading remains text-only.
`from_pretrained_with_options` accepts explicit model options and
`PretrainedOptions`: optional revision and subfolder, cache directory, offline
mode, endpoint and Hub runtime policy. Leave `revision` and `subfolder` as
`None` to inherit a copied Hub URL's selectors, falling back to `main` and the
repository root. Explicit values must agree with the URL, even
`revision: Some("main".into())` or `subfolder: Some("".into())`.
To reuse a selection, pass the result of `pretrained::Source::parse` to
`PretrainedSource::from_source` instead of reparsing a normalized repository name.
For a known remote ID, `pretrained::Source::hub` skips local lookup.
`PretrainedSource::resolve` reads HF
configuration or native checkpoint headers without reading tensor payloads;
`load_chat_tokenizer` and `load_model` acquire their assets independently.
The requested load mode and capabilities are checked before weight acquisition,
including for Hub sources. An unsupported training request is not an unknown
architecture or a missing-backend error.

### Embedded GGUF tokenizers

Call `source.load_text_tokenizer().await?` on a resolved `PretrainedSource` to
encode text without a chat template or external files. The registered family
checks `tokenizer.ggml.model` and `tokenizer.ggml.pre` before reading the BPE
vocabulary, token types and merges. Array indices are token IDs.

| `general.architecture` | `model` | `pre` | Text rules |
| --- | --- | --- | --- |
| `qwen35` | `gpt2` | `qwen35` | Byte-level, single digits, no NFC normalization |
| `smollm3` | `gpt2` | `smaug-bpe` | Byte-level, groups of up to three digits, exact vocabulary matches first |
| `gemma4` | `gemma4` | absent | Spaces become `▁`; requires `▁` as a normal token, an unknown token and all 256 byte fallback pieces |

Use `encode(text, false)` for raw IDs. With `true`, Gemma prepends the declared
BOS when `add_bos_token` is set. That ID must fit both the tokenizer table
and the model's embedding table. Neither byte-level tokenizer adds BOS, and
none appends EOS. `load_chat_tokenizer()` also needs an embedded
`tokenizer.chat_template` and EOS. Chat encodes the rendered prompt as-is so a
template's BOS is not duplicated.

For a different tokenizer, incomplete tables or unsupported normalization,
provide a matching tokenizer explicitly where supported (for example,
`--tokenizer /path/to/tokenizer.json` for perplexity), or pass token IDs.
Match the vocabulary **and** merge order, not just the model name. GGUF loading
does not fetch sidecars. `load_generation_eos()` uses the file's stop IDs
independently of tokenizer construction; Qwen35 also recognizes conventional
control-token stops.

### Prepare files without constructing a model

`PretrainedSource::prepare().await` acquires the selected weights and validates
their headers plus inference generation metadata. It accepts no device or
decoder configuration and creates no model, Tensor or KV storage. Model-only
preparation does not require chat files; request those separately when needed:

```rust,ignore
let source = clumsy_transformer::PretrainedSource::resolve(
    "Qwen/Qwen3.5-0.8B",
    clumsy_transformer::PretrainedOptions {
        local_files_only: true,
        ..Default::default()
    },
).await?;
let tokenizer = source.load_chat_tokenizer().await?; // Optional for model-only use.
let prepared = source.prepare().await?;
println!("{} stored weight bytes in {} files", prepared.weight_bytes, prepared.weight_files);
```

Use `local_files_only: false` to acquire uncached Hub files. Cache-only failure
does not prove remote absence. A found index requires every referenced shard;
native and feature-gated local GGUF inputs preserve their existing source rules.
An explicit separate chat directory can instead be validated with
`ChatTokenizer::load`. Embedded assets remain authoritative when no override is
selected. The borrowed source can be retried after a cancelled acquisition.

`PreparedSource` contains architecture/model type, resolved Hub revision,
weight-file and tensor counts, and stored tensor payload bytes. The byte count
excludes headers and chat assets; it is not GPU allocation demand or total cache
disk usage. Preparation checks neither numerical payload contents nor runtime
model/device admission. The [inference preparation API](../inference/serving.md#discover-and-prepare-models)
adds complete chat preparation, bounded jobs, and source discovery records.

### Reload a resolved model

`PretrainedSource::model_load_plan(options).await` resolves the selected weight
files and captures configuration, loading policy and effective EOS. Its
`ModelLoadPlan::load(device).await` constructs a fresh numerical model each time
from the same opened source generation. The plan retains no device, Tensor,
decoder state or pinned weight cache; the caller can drop a model before loading
its replacement. Chat assets remain separately owned.

This avoids resolving a mutable Hub branch or reopening a replaced pathname
during logical request continuation. It does not snapshot mutable file contents:
the archive's immutable-source contract and length/mtime checks still apply.
Each load repeats normal model validation and resource preflight. See
[tool transcript replay](../inference/responses.md#release-and-replay) for the
service's exclusive admission, cancellation and artifact lifetime.

### Choose the Hub runtime

Applications already driving Tokio can use `HubRuntime::CurrentTokio` inside
their [`clumsy_runtime::nested` session](../runtime/index.md):

```rust,ignore
let source = PretrainedSource::resolve(
    "Qwen/Qwen3.5-0.8B",
    PretrainedOptions {
        hub_runtime: HubRuntime::CurrentTokio,
        ..Default::default()
    },
).await?;
```

The source then awaits HF directly on the current thread. Resolution and every
later asset download require the same actively driven Tokio runtime with I/O
and time enabled. Default `Owned` behavior does not change when a Tokio handle
is merely entered. Local directories ignore this setting. HF can still use
internal transfer workers, and synchronous cache writes can pause the caller.
See the [inference execution guide](../inference/execution.md) for cancellation,
shutdown and the workspace's HF progress-task backport.

Later files are pinned to the config's resolved commit. The index, shard
inventory and tensor assignments are validated by the ordinary archive loader.
No remote model code is executed. Local model directories follow filesystem
symlinks, so an existing HF `snapshots/<revision>` directory works directly,
including links to shared blobs outside it. No copy or special loading option
is needed. Index filenames must still be relative without `..` traversal;
shard inventories, tensor assignments and sizes are checked after resolution.

`into_generator` consumes the model and transfers its existing decoder and
allocated cache into the continuous batcher. Lanes must be empty, enabled
and resident. The application drives `step`, handles tokens and cancellation,
and owns the executor; no `Send`/`Sync` model requirement is added.

Local/Hub inference loads validate optional `generation_config.json` before
opening weights. A scalar or list `eos_token_id` overrides the model's EOS;
absent/null retains it, and an explicit empty list disables EOS stopping.
All IDs must fit the model vocabulary. Explicit `from_archive` loads and direct
`ContinuousBatcher::new` use the concrete model config EOS. Ordinary submissions
release the completed lane through decoder reset. Opt-in retained prepared
submissions instead preserve it for a compatible next turn.

Submissions default to greedy decoding. Use `submission.with_sampling(sampling)`
for per-request sampling. `PretrainedSource::load_sampling_hints()`
returns optional `SamplingHints` (`do_sample`, `temperature`, `top_p`) without
loading weights. Native exports carry these values with the model, independently
of neighboring HF files. The inference service can
initialize its [saved generation defaults](../inference/serving.md#saved-model-profiles)
from the checkpoint; later requests use the deployment's saved policy.

Qwen and Gemma Auto generation use one device and the
[shared KV policy](../inference/limitations.md#paged-attention-and-cache-formats).
Weights are [resident by default](../inference/limitations.md#weight-loading-and-placement).
Both can replay [eligible generated text tokens](decoding.md#native-decode-replay);
prompt processing stays eager.
Qwen convolution history/DeltaNet recurrence and Gemma sliding-window state are request-owned, so completed KV
blocks alone cannot provide global token-only prefix reuse. [Retained text and
prepared contexts](decoding.md#retained-generation-contexts) can reuse complete
lane state, including recurrence, windowed state and any image positions.
Generation availability does not establish qualification of every
backend, checkpoint, context length or task.
See [inference limitations](../inference/limitations.md).

## Chat templates

`ChatTokenizer` loads `tokenizer.json`, `chat_template.jinja` and optional
`tokenizer_config.json`. The template receives special-token strings, including
those stored under `content`. It supplies BOS itself; encoding the rendered
prompt does not add special tokens again. MiniJinja uses Hugging Face's
`trim_blocks` and `lstrip_blocks` settings and supports `break` and `continue`.

Use `clumsy_transformer::chat::Role` for user, assistant and tool messages.
Only the first message may be `System`. Both inference and training reject
`Developer` at the renderer boundary. The server's [Chat Completions adapter](../inference/responses.md#chat-completions)
combines leading instructions before rendering.

Pass a `ChatDate` to the renderer. Construct it with `ChatDate::from_ymd(2024, 5, 3)?`
or parse `"03 May 2024"` (`DD Month YYYY`, English). Templates see that string
as `today`. `strftime_now('%Y-%m-%d')` formats the same date as `2024-05-03`.
It supports `%Y`, `%y`, `%m`, `%b`, `%h`, `%B`, `%d`, `%e`, `%j`, `%a`, `%A`,
`%u`, `%w`, `%F`, `%D`, `%x` and `%%`. Other directives, including time of day,
fail rather than reading the clock.

## Weight loading options

Resident inference defaults to `weight_block_bytes: Some(256 << 20)` in both
the library and serving. Set `weight_block_bytes: None` per load, or enable
`unpacked-weights`, to keep individual allocations. Training always keeps mutable
individual weights. Models declare execution groups, and the shared
planner packs their canonical members. This preserves checkpoint representation
and aliases; packing is not quantization.

Native portable file-backed loads use the bounded concurrent loader in both GPU
completion modes, independently of packing. These defaults also apply with
`--no-default-features`. Each GPU owner's immutable completion options choose
cooperative polling or native waits while preserving transfer and prefetch APIs.
The library uses the application's file runtime; examples/tests use main/test
macros that create Clumsy's owned local runtime.
See the [runtime guide](../runtime/index.md) for executor integration.

SmolLM3 and Qwen3.5 Auto text inference support `WeightStreaming { budget_bytes,
slots, source }`. Qwen rolls whole decoder layers on one device. Smol also
supports explicit placement such as `model.embed_tokens=cpu`. Library callers pass
that string in `ModelLoadOptions::placement`; they do not get implicit
`CLUMSY_PLACEMENT` lookup. The CLI performs that lookup at startup.
Read [placement](placement.md), [streaming](streaming.md), and
[concurrent loading](concurrent-loading.md) for budgets and ownership.

## Further reading

- [Paged attention](../tensors/paged-attention.md) and [decoder lifecycle](decoding.md).
- [Quantized weights](../tensors/quantization.md) and [model conversion/evaluation](quantized-models.md), separate from KV formats.
- [Modules](modules.md), [custom MLPs](../tensors/custom-mlp.md), and [named state](named-state.md).
- [Resident training](../training/resident-models.md), [LoRA](../training/lora.md), and [optimizers](../training/optimizers.md).
- [Capture](capture.md) for the distinction between graph export and native decode replay.
- [Current inference limitations](../inference/limitations.md) for deferred model integrations.
