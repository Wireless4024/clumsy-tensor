# Conditioning for Qwen-Image 2.1

The `qwen::qwen3_vl::TextEncoder` returns the final decoder layer's
output **before the final model RMSNorm**, with shape `[tokens, hidden_size]`
and BF16 values. It loads the embedding and decoder layers through the existing
archive, placement, packing and resident-admission machinery. The final model
norm, vocabulary head and vision tower are not declared.

This is a component API. It does not implement the causal-LM Auto interface,
allocate a persistent token cache or advertise chat/image generation.

## Load and encode

A local Image 2.1 pipeline directory supplies `text_encoder/config.json`, its
safetensors files or shard index, and `processor/` tokenizer/template assets:

```rust,ignore
use clumsy_transformer::{ResidentOptions, qwen::image2_1::TextConditioner};

let conditioner = TextConditioner::load(
    pipeline_directory, device, ResidentOptions::default(),
).await?;
let conditioning = conditioner.encode("A red cube on a wooden table.", 512).await?;
drop(conditioner);
let vectors = conditioning.hidden_states();
let token_ids = conditioning.tokens();
```

The output owns an independent allocation containing only the retained rows, so
it remains valid after the encoder is released. The [DiT velocity component](image-velocity.md)
accepts these rows with a matching feature width and device.

The runnable example prints the resulting shape, retained token IDs and resident
weight bytes:

```sh
CLUMSY_DEVICE=cpu cargo run --locked --release -p clumsy-transformer \
  --no-default-features --example qwen_image_conditioning -- \
  /path/to/Qwen-Image-2.1 "A red cube." 512
```

Use the existing [CUDA setup](../backends/cuda.md) and `cuda,cublaslt` features
for native execution. A small seeded pipeline directory is prepared by the
[conditioning fixture recipe](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_vl.md#qwen3-vl-text-conditioning).

## Prompt and output contract

`image2_1::PromptProcessor` loads assets independently of weights. It preserves
the pipeline's literal system/user/assistant template, whitespace and final
newline. An empty prompt becomes one space. It derives the number of system
tokens from the checkpoint's system-only template and verifies that the raw
prompt begins with that token prefix.

The encoder consumes the complete sequence. Only then does `TextConditioner`
remove the system rows. User-role delimiters, the user's text and the assistant
prefix remain. The returned token IDs identify those rows.

Text-only calls accept one unpadded prompt; every output row is valid. Context
overflow and image/video markers are errors; input is never silently truncated.
Batching and padded inputs are unsupported.

For image conditioning, load `qwen3_vl::vision::VisionEncoder` from the
full wrapper configuration and dense BF16 visual weights. Its image processor
uses the paired pixel settings, and `encode` returns main and DeepStack feature
tensors. `encode_images` returns one feature bundle per prepared image, retaining
input order and each image's geometry. The visual loader declares only visual members, so accompanying
language weights are not loaded. Release it before loading the text encoder
when using serial residency.

For a loss on still-image conditioning, load both encoders from the same dense
BF16 checkpoint with `VisionEncoder::load_for_training` and
`TextEncoder::load_for_training`. Keep both owners alive, pass the features from
`vision.encode_images(...)` to `text.encode_visuals(tokens, ranges, &features)`, and call
`autograd::backward(&loss, None, BackwardMode::Detached).await?`.
The final argument of each loader selects what to train. `None` trains that encoder's
dense weights; `Some(clumsy_nn::LoraConfig { targets, rank, alpha })` freezes
them and exposes only the selected A/B factors through `parameters()`.
For text, `TextEncoder::load_for_training(config_dir, weights, device, lora)` accepts
`None` for the directory's safetensors or `Some(gguf_path)` for a separate frozen
text GGUF with matching configuration (`ggml` feature). The frozen text projections
use the same packed arithmetic as inference when the device and layout support it.
Otherwise, the projection uses the weight's logical BF16 values; see
[quantized products](../tensors/quantization.md#shared-cpucudahip-quantized-products).
The vision tower still requires dense BF16
weights. Use an exact constructor scope, without `.weight`: for example,
`model.visual.merger.linear_fc2` on vision or
`model.language_model.layers.1.self_attn.q_proj` on text. A loss can propagate
through both owners, but each optimizer updates only the parameters it is given.
An adapter run on the text encoder can [recompute its layers during backward](../training/lora.md#recompute-blocks-instead-of-retaining-activations).
The inference text encoder does not accept tracked visual features. Gradients
can reach the main and DeepStack visual projections, not the raw RGB pixels. This is not
chat-model fine-tuning: the final RMSNorm and vocabulary head are not trained.

`TextConditioner::encode_images(prompt, max_tokens, &features)` uses the
checkpoint's ordered `<image1>` through `<imageN>` template and expands each
placeholder to that image's merged visual-grid area. `TextEncoder::encode_visuals`
offers the same backbone operation for an explicit token sequence, ordered
image ranges and feature bundles. Ranges must be nonempty, ordered, disjoint,
in bounds and cover exactly the image-pad tokens. Visual rows replace token
embeddings; each image's spatial MRoPE advances the compressed cursor by its
largest merged side. Its DeepStack output `j` is added to the matching image
rows after text layer `j`. The output stays before final RMSNorm and removes
only the system prefix. `TextConditioning::image_ranges()` returns all retained
spans for denoising. `Prompt::image_ranges()` includes the system rows instead.
The raw user prompt must not contain media tokens. See the
[serial editing API](image-pipeline.md#edit-reference-images).

For a backbone-only caller, `TextEncoder::load` takes the text-encoder directory.
`from_archive` accepts an explicit `Config` and ordinary `SourceArchive`.
`encode` retains every input row, including any system context; it applies no
prompt formatting or trimming. `encode_observed` exposes ordinary named
intermediates to a diagnostic callback. Keeping callback tensors retains their
memory.

## Memory and weight representation

`clumsy_transformer::ResidentOptions` supplies the single owner's weight budget, compact block
size, managed host/pinned/headroom policy, caller-retained host bytes and optional
`LoadProgress`. The loader checks declared backing before materialization and
publishes the component bundle and admission report. A caller can inspect
`encoder.placement().resource_bundle()` to compose later execution phases.

These loading limits exclude temporary activations and returned conditioning.
The prompt's token limit bounds sequence length; it is not a total execution
memory reservation. Concurrent unrelated GPU allocations can still change
available capacity.

Native safetensors can retain GGML Q8_0 projection matrices through the ordinary
Linear path. The placement exporter selects those matrices with
`QuantizedFormat::Q8_0`; supply configuration separately when reopening a
component-only archive.

`TextEncoder::load_for_qat(config_dir, device, target, format)` trains one
dense BF16 text projection with an explicit GGML encoding (such as `Q8_0`).
Use the full HF language scope, e.g. `model.language_model.layers.1.self_attn.q_proj`.
`parameters()` exposes only its BF16 master. Use the normal `encode_visuals`
conditioning loss; the visual encoder and its processor stay separate. Write
the standalone text weights with `Placement::export` and `ExportRequest::Qat` in
`QatExport::Full` mode, then reopen them with `TextEncoder::from_archive`.
For saved PEFT factors instead, pass the original base and `AdapterFile` to
`TextEncoder::from_archive_with_adapter`. A text-only checkpoint can save its
factors under `layers.*` or `language_model.layers.*`; the loader resolves these
against the same language root as the base weights. Visual factors are not
language projections.

With `ggml`, the stock Qwen3-VL `token_embd` / `blk.*` GGUF layout is also
supported. Open it with `GgufArchive`, check `Config::validate_gguf`, then pass
`into_inference_weight_source()` to `from_archive`. Eligible text projections
use packed weights and activations. The
[pipeline's independent component sources](image-pipeline.md#independent-configuration-and-weights)
perform this validation automatically for an encoder weight override. It checks
the architecture, dimensions, context and rotary geometry against the supplied
HF configuration before reading payloads. `TextEncoder::load` retains its native
directory discovery contract.

A packed embedding remains packed in placement; lookup decodes only requested
rows to BF16. GGUF F32 normalization scales remain physically F32 and are rounded
to BF16 at execution, preserving the existing normalization boundaries. The
unused final norm, output head and visual tensors remain undeclared. Streamed
weights, training a new master from GGUF, and multi-owner placement are outside this component's scope.

Select a direct block encoder for a native projection-only export:

```sh
cargo run --release --locked -p clumsy-transformer --no-default-features \
  --features ggml --example qwen_image_conditioning -- \
  export q4_k /models/qwen-image/text_encoder /models/qwen-image/text-encoder-q4k.safetensors
```

Preparation loads only the text backbone on CPU, uses a 64 MiB export buffer,
and requires a new output path. Its resident host weights are separate from that
buffer. Embeddings and norms stay dense; the seven attention/MLP projections per
layer must fit whole blocks of the selected format. This is a lossy weight variant, not a lossless archive
conversion. Supply the result as the image API's `text_encoder_weights` override.

## Reference boundary and scope

The reference exporter captures both the last HF decoder output and the input
to its final norm. It verifies that they agree and that applying the final norm
changes the result. This avoids relying on the version-dependent interpretation
of `hidden_states[-1]`. See the
[Transformers output-capture change](https://github.com/huggingface/transformers/pull/48087)
and the
[pinned Diffusers conditioning implementation](https://github.com/huggingface/diffusers/blob/d9586a3dc62cce5091bdb7cff981d725f4a6dfe5/src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py).

The fixtures use locally seeded weights, actual 128-wide attention heads,
4:1 grouped-query attention, the released rotary geometry and official processor
assets. Independent BF16/F32 comparisons use the
[non-text numerical policy](../development/testing.md#non-text-bf16-and-f32-references);
the causal-LM perplexity rule does not qualify these hidden states. Exact
tokenization, retained-row and isolation checks keep their own assertions.
Diagnostic-only reference calls report every boundary without qualifying it.

The [seeded conditioning and visual-reference checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#current-bounded-qualification)
pass on CUDA and HIP, including the longer conditioning attention case.
Q8-versus-dense comparisons measure quantization differences separately.

These checks do not establish trained-checkpoint quality or qualify the DiT,
scheduler, VAE or image service. The checkpoint and tokenizer have their own
licenses, separate from the Rust implementation's license.
