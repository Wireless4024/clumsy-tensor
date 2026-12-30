# Qwen-Image 2.1 serial pipeline

`qwen::image2_1::pipeline::Pipeline` connects text or ordered reference-image
conditioning, cached denoising and RGBA decoding. It consumes a prompt and a uniquely owned
BF16 initial latent grid, then returns an owned BF16 RGBA image. Each request
loads, executes and releases one heavy component at a time on the same `Device`.

## Open sources and generate

```rust,ignore
use clumsy_transformer::{
    qwen::image2_1::pipeline::{GenerateOptions, Pipeline, Sources},
    ResidentOptions,
};

let sources = Sources::open(
    directory.join("processor"),
    directory.join("text_encoder"),
    directory.join("transformer"),
    prepared_vae_path, // explicit Decoder::prepare output, or a dense BF16 directory
    directory.join("scheduler"),
).await?;
let mut pipeline = Pipeline::new(sources, device, ResidentOptions::default())?;
let options = GenerateOptions::new(prefix_cache_byte_limit); // 40 steps
let rgba = pipeline.generate("A red cube.", initial_latents, options, |_| Ok(())).await?;
```

`Sources::open` reads configuration, tokenizer and archive metadata, without
materializing component weights. Sources remain captured across calls; each load
forks their opened file handles instead of resolving the checkpoint pathname
again. Keep checkpoint files immutable. The public `Checkpoint` fields also
accept explicitly opened native archives. Use `Sources::open_components` below
when configuration and weight files are stored independently, including native
Q8_0 exports and stock GGUF. The transformer directory also accepts a
[supported DiT GGUF](image-velocity.md) with `ggml`; its packed source is forked
and loaded only for denoising. The decoder uses dense BF16 weights; prepare
original F32 VAE checkpoints explicitly with
[the existing preparation API](image-decoding.md#loading-and-arithmetic).
The pipeline requires file-backed archives and rejects in-memory sources in its
constructor: forking owned bytes would copy a complete payload before phase
admission. Standalone component APIs retain their existing in-memory support.
Other caller-owned host backing belongs in `ResidentOptions::retained_host_bytes`.

For a single request, call `sources.prepare_request(prompt, references, options)`
before opening a device. Pass an empty vector for generation. The returned
`PreparedRequest` keeps the checkpoints, tokenized prompt and ordered reference
pixels together. Use `request.latent_shape([height, width])?` to size your BF16
noise, then `request.run_observed(device, loading, adapter, noise, observe).await?`.
Pass `None` without a denoiser adapter. Preparation distinguishes configuration,
image and prompt errors; execution reuses the token IDs and visual plan.

`Pipeline::new` rejects unsupported component modes and checks that the text
feature widths and latent channels match. For reference images, it also checks
the DeepStack count against the text layers and the image token against the
text vocabulary. Each component checks its own geometry when it is built.
A request checks prompt length, BF16 dtype, device identity,
unique input ownership, latent geometry, schedule and cache limit before loading
the encoder. The initial tensor must own its backing uniquely; retaining a clone
is rejected. Ordinary views charge their entire storage allocation. Read-only
storage requires an independent copy: representation-local regions can expose
a smaller extent than the retained parent allocation. An explicit
`copy().await?` preserves the bits for those inputs or when a caller also needs
to keep its original sample.

The component sequence is:

1. Load the encoder, produce the retained conditioning rows and complete their
   independent copy. Drop the encoder and await its release.
2. Load the DiT, run the complete schedule with request-local prefix reuse, and
   consume the session. Drop the prefix, DiT and conditioning, then await release.
3. Load the VAE, decode the final latent grid and complete execution. Drop the
   VAE and latents, await release, and publish the RGBA tensor.

Conditioning and latents stay as BF16 tensors on the same execution owner. The
wrapper adds no casts, packing or normalization. The existing VAE handles latent
statistics and produces `[4,16H,16W]` RGBA in `[0,1]`, including alpha. Initial
noise generation, CFG, batching, output encoding and serving remain
separate caller responsibilities. The inference server's
[direct image API and dashboard](../inference/image-generation.md) supply seeded
noise and PNG encoding around this numerical pipeline. The server uses
`vae::rgba8_from_planar` to interleave the four channels. A non-finite value in
any channel, including alpha, fails the request instead of producing a PNG.

## Edit reference images

Editing adds an independently loaded Qwen3-VL visual encoder and the VAE encoder.
The text and DiT weight sources can still be Q8_0. The visual and VAE sources
must contain their dense BF16 tensors; a decoder-only prepared VAE artifact
does not contain the encoder needed here.

```rust,ignore
use clumsy_transformer::qwen::image2_1::pipeline::{ComponentSource, ReferencePixels};

let sources = sources.with_vision(
    &processor_directory,
    ComponentSource {
        config: &full_qwen3_vl_config,
        weights: Some(&vision_bf16_safetensors),
    },
).await?;
let mut pipeline = Pipeline::new(sources, device, loading)?;
let reference = ReferencePixels::new([height, width], interleaved_rgba8)?;
let rgba = pipeline.edit_images(
    "Make the cube blue.", &[reference], initial_latents, options, |_| Ok(()),
).await?;
```

`edit_images` takes a nonempty ordered slice; an empty
slice is rejected, and `generate` is the path without references. For multiple
images, reference numbering in the prompt follows the slice order:

```rust,ignore
let references = [background, person];
let rgba = pipeline.edit_images(
    "Place the person from image 2 into the room in image 1.",
    &references, initial_latents, options, |_| Ok(()),
).await?;
```

`ReferencePixels` accepts height/width in that order, each a positive multiple of
32 and at most 4096. The pixels must already have the desired reference size.
The pipeline requires the visual processor to preserve that size and performs
no implicit resampling. It retains alpha for the VAE and composites RGB over
white for vision. The VAE receives F32 values in `[0,1]`, applies `2*x-1` in F32,
then encodes in BF16. The deterministic posterior mean is normalized using the
checkpoint's latent channel statistics. Initial target noise remains independent
of the reference image; editing does not blend a noisy copy of that image.

The visual tower returns separate main and DeepStack features for each image,
then releases before the text encoder loads. Those features replace the prompt's
corresponding expanded image slots in input order;
the corresponding DeepStack output is injected after each of the first text
layers. Each image advances the compressed text rotary cursor by its largest
merged side. The text encoder releases before one VAE encoder processes the
references sequentially. All normalized reference latents remain alongside
conditioning while the DiT runs. Finally, reference tensors and DiT release
before the VAE decoder loads.

The denoiser replaces each visual placeholder with four raster reference-latent
rows. Prefix admission therefore uses expanded text/reference rows, not the
VLM token count. The original 32-layer, width-4096 DiT retains 524,288 bytes of
K/V per prefix row. A 512×512 reference contributes 512 MiB; two such references
contribute 1 GiB before text. A 1024×1024 reference contributes 2 GiB before text.
Each image remains a separate internally bidirectional prefix segment, including
adjacent image spans. Later segments can attend to preceding segments. Choose an explicit
`max_prefix_cache_bytes` that fits the request. The text-generation default is
not automatically increased. Scheduler resolution shift uses target geometry.

`edit_images` has the same event, observer cancellation and cleanup contract
as generation, with two additional phases: `Vision` and `ReferenceEncoding`.
Use `workspace.vision` and `workspace.reference_encoding` for their additional
activation reserves, and `GenerateOptions::encode` to cap each encoder
attention score tensor. Admission sums all retained RGBA inputs, visual features,
reference latents and expanded prefix K/V. VAE upload/conversion charges use the
largest current reference because encoding is sequential. Masks, strength
controls and batched outputs are outside this API.

## Independent configuration and weights

`ComponentSource` separates a component's configuration from an optional weight
source. `config` may name the directory containing `config.json` or the JSON file
itself. With `weights: Some(...)`, source resolution opens only that selected
archive; there need not be an original checkpoint beside the configuration.
With `weights: None`, existing directory/prepared-artifact discovery is retained.

```rust,ignore
use clumsy_transformer::qwen::image2_1::pipeline::ComponentSource;

let sources = Sources::open_components(
    processor_directory,
    ComponentSource { config: &encoder_config, weights: Some(&encoder_gguf) },
    ComponentSource { config: &dit_config, weights: Some(&dit_gguf) },
    ComponentSource { config: &vae_config, weights: Some(&vae_bf16_safetensors) },
    scheduler_directory,
).await?;
```

With `ggml`, the encoder accepts the stock Qwen3-VL GGUF layout and validates its
header against the supplied HF configuration. Packed embedding lookup decodes
only requested rows. The DiT accepts Diffusers names or the stock prefix and
fused `[gate; up]` projections, binding their physical regions without a dense
whole-model expansion. Dense F32 normalization scales and final modulation
weights are rounded to BF16 during execution, preserving the existing numerical
boundaries. Their temporary casts belong in the workspace allowance, while their
physical source storage remains in the component's weight admission.

The stock BF16 VAE safetensors can be read with its original separate config;
only the decoder's required tensors are declared. The inference server's
[Hub recipe](../inference/image-generation.md#download-a-hub-recipe) supplies
these independently pinned files from the cache. None of these source adapters
changes the one-heavy-component-at-a-time sequence or adds checkpoint conversion.

Use `Pipeline::with_denoiser_adapter` with a [resolved denoiser LoRA](image-velocity.md#apply-a-denoiser-lora)
to apply it only during denoising. Text conditioning and VAE loading are unchanged.

## Admission and release

Each loader first resolves its ordinary physical weight and staging geometry.
Before loading payloads, the pipeline combines that geometry with the request's
live tensors, planned outputs, prefix K/V and explicit workspace reserve through
`clumsy_nn::resource::Bundle`:

| Phase | Already live | Planned request backing |
| --- | --- | --- |
| Vision, editing only | Initial latent storage | Pixel tensors, main/DeepStack features, visual workspace |
| Conditioning | Initial latent storage, visual features when editing | Retained conditioning, encoder workspace |
| Reference encoding, editing only | Initial latents and conditioning | Largest current F32 RGBA input, all normalized reference latents, encoder workspace |
| Denoising | Conditioning, current latent storage, reference latents when editing | Next latent, expanded prefix K/V, denoising workspace |
| Decoding | Final latent storage | RGBA output, decoder workspace |

Live storage is charged once and is excluded from additional device allocation
demand. Native pool credit is evaluated once for each combined phase. The next
phase is checked after the previous model has been dropped and stream-ordered
frees have completed. The supplied `ResidentOptions` policy applies to every phase;
`weight_budget` remains the component's resident weight budget.

`GenerateOptions::workspace` declares extra simultaneous execution backing for
each phase. It defaults to zero, which declares no activation coverage. Set it
from the workload's known peak requirements. These bytes are admission reserves,
not allocated scratch buffers; ordinary allocation failures can still occur.
Weights, staging, handoffs, final outputs and prefix storage are accounted
separately, so do not include them again in the reserve. VAE attention score
limits still bound individual score tensors, not the complete encoder/decoder
workspace. Editing also charges borrowed RGBA8 host pixels and a bounded host
conversion reserve during the image-encoding phases.

Admission is a fresh availability snapshot, not a reservation, RSS limit or
automatic activation estimator. The mutable pipeline borrow serializes its own
requests; callers must coordinate independent users of the physical device.
The device and reusable native pool may stay allocated after a phase. Pool
reserved bytes do not mean that retired weights are still live.

`generate` passes its observer owned metadata for admitted, loaded and released
components and completed denoising steps. It never gives the observer component
or tensor handles. A released event follows completion of teardown; the next
component has not loaded yet. Returning an error stops the request, releases
its owners and awaits cleanup before returning. Once request execution starts,
cancelling the future retains cleanup ownership until its native drain completes,
which may block the cancelling thread. This explicit drain guarantee begins on
the first poll. Dropping an unpolled future uses the input tensor's ordinary
destruction; the next started request synchronizes before admission. No partial
image is returned. Retry starts a fresh request using the captured sources.

## Run the example

The example writes all four output channels to PNG. After preparing the existing
[component fixtures](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/image2_1.md#qwen-image-21-component-residency), run:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-transformer \
  --no-default-features --features image-io --example qwen_image_pipeline -- \
  clumsy-transformer/tests/fixtures/generated/qwen3_vl/processor \
  clumsy-transformer/tests/fixtures/generated/qwen3_vl/text_encoder \
  clumsy-transformer/tests/fixtures/generated/qwen_image21_dit/transformer \
  clumsy-transformer/tests/fixtures/generated/qwen_image21_vae/vae \
  clumsy-transformer/tests/fixtures/generated/qwen_image21_scheduler/scheduler \
  clumsy-transformer/tests/fixtures/generated/qwen_image21_dit/reference-bf16-cpu.safetensors \
  rect2x4.latents 'A red cube.' 24576 output.png 2
```

Omit the final step count to use 40. Use the [CUDA setup](../backends/cuda.md)
and `built-in,cuda,cublaslt,image-io,ggml` for native Q8_0-capable execution.
The fixture has 12 retained text rows, two DiT blocks and hidden width 256, so
its prefix occupies `4 × 2 × 12 × 256 = 24,576` bytes. Its initial latent grid is
`[64,2,4]` and its RGBA output is `[4,32,64]`.

Lifecycle qualification compares the final output bits with direct calls to the
same existing components on identical initial inputs, for dense BF16 and Q8_0
projections. This checks orchestration and representation preservation.

## Independent reference and numerical limits

The separate [full pipeline reference](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/image2_1.md#qwen-image-21-full-pipeline-reference)
invokes the actual pinned Diffusers pipeline from prompt to returned BF16 RGBA,
using the same initial latent bits and 40 cached denoising steps. CPU and CUDA
diagnostics compare conditioning, every velocity/update and decoder boundaries.
Public `Pipeline` output must exactly match the observed component sequence.
Recorded upstream velocities replay through Euler bit for bit on both backends.

Independent BF16/F32 boundaries use the
[non-text numerical policy](../development/testing.md#non-text-bf16-and-f32-references).
Exact public/component composition and recorded-velocity Euler replay keep
their separate assertions. A complete diagnostic run does not itself establish
that every reference boundary passed its bounded-tail, hard element and
relative-L2 checks.

**The full seeded pipeline fails numerical qualification on CUDA and HIP.**
Conditioning and all 40 denoising updates pass, but `decoder.conv_out` exceeds
both the nominal-tail and hard element limits. Relative L2 below 1% is not
sufficient. See the [per-backend measurements](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#current-bounded-qualification).

One- and two-reference edits fail earlier on both GPUs. The first reference's
VAE posterior mode exceeds the nominal-tail allowance even though it meets
the hard and relative-L2 limits. The standalone DiT comparisons pass, including
the [multiple-reference attention case](image-velocity.md#reference-scope).
Exact public/manual composition for dense and Q8 sources, admission and
cancellation checks do not qualify the VAE.

GGML Q8_0 projection checks compare with both dense HF and local dense execution,
keeping the VAE dense. They characterize this seeded fixture, not trained image
quality, full-resolution behavior, full-model memory capacity, performance or
HIP quantization parity.
