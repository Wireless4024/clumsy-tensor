# Qwen-Image 2.1 velocity component

`qwen::image2_1::dit::Transformer` predicts one BF16 velocity grid from text or
ordered reference conditioning, a noisy latent grid and a normalized timestep. It is a standalone
resident component built from the existing NN/Tensor operations. The
[FlowMatch Euler session](image-denoising.md) consumes its velocity output,
and the [VAE decoder](image-decoding.md) converts the final latent grid to RGBA;
this API alone does not produce an image or register a generation service.

## Load and run

```rust,ignore
use clumsy_transformer::qwen::image2_1::dit::Transformer;

let transformer = Transformer::load(pipeline_directory.join("transformer"), device).await?;
let velocity = transformer.velocity(
    &latents,                       // BF16 [in_channels, height, width]
    conditioning.hidden_states(),   // BF16 [text_tokens, context_in_dim]
    &[],                            // no reference images
    0.75,                           // normalized timestep in [0, 1]
).await?;
drop(transformer);
// velocity owns its BF16 [out_channels, height, width] allocation.
```

The [text conditioner](conditioning.md) supplies compatible rows. The caller
must keep its output on the DiT device and use matching checkpoint feature
widths. The encoder can be released before loading the DiT. There is no implicit
dtype/device conversion or token-cache allocation.

`load` accepts the transformer's `config.json` and ordinary Diffusers
`diffusion_pytorch_model.safetensors` or its shard index. Native
`model.safetensors` names also work. With `ggml`, the same directory may instead
contain `diffusion_pytorch_model.gguf` or `model.gguf`, with the original Diffusers
names or the stock `model.diffusion_model.` prefix. The GGUF reader preserves
packed Q8_0 weights. Fused `img_mlp.gate_up.weight` binds two disjoint leading-axis
regions in `[gate; up]` order; the loader neither materializes the fused parent
nor rewrites the checkpoint. Mixed fused/separate declarations and incompatible
shapes are rejected.
`from_archive` takes a validated `Config` and `SourceArchive`, including a
component-only native export or an explicitly opened GGUF weight source.
The [pipeline](image-pipeline.md#independent-configuration-and-weights) can resolve
configuration and weights from separate locations. Configuration remains explicit
when GGUF architecture metadata is absent; the component declarations validate
required names, shapes and encodings. Other GGUF naming schemes are unsupported.

For denoiser training, `Transformer::load_for_training(directory, device, TrainingWeights::Dense)`
loads dense BF16 weights as optimizer parameters. Pass `TrainingWeights::Lora(config)` instead
to freeze a safetensors or GGUF base and train only the factors of selected Linear
projections. Use logical names even when the GGUF stores one packed `gate_up.weight`:
`transformer_blocks.0.img_mlp.gate_layer` and `transformer_blocks.0.img_mlp.proj`
select the gate and up branches independently. Use `parameters()` for the optimizer and `velocity()`
for each fresh forward pass. When block activations limit the latent size of an adapter run,
[recompute them during backward](../training/lora.md#recompute-blocks-instead-of-retaining-activations). Prefix caches are inference-only: their keys and
values would become stale after a weight update.

With `ggml`, `TrainingWeights::GgufQat(["proj_out".into()].into())` trains the
output projection of an original GGUF in its source encoding. Use an encodable
packed Linear that binds a whole tensor; a slice of `gate_up.weight` is not an
independent GGUF replacement. Only the selected BF16 masters are trainable.
Export through `transformer.placement().export(path, ExportRequest::Qat { mode, metadata: &Default::default() }).await?`.
For `QatExport::Full`, open the exported `SourceArchive` and pass it to
`Transformer::from_archive` with the component config. For `TrainableOnly`, first
apply the export to the original GGUF weight source with `with_gguf_replacements`.
Both reloads are for inference and use the same component config; neither needs optimizer state.

Dense attention RMSNorm scales may be BF16 or F32. F32 storage is rounded to BF16
at the operation boundary so it preserves ordinary BF16 normalization semantics.
The stock F32 final adaptive projection likewise uses a temporary BF16 weight
for its existing matrix product. For a 4096×4096 projection this temporary is
32 MiB, in addition to its resident F32 source; account for it in execution
workspace. Other packed projections remain encoded, and no dense whole-model
copy is created.

A frozen GGUF projection keeps its packed weights; a QAT projection keeps a
BF16 master and quantizes it for each forward pass. The packed weight size is
therefore not a training-memory estimate or a throughput measurement.

After preparing the [seeded fixture](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/image2_1.md#qwen-image-21-dit-velocity),
the runnable example executes a complete velocity call and prints its shape,
first values and resident weight bytes:

```sh
CLUMSY_DEVICE=cpu cargo run --locked --release -p clumsy-transformer \
  --no-default-features --example qwen_image_velocity -- \
  clumsy-transformer/tests/fixtures/generated/qwen_image21_dit/transformer \
  clumsy-transformer/tests/fixtures/generated/qwen_image21_dit/reference-bf16-cpu.safetensors \
  rect2x4 0.73
```

Use the [CUDA setup](../backends/cuda.md) and `cuda,cublaslt` features for native
execution. `velocity_observed` exposes named intermediate tensors for diagnosis;
retaining those tensors increases execution memory.

## Apply a denoiser LoRA

Pass a local safetensors file, adapter directory, or Hub ID after the timestep.
For example, with the **full-size** Qwen-Image 2.1 denoiser and its input tensors:

```sh
CLUMSY_DEVICE=cpu cargo run --locked --release -p clumsy-transformer \
  --no-default-features --features ggml,hf-hub --example qwen_image_velocity -- \
  "$DIT_DIR" "$INPUTS" smoke 0.5 \
  lightx2v/Qwen-Image-2.1-Lightning 6b0a1176327c01522a44276c5da67331a025b6fc
```

To use the Pruna **ComfyUI Model Only** export, replace the adapter ID and revision
above with the following file identifier, commit, and model strength:

```text
PrunaAI/P-Q-Image-2.1-Comfy/p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors aa7dcecb1767e220e31a55706e33fd057c9a3fca 1.0
```

`dit::LoraAdapter::resolve` reads `pytorch_lora_weights.safetensors` by default,
or the exact file named by the caller. It delegates local file handling to
`clumsy_nn::peft::AdapterFile::open_component` with component `transformer`:

| Names on disk | Scaling |
| --- | --- |
| Component-prefixed pairs (`lora.down`/`lora.up` or `lora_A`/`lora_B`) with embedded `lora_adapter_metadata` | Rank and alpha from the embedded config |
| `lora_A.weight` and `lora_B.weight`, either bare or consistently `transformer.`-prefixed | Rank from the factors. Use the module's `.alpha / rank` when the scalar tensor is present, otherwise `1` |

`with_strength` multiplies the adapter scale (default `1`); zero does not bypass
target validation. One adapter must have a uniform rank and effective alpha.
Unsupported tensor names, unmatched factors, and unsupported projections fail
the load rather than applying a subset. `Transformer::load_with_adapter` keeps
the factors separate from the resident base. Loading a model-only file does not
import a ComfyUI workflow, configure its sampler, or change its timestep schedule.
For `clumsy-inference`, set `denoiser_adapter` in the
[served image model configuration](../inference/image-generation.md#start-and-configure),
not in individual generation or edit requests.

Call `trained.save_lora("my-style.safetensors").await?` on a LoRA training load
to export one new file of `transformer.<projection>.lora_A.weight` and
`.lora_B.weight` matrices. The exported B copy includes the training
`alpha / rank`, so its file scale is one; inference strength is not baked in.
This avoids requiring either consumer to infer alpha. It is an inference export,
not a lossless training checkpoint for arbitrary floating-point scales. If
folding the scale overflows F32 or rounds a nonzero product to zero, the export
fails and names the affected projection rather than writing an unusable file.

## Supported geometry and attention

### Reference conditioning

`velocity` and `prefill` take an ordered slice
of `ReferenceImage` values, each containing borrowed BF16 `[64,H,W]` latents
and its image-placeholder range in retained conditioning. Each raster latent
area must equal four times its placeholder count. Ranges must be ordered,
disjoint and in bounds. Reference rows replace their corresponding placeholders;
packed references stay in input order followed by target. Reference attention
is bidirectional within each image's block, including distinct adjacent image
blocks. Later blocks see preceding blocks, surrounding text remains causal,
and target rows see the whole prefix plus target. Prefix rows use timestep zero.

Each reference's rotary frame begins after preceding text and earlier reference
frames; following text resumes after its larger latent side. The target frame
uses non-image text count plus the sum of those larger sides, not the expanded
prefix length. The actual rotary frame must remain
below 8192, while expanded prefix rows can exceed 8192.

`dit::Config::prefix_cache_bytes` accepts shape-only `ReferenceShape` descriptors
and uses the same geometry/range validation to compute complete K/V admission
before loading. A single reference is a one-element slice; an empty slice follows
the text-only path. `PrefixCache::prefix_rows()` includes expanded
reference rows; `text_rows()` counts non-image text. Warm calls execute only the
target with independent copied prefix K/V. The [denoising session](image-denoising.md)
offers `new_with_references` and retains the borrowed inputs through denoising.

### Text-only conditioning

Each call accepts one nonempty, unpadded text prefix and one target latent grid.
The model must use patch size one and causal conditioning. H/W are positive,
even and at most 2048; the prefix has fewer than 8192 rows. These bounds preserve
the upstream positive/negative rotary table domains. Inputs are dense BF16 on
the component's device. Uncached velocity calls can differentiate target latents,
conditioning rows and reference latents through frozen weights (including Q8_0).
Track the inputs with `with_grad()` and backpropagate an F32 loss on the returned
velocity. For edits, conditioning slots replaced by reference latents receive no
direct gradient. The VAE can encode tracked F32 RGBA pixels and decode tracked
BF16 latents, so a loss on decoded pixels can reach the reference pixels through
an uncached edit step. This does not train or rewrite the DiT or VAE weights.
Prefix-cache calls still require untracked inputs.

CHW latents flatten in row-major spatial order with no 2×2 channel packing.
Text rows precede image rows. Adjacent rotary pairs use three axes: text row j
has `(j,j,j)`, and image position `(r,c)` has
`(text_tokens,r-height/2,c-width/2)`. This differs from the text encoder's
split-half rotary representation.

Text attention is causal and cannot read image rows. Image attention reads the
whole text/image union in one noncausal softmax. The two domains compose existing
SDPA calls and require no new kernel or dense quadratic mask. The shared learned
timestep modulation uses t=0 for every text row and the caller's timestep for
image rows. Final adaptive normalization selects the same rows.

Batching and padding are not supported. The component returns target-only velocity, while the upstream
transformer returns the joint sequence for its pipeline to slice.

## Reuse a request's text prefix

`prefill` predicts the first velocity through the ordinary joint path and returns
an immutable `PrefixCache` for later calls with the same model and target geometry:

```rust,ignore
let text = conditioning.hidden_states();
let cache_limit = transformer.config().prefix_cache_bytes(text.layout().dim(0), &[])?;
let (first_velocity, prefix) = transformer.prefill(
    &latents, text, &[], 0.75, cache_limit,
).await?;
let next_velocity = prefix.velocity(&next_latents, 0.70).await?;
assert_eq!(prefix.retained_bytes(), cache_limit);
drop(prefix);
// The velocity tensors remain owned after the cache and model are released.
```

The cache borrows its exact transformer and owns independent per-layer copies
of K after normalization/RoPE and projected V. It accepts no replacement model
or conditioning. The snapshot is taken during successful prefill; later mutation
through a `TensorMut` alias or release of the input conditioning cannot change
it. Both the full cache and first velocity are returned only after execution
completes. A failed or cancelled prefill publishes neither.

Warm calls compute image rows only through the same projections, normalization,
residuals and MLP. Target attention remains one noncausal operation over
`[cached text K/V, current image K/V]`. The original timestep/modulation dtype
boundaries remain in place; copying K/V adds no dtype conversion. Both height
and width are bound to the request, so even an equal-area H/W swap is rejected
before weight acquisition. Device, BF16 inference dtype and timestep checks
also apply to every cached call.

The explicit cache limit covers retained tensor payload:
`4 * layers * text_rows * hidden_width` bytes for BF16 K and V. It is independent
of image area and weight encoding. The two-layer, width-256 fixture retains
6,144 bytes for three text rows; the original 32-layer, width-4096 configuration
requires 512 KiB per row. `prefix_cache_bytes` checks sizing without allocation,
and insufficient limits are rejected before execution. Copies own exactly the
prefix payload, even when a contiguous slice would retain a larger joint
allocation. Host descriptors, forward temporaries (including concatenated K/V)
and caller-retained observations are outside this limit.

`prefill_observed` exposes full joint intermediates; `prefix.velocity_observed`
exposes target-only block intermediates. The [denoising session](image-denoising.md#optional-prefix-cache)
can own this cache and populate it on its first successful step. Each request
owns its cache; there is no implicit cross-request lookup or cache offloading.

## Loading and representation

`clumsy_transformer::ResidentOptions` supplies the same policy as for conditioning:
weight budget, block size, managed host/pinned admission and load progress.
`placement().resource_bundle()` describes resident backing. These loading limits
exclude forward temporaries, caller inputs and returned velocity; they are not
a whole-pipeline execution-memory reservation.

The original Q8_0 export fixture encodes only attention and feed-forward projection matrices.
Normalization, text/image input projections, timestep/modulation, final adaptive
scale and output projection remain dense. Export selects
`QuantizedFormat::Q8_0`; reload preserves physical 34-byte blocks of 32 values
and executes through the existing Linear operators. Dense-versus-Q8 differences
are quantization diagnostics, not same-weight reference parity or trained-image
quality qualification. The separate
[stock-layout fixture](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/image2_1.md#qwen-image-21-stock-gguf-layouts)
also exercises packed timestep, modulation and output projections, prefixed
fused weights and dense F32 scales against identical native weight values.

Q8_0 models use the same prefix API. Their cache contains dense BF16 activations,
so it has the same byte accounting as a dense model's cache.

## Reference scope

The reference driver calls the actual Diffusers transformer at revision
[`d9586a3`](https://github.com/huggingface/diffusers/blob/d9586a3dc62cce5091bdb7cff981d725f4a6dfe5/src/diffusers/models/transformers/transformer_qwenimage21.py).
It saves locally seeded BF16 weights, rectangular latent/text inputs and ordinary
intermediates. It verifies FP32 nonpersistent timestep frequencies after loading,
following the precision issue described in
[Diffusers #14935](https://github.com/huggingface/diffusers/issues/14935).
CUDA references retain the upstream boolean text mask and record the ATen
attention operators actually selected. No pretrained weights are downloaded.

The fixture uses two layers, two 128-wide heads, released `[16,56,56]` rotary
axes and 64 input/output channels. It checks both rectangular orientations and a
sequence crossing the existing 64-key attention split. Structural tests cover
causal text isolation, timestep-independent prefix rows, bidirectional image
attention, strided inputs, early input/admission errors and owned output after
component release. See the manual recipe for numerical qualification results.

Independent BF16/F32 reference comparisons use the
[non-text numerical policy](../development/testing.md#non-text-bf16-and-f32-references).
Exact inputs, rotary geometry and cache ownership checks keep their separate
contracts. Complete diagnostics can locate differences without establishing a
reference pass.

CUDA and HIP pass the [seeded velocity references](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#current-bounded-qualification),
including the 85-token case, single-reference editing and asymmetric
multiple-reference editing. The wide-prefix and 40-step cached-session
references also pass. The independent-reference allowance does not apply to
same-implementation consistency checks.

The [prefix-cache recipe](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/image2_1.md#qwen-image-21-request-local-prefix-cache)
compares actual upstream extraction/reuse and 40 cached denoising steps under
the same reference policy. Cache ownership, cancellation/retry, payload limits
and target-only execution have independent exact or same-implementation checks.

Ordered-reference fixtures cover four single-reference layouts and asymmetric
multiple-reference layouts. At D128 attention on SM89, a saved-input replay
showed 32-key noncausal Flash tiles in the donor and 64-key tiles in the shared
native kernel. Masked text uses the donor's separate efficient attention kernel.
Even exact Q/K/V and rotary inputs need not produce identical attention outputs.

These bounded checks do not establish trained-checkpoint image quality,
scheduler or VAE correctness, full-resolution performance or serving support.
