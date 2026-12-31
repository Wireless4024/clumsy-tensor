# LoRA training and dense export

Adapt an existing model without replacing its ordinary `Linear` fields.
A `LoraConfig` selects exact constructor scopes and factor rank/scaling. The
checkpoint stays frozen; the optimizer updates only the selected factors.
A supported inference load can then [apply the saved factors](#apply-saved-factors-without-training)
without merging them, from such a run or from a [PEFT adapter](#load-a-peft-adapter).

An adapted projection adds the scaled `B(A(x))` to the output of its unchanged
base weight. [Linear computation](#linear-computation) gives the formula and the
precision of that add.

For a SmolLM3, Qwen3.5 or Gemma 4 text GGUF, compare [full-rank QAT and low-rank LoRA](../models/quantized-models.md#choosing-between-full-rank-qat-and-low-rank-lora)
before choosing an update: training memory and inference cost are separate decisions.

## Resident adapters through Auto or Placement

Pass the configuration with a training load. For example, this targets just
one value projection, not every projection with the same suffix:

```rust,ignore
let options = ModelLoadOptions {
    mode: LoadMode::Training,
    lora: Some(LoraConfig {
        targets: Box::new(["model.layers.0.self_attn.v_proj".into()]),
        rank: 4,
        alpha: 8.0,
    }),
    ..Default::default()
};
let model = AutoTransformerModel::load_with_options(path, device, options).await?;
let parameters = model.parameters()?; // A and B, not the checkpoint weight
```

Ordinary placed `Linear` layers need no adapter-specific constructor. Call
`placement.configure_lora(&config)` before building with `placement.builder(dtype)?`,
then `resolve` and `materialize_training().await?`. A missing target fails resolution.
Placement reserves both F32 factors on the projection's device against its weight
budget. B starts at zero, so the initial forward is the unchanged base. The
returned store holds the same tensors used by forward, under the names from
`LoraConfig::factor_names(scope)`: `<scope>.lora.a.weight` and `<scope>.lora.b.weight`.
For a root `Linear`, select `""` and use `lora.a.weight` and `lora.b.weight` without
a leading dot. The store is **not** a standalone model checkpoint.

A dense, unit-stride, ungrouped 1×1 convolution is a channel projection at
each position and takes the same factors. The Qwen-Image VAE, the Qwen3-TTS
speaker encoder and the Qwen3-TTS codec decoder bind them to every such
convolution they build. A wider, strided, grouped or transposed convolution is
not a target, and naming one fails resolution like any other missing target.
The original convolution and bias still compute the base output. The same A
and B project the input channels independently at each position in F32, and
the update is added [as on a `Linear`](#linear-computation). See the
[Qwen3-TTS speaker encoder](../models/qwen3-tts.md#training-the-base-speaker-encoder),
the [Qwen3-TTS codec decoder](../models/qwen3-tts.md#inputs-and-output) and the
[Qwen-Image VAE](../models/image-decoding.md#train-on-a-still-image-reconstruction)
for their scopes. `clumsy_nn::Conv` binds eligible dense projections automatically.
For a custom convolution, call `PointwiseLora::declare` with its weight at the
constructor scope, then pass the convolution's input and base output to `apply`. These
factors belong to Placement loads; [native `Model` checkpoints](#dense-native-model-checkpoints),
their resume and their dense merge adapt Linear layers only.

The [text training checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/tests/text_lora.rs)
exercise dense BF16 and frozen packed Q8_0 projections (`ggml`): a SmolLM3
value projection and Qwen3.5 and Gemma4 attention output projections. The
Qwen and Gemma Q8 fixtures encode the attention output weights, not the entire
checkpoint. These are adapter checks, not quantization-quality comparisons.
After preparing the tiny text checkpoints with `cargo xtask fixture`, run:

```sh
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer \
  --no-default-features --features ggml --test text_lora -- --include-ignored \
  --skip gemma4_gguf_lora_step --skip gemma4_checkpoint_measure \
  --skip qwen35_gguf_exported_attention_and_mlp_match_training
```

The three skipped tests need separately generated GGUF files. See the
[manual test guide](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#gguf-text-geometry-and-chat)
for GGUF fixture setup, including `CLUMSY_GGUF_REFERENCE` for the Qwen export test.
On a native device add `--test-threads=1`. The saved-factor tests generate with
decode replay, and with parallel test threads in one process decode-step capture
fails intermittently on CUDA with `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`,
with or without an adapter. One test at a time passes.

For a supported SmolLM3, Qwen3.5 or Gemma 4 text GGUF, use the same `ModelLoadOptions`
and logical target names as for a safetensors base. For example, a Gemma target
is `model.layers.0.self_attn.o_proj`, not the GGUF tensor name `blk.0.attn_output.weight`.
The same decoder projection scope can be passed to
`ModelLoadOptions::weight_qat` instead of `LoraConfig::targets` to train the
whole matrix rather than two factors. For LoRA, load the adapter as usual:

```rust,ignore
let model = PretrainedSource::resolve(gguf_path, Default::default()).await?
    .load_model(device, options).await?;
```

The reader takes each tensor's encoding from the file; there is no LoRA
quantization option. Frozen base projections use the same eligible packed
forward kernels as inference. Q8_1 activation packing is temporary: the LoRA
branch takes the original input, and the base input gradient multiplies the
unpacked F32 output gradient by the frozen weight at the selected decode precision.
On CUDA/HIP, ordinary 2-D GGML projections compute this gradient with a
[chunked decode followed by dense GEMM](../tensors/quantization.md#gradients-through-quantized-weights).
Only the selected F32 factors receive optimizer state. This requires a resident
model and backend support for the actual operations; GGUF size alone does not
predict whether a training step fits. Full-weight GGUF training, NF4 and
streamed adapter training are not supported.

### Recompute blocks instead of retaining activations

Set `ModelLoadOptions::activation_checkpointing` to `true` for resident Qwen3.5
or Gemma 4 LoRA when decoder activations, rather than the base weights,
limit context length. The uncached forward retains block boundaries and
recomputes each tracked block during backward. Gemma also keeps the per-layer
inputs and the shared attention keys and values needed by later layers.
This trades recomputation for VRAM; it does not
stream weights, reduce the all-token logits, or change the adapter on disk.
The default is off. Cached decoding does not replay training blocks.
With the image tower loaded, the image rows of a prepared prompt are decoder
rows and are replayed with the text; the vision tower's own blocks keep their
activations.

The component models make the same trade after loading, with
`set_activation_checkpointing(true)` on a LoRA training load:

| Component | Replayed | Stays eager |
| --- | --- | --- |
| Qwen-Image 2.1 `dit::Transformer` | each transformer block of `velocity`, with or without reference images | `velocity_observed` |
| `qwen3_embedding::Model` | each decoder layer of `encode` | |
| `qwen3_asr::Model` | each text decoder layer | the audio encoder |
| `qwen3_tts::generator::Model` | each talker layer | the code predictor |
| `qwen3_vl::TextEncoder` | each text layer, image rows included | DeepStack additions between layers, the vision encoder |

The call fails on a load without adapters. Block boundaries and rotary tables
are still retained, and adapters upstream of the replayed blocks train through
them. Outside the DiT, an observer attached to a replayed call receives each
layer's output but none of its interior values. DiT prefix caches are
inference-only: they refuse a training load, with or without replay.

Replay reproduces the eager forward values. On CUDA/HIP, gradients can still
differ between identical runs beyond short sequences, with replay on or off: the
[paged attention adjoint](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/nn/src/flash/backward.rs)
adds key and value contributions in no fixed order before rounding to BF16.
The CPU backend visits rows serially and repeats exactly.

### Apply saved factors without training

SmolLM3, Qwen3.5 and Gemma 4 text take the factors of a finished run on an inference load.
Each selected projection then adds `scale * (B @ A)` of its input beside the
frozen base weight in every forward, cached decoding and generation included.
Nothing is merged, and the base keeps its stored encoding and its inference
kernels. Copy the factors out of the training store and pass them with the
selection that trained them:

```rust,ignore
let store = trained.training_state().expect("LoRA training load");
let factors = LoraFactors::from_parameters(&config, &store.parameters()).await?;
let options = ModelLoadOptions {
    lora: Some(config),
    lora_factors: Some(factors),
    lanes: Some(lanes),
    ..Default::default()
};
let model = AutoTransformerModel::load_with_options(path, device, options).await?;
```

`from_parameters` takes an F32 host copy of each factor, so the set is unaffected by
further training. The factors must cover exactly the selected targets: a target without
factors, factors for a scope that is not a target, a rank other than the
configured one, or a shape that does not fit the projection fails the load
by name, and nothing is applied in part. One rank and one alpha apply to
every target. The load has no trainable parameters and `training_state()`
is `None`.

`ModelCapabilities::inference_adapters` names the architectures that accept
this. SmolLM3 accepts its decoder's attention and MLP projections, for example
`model.layers.0.self_attn.v_proj`, on dense or packed resident weights.
Qwen3.5 also accepts text GGUF and, with image input, the Linear projections
of the vision tower and its merger. Gemma 4 accepts text projections and, when
image input is enabled, `model.embed_vision.embedding_projection`. The Gemma
vision tower itself is not supported on adapter reload. All three require resident base weights.

The factors live in F32 on their projection's device. They count toward the
load's memory check and appear as the `adapters` component of
`placement().resource_bundle()`. A `ModelLoadPlan` keeps the host copies so
that a reload applies the same adapter, and its `disk_cache_identity()`
covers the selection and the factor values: KV state saved under one adapter,
or under none, is not accepted by another.

On a LoRA training load of SmolLM3, Qwen3.5 or Gemma 4, `lora_factors`
replaces the fresh factors with the saved values. Optimizer state is not part
of the set, so a continued run starts with fresh moments.

The checks compare the inference load with the model that trained the factors
byte for byte. In `text_lora`, `qwen35_frozen_adapter_matches_trained_model`
adapts all fifteen Linear projections in the fixture's decoder layers on a
dense base, and its `q8` twin stores thirteen of those weights as Q8_0.
`qwen35_frozen_adapter_matches_trained_image_logits` in `qwen_image_training`
adapts the merger's output projection and two decoder projections with an
image in the prompt. `gguf_text_sft_adapters` in `qwen_gguf_weights` adapts
one attention output projection on seeded Q8_0 and Q4_K GGUF files. Where
they generate, tokens must agree with and without decode replay and differ
from the base model's. All of these use tiny seeded checkpoints; a full-size
model is not part of them.

### Load a PEFT adapter

For a local model built directly with `clumsy-nn`, no transformer registry or
Hub client is needed. A PEFT directory stores the F32 factors and training
alpha separately; it contains no base weights or optimizer state.

```rust,ignore
use clumsy_nn::{LoraFactors, peft};

let factors = LoraFactors::from_parameters(&config, &trained.parameters()).await?;
peft::save("my-adapter", &config, &factors, None, None).await?;
let (selection, factors) = peft::AdapterFile::open("my-adapter").await?.read().await?;
placement.configure_lora(&selection)?;
// Construct the named Linear layers through this placement's builder.
placement.set_lora_factors(factors)?;
placement.resolve(None)?;
placement.materialize_frozen_lora().await?;
```

`read()` preserves exact names; `read_mapped()` lets a model translate names
to the scopes it actually constructs. The load must bind every target. For a
single-file component export, see [Qwen-Image LoRA](../models/image-velocity.md#apply-a-denoiser-lora).

`AdapterSource` resolves a saved [PEFT](https://huggingface.co/docs/peft) LoRA
adapter the way `PretrainedSource` resolves a model. Pass it as
`ModelLoadOptions::adapter` in place of `lora` and `lora_factors`:

```rust,ignore
let adapter = AdapterSource::resolve("someone/qwen3.5-lora", PretrainedOptions::default()).await?;
let options = ModelLoadOptions {
    adapter: Some(adapter),
    lanes: Some(lanes),
    ..Default::default()
};
let model = PretrainedSource::resolve(base, PretrainedOptions::default())
    .await?
    .load_model(device, options)
    .await?;
```

The source is a local directory that holds `adapter_config.json` and
`adapter_model.safetensors`, the factor file itself with its configuration
beside it, or with `hf-hub` a repository ID. A repository takes
`PretrainedOptions::subfolder`, or names the factor file after the ID, as in
`someone/qwen3.5-lora/checkpoint-500/adapter_model.safetensors`. Hub files come
from one resolved commit and stay in the Hub cache. Resolving checks the
configuration and the factor file's header without reading factor values.
Base-specific checks run when the model loads. The inference server
takes the same sources through [`serve --adapter`](../inference/serving.md#serve-a-lora-adapter).

**What is read.** Plain LoRA factors of Linear modules with one rank and one
alpha: tensors named `base_model.model.<module>.lora_A.weight` and
`.lora_B.weight`, stored as F32, F16 or BF16. Half precision is widened, which
is exact. The adapted modules come from those names, not from
`target_modules`. `use_rslora` is applied. Fields that select modules,
configure training or identify the base model do not change what saved
factors compute and are ignored. In particular, `base_model_name_or_path` does
not pin the base: the loader checks the actual projection names, shapes and
supported coordinates.

**What is refused**, by name and with nothing applied:

- a `peft_type` other than `LORA`, or a `bias` other than `none`;
- `init_lora_weights` of `pissa`, `olora`, `corda`, `astra` or `loftq`, for
  which PEFT rewrites the base weights so the factors fit only that rewritten
  base, and of `mica`, which selects a variant. Convert such an adapter to
  plain LoRA in PEFT first;
- any other option that is set, such as `use_dora`, `lora_bias`,
  `modules_to_save`, `rank_pattern`, `alpha_pattern`, `fan_in_fan_out`,
  `layer_replication`, `trainable_token_indices` or `target_parameters`. An
  option this reader does not know is refused when it holds anything but null,
  false, an empty string or an empty list, rather than assumed harmless. An
  empty object counts as unset only for `rank_pattern` and `alpha_pattern`:
  from `{}` PEFT builds a variant's default configuration;
- a factor file with any other tensor (`lora_embedding_A`,
  `lora_magnitude_vector`, a saved module), a module with one factor, a rank
  other than `r`, or a factor file that is not safetensors, such as a pickled
  `adapter_model.bin`.

**Which projections receive it.** PEFT names modules of the HF model that was
adapted, and [the receiving model](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/model/registry.rs)
maps those paths onto its own projections. Qwen3.5 accepts its decoder layers
under any of the four HF paths, `model.language_model.layers`, `model.layers`,
`language_model.layers` and `layers`, and applies them to the decoder of the
selected base, GGUF included. Vision modules keep their place, so they fit
only a base loaded with image input. Gemma 4 maps decoder layer targets under
`model.layers` (standalone text) or `model.language_model.layers` (multimodal
wrapper) onto the text decoder of the selected base. For example, either
prefix can name layer `0.self_attn.o_proj`; other paths keep their exact
names. SmolLM3 uses exact projection names throughout. If any target does not
name an adapter-capable projection, the entire load fails by name.

Matching names and shapes do not guarantee matching coordinates. On a GGUF-layout
Qwen3.5 base, the loader rejects PEFT `linear_attn` targets when there are
multiple key heads and more than one value head per key: HF and GGUF flatten
those heads in different orders. Full-attention and MLP targets are unaffected.
On converter-order SmolLM3 decoder layers, it rejects `self_attn.q_proj` and `k_proj`
when each head has more than one channel pair, including layers without RoPE.
These checks apply to raw GGUF and standalone checkpoints retaining that layout,
not to LoRA factors trained and restored directly in the base's own coordinates.

From there the adapter behaves as [saved factors](#apply-saved-factors-without-training)
do: frozen residuals on a supported inference load, starting values on a LoRA
training load. A `ModelLoadPlan` keeps the adapter source instead of host
copies and reads the factors again for each load. Its `disk_cache_identity()`
covers rank, alpha and the factor file's captured generation, like the base
weights', not a hash of the values.

The checks write adapter directories with the configuration fields PEFT 0.22.0
saves and load them into the tiny seeded checkpoints. In `text_lora`,
`qwen35_peft_adapter_matches_trained_model` reproduces the trained model's
logits from each of the four decoder paths, with rsLoRA scaling and on a
training load; `qwen35_half_precision_peft_adapter_is_widened_exactly` covers
F16 and BF16 files; `qwen35_load_plan_reads_the_peft_adapter` covers the plan,
its identity and a factor file that changed after it was resolved. The
refusals are split between two tests. `options_that_change_the_forward_are_refused_by_name`,
beside the reader, covers the configuration options one by one;
`peft_adapters_are_refused_by_name` repeats four of them through a directory
and covers the tensor, file and receiving-model refusals. The image check
loads such a directory as well. The GGUF check loads the directory
`peft::save` writes, whose configuration holds fewer fields than PEFT saves.
`hub_adapter_pins_one_revision_then_works_offline` in `pretrained` resolves an
adapter through a local stand-in for the Hub. No full-size model and no
download from the real Hub is part of these checks.

One opt-in check uses PEFT itself. The `qwen3-5-peft` fixture recipe has PEFT
0.22.0 create and save an adapter over all fifteen decoder projections of the
tiny Qwen3.5 checkpoint, with seeded factor values, and saves the BF16 logits
Transformers gives with it, in one forward and through its cache.
`*_qwen35_adapter_saved_by_peft` in `qwen3_5` loads that directory on an
inference load and holds its logits to the [text-model reference gates](../development/testing.md#text-model-reference-gates):
every logit at `atol=rtol=3e-5` on CUDA, and perplexity within one percent on
CPU. PEFT's logits without the adapter miss the perplexity gate by about three
percent, so a load that ignored the adapter fails. The
[manual](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_5.md#qwen35-peft-adapter)
has the commands.

### Save and reattach a Qwen GGUF adapter

Save the two F32 factors per selected Qwen3.5 text projection to a new directory.
The writer accepts `self_attn.{q_proj,k_proj,v_proj,o_proj}` and
`mlp.{gate_proj,up_proj,down_proj}` from either a safetensors or a GGUF base.
It rejects DeltaNet (`linear_attn`) targets rather than writing factors in the
wrong value-head order, and does not export vision or output-head targets.
`HfTextTower` selects the
parameter names of the receiving HF model: `CausalLm` for a standalone text
model, `ConditionalGeneration` for a text decoder nested inside a multimodal model.

```rust,ignore
use clumsy_transformer::qwen::qwen3_5::peft::{self, HfTextTower};
let adapter_dir = Path::new("./checkpoints/qwen-adapter");
peft::save(&model, adapter_dir, "Qwen/Qwen3.5-9B", HfTextTower::ConditionalGeneration).await?;
drop(model);
let options = ModelLoadOptions {
    mode: LoadMode::Training,
    adapter: Some(AdapterSource::resolve(adapter_dir.to_string_lossy(), Default::default()).await?),
    ..Default::default()
};
let restored = PretrainedSource::resolve(gguf_path, Default::default())
    .await?
    .load_model(device, options)
    .await?;
```

`adapter_model.safetensors` holds A/B under HF module names; `adapter_config.json`
records the base identifier, exact targets, rank and alpha. Use the same GGUF to
reproduce adapted logits; the HF base identifier is not a GGUF content checksum.
The directory is read back like [any PEFT adapter](#load-a-peft-adapter); leave
out the training mode and give lanes to serve it instead. No base weights or
optimizer moments are saved and no merge or modification of the GGUF is involved.

To use that same adapter on the matching local HF BF16 weights without loading
the model onto a GPU:

```python
import torch
from peft import PeftModel
from transformers import Qwen3_5ForConditionalGeneration

base = Qwen3_5ForConditionalGeneration.from_pretrained(
    hf_base_dir, dtype=torch.bfloat16, device_map={"": "cpu"}, local_files_only=True
)
model = PeftModel.from_pretrained(base, adapter_dir, local_files_only=True, torch_device="cpu").eval()
```

Compare the adapter contribution on the same projection input when checking
interoperability; outputs from a BF16 base and a quantized base need not match.

### Merge an adapter into its base weights

`model.export(directory, TransformerExport::Merge(options))` writes a LoRA training
load as an ordinary inference checkpoint in which each adapted weight is stored
as `W + scale * (B @ A)`. The layout and reloading are those of the
[bounded export](../models/transformers.md#self-describing-native-checkpoints);
the result holds no factors and loads without any LoRA option:

```rust,ignore
use clumsy_transformer::TransformerExport;
let report = model.export("./checkpoints/adapted", TransformerExport::Merge(ExportOptions::default())).await?;
for weight in &report.merged {
    println!("{}: rounding / update = {:?}", weight.name, weight.rounding_ratio());
}
let merged = AutoTransformerModel::load(report.index, device, lanes).await?;
```

The export always writes the merge and leaves the verdict to the caller.
`report.merged` lists each merged weight with the norm of its update and the
norm of what storing the sum changed. `rounding_ratio()` divides the second by
the first: near zero, the stored weight holds the update; at one or above, it
is no closer to the adapted weight than the unmerged base was.

The update is computed in F32 on the CPU from the current factors and rounded
once to the weight's stored BF16 or F32. An update far below a BF16 weight's
spacing is therefore lost, and predictions match the adapted model only up to
that rounding. The loaded model keeps its adapters, and neither the source
checkpoint nor the resident weights change. Each merged tensor is held whole
in host memory while it is written, in addition to `buffer_bytes`.

A packed base weight is decoded to F32, merged and packed in its own format
again, so it stays packed in the result. That needs a format this build
decodes and encodes from values alone, without a shared header: Q8_0, Q4_K, Q5_K, Q6_K
and IQ4_XS with `ggml`.

Packing quantizes the sum a second time. That rounding is set by the format's
step for the weight, not by the update, so **an update smaller than the step is
partly or wholly rounded away while the export still succeeds**. As a guide,
an update has to reach a few percent of the weight's magnitude to survive
Q8_0 and tens of percent to survive the four-bit formats. Well below that the
merged weight is no closer to the adapted one than the base was, and a
four-bit weight can come back unchanged. Read the ratios in the report before
discarding the factors; for a small adapter on a four-bit base, keep the
factors separate.

A target is rejected by name, before anything is written, when its base
weight is dense in a type other than BF16 or F32, is packed in a format
without such an encoder (the decode-only GGML formats, and FP8, whose header
scale comes from a fitting strategy the checkpoint does not record), or is
shared by more than one layer (such as a tied output head). LoRA merge does not
accept a GGUF base, so a Qwen GGUF adapter stays a separate PEFT directory.
For packed replacements or a standalone native checkpoint from QAT instead,
see [QAT training and export](../models/quantized-models.md#training-and-export).
A component that owns its placement, including one with adapted 1×1
convolutions, uses `Placement::export` with `ExportRequest::Merge` directly.

## Dense native Model checkpoints

Existing native models can keep ordinary `Linear` fields and constructors. Load
a dense checkpoint with `Model::load_with_lora`, select exact construction scopes,
and supply an A initializer. Selected Linear values receive an optional
`LoraState`; their `LinearConfig` and the native model's field types stay unchanged.
The original dense root recipe stays in `ModelSpec.root`. An optional, versioned
`ModelSpec.lora` records the adaptation and canonical state bindings for resume.

## Linear computation

A selected Linear computes the following expression using the existing reference
matmul, scalar multiply and same-shape addition:

```text
output = input * W_base^T + bias + effective_scale * (input * A^T) * B^T
```

Weight is `[out_features, in_features]`, A is `[rank, in_features]`, and B is
`[out_features, rank]`. Both adapter projections are bias-free. This follows the
[LoRA paper](https://arxiv.org/abs/2106.09685) and its
[original implementation](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py).
Train and evaluation calls use the same formula; there is no adapter dropout.

The factors are F32 and so is the update. An F32 base output stays F32. A BF16
or F16 base output is widened to F32 for the add and the sum is rounded to the
output's type once, the order in which PEFT 0.22.0 adds an adapter to a
half-precision layer;
[`add_residual`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/lora.rs)
owns that rule. A recorded forward keeps the widened output and the F32 sum of
each adapted BF16 projection for as long as its graph lives.

## Run the complete pipeline

Source: [lora_pipeline.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/lora_pipeline.rs).

```sh
CLUMSY_DEVICE=cpu cargo run -p clumsy-nn --example lora_pipeline

cargo xtask amdgpu --gfx gfx1036 --all-families
CLUMSY_DEVICE='hip(0)' cargo run -p clumsy-nn --features hip --example lora_pipeline

CLUMSY_DEVICE='cuda(0)' cargo run -p clumsy-nn --features cuda --example lora_pipeline
```

Choose the AMD processor and CUDA build target for the actual device. Open one
`Device` and pass clones of that owner to construction, inputs, the optimizer and
resume. Reopening the same ordinal creates another execution owner, which is not
interchangeable for arithmetic.

The executable example creates a tiny
pretrained checkpoint with two native Linear fields. Only the first is adapted;
the second stays frozen while passing input derivatives to the first. It trains
seven adapter scalars while retaining all 27 base parameter scalars. Independent
targets specify a rank-one change to the first weight followed by the second
layer's signed permutation and bias.

The example saves after 137 updates, resumes with strict AdamW state, and checks
that both continuations have identical complete checkpoints after 500 updates.
It then exports twice, reloads the dense result with the same native registry,
compares outputs, checks independent storage and verifies source preservation.
Files are written under `target/lora-pipeline-example/<backend>` (for example,
`cpu`, `cuda-0` or `hip-0`): `dense.safetensors`,
`training-137.safetensors`, `adapted.safetensors`, and `merged.safetensors`.

The startup call is:

```rust,no_run
# clumsy_runtime::block_on(async {
use clumsy_nn::*;

async fn start_adapters(registry: &ModuleRegistry) -> Result<(Model, AdamW)> {
    let device = Device::from_env()?;
    let rng = Rng::new(42);
    let model = Model::load_with_lora(
        "dense.safetensors", device.clone(), registry,
        LoraConfig { targets: Box::new(["model.first".into()]), rank: 1, alpha: 2. },
        async |request| Init::KaimingUniform { fan: Fan::In, gain: 1. / 3f64.sqrt() }
            .tensor(request.shape, request.dtype, request.device, &rng).await,
    ).await?;
    let optimizer = AdamW::new(
        model.adapter_parameters()?,
        AdamWConfig { learning_rate: 0.05, weight_decay: 0., ..Default::default() },
        VarBuilder::from_store(model.store().clone(), DType::F32, device).pp("optimizer"),
    ).await?;
    Ok((model, optimizer))
}
# })
```

The initializer borrows the shared construction RNG in the `FnMut` callback;
see [Initialization](../models/initialization.md) for the common weight recipes. Each request supplies the
canonical factor name, `[rank, in_features]` shape, F32 dtype and selected device.
Return a fresh untracked owner containing finite values with at least one nonzero
value. B is created as zeros; it has `[out_features, rank]` shape. No base value
is initialized by this path. Empty target lists, duplicate/unmatched scopes,
invalid scaling, pre-existing factors and missing base state are errors.

Rank must be positive. Alpha may be any finite value, including zero or negative
values. The effective alpha/rank is rounded to F32; overflow or underflow of a
nonzero alpha to zero is rejected. `Linear::adapter().unwrap().scaling()` exposes
that effective scale as F64. Factor storage and canonical names must be distinct
from each other and from the retained base. For ranks greater than one, callers
should initialize A with useful, distinct rows rather than repeated constants.

Targets are exact `VarBuilder::prefix()` values, such as `model.first` when the
root is scoped to `model` and the native constructor calls `vb.pp("first")`.
An empty string selects a root Linear. Graph node diagnostic names are separate
from construction scopes. ModuleSpec bindings may relocate weights or adapters;
`adapter_parameters()` selects their recorded canonical names and therefore does
not depend on a naming prefix. `Linear::adapter()` exposes the optional factors.

All retained pretrained parameters are untracked, including untargeted layers.
Only A and B become tracked leaves, and the explicit adapter selection limits
AdamW state and updates to those factors. This leaves the existing ParameterPolicy
and AdamW semantics intact. Frozen Linear forwards also detach their weight/bias
operands, preserving input derivatives through both selected and unselected layers.
When forward arithmetic is finite, nonzero A and zero B preserve the dense output. The
first A gradient is zero while B can receive a nonzero gradient; once B changes,
A can learn as well. A present zero gradient is still an AdamW update event, so
its local counter advances even when the parameter does not change. Reset the
GradStore at each accumulation window and complete backward before updating;
see [AdamW](optimizers.md) for the shared accumulation contract.

## Resume and export

```rust,no_run
# clumsy_runtime::block_on(async {
use clumsy_nn::*;

async fn resume_and_export(model: &Model, device: Device, registry: &ModuleRegistry,
    adamw_config: AdamWConfig) -> Result<()> {
    model.save("training.safetensors").await?;
    let resumed = Model::load("training.safetensors", device.clone(), LoadMode::Training, registry).await?;
    let _optimizer = AdamW::new(resumed.adapter_parameters()?, adamw_config,
        VarBuilder::from_store(resumed.store().clone(), DType::F32, device.clone())
            .pp("optimizer")).await?;
    let dense = resumed.merge_lora(registry).await?;
    dense.save("merged.safetensors").await?;
    let _inference = Model::load("merged.safetensors", device, LoadMode::Inference, registry).await?;
    Ok(())
}
# })
```

Ordinary Model loading restores the persisted plan without an initializer and
tracks only its adapters in Training mode. Missing or incompatible factors fail;
the checkpoint-backed builder also rejects missing moments/counters automatically.
Live `Model::restore` requires the same recipe and plan, preserves tensor identities,
and restores existing optimizer handles. Generic state-only VarStore loading keeps
its original all-parameter training behavior; use Model loading for selective LoRA
resume. Building an adapted recipe over an all-tracked store is rejected.

`merge_lora` creates a fresh inference Model and computes
`W_dense = W_base + effective_scale * (B @ A)`. It copies all retained parameters,
buffers and constants into independent storage, preserves required aliases and
current model metadata, and excludes adapter/optimizer state. Its root is the
original dense recipe and its LoRA plan is absent. Repeated calls start from the
unchanged source, so the update is applied once per exported copy. The source
continues to hold its adapters and optimizer state. Floating-point operation order
changes on merge, so compare predictions with a tolerance. Non-finite merged
weights are rejected before returning an export.

## Construction contract and current limits

Fresh startup runs native constructors twice: once to discover required model
state and target Linears strictly, then once with initialized adapters. Constructors
must use the supplied VarBuilder for state and metadata and behave deterministically
for the same recipe. Model state accessed through lookups or positive presence
queries is retained; absent-state and absent-metadata queries must remain absent. Presence queries do
not count as another consumer when checking shared weights. Unrelated checkpoint
state is omitted. Hidden external state, independent builders and arbitrary
constructor side effects cannot be inferred.

Merge currently requires each selected canonical weight to have one recorded
construction use. Aliases/bindings with a single use work; tied weights shared by
multiple layer constructions are rejected, including an adapted and an untargeted
use. This conservative restriction prevents a merge from changing another layer's
behavior. Reusing one already-constructed Linear in forward is fine because all
those calls share the same adapter. A selected weight must be consumed through
that Linear's forward only: do not retain a separate raw `weight()` consumer or
cache a derived value from it for another forward branch. Construction lookup
counts cannot detect such native Tensor reuse, so this remains a caller contract.

Fresh adaptation through `Model::load_with_lora` requires F32. CPU, CUDA and HIP use the
same model, Tensor graph, kernel exports and numerical bodies for this
lifecycle. The required GPU backward subset is Add/Sub/Mul/Div, matmul, copies
and semantic views, broadcast reductions, and scalar `UMul`. The native
CPU/CUDA/HIP unary backward path also supports every stock F32/F64 unary
type, including configured activations. Graph-building backward through a unary
node needs an admitted graph recipe; see
[Unary derivatives](../kernels/unary-backward.md) for both limits. This
establishes the reference Linear LoRA pipeline, not arbitrary model/operator
coverage.

The reduce family (`clumsy-kernels/reduce/README.md`) owns full sums and
`operation::reduction::sum_to_shape`. Rounding follows the selected backend
reduction tree. GPU
binary/view gradient accumulation uses a disjoint Add result followed by a
data-family copy into the existing gradient slot. Unary rules fuse overwrite/add
into their arity traversal. Matmul and AdamW also use their existing families.
There is no CPU fallback for this arithmetic. Initializer checks, scalar inspection,
serialization and merge validation explicitly read back values; `bytes::to_le_bytes`
detaches its readback and does not create a device-transfer derivative.

Transparent NN capture emits explicit detaches for base parameters. The resulting
primitive Graph is a separate recipe without a native LoRA plan; retain the native
Model checkpoint for adapter resume and merge. Opaque capture inside automatic
adaptation, raw capture that bypasses NN lowering, and merge during capture are
rejected. Dropout, quantized base weights and mixed-precision adapters are not part of this API, and a native `Model` cannot load an adapter-only file; `peft::save` writes factors for a Placement LoRA load.
