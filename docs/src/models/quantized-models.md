# Quantized model checkpoints

The examples below convert supported text-model weights and compare them on a
shared token schedule. Storage format, KV policy and weight placement remain
independent. Read [quantized storage](../tensors/quantization.md),
[scaled FP8](../tensors/scaled-fp8.md) and [loading](transformers.md) for their
separate contracts.

Supply a local model directory and dataset where indicated. CPU conversion needs
no GPU images. Native commands require the matching images and SDK/runtime setup
from the [CUDA](../backends/cuda.md) or [HIP](../backends/hip.md) guide; selecting a
host feature alone does not rebuild those images. All outputs below are generated
under `target/`, and an existing checkpoint or report is never overwritten.

## Check a downloaded format

Use the dashboard's quantization catalog or the
[format and container guidance](../features/clumsy-tensor.md#inspecting-formats-and-checkpoint-compatibility)
to distinguish decoder availability from GGUF import support. The dashboard
reads the existing codec catalog and the loader's own container mapping; it does
not infer model compatibility from a filename. A GGUF file can contain different
tensor encodings, and all of them must be supported by the reader. Model family,
tokenizer and component requirements are checked separately during loading.

Block bytes include their block-local metadata. A shared header and, for FP8
grids, the scale table and padding add storage beyond the raw payload. Use the
repository's reported file size when choosing a download; codec geometry is not
a model memory estimate. The Library download action acquires files and does not
convert their quantization format.

## Export a portable Q8 chat bundle

For a self-contained SmolLM3, Qwen3.5 text or Gemma4 text model, prefer the
[inference export command](../inference/serving.md#export-a-portable-model):

```sh
cargo run --locked --release -p clumsy-inference --features ggml -- \
  export /path/to/Qwen3.5-0.8B target/qwen-q8_0.safetensors \
  --offline --quantize-weight q8_0
```

This example uses GGML Q8_0 for eligible BF16 attention/MLP projections,
including Qwen recurrent linears; selected rows must contain whole 32-value blocks.
Protected weights stay in their original
representation; configuration, effective EOS, exact chat assets and aliases are
retained. Move only the output file and use ordinary `serve FILE --offline`.
The CLI selects KV independently of weight encoding and
reports newly quantized versus retained canonical tensors.

This policy is role/shape selection, not a learned sensitivity test or an
importance-matrix calibration pass. It rejects unsupported selected matrices
and requantization. CPU model residency plus per-tensor encoding scratch is
required. Q8_0 is lossy; successful packaging/loading is not a quality guarantee,
and native backend performance is a separate qualification.

The examples below remain useful for other formats and paired evaluation. Their
weights-only output does not replace the metadata-complete bundle exporter.

## Convert SmolLM3 weights

The [conversion example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/quantize_smollm3.rs) encodes the seven attention/MLP projection matrices
per layer, preserving BF16 embeddings (also used by the tied LM head) and
normalization parameters. It reads one source tensor at a time and keeps the
resulting state on CPU; the existing saver snapshots that state before writing.
The output is a native-state checkpoint, not an HF-compatible dense checkpoint
or a GGUF file. Existing output files are not overwritten.

```sh
mkdir -p target/quantized-models
cargo run --locked --release -p clumsy-nn --no-default-features --features ggml \
  --example quantize_smollm3 -- /path/to/SmolLM3-3B \
  target/quantized-models/smollm3-fp8.safetensors fp8
```

The `fp8` choice uses scaled E4M3FN weights. Other choices are resolved from
the direct encoder registry, for example `q4_k` or `q6_k`. These shared examples require
the `ggml` feature even when selecting FP8. FP8 fits one fixed F32 absmax scale per
projection matrix and stores one byte per weight after its 16-byte header.
Static weight tensors do not use
the KV page's initial scale headroom. Logical weight and activation dtypes stay
BF16. Linear automatically selects FP8 operand arithmetic from scaled-FP8 weight
storage on supported execution owners and quantizes activations at each matrix
boundary using AbsMax scaling. Older CUDA devices retain weight-only matmul.
Other weight representations retain their existing compute paths.
`CLUMSY_DEVICE` and `CLUMSY_KERNEL_IMAGES` can select a native encoder with the
corresponding host feature and current DATA/REDUCE/UNARY images. The source
checkpoint is not modified.

The converted file carries native state metadata, not a self-contained model
configuration or chat assets. Supply the original `config.json` when constructing
the model through Auto. `SourceArchive::inspect_state` validates native state
metadata and exposes logical dtypes/encodings without reading tensor payloads:

```rust,ignore
use clumsy_transformer::{AutoTransformerModel, ModelLoadOptions, TransformerConfig};
use clumsy_transformer::decoder::{DecoderConfig, KvFormat};
let config = TransformerConfig::from_json(serde_json::from_slice(&std::fs::read(config_path)?)?)?;
let model = AutoTransformerModel::from_archive(
    config, clumsy_nn::SourceArchive::open(checkpoint).await?, device,
    ModelLoadOptions {
        lanes: Some(DecoderConfig { max_seq_len: 512, ..Default::default() }),
        kv_format: Some(KvFormat::Bf16), ..Default::default()
    },
).await?.without_native_replay();
```

Ordinary `Linear` keeps packed weights and produces dense BF16 projections. Its
packed entries read the codes; a product none of them takes decodes the weight
for that one product. The explicit KV selection retains BF16 paged
history and attention; select `KvFormat::Fp8` to combine encoded weights with
FP8 attention/KV. Residuals and projection outputs remain BF16; existing
normalization and reduction arithmetic is unchanged.
Conversion does not enable native-graph replay. Quantized tiny-model tests cover
the storage and activation contract; they do not establish numerical equivalence
or capacity for an arbitrary full checkpoint.

### Train base weights for a packed deployment format

#### Choosing between full-rank QAT and low-rank LoRA

For SmolLM3, Qwen3.5 and Gemma 4 text GGUF decoder projections, **full-rank** describes how Clumsy trains
each **selected matrix**, not how many layers are selected. A projection with
`d_in` inputs and `d_out` outputs has the following trade-off:

| | Selective full-rank QAT | Low-rank LoRA |
| --- | --- | --- |
| What the optimizer updates | All `d_out × d_in` entries of the floating-point master. Its forward uses the quantized weight. | Two factors with `r × (d_in + d_out)` entries. The base weight stays frozen; the update has rank at most `r`. |
| What runs after export | One projection using the saved packed weight. Both export modes install the same weight; neither re-encodes it per token. | With a separate adapter, the base projection **plus** two smaller projections and a scaled residual add. A [supported merged export](../training/lora.md#merge-an-adapter-into-its-base-weights) folds the factors into the weight and removes that extra math. |

Choose **LoRA** when training memory is tight or you want several small adapters
for one base. Choose **full-rank QAT** when the update should not be constrained
to rank `r` and you can afford a master, gradients and optimizer state for every
entry of the selected projections. “Full-rank” does not guarantee that the
resulting update has maximum mathematical rank.

**No adapter math does not guarantee base-model speed.** The saved QAT weight
has the base shape and source encoding, but kernel selection can differ (for
example, whether activations are packed). Compare prefill and decode separately
on the same device with the same batch and context before claiming equal latency
or throughput. The extra work of **unmerged** LoRA likewise has no fixed
percentage cost.

#### Training and export

`VarBuilder::with_weight_qat(format)` makes Linear encode its current BF16/F32
weight for each forward. The BF16 path used below keeps activations dense;
backward passes the logical weight gradient to the dense parameter, not to the
fitted scales or codes.
Choose a GGML format with a direct encoder and compatible projection widths.
Training still needs memory for dense parameters, gradients and temporary encodings.

Set `ModelLoadOptions::weight_qat` to the **same exact module scopes as LoRA**, without `.weight`. For example, `model.layers.0.self_attn.o_proj` selects Gemma 4's first attention output (`blk.0.attn_output.weight` in GGUF); a scope the layer does not construct is rejected. Only selected projections get BF16 masters and F32 gradients. The embedding, output head and unselected layers retain their original storage.

For a **dense BF16 projection**, set `weight_qat_format: Some(QuantizedFormat::Q8_0)` (or another compatible direct GGML encoder). The master starts from the dense checkpoint, but every forward and the full deployment export encode it in that format. Save with `model.export(path, TransformerExport::Qat(QatExport::Full)).await?` and reopen with `from_checkpoint`; no original GGUF or replacement file is involved.

For paired image training and reload, set `images: Some(Default::default())`.
Select a Qwen3.5 visual Linear such as `model.visual.merger.linear_fc2`, or
Gemma 4's `model.embed_vision.embedding_projection` between the pooled vision rows
and the language model. Gemma's vision tower and clipping constants stay dense.
Train on the answer logits from a prepared image prompt. Only selected weights
are updated. The full checkpoint retains the processor so the reloaded model
can prepare fresh pixels without saved image features.

For an **original GGUF**, leave `weight_qat_format` unset: each selected tensor keeps its own source encoding. A split GGUF qualifies; a view with native replacements already applied can reload for inference, but cannot start a new QAT run. A Q8 projection in an ordinary native checkpoint can be a frozen LoRA base, but is neither a dense QAT target nor an original GGUF. Invalid selections fail rather than falling back to ordinary dense training.

The `weight_qat` Parquet example below uses a Qwen3.5 GGUF with a
[supported embedded text tokenizer](transformers.md#embedded-gguf-tokenizers).
For a checkpoint without one, pass token IDs to the model API. The SmolLM3 round-trip check selects `model.layers.0.self_attn.q_proj` in a tied, unscaled GGUF with Q8_0 query and key weights; the key stays frozen.

```sh
CLUMSY_DEVICE='cuda(0)' CLUMSY_KERNEL_IMAGES=/path/to/sm89 \
  cargo run --locked --release -p clumsy-transformer --no-default-features \
    --features cublaslt,ggml,parquet --example weight_qat -- \
    /path/to/model.gguf /path/to/train.parquet /path/to/validation.parquet \
    /path/to/new-output model.layers.3.self_attn.k_proj,model.layers.3.self_attn.v_proj gguf 5 16 32
```

After the projection list and output mode, supply AdamW steps, tokens per window and validation windows. Optionally append the learning rate (default `5e-5`) and windows per update (default `1`). The example checks the native reload against the final QAT forward and scores held-out windows with the requested deployment artifact. A short run need not improve perplexity.

- `trainable-only`: complete packed replacements for the selected weights, not deltas. Set `ModelLoadOptions::qat_replacements` to the file when loading the original GGUF. Reload verifies the content of the base, including split parts.
- `full`: a standalone Clumsy-native inference checkpoint. `AutoTransformerModel::from_checkpoint` needs no original GGUF. Unselected weights are copied without decoding. The tokenizer is separate in both modes; neither file contains optimizer state.
  Qwen3.5 checkpoints with GGUF layout must include the [DeltaNet aliases](../tensors/quantization.md#ggml-blocks-and-gguf-imports). Older full exports without them cannot be loaded by name.
- `gguf`: writes `trained.safetensors` (trainable-only), then applies it to a **new copy** of the local single-file GGUF and scores `trained.gguf`. The input stays untouched; both outputs are kept. In-place patching remains a separate, explicit operation below.

#### Apply packed replacements to a GGUF

To use the trained weights in a GGUF reader, supply the exact original
**single-file GGUF** and the **trainable-only** export (not `full` or LoRA):

```sh
cargo run --locked --release -p clumsy-nn --no-default-features --features ggml \
  --example patch_gguf -- original.gguf trained.safetensors updated.gguf
```

The command publishes a new file and refuses to overwrite an existing output.
It verifies the base fingerprint and tensor layouts, then copies the packed
bytes into their original ranges. The header, metadata, padding and unselected
tensors are unchanged. No general GGUF writer, dense model or GPU is needed.
The result is a plain GGUF: inference uses the reader's ordinary kernels,
so identical packed bytes do not promise identical logits across kernels.

To avoid the extra model-sized copy, replace `updated.gguf` with **`--in-place`**.
Use this only on an offline, backed-up file: the writes are **not atomic**.
If interrupted, restore the original before retrying. Split GGUFs are not
supported by this operation.

### Score a checkpoint on Parquet

`auto_ppl score MODEL DATASET` reports teacher-forced perplexity on the file's
`text` column. Existing local paths take precedence. With `hf-hub`, `MODEL` can
also be a Hub model ID or `owner/repo/file.gguf`; `DATASET` names a file in a
**dataset** repository, not a model or a whole dataset split:

```sh
CLUMSY_DEVICE=cuda:0 cargo run --locked --release -p clumsy-transformer \
  --no-default-features --features parquet,hf-hub,ggml,cublaslt --example auto_ppl -- \
  score Qwen/Qwen3.5-0.8B Salesforce/wikitext/wikitext-2-v1/test-00000-of-00001.parquet \
  --targets 128
```

Use `--targets 0` for the full file. Rows join with two newlines and are
tokenized once, without a chat template. Use `--tokenizer /path/to/tokenizer.json`
for a checkpoint whose embedded tokenizer is unsupported; the file must match
the checkpoint's token IDs. `--report new.json` saves metrics and resolved Hub
revisions without overwriting a prior run.

Add `--reference MODEL` to report reference PPL and **mean KL(reference ||
candidate)** in nats per scored token, over the full vocabulary. Zero means
identical next-token distributions, not necessarily good predictions. Both
models see the same token IDs, BOS policy and overlapping windows; token-ID
mappings must match. When both arguments name the same checkpoint using the
same identifier and resolved revision, `--tokenizer` supplies the mapping for
both. Otherwise the reference must provide its own matching mapping.
Both models stay resident; `--reference-device cpu` (or
another GPU) can move the reference off the candidate GPU. `--kv-format`
selects the candidate KV format; the reference uses BF16 KV. The KL calculation
reads only the current scored chunk of logits back to the CPU.

### Local weight and cache comparisons

The [auto_ppl](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/examples/auto_ppl.rs) command accepts SmolLM3,
Qwen3.5 text and Gemma4 text through Auto. It compares a native checkpoint against the original
weights and BF16 KV on identical tokens. Qwen's dense F32 delta state is preserved;
encoded projection weights retain BF16 execution. The checkpoint comparison
uses BF16 KV by default; use `CLUMSY_KV_CACHE_TYPE` for a supported combined
comparison. Reports distinguish `quantized_weights`, `quantized_weights_and_kv`
and the KV-only mode.
Use eager execution for these checks, with current native images
selected through `CLUMSY_KERNEL_IMAGES`:

```sh
CLUMSY_DEVICE='cuda(0)' CLUMSY_GRAPH_CAPTURE=0 CLUMSY_KV_CACHE_TYPE=fp8 \
  cargo run --locked --release -p clumsy-transformer --no-default-features --features ggml,parquet,cublaslt \
  --example auto_ppl -- /path/to/SmolLM3-3B \
  target/quantized-models/smollm3-fp8.safetensors /path/to/test.parquet \
  target/quantized-models/fp8-weights-and-kv-ppl.json 4096 512 256 64
```

Use `CLUMSY_KV_CACHE_TYPE=bf16` and a different report path to isolate weight
quantization. FP8 quality and throughput have no assigned acceptance threshold
in this example; a successful run alone is not a speed or full-corpus quality claim.

The candidate's scaled E4M3FN/E5M2 Linear weights automatically select FP8
activation arithmetic where supported; older CUDA devices and the original dense
baseline retain BF16 activation arithmetic.
The report records this in `candidate_activation_arithmetic`. No FP8 environment
option is needed. Residuals, normalization and output tensors remain BF16.

## Load HF block-scaled FP8 weights

Auto pretrained loading recognizes the supported `quantization_config`:
`quant_method="fp8"`, `activation_scheme="dynamic"`, and
`weight_block_size=[128,128]`. `modules_to_convert` may be omitted, null or empty.
The supported scale containers are:

| `scale_fmt` | `.weight_scale_inv` dtype | Native scale grid |
| --- | --- | --- |
| Omitted or `"float"` | F32 | Original F32 values |
| `"ue8m0"` | `F8_E8M0` | Exactly decoded F32 powers of two |

Nonempty additional-module selection and other scale formats remain unsupported.
Each rank-two E4M3FN `.weight` is paired with its scale grid. Weight codes remain
unchanged, and other dense tensors are retained. UE8M0 scales expand in place
during materialization, including bounded asynchronous loading; no weights are
requantized. All finite UE8M0 codes are accepted: byte zero means `2^-127`, and
byte 255 is NaN and is rejected. UE8M0 configurations with F32 or U8 scale
containers are not supported. Imported matrix dimensions
must be positive multiples of 128. Missing/orphan scale tensors, wrong dtypes or shapes,
unsupported configuration fields and excluded modules containing FP8 weights
are rejected. Despite its name, `weight_scale_inv` is already the decode
multiplier and is imported directly.

The adapter uses `SourceArchive` and the existing native encoded-weight/Linear
path. It introduces no model-specific GEMM or dense weight reconstruction.
Qwen3.5 keeps dense recurrent state regardless of its attention KV format.
FP8 weight import does not enable page-scaled FP8 KV. Tensorwide native
checkpoints retain their identities and arithmetic.

### Tensorwide HF weights

An explicit `weight_block_size=null` selects one F32 decode scale for each
rank-two E4M3FN weight. The companion `weight_scale_inv` may have shape `[]`,
`[1]` or `[1,1]`; matrix dimensions must be positive, with no 128-divisibility
requirement. An omitted block-size field defaults to `[128,128]`.
Tensorwide UE8M0 scales remain unsupported.
Model declarations must match the physical checkpoint weight shape, including
when another shape would have the same element count.

Auto loading and `Placement::builder` on an adapted source select
`Fp8Scale::DynamicRows` for these weights. Each activation row/token uses one
scale over its full K dimension. The stored scale evaluates
`amax / 448` in F32, including zero. Quantization divides by
`max(scale, 1e-12)`, truncates the normalized value
to F16, then rounds to E4M3FN. This follows the qualified HF CUDA conversion
boundary. Inputs must be finite. The shared CPU/CUDA/HIP GEMM applies the row
scale and scalar weight scale after accumulating raw FP8 products, then rounds
once to the output dtype. This policy uses the custom kernel. Existing native
`AbsMax`/`Value` and K128 `DynamicGroups` policies keep their own contracts.

Imported tensorwide sources support inference and lossless HF-format export.
Native placement export and training materialization reject them because native
model state does not serialize the required activation policy. Saving only the
scalar weight encoding would select whole-tensor `AbsMax` after reload.

### Export HF FP8 weights

`placement.export(directory, ExportRequest::HfFp8 { options, config }).await?`
writes the supplied original model JSON and the supported HF inventory,
including dense tensors unused by the declared text model.
It does not add native documents to the HF configuration. If an attached
drafter's tensors are present, those tensors alone do not enable automatic
drafter discovery on HF reload. Where the weights support native export,
use it to keep the attached config.
It uses bounded source copies and preserves payload and scale bytes. As with
native placement export, it exports immutable source weights rather than
resident training updates. This also preserves the original configuration and
physical tensors of imported [compressed-tensors MXFP8](#load-compressed-tensors-mxfp8-weights)
sources. For imported block weights, `Placement::export` retains native encoded
metadata, including 1x32 geometry and its weight-only execution policy.
Native block-FP8 archives can use the same HF exporter through
`Placement::with_state` and `scale_fmt="float"`: their explicit schema identifies
the original matrix, and the exporter separates its existing payload and scale
ranges without
requantization. Imported UE8M0 sources keep their original scale dtype and bytes
when exported back to HF; native placement export stores their decoded F32 grid.
Converting a native F32 grid to an HF UE8M0 container is not supported.
Native-to-HF compressed-tensors MXFP8 export is also unsupported; its HF export
requires an imported source so the original exponent bytes and configuration
remain available.
Native-to-HF export requires 128x128 weight cells and positive matrix
dimensions divisible by 128; native tail cells remain supported internally.
Imported tensorwide sources preserve their original scalar shape and bytes.
Native alias maps cannot be represented by this HF scheme and are rejected;
native placement export preserves them. HF export and native export assembled
from HF pairs require a buffer of at least four bytes and validate scale values
before publishing a new index.
The destination must not contain a root `model.safetensors`: HF gives that file
precedence over a sharded index, so the exporter rejects the ambiguous destination.

The `fp8_qwen35_smoke` example targets the Qwen3.5-2B-FP8 inventory. It uses ordinary
`AutoTransformerModel::from_pretrained_with_options` with explicit BF16 KV, one lane with
an eight-token capacity, four-token full/cached forwards and exact same-schedule reset
comparisons.
A refused KV reset must leave the lane and its next logits unchanged, and a final
reset to FP8 KV replays the schedule and reports its difference from BF16 KV.
With current HIP images available:

```sh
CLUMSY_DEVICE='hip(0)' CLUMSY_KERNEL_IMAGES=/path/to/current/gfx1201/images \
cargo run --locked --release -p clumsy-transformer --no-default-features \
  --features hipblaslt --example fp8_qwen35_smoke -- \
  /path/to/Qwen3.5-2B-FP8 target/fp8-qwen35-smoke --export
```

Use a new output directory. `--export` writes the complete physical HF inventory;
omit it for execution checks alone. The example saves logits and a JSON report,
including full-versus-cached differences and synchronized device memory snapshots.
Those snapshots are not a process peak measurement. The cross-schedule comparison
is diagnostic and does not establish parity with a matched Transformers runtime.

### Check Transformers exports

`clumsy-transformer/tests/fixture.py fp8` creates a small seeded Qwen3.5 text model and
uses Transformers' own quantizer and `save_pretrained` APIs to export it. The
producer requires Transformers 5.20.1, PyTorch with CUDA FP8 conversion,
Accelerate, kernels and safetensors. It needs no pretrained model download. Its
output records the producer versions, complete tensor inventory, configuration and
export diagnostics; producer files are not rewritten to fit the importer.

Install the [FP8 reference extras](../development/testing.md#generated-binary-fixtures)
once. The load probes are registered ignored `external_` tests:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py fp8
CLUMSY_DEVICE=cpu \
  cargo test --locked --release -p clumsy-transformer --no-default-features \
  --test fp8_hf_exports \
  -- --ignored --exact external_hf_random_qwen_exports_load_without_forward --nocapture
```

The Clumsy probe loads on CPU without running a model forward. It checks the
ordinary Auto loader, ready resident weights, packed FP8 allocation sizes,
dense embedding/head tensors and one acquired weight's exact codes and decode
scales. The supported
128x128/F32 cases include monolithic and sharded files, an empty
`modules_to_convert` list and an excluded projection. It also checks a 128x128
UE8M0-scale export and a tensorwide F32-scale export. The consumer owns the current supported-case list, so older
genuine exports can be reused without rewriting their configuration or tensors.
Other block sizes and that producer's `quant_method="mxfp8"` configuration
are rejection cases. The supported compressed-tensors weight-only MXFP8 contract
has a [separate producer](#load-compressed-tensors-mxfp8-weights).
Producer failures are recorded separately; a static-activation export without calibrated scales
is not counted as a valid fixture.

The separate `clumsy-tensor/tests/fixture.py fp8` recipe calls the actual HF CUDA
activation quantizer and linear operator. It saves F32/F16/BF16 inputs, raw FP8
codes, scale bits and outputs for unequal row magnitudes, zero/tiny values,
conversion boundaries and K/N tails. The consumer compares contiguous, batched
and noncontiguous logical inputs, reporting output errors and ULP distributions
separately from code/scale identity:

Select the ignored reference explicitly after setup:

```sh
.venv-test-references/bin/python clumsy-tensor/tests/fixture.py fp8
CLUMSY_DEVICE='cuda(0)' CLUMSY_TEST_KERNEL_IMAGES=/path/to/current/sm89/images \
  cargo test --locked --release -p clumsy-tensor --no-default-features \
  --features cublaslt --test fp8_tensorwide_reference \
  -- --ignored --exact external_huggingface_tensorwide_fp8_reference --nocapture --test-threads=1
```

Use current DATA and NN images with the matching host build. The fixture records
and checks its supported upstream versions. This is a bounded operator check;
it does not establish full-model quality or performance.

Optional `--pretrain-steps`, `--train-text` and `--validation-text` arguments
briefly train the same tiny model before exporting. Text files must be separate
UTF-8 training and validation corpora. This mode uses byte IDs 0..255, FP32
parameters with BF16 autocast, and saves BF16 weights. Its loss is byte-level
validation NLL before the save conversion, not production-tokenizer perplexity
or FP8 quality qualification. `--max-train-seconds` bounds the optimizer loop
between steps; data preparation, validation and exporting are outside that budget.

### Numerical parity and perplexity

**Strict HF logit parity fails, with large elementwise errors, while the measured
perplexity increase is very small on the qualified text slice.** These are
separate outcomes; successful checkpoint interoperability does not establish
numerical parity, and a small PPL difference does not make the logits identical.

For Qwen3.5-2B-FP8, the four-token full-forward comparison against HF CUDA fails
at unchanged `atol=rtol=3e-5`: maximum absolute logit error is `0.671875` on
RTX 4080 CUDA and `0.71875` on RX 9070 XT HIP. The real-text probe also shows
widespread differences: across 121 preselected full-vocabulary output rows,
median BF16 representable-step distance is 9 on CUDA and 10 on HIP, with
90th percentiles of 60 and 61. HF's own full-versus-cached comparison on those
same rows has median 9 and 90th percentile 57. These ULP distances count ordered
BF16 values with signed zeros merged; logits crossing zero can have very large
step distances despite modest absolute error.

The matched quality probe scores the first 4,096 next-token targets from
WikiText-2 raw test, with context 512, stride 256 and cached chunks of 64.
Each independent window resets state; every target is scored once. All arms
use the same FP8 checkpoint, saved token IDs, BF16 logits and F64 scoring, with
no chat template or added BOS. The reference is Transformers 5.20.1 with
PyTorch 2.13.0+cu130. The HF full-window arm changes the execution schedule while
preserving the context and scored targets.

| Execution | Perplexity | Relative change from HF cached |
| --- | ---: | ---: |
| HF CUDA, cached chunks | 15.46765379 | Reference |
| HF CUDA, full windows | 15.46908483 | +0.00925% |
| Clumsy CUDA, cached chunks | 15.47248866 | +0.03126% |
| Clumsy HIP, cached chunks | 15.48351999 | +0.10258% |

The aggregate PPL loss is barely visible in this bounded probe. Individual
prediction changes remain: mean absolute per-target NLL difference is about
0.077 nats for either Clumsy backend, compared with 0.074 nats for HF's own
schedule change. Improvements and degradations partly cancel in the mean.
The PPL result covers this deterministic corpus prefix; the ULP distributions
cover the 121 selected positions. Full-corpus and long-context quality remain
unqualified, and the strict logit-parity failure remains recorded.

## Load compressed-tensors MXFP8 weights

Auto pretrained loading also accepts the following compressed-tensors
weight-only contract inside `quantization_config`:

| Configuration | Supported value |
| --- | --- |
| `quant_method` | `"compressed-tensors"` |
| `format` | `"mxfp8-quantized"` |
| `quantization_status` | `"compressed"` |
| Every group's weights | `num_bits=8`, `type="float"`, `strategy="group"`, `group_size=32`, `symmetric=true`, `dynamic=false` |
| Group `input_activations` / `output_activations` | Omitted or null |
| `kv_cache_scheme` / `moe_sparsity_config` | Omitted or null |
| `targets` and `ignore` selectors | Exact module names or `"Linear"`; no regular expressions |

At least one quantization group is required, and every group must use this same
contract. A group-level `format`, if present, must also be `"mxfp8-quantized"`.
`scale_dtype` and `zp_dtype`, when present, must be `"torch.uint8"`. Activation
ordering and block transforms are unsupported. Calibration observer metadata
does not change the stored scale interpretation.

Each targeted, non-ignored `.weight` stores rank-two E4M3FN codes with shape
`[N,K]`, positive N and K, and K divisible by 32. Its `.weight_scale` companion
must be U8 with shape `[N,K/32]`. These bytes encode E8M0 powers of two: byte zero
is the valid scale `2^-127`, while byte 255 denotes NaN and is rejected. This U8
container is specific to the compressed-tensors contract; the fine-grained
`scale_fmt="ue8m0"` adapter still requires `F8_E8M0` and `.weight_scale_inv`.
Missing/orphan scales, wrong shapes or dtypes, zero-point/packed-weight tensors,
activation-scale tensors and encoded weights outside the configured selection
are rejected.

Import preserves every weight code and expands each exponent scale exactly to
F32 in the existing 1x32 native representation. Dense tensors stay dense.
Source storage uses 1.03125 bytes per weight before file metadata; native storage
uses 1.125 bytes per weight plus its geometry header and alignment padding.
Loading uses the existing placement and bounded source-reading paths.

`Linear` executes these weights through ordinary encoded matmul with dense
activations. Weight reconstruction uses the selected BF16/F16/F32 working dtype;
BF16/F16 inputs retain W8A16 semantics. BF16 inputs with BF16 weight reconstruction
use the [fused decode and matrix path](../tensors/scaled-fp8.md#imported-1x32-weights)
for M at least 16, K at least 64 and unit K strides on both operands. It rounds
decoded weight tiles to BF16, accumulates in F32 and creates no full dense weight
copy; native matrix reduction order can differ from the generic paths used by
other dtype/shape/layout combinations. Native state records the 1x32 geometry,
so reloading it selects the same weight-only policy. Imported HF export preserves
the original physical inventory, exponent bytes and model configuration.
Clumsy does not quantize new MXFP8 weights, export native weights as HF MXFP8,
or select native MXFP8 W8A8 acceleration.

The published
[NVIDIA Dory MXFP8 configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8/blob/main/config.json)
is a schema reference; accepting its quantization contract does not add the Dory
model architecture. Use an already supported model architecture with this
checkpoint layout. MiniMax-style `quant_method="mxfp8"`, ModelOpt schemas,
compressed-tensors groups with quantized inputs or outputs, and mixed
compression formats remain unsupported.

The NN-owned `tests/fixture_generators/mxfp8.py` calls compressed-tensors 0.20.0's
compressor and decompressor APIs to produce weight-only fixtures. The transformer
entry point reuses its exporter on the seeded Qwen fixture without downloading or
training a model. CUDA operator references keep inputs
dense and apply the decompressed weight in the input dtype; F32 cases serve as
arithmetic controls alongside BF16/F16 W8A16 cases. The producer also records
the original codes, exponent bytes and an independent exponent-decoding check.
These operator and load fixtures do not establish full-model quality,
throughput or support for every MXFP8 export dialect.

On CPU, CUDA and HIP, the bounded reference comparison covers 36 producer cases
with contiguous and strided inputs, including the BF16 matrix path and generic
fallbacks. It checks 6,232 outputs per dtype per backend, with exact imported
codes, scales and decoded working weights. BF16 is bit-identical throughout
(zero ULP). F32 passes the unchanged
`atol=rtol=3e-5` gate with maximum absolute error `1.9073486328125e-6`.
F16 has 6,230 exact outputs and two one-ULP differences: the same output repeated
for contiguous and strided inputs. **The strict F16 operator gate remains
failed.**

For that output, Clumsy returns `-0.406494140625` and the PyTorch CUDA reference
returns `-0.40625`. The exact rational dot product rounds to Clumsy's value;
it lies approximately `5.02914e-8` below the F16 rounding midpoint. Clumsy's
increasing-K F32 accumulation followed by nearest-even F16 conversion gives
the same result. Illustrative partial-sum reductions reach the midpoint and
round to the reference value, but the actual cuBLAS reduction schedule has
not been established. This bounded discrepancy does not indicate changed
weight codes or scales.

### Reproduce MXFP8 compatibility checks

Install the [FP8 reference environment](../development/testing.md#generated-binary-fixtures)
once. Each entry point prepares its fixed recipe and reuses completed output:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py fp8
CLUMSY_DEVICE=cpu \
  cargo test --locked --release -p clumsy-transformer --no-default-features \
  --test fp8_hf_exports \
  -- --ignored --exact external_compressed_mxfp8_qwen_exports_load_without_forward --nocapture
```

The load check consumes the model exports, checks monolithic and sharded checkpoints, and executes
no model forward. Set `CLUMSY_MXFP8_LOAD_REPORT` to a writable file path to retain
its JSON report. Exact test filters keep the fine-grained and MXFP8 loader
checks independent even though they share the same Cargo test target.

Prepare the independent NN operator comparison separately:

```sh
.venv-test-references/bin/python clumsy-nn/tests/fixture.py fp8
CLUMSY_DEVICE=cpu \
  cargo test --locked --release -p clumsy-nn --no-default-features \
  --test mxfp8_reference \
  -- --ignored --exact external_compressed_mxfp8_upstream_reference --nocapture --test-threads=1
```

For native execution, set `CLUMSY_DEVICE='cuda(0)'` or `CLUMSY_DEVICE='hip(0)'`
and `CLUMSY_TEST_KERNEL_IMAGES` to the matching current device images. The
operator check compares code/scale identity, decoded weights and Linear outputs
for contiguous and strided inputs, reporting output errors and ULP distributions.

## FP8 model execution

Native checkpoint construction selects `operation::linalg::scaled_mm` automatically for
Linear weights stored as tensorwide-scaled E4M3FN or E5M2 on supported execution
owners, using AbsMax activation scaling. CUDA devices below SM89 retain
weight-only matmul by default; an explicit
[`operation::linalg::scaled_mm`](../tensors/scaled-fp8.md#fp8-weight-computation) runs
there by widening FP8 codes to F16. Each FP8 activation receives the weight's FP8
format at that matrix boundary; the result keeps the activation dtype. Other
Linear weights retain their existing arithmetic, including the converter's dense
tied LM head. The converter's `fp8` option above emits E4M3FN; the execution policy
also accepts a store prepared with scaled E5M2 weights.

Imported HF fine-grained configurations select DynamicRows for tensorwide
E4M3FN weights or DynamicGroups for 128x128 blocks through `Placement::builder`. These explicit
policies require FP8 execution support and do not use the dequantized
weight-only fallback; on a CUDA device below SM89 they widen FP8 codes to F16.
Compressed-tensors MXFP8 uses 1x32 weights with ordinary
matmul and dense activations, including after native state reload.

For SmolLM3, supply the original parsed configuration and the execution device:

```rust,ignore
use clumsy_nn::{DType, LoadMode, VarBuilder, VarStore};
use clumsy_transformer::{decoder::KvFormat, smollm::smollm3::Model};

let store = VarStore::load(checkpoint, device.clone(), LoadMode::Inference).await?;
let variables = VarBuilder::from_existing(store, DType::BF16, device.clone());
let model = Model::from_variables(config, variables).await?
    .with_kv_format(KvFormat::Fp8);
```

`KvFormat::Bf16` keeps ordinary BF16 attention and history instead. The weight
compute policy and KV format are independent; residuals, normalization and
projection outputs remain BF16. FP8 weights stay encoded throughout the model's
forward, with their existing headers and payloads unchanged. Automatic dispatch
also applies through `AutoTransformerModel::from_pretrained` and `from_archive`
for SmolLM3, Qwen3.5 and Gemma4, including mixed dense/E4M3FN/E5M2 checkpoints.
It uses weight metadata, not a model-wide precision setting or filename.
The backend chooses a supported vendor/native/shared implementation; this is
not a guarantee that every FP8 workload is faster than dense execution.
The supported external schemas are described in
[HF block-scaled FP8 loading](#load-hf-block-scaled-fp8-weights) and
[compressed-tensors MXFP8 loading](#load-compressed-tensors-mxfp8-weights).

Use `VarBuilder::with_fp8_compute(scale)` to override the selected activation
policy. Explicit overrides are not serialized, so reapply them when
reconstructing a model.

The direct `from_variables` constructor starts in eager mode. For resident
SmolLM3 inference with native scalar FP8 weights on CUDA/HIP, explicitly enable
its qualified one-step native replay:

```rust,ignore
let model = model.with_native_replay()?;
```

`CLUMSY_GRAPH_CAPTURE=0` still forces eager execution. Replay applies to
unobserved single-token steps on each active lane; prefill, mixed token counts
and observed forwards use the same eager arithmetic. The current lane-count and
attention-capacity signature owns a fixed-address graph. Embedding rows, rotary
coefficients and cache tables are refreshed for each step, and FP8 activation scale
preparation runs inside the graph. A changed capacity prepares a new signature.
Device status is checked before decoder state and public output snapshots are
published; a failed preparation must not be treated as a successful token step.

This native inference graph is separate from forward-recipe capture. The
recipe still rejects quantization, quantized matmul and
`linalg::scaled_mm`; it does not record this model as a reusable logical training recipe.
Native replay does not capture backward or optimizer updates. See
[graph ownership](../design/graphs.md) and the
[FP8 backward contract](../tensors/scaled-fp8.md#logical-gradients).

## Train dense parameters with FP8 operands

`with_fp8_block_training()` selects 128x128 E4M3FN weight cells and dynamic
1x128 activation groups while retaining dense canonical parameters and optimizer
state. For tensorwide scaling,
`with_fp8_training(format, activation_scale, weight_scale)` selects a different
construction policy. Canonical Linear weights remain dense BF16/F32 optimizer
parameters. Every forward uses the existing encoder to prepare a temporary FP8
weight from the current parameter, then `linalg::scaled_mm` prepares the activation.
Both formats, `QuantizedFormat::ScaledF8E4M3FN` and `ScaledF8E5M2`, are supported;
the two scale policies independently select AbsMax fitting or an explicit positive
finite decode multiplier. This policy applies to every constructed Linear and
rejects encoded weights or unsupported weight dtypes.

The following direct SmolLM3 construction uses the original dense BF16 archive,
the existing training store and the existing AdamW optimizer.
`config` and `device` identify the model and execution owner, and each batch
contains equal-length `Vec<U24>` token and label sequences:

```rust,ignore
use clumsy_nn::{
    AdamW, AdamWConfig, DType, Fp8Scale, SourceArchive, VarBuilder, VarStore,
};
use clumsy_tensor::QuantizedFormat;
use clumsy_tensor::autograd::{backward, BackwardMode};
use clumsy_transformer::{TransformerModel, decoder::KvFormat, smollm::smollm3::Model};

let source = SourceArchive::open(original_dense_checkpoint).await?;
let (variables, parameters) =
    VarBuilder::from_archive_for_training(source, DType::BF16, device.clone())?;
let variables = variables.with_fp8_training(
    QuantizedFormat::ScaledF8E4M3FN,
    Fp8Scale::AbsMax,
    Fp8Scale::AbsMax,
)?;
let model = Model::from_variables(config, variables).await?
    .with_kv_format(KvFormat::Fp8);

let optimizer_state = VarStore::new();
let mut optimizer = AdamW::new(
    parameters.parameters(),
    AdamWConfig { learning_rate: 1e-4, ..Default::default() },
    VarBuilder::from_store(optimizer_state.clone(), DType::F32, device.clone())
        .pp("optimizer"),
).await?;
for (tokens, labels) in batches {
    let loss = model.sft_loss(&tokens, &labels).await?;
    let gradients = backward(&loss, None, BackwardMode::Detached).await?;
    drop(loss);
    optimizer.step(&gradients).await?;
}
```

Labels align with input tokens before the next-token shift; `U24::MAX` masks
unsupervised targets. Each batch must contain at least one supervised shifted
target. `sft_loss` owns a fresh full-sequence cache, so its saved backward values
are independent of an inference decoder's replay state. This example uses the
direct model constructor; it does not change the general loader's training/KV
admission rules.

The default AdamW policy updates the canonical parameter directly with BNB8
moments and no separate master weights for these native BF16/F32 parameters.
A new forward re-encodes the updated weights, without retaining a stale
packed copy. The dense embedding and tied output head retain one canonical
parameter: embedding lookup reads it directly, and the head prepares its own
temporary FP8 operand. Residuals and model logits remain BF16. Saving the parameter
store preserves dense canonical state; save optimizer state separately and reapply
the runtime FP8 policy after loading. Selecting `with_fp8_training` replaces a
previous `with_fp8_compute` policy, or vice versa. The selected policy also applies
during evaluation.

First-order `linalg::scaled_mm` backward retains the original inputs as gradient parents
and saves the rounded FP8 activation used by forward. It computes dense logical
gradients at those saved operands in F32, then converts contributions to each
input's BF16/F32 cotangent dtype. The weight encoder's existing identity
straight-through rule delivers the temporary weight's logical gradient to the
canonical parameter. Scale fitting, code selection and native accumulation
rounding have no separate derivative. This composes the existing quantizer and
optimizer contracts; it introduces no new QAT algorithm or persistent packed
master-weight state.

Loaded encoded checkpoint weights remain frozen for optimizer purposes.
Explicitly tracked encoded leaves can receive logical gradients, but they do not
enter `VarStore::parameters()` and cannot be updated by this dense-parameter
policy. Persistent packed-weight updates and higher-order differentiation remain
unsupported.

### Independent model reference

`clumsy-transformer/tests/fixture.py fp8` runs the generated tiny model
through the actual Hugging Face implementation with independently quantized
FP8 Linear operands.
The reference uses the fixture's pinned PyTorch 2.13.0+cu130 revision
`cf30153c4c131c8164ee7798e5022d810682e2cb`, Transformers 5.20.1 and safetensors 0.8.0.
The output metadata records the installed Torch revision, Transformers version
and arithmetic choices.

Install the [reference Python environment and FP8 extras](../development/testing.md#generated-binary-fixtures),
then prepare the reusable fixture from the repository root:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py fp8
CLUMSY_DEVICE=cpu \
  cargo test --locked --release -p clumsy-transformer --no-default-features \
  --test fp8_model_reference -- --ignored --exact external_fp8_model_hf_reference --nocapture
```

The FP8 reference keeps BF16 FlashAttention/KV and uses F32 raw-codepoint dot
products, ordered activation/weight scale multiplication and BF16 projection
outputs. It preserves the original parameters and tied head. It does not emulate
native FP8 accumulation or the FP8 attention algorithm. Native comparisons need
the corresponding Cargo feature and matching `CLUMSY_KERNEL_IMAGES`.

Native FP8 accumulation and vendor scale arithmetic can move a value across a
BF16 rounding boundary. The strict model comparison retains its budget in that
case; a passing per-operation native bound does not imply a model-reference pass.
Select `cuda` or `hip` without the Lt feature to qualify the custom path
separately from vendor forwarding. Set `CLUMSY_FP8_MODEL_TRACE` to a directory
to retain the existing model observation points for a failing comparison.

The comparison retains the existing Smol forward/loss budget. Its dense control
also checks every parameter gradient. FP8 full-model gradients are reported as
diagnostics: the BF16 PyTorch graph rounds intermediate cotangents to BF16,
whereas Clumsy's FP8 matmul declares F32 output cotangents. The report does not
assign a pass threshold to those different gradient contracts. Set
`CLUMSY_FP8_MODEL_REPORT` to save the comparison JSON. The separate
[F32 tensor reference](../tensors/scaled-fp8.md#independent-numerical-reference)
checks matching saved-operand gradient contracts.

## Compare Smol KV formats

For a KV-only comparison, pass `--kv-cache` instead of a checkpoint. The
[auto_ppl.rs example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/examples/auto_ppl.rs)
retains the loaded weights and calls `reset_kv_cache` between the two evaluations,
using different KV formats on the same token/window/chunk schedule from the start.
This discards the old context, not the weights; see the
[reset caution and transient allocation](decoding.md#changing-kv-format-without-reloading-weights).
Text inference uses the [shared KV codecs](../tensors/turboquant.md).
For a KV-only comparison, Smol and Qwen default to Q8_0 with `ggml` and BF16
otherwise; Gemma defaults to BF16. Explicit choices are not downgraded;
`--turboquant-kv` explicitly selects K8/V8.

```sh
CLUMSY_DEVICE='cuda(0)' CLUMSY_GRAPH_CAPTURE=0 CLUMSY_KV_CACHE_TYPE=fp8 \
  cargo run --locked --release -p clumsy-transformer --no-default-features \
  --features ggml,parquet,cublaslt --example auto_ppl -- \
  /path/to/SmolLM3-3B --kv-cache /path/to/test.parquet \
  target/quantized-models/fp8-kv-ppl.json 4096 512 256 64
```

The final arguments select target count, context, stride and scored-forward chunk
size. Target count zero selects the full split. Corpus rows join with two newlines
and tokenize once without automatically inserted special tokens. Every selected
target after the first corpus token is scored once; overlapping windows supply
context. Model logits remain BF16, while Tensor scoring uses F64 on the same owner
and transfers the reduced loss.
Gemma reserves one position within `CONTEXT` for an unscored BOS from its config,
reapplied at every independent window. Smol and Qwen do not receive this prefix.

Reports include the input token IDs, schedule, format, persistent cache allocation,
NLL and PPL. Smol's Q8_0 and TurboQuant K8/V8 KV-only comparisons have a
provisional 0.5% relative-PPL gate and save the report before reporting a
failed gate. Qwen Q8_0, FP8, other TurboQuant widths and combined weight/KV
comparisons have no assigned quality threshold. Auto evaluation time includes
window preparation and scoring but excludes model loading and cache setup;
the report labels this boundary. It is not a kernel throughput measurement.
Compare results only under the same tokenization and context protocol.

## Resident Qwen3.5 and Gemma4 weights

[quantize_transformer.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/quantize_transformer.rs) shares the SmolLM3 converter and also handles Qwen3.5
and Gemma4 text checkpoints. It preserves embeddings/tied LM head, normalization,
Qwen convolution and F32 parameters, and Gemma per-layer embeddings (PLE).
Attention/MLP projection matrices, including Qwen's linear-attention projections,
use the selected encoding. Vision/audio weights are not included in this text-only
checkpoint. The existing `quantize_smollm3` command remains available.

```sh
mkdir -p target/quantized-models
CLUMSY_DEVICE='cuda(0)' cargo run --locked --release -p clumsy-nn --no-default-features \
  --features ggml,cublaslt --example quantize_transformer -- \
  /path/to/Qwen3.5-9B target/quantized-models/qwen-fp8.safetensors fp8
```

Both models' `Model::from_archive` accepts the native checkpoint through
`Placement::from_archive`. Its validated metadata selects logical dtypes and
encoding, not placement policy. No profile means resident weights on the supplied
device; a weight budget must cover the resolved allocation. Activations and
temporary allocations require additional GPU memory.

The [paired evaluator](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/examples/quantized_models_ppl.rs) retains BF16 activations and KV, with Qwen's existing F32
recurrent arithmetic unchanged. It requires every candidate weight group to be
resident and checks the typed placement allocation and source/cache counters
before and after inference: no additional weight reads, uploads, evictions or
reloads. It never silently falls back to streamed candidate weights.

```sh
CLUMSY_DEVICE='cuda(0)' CLUMSY_GRAPH_CAPTURE=0 CLUMSY_KV_CACHE_TYPE=bf16 \
  CLUMSY_PPL_BASELINE_WEIGHT_BUDGET=5368709120 \
  CLUMSY_PPL_WEIGHT_BUDGET=12884901888 \
  cargo run --locked --release -p clumsy-transformer --no-default-features --features ggml,parquet,cublaslt \
  --example quantized_models_ppl -- /path/to/Qwen3.5-9B \
  target/quantized-models/qwen-fp8.safetensors /path/to/test.parquet \
  target/quantized-models/qwen-ppl.json 4096 512 256 64
```

Set `CLUMSY_KERNEL_IMAGES` to current images for the selected model and scoring
operations. The baseline budget above explicitly streams the original BF16 Qwen
control, which does not fit on a 16-GB GPU. Omit
`CLUMSY_PPL_BASELINE_WEIGHT_BUDGET` for a resident BF16 control, as used for
Gemma-4-E2B-it. Both arms score identical tokens and windows through the same
shared PPL evaluator as SmolLM3. Report paths must not already exist.
Corpus tokenization omits special tokens. Gemma additionally starts each
independent window with its configured BOS token, which supplies context but is
not scored. `CONTEXT` includes this token, and reports record `bos_token_id`.
Qwen and SmolLM3 retain their existing no-prefix protocol.
This is an eager weight-storage/quality check, not a native FP8 GEMM or throughput
qualification.
