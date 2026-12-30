# Async datasets and training preparation

Load records, prepare them with the model's tokenizer, and feed the resulting
sequences to the ordinary model loss and optimizer. The entry points live in
`clumsy-data-loader` and `clumsy-transformer::training`; no Python process or
particular trainer framework is required.

For a first CPU run with two local text files, [check the prepared windows
before training](#run-a-tiny-wikitext-training-example). For your own model,
choose the tokenizer, context limit and which tokens contribute to the loss.

This follows the useful part of the
[Unsloth dataset workflow](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/datasets-guide):
load a familiar dataset, apply the model's template, then train. The training
objective remains explicit. A text corpus predicts every next token; a chat
record can supervise assistant responses while retaining the rest as context.
[TRL's SFT guide](https://huggingface.co/docs/trl/sft_trainer) makes the same
distinction between language modeling, completion loss and assistant-only loss.

Source: [dataset.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-data-loader/src/dataset.rs),
[record.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-data-loader/src/record.rs),
[training.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/training.rs).

## Load, prepare, train

For each record, `CausalLmPreparer` produces input IDs and aligned labels.
Pass them to `sft_loss` **without shifting the labels**: the model shifts
once. See [labels and templates](#labels-and-templates-are-part-of-correctness)
for selecting the targets.

```rust,no_run
use clumsy_data_loader::Dataset;
use clumsy_nn::AdamW;
use clumsy_tensor::autograd::{backward, BackwardMode};
use clumsy_transformer::{TransformerModel, training::CausalLmPreparer};

async fn train(
    model: &impl TransformerModel,
    optimizer: &mut AdamW,
    preparer: CausalLmPreparer,
) -> anyhow::Result<()> {
    let records = Dataset::load("train.jsonl").await?;
    let mut sequences = preparer.dataset(records, 2)?;
    while let Some(sequence) = sequences.next().await {
        let sequence = sequence?;
        let loss = model.sft_loss(&sequence.input_ids, &sequence.labels).await?;
        let gradients = backward(&loss, None, BackwardMode::Detached).await?;
        optimizer.step(&gradients).await?;
    }
    Ok(())
}
```

Run this under `clumsy_runtime::block_on` or await
`clumsy_runtime::nested(...)` in an existing executor. The nested wrapper is
`!Send`: in Tokio, await it from the outer root/local future or a
`LocalSet`/`spawn_local` task, not `tokio::spawn`. See the
[embedding guide](../runtime/index.md#keep-the-session-local). The model and optimizer
stay on their owning thread. Here `backward` returns fresh gradients for
each sequence. If you reuse a `GradStore` instead, [reset it once per
accumulation window](../tensors/autograd.md#accumulation-windows-and-failure).

For ordinary text, construct `CausalLmPreparer::new(tokenizer, config)`. For chat,
use the checkpoint's `ChatTokenizer` and `CausalLmPreparer::from_chat`:

```rust,no_run
use clumsy_transformer::{chat::ChatTokenizer, training::{
    CausalLmPreparer, PreparationConfig, Truncation,
}};

fn prepare_chat(
    tokenizer: ChatTokenizer,
    model_vocabulary: usize,
    template_date: &str,
) -> anyhow::Result<CausalLmPreparer> {
    CausalLmPreparer::from_chat(
        tokenizer,
        PreparationConfig {
            max_length: 2048,
            vocab_size: model_vocabulary,
            eos_token_id: None, // The chat template supplies end-of-turn tokens.
            truncation: Truncation::Error,
        },
        false, // enable_thinking: choose the checkpoint's intended training mode.
        template_date.parse()?,
    )
}
```

The vocabulary and context must match the actual model. Pass a fixed date such
as `"03 May 2024"` for reproducible prompts. Preparation applies the same
[chat role and date rules](../models/transformers.md#chat-templates) as inference,
even when the dataset can store a broader set of roles.
`ChatTokenizer::load` is synchronous; when opening a
checkpoint inside async work, use `clumsy_runtime::run_blocking` with an owned path.
This loader does not infer a tokenizer from the dataset or download a model.

## Run a tiny WikiText training example

Source: [wikitext_train.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/examples/wikitext_train.rs).

The example creates a fresh SmolLM3 with two layers, hidden size 32, intermediate
size 64, four query heads and two KV heads. It uses BF16 parameters, a local
257-token byte vocabulary and BF16 KV. No model download is needed. Its defaults
are context 32, eight AdamW updates and two prefetched windows. This is a small
correctness/learning example, not a useful language model or speed benchmark.

Start with separate local `train.txt` and `validation.txt` files, one document
per line. The defaults need eight training windows and two validation windows.
For example, use eight short training lines and two different validation lines.
From the repository root, check preparation
without creating the model:

```sh
CLUMSY_DEVICE=cpu cargo run --locked --release -p clumsy-transformer \
  --no-default-features --example wikitext_train -- train.txt validation.txt --prepare-only
```

Look for `WIKITEXT_PREPARED` with eight training sequences and two validation
sequences. Remove `--prepare-only` to train. A successful run ends with
`WIKITEXT_TRAIN_PASS steps=8`. Text-record JSONL works with the same command.

To use Parquet instead, obtain the
[WikiText-2 raw splits](https://huggingface.co/datasets/Salesforce/wikitext) with
the optional Python `datasets` package:

```python
from datasets import load_dataset

corpus = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
corpus["train"].to_parquet("train.parquet")
corpus["validation"].to_parquet("validation.parquet")
```

Then run from the repository root:

```sh
CLUMSY_DEVICE=cpu cargo run --locked --release -p clumsy-transformer \
  --no-default-features --features parquet,fast-cpu-compile \
  --example wikitext_train -- train.parquet validation.parquet
```

Both input paths accept `--prepare-only`. `--steps`
accepts 1–1,000, `--context` accepts 2–256, `--prefetch` accepts 1–64, and `--seed`
accepts a `u64`. `--help` lists the usage and defaults.
The example examines at most 10,000 records per pass and evaluates two windows
per split before and after training. It treats each row as a separate document;
its token sequence is intentionally different from `auto_sft`'s first-100-row
concatenation.

Every step checks finite loss and gradients, a nonzero gradient, expected
optimizer update counts, and ultimately an actual embedding change. The final
JSON reports train/validation losses and how many measured preparation intervals
overlapped actual training intervals. Zero overlap is reported as zero; a producer
on another thread alone does not prove overlap or speedup. CPU kernels remain
synchronous between cooperative checkpoints. No checkpoint is exported by this
example. Existing [LoRA](lora.md) and [optimizer](optimizers.md) APIs remain the
owners of parameter selection and updates; this dataset layer does not silently
attach adapters or promise support for every Transformer architecture.

## Supported records and files

`Dataset::load(path).await?` selects a physical format by extension. Use
`DatasetSource::new(path).format(SourceFormat::Jsonl)` for an explicit override.
Retain a `DatasetSource` and call `open()` for each epoch; reopening reads current
file contents and is not persistent checkpoint/resume. The preparer is reusable:
each `preparer.dataset(source.open().await?, capacity)` call clones its host
tokenizer/template configuration once for that pipeline. It does not consume the
preparer or borrow it across a worker boundary.

| Input | Loaded record | Preparation policy |
| --- | --- | --- |
| `.txt` / `.text` | One `Text` per physical line, including blank lines | Per-document windows, optional EOS, all next-token targets |
| `.jsonl` / `.ndjson` with `text` | `Text`, with other fields retained | Same per-document policy |
| JSONL with string `prompt` and `completion` | `PromptCompletion` | Completion-only labels from one full tokenization |
| JSONL with `messages` | `Conversation(ChatExample)` | Assistant-only labels; assistant `weight: 0` stays context |
| `.parquet`, with the `parquet` feature | One `Text` per top-level UTF-8 column value | Same per-document policy; column defaults to `text` |
| Custom owned Serde type through `Dataset::<T>::jsonl` | Caller-defined `T` | Map explicitly into a training record or prepared sequence |

Text and JSONL need no format feature. JSON parsing uses `simd-json` by default,
with reusable parser buffers and two ordered Rayon parse jobs in flight by
default. `JsonlOptions::parse_parallelism` changes this record bound independently
of Rayon's CPU-thread count. JSONL skips blank lines by default and reports
physical path, line and byte offset on parse/schema errors. `JsonlOptions` can
reject blanks. `LineOptions` defaults to 64 KiB reads and an 8 MiB limit on raw
bytes before LF, including CR from CRLF. UTF-8 may cross read boundaries. CRLF is
stripped; a final CR without LF remains content. Errors stop the stream.

`DatasetSource` decodes only the selected Parquet text column on bounded workers, in finite jobs of
64 rows by default. `text_column` and `decode_batch_size` configure the source.
Null values are errors; whitespace and empty strings survive. Uncompressed,
Snappy and Zstd files are supported. Metadata and decoder pages/dictionaries
can exceed the item queue's memory, so this is not a fixed byte limit. The
synchronous `parquet::TextReader` remains available for synchronous callers.
Parquet construction is lazy: opening/metadata errors appear on the first pull.

## OpenAI-style SFT JSONL

OpenAI's [supervised fine-tuning format](https://developers.openai.com/api/docs/guides/supervised-fine-tuning)
uses one conversation object per JSONL line. Its
[multi-turn guidance](https://developers.openai.com/api/docs/guides/fine-tuning-best-practices)
allows assistant-message weights of zero or one. For example, these are two
independent training records:

```jsonl
{"messages":[{"role":"user","content":"Name a primary color."},{"role":"assistant","content":"Blue."}]}
{"messages":[{"role":"user","content":"What is 3 + 4?"},{"role":"assistant","content":"Let me check.","weight":0},{"role":"user","content":"Please answer directly."},{"role":"assistant","content":"7.","weight":1}]}
```

The record layer validates the supported structural subset and preserves unknown
fields in extension maps. It rejects ambiguous record families, duplicate JSON
keys, invalid roles/weights and conflicting reserved fields. It does not impose
hosted-service minimum example counts or model-specific token limits. This is
local format support, not an OpenAI upload validator or API client.

Function tool calls, tool definitions, `tool_call_id`, tool-only assistant turns,
and `parallel_tool_calls` are retained. Raw OpenAI function arguments stay JSON
strings during read/write round trips. `ChatExample::to_hf_template()` explicitly
converts them to objects for
[Hugging Face tool templates](https://huggingface.co/docs/transformers/chat_extras),
rejecting malformed/non-object arguments. Text content parts can be flattened
only when no metadata is lost. Images and other opaque parts can survive raw
ingestion/export, but text preparation rejects them. No image/audio trainer,
legacy function-call adapter, DPO or reinforcement-fine-tuning objective is
provided by this interface.

## Labels and templates are part of correctness

`PreparedSequence` contains aligned, **unshifted** `input_ids` and `labels`.
The existing `causal_lm_loss` / `sft_loss` performs the next-token shift once:
logit row `i` predicts `labels[i + 1]`. `U24::MAX` masks a target without removing
its input token from attention context. The first label is not a target.

Plain text is tokenized per document, with no inferred separator or automatic
BOS. An optional EOS is appended only if it is not already the last token.
Windows overlap one token, so each adjacent-token target appears once. Empty
or single-token documents yield no windows. A complete document is tokenized
before its windows are produced; maximum sequence length is not a document
memory limit.

Chat renders the full conversation with `add_generation_prompt=false`, matching
the [Transformers training guidance](https://huggingface.co/docs/transformers/chat_templating#model-training).
To locate supervised responses, the preparer checks that each assistant's
generation prefix and completed turn are exact prefixes of the full rendering.
The generation prefix must also retain the prior history rendered without a
generation prompt; a shortened prefix cannot move supervision into earlier
user or weight-zero turns. One tokenization of the full rendering supplies byte offsets. Rendered
end-of-turn suffixes are included in the supervised span. Weight-zero assistant
turns are retained as context. Inference rendering keeps its generation prompt.

History-rewriting templates, zero-width offsets and tokens crossing a supervision
boundary fail explicitly. This includes a prompt/completion BPE token merging
across trailing prompt whitespace. These helpers do not guess masks by searching
response text or by separately tokenizing a prompt. Arbitrary HF templates are
therefore not all supported; inspect the error before changing formatting.

`Truncation::Error` is the default policy chosen in these examples. `Left` and
`Right` are explicit alternatives for single sequences, including chat. Both
revalidate the remaining effective targets; an all-masked example is an error.
`text_windows` splits long documents instead of applying truncation. No document
packing, automatic shuffling, padding collator or multi-example model batch is
implied by `Dataset::batch`, which only groups host records.

## Pipeline ownership and cancellation

`Dataset` implements `Stream<Item = anyhow::Result<T>>`. Its convenience methods
are `map`, `then`, `map_rayon`, `map_rayon_init`, `map_blocking`, `filter`, `flat_map`, `take`, `batch`, and
`prefetch`. In-memory fallible iterators and arbitrary local streams are accepted;
`from_blocking_iter` constructs/advances an owned `Send` iterator on workers.

Lightweight transforms may capture local owners. Worker transforms move only
owned `Send` data/results across threads; do not capture a Tensor, VarStore or
device owner there. JSONL parsing/serialization and tokenization submit directly
to [Rayon](../runtime/index.md#cpu-preparation-on-rayon), without occupying a
file worker. `map_rayon(n, map)` admits at most `n` queued, running or completed
unconsumed records. Results and errors arrive in input order; side effects do
not have that guarantee. A later job can start before an earlier record fails.
`map_rayon_init(n, init, map)` initializes mutable scratch on Rayon and reuses it
between jobs; the state needs `Send`, not `Sync`, and can move between workers.

Parquet decoding and explicit blocking transforms use the runtime's
[bounded worker pool](../runtime/index.md#finite-blocking-preparation),
shared with file metadata and fallback I/O. Neither
path spawns a thread per record or requires Tokio. Native text/JSONL reads use
io_uring when selected and asynchronous worker fallback otherwise.

`prefetch(n)` admits a source pull only after reserving an item slot. Its bound
includes queued and in-progress items; source-internal buffers and the item
already handed to the consumer are additional. Put it after `batch(n)` to bound
batches. The transformer's `preparer.dataset(records, n)` permits two ordered
document preparations on Rayon, keeps one prepared document in its prefetch
stage, and prefetches `n` windows. The current document, upstream reader buffers
and every stage's in-flight work are additional. Use
`preparer.dataset_parallel(records, n, parallelism)` to choose the document bound.

The pool the preparations [inherit](../runtime/index.md#domains-and-pool-selection)
controls CPU threads: the runtime's own pool when it was built with CPUs, and
otherwise Rayon's (`RAYON_NUM_THREADS` or `ThreadPoolBuilder`). Dataset parallelism controls records, and `blocking_workers` /
`blocking_capacity` control filesystem/blocking jobs. With two near-limit
8 MiB JSONL records, raw input alone can approach 16 MiB, before parser scratch,
decoded values or downstream queues. Increasing file workers does not increase
Rayon parser concurrency; it can help concurrent synchronous readers.

Cancelling a borrowed `next()` leaves pending I/O, transforms and partial records
in the dataset. Dropping the dataset aborts its owned prefetch task. Already
accepted runtime-owned worker jobs can finish and are drained at runtime shutdown.
Rayon jobs instead retain their owned inputs independently: queued work may skip
an abandoned task, while already-running work can outlive Clumsy shutdown.
Arbitrary synchronous closures cannot be preempted. A producer panic becomes an
error after queued items, never silent EOF. All errors are terminal. `batch`
discards an incomplete batch on error and emits its final short batch only at EOF.

### Borrow fields before retaining output

`jsonl::read_raw(path, map).await?` passes a `RawRecord<'record>` to a synchronous
Rayon callback. Use `raw.deserialize::<Fields<'_>>()` for a schema with borrowed
`&str` fields, or `raw.value()` for a dynamic `simd_json::BorrowedValue`. Transform
the temporary record directly into token IDs, two owned strings or another
owned result. The callback's fixed output has `Send + 'static`; its input borrows
only the current mutable line. A borrowed field cannot escape that callback.
The default owned-record reader delegates to this same pipeline.

Typed projection can avoid constructing a full dynamic object and only copies
strings that the output retains. simd-json still scans the input, rewrites escape
sequences and uses parser scratch/tape; dynamic objects and arrays can allocate.
See [Serde's lifetime contract](https://serde.rs/lifetimes.html) and
[simd-json's borrowed values](https://docs.rs/simd-json/latest/simd_json/borrowed/index.html).

The consuming decode methods validate JSON. A raw callback that only examines
`as_bytes()` controls its own validation. Framing, record limits, blank-line
policy, ordering and source context apply to either path. To keep the full tree,
`BorrowedValue::into_static()` owns its strings/keys; `jsonl::read::<OwnedSchema>`
remains the direct path for an owned typed record. Use
`read_raw_with_options(path, options, map)` for explicit parallelism and limits.

### Explicit mmap collection

For immutable local files, `clumsy_data_loader::mmap::{MmapLines, MmapLineParser}`
offers line-aligned partitions and ordered parallel collection. File-backed
construction is unsafe: the file must remain unchanged until all mapping clones
and outstanding jobs are gone. `collect_parallel_auto_async()` runs partition
scans and parsing on Rayon, including mapped-page faults. It retains the complete
decoded output; ordinary `Dataset::load` remains the bounded streaming path.

Automatic collection caps its partition count at
`min(available_parallelism, max(1, unread_bytes / 65536))`, using one if CPU
availability cannot be queried. Integer division keeps 100 KiB in one partition
and allows up to four for 256 KiB. Newline alignment can yield fewer or unequal
regions; 64 KiB is a sizing rule, not a strict minimum per region. Use
`MmapLines::partition_auto()` to obtain the regions or
`collect_parallel_auto(&mut output)` for synchronous collection. Explicit
`partition(n)`, parser `partitions(n)` and `collect_parallel_async(n)` remain
available when the caller chooses the count. The Rayon pool controls the actual
number of CPU threads.

Partitions cover only unread lines. Empty or unsplittable files finish normally;
whitespace/blank lines are preserved, and UTF-8/parser errors include the original
line and byte offset. A parser returns `Result<Option<T>>`: `Ok(None)` is explicit
filtering. Read-only mappings cannot supply simd-json's mutable input directly;
copy records into owned scratch first. The default JSONL reader already reuses
its parser buffers.

## Use Polars and Hugging Face files

Use standard files as the initial ecosystem boundary. No mandatory Polars or
Arrow dependency is added to the loader. Polars can
[write NDJSON](https://docs.pola.rs/api/python/stable/reference/api/polars.DataFrame.write_ndjson.html)
or [Parquet](https://docs.pola.rs/api/python/stable/reference/api/polars.DataFrame.write_parquet.html):

```python
import polars as pl

frame = pl.DataFrame({"text": ["A small document.", "A second document."]})
frame.write_ndjson("train.jsonl")
frame.write_parquet("train.parquet")  # Polars defaults to Zstd; supported here.
```

`Dataset::load` reads either file. Use JSONL for nested conversations: projected
Parquet leaves can be inside structs, but repeated message arrays are not supported. For an existing
Rust source, wrap its local stream or finite blocking iterator and map its schema.
For export, `dataset.write_jsonl(path).await?` uses simd-json and returns the
complete-record count. It creates a new file and refuses to overwrite one;
errors/cancellation may leave a partial file. It is not atomic publication or
an `fsync` guarantee.

### Pull a labeled image from the Hub

The `parquet_train` example runs the same batch-one CPU AdamW loop on two real
Hub shards. For WikiText it projects `text`; for MNIST it projects `image.bytes`
and `label`, decodes the PNG on Rayon, and uses the digit as a completion.
`parquet::read_mapped(path, columns, batch_size, mapper)` returns an ordinary
`Dataset<T>` in both cases. Select individual non-repeated primitive leaves;
dotted paths traverse structs. Return owned data from the mapper. File-worker
batches and Rayon queues bound items, not bytes allocated by the Parquet decoder.

From the repository root, use a Python environment with `huggingface_hub` to
fetch the **training** shards at pinned revisions:

```sh
work=$(mktemp -d "$PWD/parquet-example.XXXXXX")
HF_HOME="$work/cache" python - "$work" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import hf_hub_download
for repo, revision, name in [
    ('ylecun/mnist', '77f3279092a1c1579b2250db8eafed0ad422088c', 'mnist'),
    ('Salesforce/wikitext', 'b08601e04326c79dfdd32d625aee71d232d685c3', 'wikitext-2-raw-v1'),
]:
    hf_hub_download(repo_type='dataset', repo_id=repo, revision=revision,
        filename=f'{name}/train-00000-of-00001.parquet',
        local_dir=Path(sys.argv[1]) / 'data', token=False)
PY
```

Create a tiny seeded Qwen3.5 checkpoint on CPU using the [model-fixture environment
with Pillow and torchvision](../development/testing.md#generated-binary-fixtures).
This creates weights, processor configuration, and a small fixture tokenizer;
it does **not** generate any training inputs, labels, logits or gradients. Use
`--family gemma4` to run the same loop with a Gemma 4 E2B checkpoint instead.

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture_generators/gemma_image_checkpoint.py \
  --family qwen3_5 "$work/checkpoint"
cargo run --locked -p clumsy-transformer --no-default-features --features parquet,image-io \
  --example parquet_train -- mnist "$work/data/mnist/train-00000-of-00001.parquet" "$work/checkpoint" 2
cargo run --locked -p clumsy-transformer --no-default-features --features parquet,image-io \
  --example parquet_train -- wikitext "$work/data/wikitext-2-raw-v1/train-00000-of-00001.parquet" "$work/checkpoint" 2
```

`CausalLmPreparer::samples` prepares text windows or a single image followed by
a prompt and completion. In the training loop `sample.loss(&model, limits)`
encodes pixels with the **current** vision weights, expands the image prefix,
and masks it and the question out of the loss. Use `model.image_input()` and
its `placeholder_tokens()` to construct the image part of an unexpanded
prompt: Qwen expects wrappers around its placeholder; Gemma's planner inserts
them. MNIST row 0 is digit `5`; the example uses a 24×24 RGB view of the
28×28 digit so both tiny processors have complete patch and merge grids. Neither
mode writes per-row PNGs or manifests. The small vocabulary and random model
demonstrate the pipeline, not useful task accuracy. This seeded training example
uses stock AdamW (`1e-3` learning rate, `0.01` weight decay). The reported losses
are for successive samples, not repeated evaluations of one sample. For
fine-tuning pretrained quantized weights, see the separate
[weight QAT example](../models/quantized-models.md#train-base-weights-for-a-packed-deployment-format).

**Optional numerical reference**, separate from training: the extraction example
writes the first PNG and its JSONL manifest for the HF CUDA oracle. The test
reads the oracle's saved 24×24 RGB bytes so both models see identical pixels;
it does not compare Pillow resizing with the Rust example's resize. The CPU
comparison gates on answer-token perplexity. On CUDA, use the matching kernel
images, set `CLUMSY_DEVICE=cuda`, and add `--features cuda` to the Qwen test.

```sh
cargo run --locked -p clumsy-data-loader --features parquet --example mnist_image_row -- \
  "$work/data/mnist/train-00000-of-00001.parquet" "$work/row0"
.venv-test-references/bin/python clumsy-transformer/tests/fixture_generators/gemma_image_answer.py \
  --family qwen3_5 "$work/row0/train.jsonl" "$work/qwen-reference"
CLUMSY_QWEN_IMAGE_FIXTURE="$work/qwen-reference" CLUMSY_DEVICE=cpu \
  cargo test --locked -p clumsy-transformer --no-default-features \
  --test qwen_image_training qwen35_image_answer -- --ignored --exact --nocapture
```

For the Gemma CPU reference use the same extracted digit. Its CUDA logits and
gradients [do not meet the stock HF tolerance](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#manual-only-failing-qualifications).

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture_generators/gemma_image_answer.py \
  --family gemma4 "$work/row0/train.jsonl" "$work/gemma-reference"
CLUMSY_GEMMA_IMAGE_FIXTURE="$work/gemma-reference" CLUMSY_DEVICE=cpu \
  cargo test --locked -p clumsy-transformer --no-default-features \
  --test gemma_image_training cpu_image_answer_reference -- --ignored --exact --nocapture
```
