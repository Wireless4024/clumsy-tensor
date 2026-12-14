---
name: prepare-training-data
description: >-
  Load async text, OpenAI-style chat JSONL or Parquet datasets, prepare causal-LM
  labels and run a small pipelined training example. Use for dataset ingestion,
  assistant-only SFT masks, tokenizer/template boundaries, Unsloth-like data
  workflows, Polars/Hugging Face file exchange or data-loader cancellation.
---

# Prepare Clumsy training data

Use the user-selected implementation checkout and its `AGENTS.md`. Start with the
[dataset guide](../../../docs/src/training/datasets.md) and the owning API; do not
assume a dataset schema identifies a tokenizer or training objective.

## Choose the path

| Request | Owner |
| --- | --- |
| Local text/JSONL or optional Parquet; reopen for epochs | [DatasetSource](../../../clumsy-data-loader/src/source.rs) |
| Project nested Parquet fields to owned rows; train on labeled images or text | [read_mapped](../../../clumsy-data-loader/src/parquet.rs) and the [direct Hub shard example](../../../docs/src/training/datasets.md#pull-a-labeled-image-from-the-hub) |
| Custom or borrowed Serde schema, raw-record projection, JSON diagnostics or export | [JSONL](../../../clumsy-data-loader/src/jsonl.rs) |
| Chat messages, weights, tool arguments or extension preservation | [TrainingRecord](../../../clumsy-data-loader/src/record.rs) |
| Stream transforms, worker jobs, bounded prefetch or cancellation | [Dataset](../../../clumsy-data-loader/src/dataset.rs) and [worker bridge](../../../clumsy-runtime/src/worker.rs) |
| CPU jobs independent of file workers or immutable mmap collection | [Rayon bridge](../../../clumsy-runtime/src/rayon_task.rs) and [mmap parser](../../../clumsy-data-loader/src/mmap.rs) |
| Token IDs, windows, masks or truncation | [CausalLmPreparer](../../../clumsy-transformer/src/training.rs) |
| Complete small-model training | [wikitext_train.rs](../../../clumsy-transformer/examples/wikitext_train.rs) |

Ask only for information not established by the task: source/split, record
schema, model tokenizer/template, context limit, objective and intended device.
Inspect a bounded sample without dumping a private corpus. Preserve whitespace,
record order, unknown fields and train/validation separation unless the requested
transformation explicitly changes them.

## Build a correct pipeline

1. Use `Dataset::load(path).await?` for supported local training records. For a
   custom schema, use `Dataset::<T>::jsonl` and a fallible map. Keep a
   `DatasetSource` to reopen per epoch. Hub names are not local paths and are not
   fetched automatically. JSON uses simd-json; Parquet needs its explicit feature.
   For selected borrowed fields, use `jsonl::read_raw` and `RawRecord::deserialize`
   or `value` inside its callback, then return owned `Send + 'static` output.
   Keep borrowed data within that callback; raw framing alone does not validate
   JSON. Avoid promising allocation-free parsing or selective input I/O.
2. Select plain next-token, string completion-only or assistant-only chat loss.
   Construct `CausalLmPreparer` with the actual model vocabulary/context. For chat,
   use `from_chat` with the checkpoint template, thinking policy and explicit date.
   Let the template supply chat end-of-turn tokens; do not add another generation
   prompt or guess a tokenizer from the corpus.
3. Use `preparer.dataset(records, capacity)` for bounded Rayon preparation and
   local consumption. Only owned `Send` host data/closures cross workers. Keep
   Tensor, VarStore, device owners and optimizer updates on their owning thread.
   The preparer remains reusable: each pipeline clones its host configuration
   once. Run inside the owned runtime or `nested` wrapper. The wrapper is `!Send`;
   use Tokio's outer root/local future or `LocalSet`/`spawn_local`, not
   `tokio::spawn`. Follow the [embedding guide](../../../docs/src/runtime/index.md#keep-the-session-local).
4. Retain aligned, unshifted labels: the model loss shifts once. `U24::MAX` masks
   targets while keeping attention context. Weight-zero replies stay context.
   Validate after explicit truncation; never train an all-masked effective target
   set. Do not replace offset-based masks with response substring searches or
   separately tokenized prompt lengths.
5. Treat unsupported modalities, history-rewriting templates, zero-width offsets
   and boundary-crossing tokens as capability errors. Preserve raw records rather
   than silently dropping content. OpenAI tool argument strings become objects
   only through explicit HF-template conversion. Hosted-service dataset-size
   rules do not belong in the local parser.

`prefetch(n)` bounds items including preparation in progress, not arbitrary record
bytes or Parquet decoder pages. JSONL defaults to two ordered Rayon parse jobs;
preparation defaults to two document jobs, one prefetched document and the
requested number of windows. Use `dataset_parallel` for a different document
limit. Keep Rayon thread count, records in flight and file-worker settings
distinct. Cancelling a borrowed `next()` retains work; dropping the dataset
aborts its producer. Runtime-owned jobs drain on shutdown; running Rayon jobs
may outlive it. Mmap full collection requires immutable files and retains all
decoded output. Its automatic mode caps partitions at the smaller of available
CPU parallelism and `max(1, unread_bytes / 65536)`; explicit counts override this
sizing rule, and line alignment may produce fewer or unequal regions. Follow
the guide's lifetime and memory contracts. No persistent checkpoint/resume or
automatic shuffle is provided. `batch` groups host items; it is not a model
padding/packing collator.

## Verify the affected behavior

Use [build-and-verify](../build-and-verify/SKILL.md) and the narrow relevant checks:

```sh
cargo test --locked -p clumsy-data-loader --no-default-features
cargo test --locked -p clumsy-data-loader --features parquet
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer \
  --no-default-features --features fast-cpu-compile --test training_data
```

For an actual pipeline, run `wikitext_train` with separate supplied files and
the guide's feature set. `--prepare-only` verifies data preparation, not gradients.
Check finite loss/gradients, actual parameter change and optimizer counts. Use
the reported interval intersections for overlap; do not infer speedup from
thread separation. Preserve documented numerical tolerances and do not change
initializers to hide a dtype or model-construction defect.

When changing ingestion/cancellation, exercise chunk/UTF-8 boundaries, malformed
terminal records, borrowed-next cancellation and drop/shutdown ownership. The
native io_uring test is explicitly ignored unless selected on suitable hardware;
a polling fallback pass does not establish native I/O or GPU execution.

Finish with the actual load/prepare call, schema/mask limits, commands run and
observed results. Keep task notes under the checkout's ignored task lifecycle;
update maintained docs when public APIs or defaults change.
