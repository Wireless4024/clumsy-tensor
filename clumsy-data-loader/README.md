# Clumsy's Data Loader

`clumsy-data-loader` provides ordered asynchronous datasets and portable training
records. Text and JSONL work without format features; JSON parsing and writing
use `simd-json`. With `parquet`, `Dataset::load` reads a text column and
`parquet::read_mapped` projects named leaves, including nested binary image
data, into caller-defined records. The crate uses
`clumsy-runtime` and has no tensor, GPU, tokenizer, Arrow or Polars dependency.
[`clumsy-simd`](../clumsy-simd/README.md) supplies UTF-8 validation and newline
searches with shared scalar fallbacks. `DatasetSource` text errors retain standard
UTF-8 error types together with the source path, physical line number, and byte
offset. Mapped-line errors include the physical line number and byte offset.

Building this crate needs nightly Rust; the [installation guide](../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

## Load and compose

Run the pipeline inside `clumsy_runtime::block_on`, the Clumsy main macro, or
`clumsy_runtime::nested` when embedding it in another executor:

```rust,no_run
use anyhow::{Result, bail};
use clumsy_data_loader::{Dataset, TrainingRecord};

fn main() -> Result<()> {
    clumsy_runtime::block_on(async {
        let mut batches = Dataset::load("train.jsonl").await?
            .map(|record| match record {
                TrainingRecord::Text { text, .. } => Ok(text),
                _ => bail!("this pipeline expects text records"),
            })
            .batch(32)?
            .prefetch(2)?;

        while let Some(batch) = batches.next().await {
            let documents = batch?;
            println!("{} documents", documents.len());
        }
        Ok(())
    })
}
```

`Dataset<T>` implements `Stream<Item = anyhow::Result<T>>` and also has an
inherent `next().await`. `map`, `filter`, `take`, `flat_map`, `then`, `batch` and
`prefetch` compose without channel plumbing. `map` and the fallible predicates
run locally; `then` awaits a local transform. Use `map_rayon(parallelism, map)`
for bounded CPU preparation, or `map_rayon_init(parallelism, init, map)` to reuse
mutable parser scratch. Both preserve input order. `map_blocking` and
`from_blocking_iter(factory, batch_size)` use the runtime's file-worker pool for
synchronous readers. `from_iter` and `from_stream` accept existing fallible sources.

Place `prefetch` after the work to overlap with consumption. For document
tokenization followed by many sequence windows, prefetching one prepared
document before `flat_map` and a few windows afterward keeps both stages active.
The [dataset and training guide](../docs/src/training/datasets.md) covers this
pattern and the ecosystem interfaces. The runnable
[WikiText training example](../clumsy-transformer/examples/wikitext_train.rs)
uses the transformer layer for tokenization, sequence boundaries and loss labels.

## Local sources and epochs

| Extension | Records and defaults |
| --- | --- |
| `.txt`, `.text` | One UTF-8 `TrainingRecord::Text` per physical line, including blank lines. LF/CRLF terminators are removed. |
| `.jsonl`, `.ndjson` | One supported training record per nonblank line, decoded with `simd-json`. |
| `.parquet` | One `TrainingRecord::Text` per row from the `text` column; requires the `parquet` Cargo feature. |

`Dataset::load(path)` infers the format from the extension. Retain a
`DatasetSource` to open a fresh stream for each epoch or configure the source:

```rust,no_run
use clumsy_data_loader::DatasetSource;

# async fn example() -> anyhow::Result<()> {
let source = DatasetSource::new("train.parquet")
    .text_column("content")
    .decode_batch_size(64);
for _epoch in 0..2 {
    let mut records = source.open().await?;
    while let Some(record) = records.next().await {
        println!("{:?}", record?);
    }
}
# Ok(()) }
```

Use `format(SourceFormat::Text)`, `format(SourceFormat::Jsonl)` or
`format(SourceFormat::Parquet)` to override inference.
`line_options(LineOptions { .. })` configures text/JSONL framing;
`jsonl_options(JsonlOptions { .. })` also controls blank-line skipping and
`parse_parallelism` (default 2), the number of queued, running or completed
unconsumed parse jobs. Each active parser reuses its scratch buffers.
`decode_batch_size` bounds Parquet rows decoded per worker job, defaulting to 64.
Reopening reads the file again; a source description is not a data snapshot.

The `parquet` feature enables uncompressed, Snappy and Zstd data with Apache
Parquet's native reader and dependency defaults/Arrow disabled. The chosen
column must be top-level, non-repeated UTF-8. Only that column is decoded; its
whitespace and empty strings are preserved. Nulls, unsupported columns, corrupt
data and unsupported codecs report errors. The asynchronous source opens and
decodes on its first worker pull, so an open/schema error can arrive from `next`.
Parquet exported by Polars or Arrow can use this interface when its selected
column and codec meet these requirements.

## Training records and JSONL interchange

`TrainingRecord` accepts one of these JSON families:

```jsonl
{"text":"A document to train on."}
{"messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi"}]}
{"prompt":"Question: ","completion":"Answer"}
```

Conversation records support system, developer, user, assistant and tool roles;
function tool calls and definitions; assistant weights of 0 or 1; and retained
content parts and extension fields. Structural validation reports field paths.
Deserialization and serialization both validate the typed records, including
public-field edits and reserved extension keys.
Wire validation is independent of a model's template and training objective.

`ChatExample::to_hf_template()` explicitly converts a conversation into template
arguments. It parses function argument strings into JSON objects, joins supported
text content parts, and rejects unsupported content conversions. It preserves
the original record and its exact tool argument strings. Applying a model's chat
template and choosing loss masks belong to the transformer layer.

Generic Serde schemas work through `Dataset::<T>::jsonl` or `jsonl::read`:

```rust,no_run
use clumsy_data_loader::Dataset;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
struct Document {
    text: String,
}

# async fn example() -> anyhow::Result<()> {
let rows = Dataset::<Document>::jsonl("input.jsonl").await?;
let written = rows.write_jsonl("new-output.jsonl").await?;
println!("wrote {written} records");
# Ok(()) }
```

JSONL export uses `create_new`: an existing destination is never overwritten.
Serialization runs one record at a time on Rayon and output uses owned asynchronous writes.
Failure or cancellation can leave a partial file, including a partial record;
export is not atomic publication, and flushing does not promise durable storage.

## Borrowed records and selected fields

Use `jsonl::read_raw` when preparation only needs a few fields. Its callback runs
inside the bounded Rayon parse job and can borrow strings from that line's
mutable input. The callback returns an owned result before the line is released:

```rust,no_run
use clumsy_data_loader::jsonl;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fields<'a> {
    prompt: &'a str,
    completion: &'a str,
}

# async fn example() -> anyhow::Result<()> {
let mut pairs = jsonl::read_raw("train.jsonl", |raw| {
    let record: Fields<'_> = raw.deserialize()?;
    Ok((record.prompt.to_owned(), record.completion.to_owned()))
}).await?;

while let Some(pair) = pairs.next().await {
    let (prompt, completion) = pair?;
    // Prepare or tokenize these selected fields.
}
# Ok(()) }
```

`RawRecord::deserialize` accepts `Deserialize<'record>`, so the temporary schema
can contain borrowed fields. The callback's output needs `Send + 'static`; this
means it cannot retain a borrow of the temporary line, not that it lives forever.
Returning token IDs or derived numeric values can avoid copying text altogether.
The compiler rejects a callback that tries to return an input `&str`.

For dynamic fields, `raw.value()?` yields a `simd_json::BorrowedValue` that can be
inspected or changed locally. Return selected owned values, or call
`into_static()` to retain the complete tree with owned strings and keys. A typed
projection avoids materializing the full dynamic object. JSON is still scanned;
parser scratch/tape and dynamic containers can allocate. Escaped strings are
decoded in place, so this is borrowed-string parsing rather than an entirely
zero-copy or allocation-free pipeline.

The raw callback controls decoding: `deserialize()` and `value()` validate JSON,
while merely inspecting `as_bytes()` does not. Both decode methods consume the
wrapper to prevent accidental re-parsing of rewritten bytes. `line_number()` and
`byte_offset()` retain the original source position. Use
`read_raw_with_options(path, options, map)` to select limits/concurrency; returned
parse or transform errors preserve file/line/offset context and stop the stream.
`jsonl::read::<T>` uses this same path and always deserializes its owned record.

## Ownership, cancellation and memory

- Datasets and ordinary transforms are local and accept `!Send` owners.
  Worker transforms require owned `Send` input, output and closures. Tensor and
  device owners remain on the trainer's thread.
- Text/JSONL use owned native asynchronous file I/O, with the runtime's bounded
  worker fallback. JSONL parsing/serialization and text decoding use Rayon;
  Parquet decoding and explicit blocking transforms use finite jobs in the
  runtime's file-worker pool.
- Dropping a borrowed `next()` future preserves pending reads and transforms.
  Dropping a prefetched dataset aborts its local producer. Runtime shutdown drains
  accepted filesystem/blocking jobs. Rayon jobs are externally owned: queued work
  can skip abandoned tasks, but already-running work may outlive the dataset and
  Clumsy runtime. Running synchronous work cannot be preempted.
- Errors are terminal and returned once, including producer panics. `batch(n)`
  emits the final short batch at EOF; a source error discards an incomplete batch.
  Zero batch, prefetch or Rayon parallelism is rejected. Parallel transforms may
  already have started later records when an earlier record fails; errors are
  still returned in input order.
- Prefetch capacity includes queued items and the item being prepared. It excludes
  the item already given to the consumer and source-internal buffers. After
  `batch(n)`, capacity counts batches, not records or bytes.
- Line framing defaults to 64 KiB reads and an 8 MiB maximum record. The limit
  counts bytes before LF, including a CR in CRLF. `lines::Lines` retains physical
  line numbers and byte offsets, yields a final unterminated line, and preserves
  a bare final CR. Parquet metadata, pages and dictionaries, decoded item sizes,
  and application transforms have their own allocations; prefetch is not a fixed
  whole-pipeline byte limit.

## CPU threads and records in flight

| To limit | Set |
| --- | --- |
| Records queued, running or waiting for consumption | `map_rayon(n, ...)` and JSONL `parse_parallelism`, independently per stage |
| CPU threads | `RAYON_NUM_THREADS` or the Rayon pool builder |
| Synchronous Parquet reads and `map_blocking` jobs | Runtime `blocking_workers` and `blocking_capacity`, shared with file operations |

`map_rayon` uses the current Rayon pool at submission, or the global pool
outside Rayon. Keep the async consumer outside a small pool: blocking its
workers while waiting for jobs in that same pool can exhaust it. See the
[dataset guide](../docs/src/training/datasets.md#pipeline-ownership-and-cancellation)
for queue sizing and the [runtime guide](../docs/src/runtime/index.md#cpu-preparation-on-rayon)
for individual CPU jobs.

## Immutable mmap input

`mmap::MmapLines` and `mmap::MmapLineParser` provide explicit parallel parsing of
stable local files. `MmapLines::partition(n)` and parser `partitions(n)` produce
at most `n` regions covering only unread lines. Empty and unsplittable input
terminate normally; `reset()` stays within the current partition. Whitespace,
blank lines, CRLF and final unterminated lines follow the ordinary text reader.
Invalid UTF-8 or a parser error is returned once with its original line/offset.

`partition_auto()`, `collect_parallel_auto(&mut output)` and
`collect_parallel_auto_async()` choose their partition budget with simple byte
arithmetic:

```text
min(available_parallelism, max(1, unread_bytes / (64 * 1024)))
```

The division rounds down: 100 KiB permits one partition, 128 KiB permits two,
and 256 KiB permits four, subject to the CPU cap. A failed CPU query uses one.
Line-aligned regions can differ in size or produce fewer partitions, so this is
a count limit rather than a strict 64 KiB minimum for each region. Empty input
produces no partitions. Explicit counts remain available as an override, while
the Rayon pool controls how many threads actually execute the partition jobs.

```rust,no_run
use clumsy_data_loader::mmap::MmapLineParser;

# async fn example() -> anyhow::Result<()> {
// SAFETY: this application keeps the file immutable until every parser job ends.
let parser = unsafe {
    MmapLineParser::new("numbers.txt", |line| {
        if line.is_empty() { return Ok(None); }
        Ok(Some(line.parse::<u64>()?))
    })
}?;
let numbers = parser.collect_parallel_auto_async().await?;
# let _ = numbers;
# Ok(()) }
```

Opening the mapping is synchronous. The async collector runs partition scans and
parsing together on Rayon, including mapped-page faults. The synchronous
`collect_parallel_auto(&mut output)` and explicit `collect_parallel(n, &mut output)`
append in file order and leave the output unchanged on a returned error. All
collectors materialize the complete decoded output; use ordinary JSONL streaming
when records must remain bounded.

File-backed construction is unsafe because other writers or truncation can
invalidate a live mapping. Its immutability obligation includes clones and
already-running jobs whose awaiters were dropped. A read-only mmap cannot be
used as simd-json's mutable input: copy a line into reusable parser-owned bytes
before parsing. `jsonl::read` already handles mutable input and scratch reuse.

## Synchronous Parquet compatibility

The optional `clumsy_data_loader::parquet::TextReader` remains a synchronous,
fallible `Iterator<Item = anyhow::Result<String>>`:

```rust,no_run
use clumsy_data_loader::parquet::TextReader;

# fn main() -> anyhow::Result<()> {
for row in TextReader::open("train.parquet")?.take(100) {
    println!("{}", row?);
}
# Ok(()) }
```

`open` selects `text`; `open_column(path, name)` selects another string column.
This adapter validates the schema at open and stops after its first read error.
Call it from synchronous code or a blocking worker; its `next` performs file I/O.

For nested image bytes and an integer label instead of a string column, see the
[pinned Hub MNIST shard example](../docs/src/training/datasets.md#pull-a-labeled-image-from-the-hub).

## Checks

```sh
cargo test --locked -p clumsy-data-loader
cargo test --locked -p clumsy-data-loader --features parquet
cargo check --locked -p clumsy-data-loader --no-default-features
```

On a host with io_uring support, select the native qualification test explicitly:

```sh
cargo test --locked -p clumsy-data-loader --test jsonl \
  native_io_uring_roundtrip_preserves_owned_records_across_small_reads -- --ignored --exact
```

Tests generate local fixtures for framing, records, source reopening, worker
admission and prefetch cancellation, including Snappy/Zstd Parquet when enabled.
The ignored local-WikiText check uses `WIKITEXT_DIR` and `WIKITEXT_TEXT_DIR` to
compare the first 100 raw train/validation rows with supplied text inputs.
No external dataset is shipped.

Original code is licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE).
See [third-party notices](THIRD_PARTY_NOTICES.md) for linked dependencies.
