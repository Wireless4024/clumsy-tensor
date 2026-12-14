# Loading models and checkpoints

For architecture routing, local/Hub model loading and chat generation, start with
[transformer loading](transformers.md) or the [inference service](../inference/serving.md).
This chapter describes the underlying archive and state APIs they reuse.

A safetensors file contains values; it does not by itself provide a model
implementation. Supply a supported constructor or registered recipe and explicit
execution owner. No loader executes checkpoint metadata as code or replaces
missing weights with random values.

## Plain weights

`SourceArchive::open(path).await` accepts a single safetensors file, a shard index, or a
directory containing `model.safetensors.index.json` or `model.safetensors`.
`open_files(paths).await` accepts an explicit shard collection. Each shard retains its normal
safetensors header; there is no special metadata-only first shard.

`SourceArchive::shard_filenames(index_bytes)` lists the unique, sorted relative
filenames in an index without file I/O. It shares the archive loader's JSON,
duplicate-key, metadata-size and path validation. This is useful for choosing a
download set; the ordinary loader still verifies physical files, tensor assignments
and the declared total size.

The application can pass the archive to `VarBuilder::from_archive` for a custom
constructor, or `Model::from_weights(spec, source, device, registry)` for a
registered model. These paths do not require a Clumsy recipe in the weight header.

The complete plain Linear consumer accepts a file/directory, a Linear JSON configuration,
and optional construction prefix:

```sh
cargo run --locked -p clumsy-nn --example plain_linear -- /path/to/weights linear-config.json layer
```

See [plain_linear.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/plain_linear.rs) for argument parsing and the constructor.

## Typed metadata

`SourceArchive::metadata()` exposes the original weight conventions, flat header
keys and named documents. GGUF numbers and arrays keep their declared widths.
`attach_metadata` accepts ordinary JSON and infers the smallest lossless width
within each numeric kind. Homogeneous arrays share one tag, so `[1, 2, 300]`
uses `U16` for all three elements. Use `attach_typed_metadata` on the archive or
a `VarStore` when the width is part of the contract.

```rust,ignore
use clumsy_nn::MetadataValue;

let ratio = MetadataValue::from(serde_json::json!(0.1));
assert_eq!(ratio, MetadataValue::F64(0.1));
let rounded = ratio.from_value::<f32>()?;
assert_eq!(rounded, 0.1_f32);
assert!(MetadataValue::U16(256).from_value::<u8>().is_err());
```

`from_value` lets the destination's Serde visitor decide which conversions to
accept. It never changes the stored value. `deserialize_metadata` checks the
declared types of GGUF fields and explicitly typed documents; inferred JSON
fields allow Serde conversions. The [metadata types](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/model/archive/metadata/value.rs)
serialize with explicit tags. A plain JSON object is imported as data, not
guessed to be one of those tags.

## Aligned archive blocks

Use `SourceArchive::write_block` to put the inventory and stored tensor bytes in
one relocatable file region. Reserve a new, empty file of sufficient size first.
Inside the [Clumsy runtime](../runtime/index.md):

```rust,ignore
use clumsy_nn::{BlockRegion, SourceArchive};

let page = BlockRegion::page_size()?;
let region = BlockRegion::new("weights.block", 0, (64_u64 << 20).next_multiple_of(page));
std::fs::File::create_new(region.path)?.set_len(region.length)?;
let mut source = SourceArchive::open("small.safetensors").await?;
let written = source.write_block(region).await?;
drop(source);

let reopened = SourceArchive::open_block(region).await?;
assert_eq!(reopened.block_metadata(), Some(&written));
assert_eq!(reopened.stats().payload_bytes, 0);
```

Pass the reopened archive to the same consumers as the original. With `ggml`,
start from `GgufArchive::open` or `open_split` and call `into_inference_weight_source`
before writing. This preserves packed weights, logical state and typed metadata;
it does not recreate a GGUF file.

For several regions, `write_blocks(&regions)` distributes whole tensors and puts
the shared index in the first region. `open_blocks(&regions)` needs the complete
set in any order. No original files or sidecar are read. Use disjoint, exclusively
reserved regions with zero headers in regular files separate from the inputs.
The writer probes the Unix host's page size at runtime. Align offsets and lengths
to that size; readers use the recorded `page_size`, not a local guess.
The returned `block_lengths` are the actual extents to copy. Keep
the files immutable while reading. The writer zero-pads tensors; `range(name)`
reports the absolute file offset and **only** the stored tensor bytes.
Opening checks the header and index, not the payload contents. Alignment does
not select direct I/O or a GPU transfer route.

## Recipe-bearing and state-only checkpoints

`Model::load(path, device, mode, registry)` loads an explicitly selected Clumsy
model recipe and its state. `VarStore::load` restores state without an architecture.
Use `LoadMode::Inference` or `Training` for the intended purpose; placement and
residency are independent choices. A registered module must exist in the caller's
registry, and its numerical operations must be supported on the selected owner.

`from_safetensors` accepts existing bytes. `from_archive` accepts an already
validated source. The optional model recipe is portable: no device UUID, backend
assignment, offload budget, or external placement profile is required in the header.

## Validation and inspection

Inventory reads parse headers and the index without allocating Tensor payloads.
Duplicate names, missing shards, index mismatches, invalid extents, wrong physical
representations, and escaping index paths fail before a value is published.
Opaque shard metadata remains shard-local. An invalid existing index does not
silently fall back to a different file.

`Model::inspect(path).await` reads a plain source without a model recipe;
`SourceArchive::inspect()` stays synchronous because its headers are already in memory.
Exporting a planning report with `write_json(path).await` is an explicit write; loading never
selects a neighboring profile automatically.

Ordinary safe loading reuses a source buffer rather than loading the complete file
into one heap vector. See [saving and restoring](saving.md) for
recipe/state formats and bounded exports.

## Archive I/O runtime

Portable archive opening, payload reads, and retained-descriptor metadata checks
use `clumsy_runtime::fs::File`. At an application or test boundary,
`clumsy_runtime::run`, `block_on`, and the Clumsy main/test macros create the owned
local runtime. Linux uses io_uring when available; the regular-file fallback
uses bounded blocking workers with `Send` staging storage. The supplied buffers
and their owners stay local, with fallback copies performed on the owning thread.
Opening and metadata checks also use `Send`-only worker jobs.

The archive APIs do not create a runtime: their default file operations require
an active owned runtime in both GPU completion modes. `CompletionMode::Blocking`
selects native GPU waits while retaining the same file-loading path. Explicit
`StdFile` remains a synchronous runtime adapter. A failed submitted operation is
not retried on another backend. See the [runtime guide](../runtime/index.md) for application
entry points and executor integration, and [file I/O](../runtime/file-io.md) for
explicit backend construction.

Inventory, placement and tensor loading clone the same opened file key and share
its per-file admission. Path replacement does not change that opened generation.
There is no loader-local descriptor adoption or duplicate file table.
`SourceArchive::fork()` creates another reader for that same generation and
range identity. It shares opened file handles and admission, while giving the
reader fresh scratch, I/O preparation and counters. Owned in-memory bytes are
copied; file sources avoid retaining a full checkpoint payload for reload.

`read_range(...).await` still accepts borrowed destination bytes. Runtime-backed
reads stage into owned storage and copy only the completed prefix back; errors
may leave that prefix written but must never publish an incomplete tensor.
Resident loading, placement and export lend their existing owned staging buffers
directly. Dropping a pending read releases its borrows without leaving OS I/O
accessing caller memory. The runtime may finish abandoned work; its buffer is
retained until that access ends. Requested-byte statistics include polled,
cancelled reads, while completed-byte/error reports describe returned operations.

GPU transfer waiting follows the owner's completion policy. Directory probing
and index-path canonicalization still use std and can block the owner thread.

Source: `clumsy-nn/src/model/archive.rs`, `model.rs`, `weights.rs`.
Format references: [safetensors](https://github.com/huggingface/safetensors) and
[Hugging Face sharded serialization](https://huggingface.co/docs/huggingface_hub/en/package_reference/serialization).
