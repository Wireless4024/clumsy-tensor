# Saving, restoring, and bounded export

Choose the save path according to who owns authoritative values. Ordinary model
and state saves serialize resident values. An immutable logical `Placement` can
export directly from source ranges, including weights absent from every device.

## Ordinary checkpoints

`Model::save` writes a recipe and state to safetensors. `VarStore::save` writes
state without an architecture. Their byte-buffer equivalents are `to_safetensors`.
The reserved keys are `clumsy.model.v1` and `clumsy.state.v1`; the model record's
`format_version` is 2. Arithmetic options belong to individual operation configs.
Version 1 recipes are rejected rather than reinterpreted.

State includes canonical names, roles, logical shapes/dtypes, aliases, supported
encodings, parameter policies, application metadata, and what a tensor holds of a
[value held in parts](../training/optimizers.md#values-held-in-parts). Values use little-endian
logical order. For [complex values](../tensors/datatypes.md#complex-numbers),
the manifest records the logical shape and dtype. C64 and C128 store F32 or
F64 pairs on an extra final axis, real first. `complex_decimal` stores two
sets of U32 words per element: each component's coefficient limbs followed
by its signed scale bits, with trailing shape `[2, limbs + 1]`. Without the
manifest these are ordinary primitive tensors.
Padded one-byte Tensor FP4 is not mislabeled as packed safetensors F4.
Runtime groups, selected owners, and placement budgets are not saved in headers.
Native model and state loaders reject older manifests containing `groups`,
even an empty list. Supply residency groups at construction instead.

Ordinary saves create a host snapshot. They are not the bounded exporter below.

For a plain file without a recipe or state manifest, use
`clumsy_nn::save_plain_safetensors(path, [("weight", tensor)]).await?`.
Names must be unique and cannot be `__metadata__`. Use a native checkpoint
for encoded weights or logical dtypes without a direct safetensors equivalent.

Native saves and exports carry [typed archive metadata](loading.md#typed-metadata)
in `clumsy.metadata.v1`, a string alongside the state or model manifest in the
file header or shard index. Opaque host strings are not parsed to guess a type.
When a transformer export supplies a native record, that record supplies
`model_config` instead of the input JSON sidecar.
GPU readback completes through the existing owner. Noncontiguous values serialize
logical elements rather than unrelated backing.

File saves use safetensors' same-directory temporary file and rename. A successful
save replaces the previous checkpoint without truncating it under existing file
readers; failure before replacement leaves the old destination intact and removes
the temporary file. The parent directory must exist. This is atomic replacement,
not a promise that the checkpoint survives a power loss: the saver flushes its
userspace buffer but does not synchronize the file and directory to durable storage.

## Restoring live objects

`restore` validates recipe, state, aliases, and immutable values, then writes into
existing mutable allocations. Model/optimizer handles and tracked identities stay
valid. Constants, encoded parameters, and read-only shared-region values cannot be changed
through this route. Metadata is replaced after success.
Parameter policies must match exactly. A checkpoint that omits a policy declared
by the live model can no longer restore into that model.

A later backend or borrow failure can leave partial mutable updates; restore does
not allocate a rollback copy of the model. Run it between training steps, not while
a pending backward needs old values.

## Bounded immutable export

Use `placement.export(destination, request).await?` with a `clumsy_nn::ExportRequest`.
For native shards, give it a directory and the declared logical state:

```rust,ignore
use clumsy_nn::{ExportOptions, ExportRequest};
let options = ExportOptions::default();
let saved = placement.export("./checkpoint", ExportRequest::Shards {
    options, metadata: &Default::default(),
}).await?;
```

Use `ExportRequest::Model { options, model: &spec }` instead to include a
compatible `ModelSpec`. A custom module may keep its config separately.

The exporter reads authoritative source ranges without acquiring absent groups or
downloading unchanged GPU replicas. It preserves canonical aliases and representation
metadata. A tensor exceeding the shard-size target receives an oversized ordinary
shard; it is not split into a nonstandard format.

`buffer_bytes` bounds the payload buffer, not inventory/header metadata. Complete
shards are written and synchronized before publishing a new index. Existing
published generations remain intact on failure before replacement. Unpublished
files belonging to the failed operation are removed; previous generations are not.

For one new file, pass a path and `ExportRequest::File { buffer_bytes, metadata,
encoding: EncodingPolicy::Copy, observer: None }`. It uses the same source and
schema checks and never overwrites an existing path. Pass `Some(&control)` with
an `ExportControl` to observe progress or request cancellation before publication.

For a GGUF weight source, declare the complete inventory and export unchanged
weights. Both native forms keep the original key bindings and packed bytes.
The result is a safetensors checkpoint, not an original GGUF base for a
trainable-only QAT export. Transforming or selecting only part of a GGUF
inventory is not supported by the ordinary copier.

`ExportRequest::Bf16 { buffer_bytes, metadata }` writes dense F32/BF16 state
to a single BF16 file. F32 values are rounded once with the shared
BF16 conversion; BF16 values are copied. Shapes and canonical alias sharing
are preserved. Encoded values, other dtypes and gradient declarations are
rejected before publication. Conversion compacts each chunk in place within
one reusable source buffer of at least four bytes. Header metadata is separate;
no resident weights or full-tensor conversion buffer are allocated. Source
files, source descriptors and resident replicas remain unchanged.

`ExportRequest::Merge { options, metadata }` exports native shards from
a LoRA load with each adapter folded into its base weight and no factors; see
[merging an adapter](../training/lora.md#merge-an-adapter-into-its-base-weights)
for its arithmetic and the targets it rejects.

In a `File` request, `EncodingPolicy::Selected { format, select }` encodes
selected BF16 matrices on CPU. `EncodingPolicy::Custom(&policy)` selects a
format or retention per logical `StateInfo`. Each selected format must have
a direct block encoder in this build, and each row must contain whole blocks.
For example, `QuantizedFormat::Q8_0` needs a multiple of 32 input values and
`QuantizedFormat::Q4_K` needs a multiple of 256 (both require `ggml`).
Selection must accept both the
canonical name and all its aliases. Saved gradient declarations are preserved;
selected packed parameters accept BF16 or F32 gradients, not F64.
Incompatible declarations, geometry or dtypes, already-encoded selections,
and an empty selection fail before publication. Output extents and
encoding metadata describe the encoded bytes; copied values remain unchanged.
Quantization holds per-tensor input/output and scratch beyond the copy buffer,
not a second full-weight snapshot. `ExportReport::quantized_tensors` counts
newly encoded canonical values. Transformer callers should use the
[model-aware bundle API](transformers.md#portable-single-file-chat-bundles).

The source generation must remain immutable. This API is not a mutable optimizer
snapshot or a writeback system. A placement whose weights `materialize_training`
made trainable rejects this source-only exporter; save the authoritative returned `VarStore`
instead, so updates are not replaced by old archive values. A QAT placement
saves its selected projections with
`ExportRequest::Qat { mode, metadata }` (`ggml`): `QatExport::Full`
also copies the frozen weights, while `QatExport::TrainableOnly` writes only the
updated projections and requires an original GGUF. See
[QAT training and export](quantized-models.md#training-and-export). A LoRA load keeps
its base immutable and is accepted: the exporters above write that base without
the adapters, and the merged export folds them in. See [streamed_experts.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/streamed_experts.rs) and
`clumsy-nn/tests/streamed_export.rs` for consumers and failure contracts.
