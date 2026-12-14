# Models, weights and session state

Model construction binds names to values. Placement decides where work runs,
loading makes its weights ready, and decoder state tracks the history needed
for the next token. Each has a different lifetime and ownership boundary.

## Named state, execution groups and packed storage

`clumsy-nn` connects model structure to concrete Tensor handles. `VarBuilder`
resolves names, shapes, dtypes and initializers during construction. A layer then
holds its bound parameters instead of repeatedly looking up checkpoint strings
during arithmetic. Canonical state and aliases also allow tied parameters to
participate once in optimizer updates.

Placement adds a different decision: where a module or group executes, which
weights it needs and when those weights must be ready. A declared execution
group gives the loader an admission boundary before payloads are materialized.
Input preparation at that boundary uses the explicitly resolved owner.

Physical packing answers another question: which immutable weights share an
allocation and upload. It can reduce allocation and transfer overhead without
changing the stored dtype or quantized encoding.

| Concept | Purpose |
| --- | --- |
| Parameter name / canonical identity | Checkpoint lookup, aliases and state selection. |
| Execution group | Declare the weights needed together and coordinate placement or loading. |
| Packed resident block | Share a physical allocation and transfer region. |
| Weight or KV encoding | Choose the representation of numerical values. |

These distinctions matter for memory budgets. Holding one Tensor view into a
packed block can retain the whole allocation. A GPU residency budget accounts
for allocated block capacity, while populated bytes determine the payload to
read and upload. Host staging has its own capacity. Packing weights does not
implicitly quantize them or change how attention history is represented.

Resident Transformer inference defaults to compact 256 MiB blocks. Eligible
CUDA/HIP portable-file loads use two reusable 16 MiB staging slots per owner,
including builds without default features. `unpacked-weights` changes the packing
default. Per-owner GPU completion options select cooperative polling or native
waits while retaining the same loading and prefetch path. A caller can override
packing for a load, and explicit placement profiles keep their policy.
Training keeps mutable individual weights. See [loading defaults](../models/transformers.md).

See [named state](../models/named-state.md), [placement](../models/placement.md)
and [streaming budgets](../models/streaming.md). The source boundaries are
[VarBuilder](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/var_builder.rs)
and [resident blocks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/placement/blocks.rs).
The [async design](async-execution.md#owned-buffers-make-bounded-loading-possible)
explains how bounded reads and uploads are scheduled.
Immutable streamed weights and resident trainable state currently have different
contracts; [resident training](../training/resident-models.md) covers the latter.

## Safetensors is the primary checkpoint container

The persistence design keeps the ordinary safetensors container and records
Clumsy-specific logical types, encodings and model/state information in metadata.
This gives future integrations with PyTorch or other consumers an established
file parser to build on. Extending an encoding should not require inventing
another container format.

The distinction is between parsing bytes and interpreting values. An ordinary
safetensors reader can inspect the physical arrays; custom block encodings or
multiword numbers still need their metadata interpreted or their values
converted to a type the consumer understands. A Clumsy model recipe likewise
needs compatible model code.

For example, encoded weights use U8 payload arrays, float expansions use F32/F64
component arrays with a trailing limb dimension, and BigDecimal uses U32
component arrays including the scale word. Logical shape, dtype and encoding
remain in the state metadata. See the
[checkpoint representation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/checkpoint.rs)
and [datatype design](datatypes.md).

`Model::save` includes a recipe and state, while `VarStore::save` writes state.
The bounded immutable exporter also writes ordinary safetensors shards and an
index, preserving representation metadata without loading every weight onto a
device. See [saving and export](../models/saving.md) for the ownership and
publication contracts.

## Architecture selection, decoder state and service sessions

The Transformer architecture registry selects a model factory from configuration
metadata. Architecture-specific parsing and arithmetic remain in the model.
The automatic model facade erases the concrete type at that boundary, so loading
a supported architecture does not require a central model enum throughout the
execution stack.

A checkpoint still supplies data for supported model code. An entry in
`config.json` does not provide an implementation, and registration does not
imply that every cache mode, backend or service integration is available.

Decoder state has its own owner. `TokenDecoder` manages positions, lanes, page
leases and the transition from provisional appends to committed history.
A failed operation can leave the committed session state unchanged even if
uncommitted physical storage was touched. Prefix sharing depends on the model's
state semantics: full attention history, a sliding window and recurrent state
need different treatment.

FP8 page growth illustrates why publication is separate from arithmetic. Growing
a decode scale requantizes existing values in a partial page. The decoder copies
that tail to a private provisional page in every pool sharing the page table,
then publishes tables and lengths only after the complete step succeeds. Cache
admission includes one extra physical page per lane for this transaction.
Completed shared prefixes retain their old bytes and scales. Direct users of
`Fp8PagedKv` must provide equivalent page ownership and publication themselves.

The inference service adds conversations, queuing, cancellation and transports.
A named conversation does not have to own one execution lane forever.
Releasing its page leases can make space reusable without freeing the underlying
GPU allocation. This is why logical history use and allocated VRAM are separate
measurements on a dashboard.

Read the [architecture registry](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/model/registry.rs),
[decoder implementation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/decoder.rs),
[decoder guide](../models/decoding.md) and
[service sessions](../inference/sessions.md).
The [inference limitations](../inference/limitations.md) page states the current
served models and integration gaps.

## Prove the single-machine design first

Distributed compute is deferred until single-machine execution, memory use and
performance are sufficiently established. Local execution owners and explicit
transfers provide useful boundaries to build on, but they do not imply a
distributed scheduler, remote memory or collective communication. Those need
their own design and verification when the project takes that step.

[All design chapters](index.md).
