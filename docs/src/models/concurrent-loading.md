# Loading grouped weights concurrently

`WeightLoader` uses the archive's shared runtime file keys through `Placement`. Independent
weights in a group can read and upload concurrently through fixed reusable staging
slots. Requests for the same canonical weight and execution owner share one pending
load. The complete group becomes usable only after every required member succeeds.

Drive the loader with `clumsy_runtime::run` or an
explicit owned `Runtime`. The default Linux backend uses io_uring when available;
its regular-file fallback uses bounded workers and staging copies while keeping
local buffer owners on the runtime thread. See the
[runtime guide](../runtime/index.md) for executor integration and the
[file backend guide](../runtime/file-io.md). Both GPU completion modes use this
loader and its transfer/prefetch APIs. `CompletionMode::Blocking` uses native waits
and completed transfer tickets; it can reduce overlap without changing the file
backend or staging policy.

Transformer Auto and concrete inference constructors select this loader by
default for native portable file archives, even with `--no-default-features`.
They use two reusable 16 MiB staging slots per owner. Transformer examples/tests
use the owned runtime through the macro entry point; applications already inside
that runtime await the loaders directly. Packing is a separate default,
disabled with `unpacked-weights` or `ModelLoadOptions::weight_block_bytes: None`.

## Construct, configure the loader, then resolve

Construct modules with the ordinary placement builder and declare their groups as
described in [placement](placement.md). Create a `WeightLoader` after construction
and before reading payloads. Selecting it before `resolve` lets the profile check
the actual bounded staging slots instead of whole-weight scratch estimates.

The complete `concurrent_loading` example is in
[concurrent_loading.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/concurrent_loading.rs):

```sh
cargo run --locked -p clumsy-nn --example concurrent_loading
CLUMSY_DEVICE='cuda(0)' cargo run --locked -p clumsy-nn --features cuda --example concurrent_loading
CLUMSY_DEVICE='hip(0)' cargo run --locked -p clumsy-nn --features hip --example concurrent_loading
```

It creates a small checkpoint under `target/concurrent-loading-example`, constructs
an expert with twenty weights and a smaller expert, and executes them with a cache
that cannot hold both. Four host slots are reused across the reads. GPU examples
require matching ordinary kernel images, as described in the backend guides.

`WeightLoader::new(placement.clone(), LoadOptions { slot_bytes, slots_per_owner })`
configures the loader synchronously and reuses the archive's opened `File` and
per-file admission. It does not reopen paths, adopt descriptor duplicates or
maintain another file table. Open the archive
and execute the loader on the application-owned runtime. Clone the loader to share
its placement state; a second independent loader for that placement is rejected.

For retained sources, set a positive `host_cache_bytes` and `pin_host_cache: true`
in the profile, resolve, then call `loader.materialize_host().await?` before
`placement.materialize_resident().await?` or preparing groups. The complete compact
host footprint is preflighted against that limit. Native reads fill final pinned
backing directly; no persistent pageable model copy or transfer-staging pool is
allocated. Failure does not silently switch sources. CPU retains ordinary host
bytes, and an explicit legacy `pin_host_cache: false` choice remains supported.
With `host_cache_bytes: 0`, `materialize_host` is a no-op and loads use bounded disk
staging instead. These existing profile values are not reinterpreted as defaults.

## Execute a typed or erased module

Call `loader.forward_single(&module, &input).await` or
`loader.forward(&module, &inputs).await`. The module's input metadata is validated
before loading. `DynModule` uses the same preparation boundary. Existing child
Linears inherit and reuse their parent's complete group.

An ungrouped MoE container deliberately has no single group. Schedule its selected
expert modules individually rather than combining every expert's weights.
The optional [routed pipeline](routed-experts.md#read-ahead-one-selected-expert)
uses this loader to admit at most the current and next selected expert. It falls
back to serial acquisition when their normal weight admission cannot fit.
`ExpertRouting::execute` performs serial demand scheduling with the shared row
batching and ordered combination. Its callback awaits
`loader.forward_single` for the selected module; see [routed experts](routed-experts.md).
`loader.prepare(&group).await` returns a protected `PreparedGroup` for custom
composition; `loader.execute(&group, &inputs, callback).await` prepares one group
and awaits a borrowing async numerical callback. Logical weight consumers
can use `loader.acquire(&weight).await` and `WeightLease::finish().await`.

`placement.materialize_resident().await` loads only resident groups through the
configured loader. Deferred and streamed groups retain their existing policies.
Once a loading runtime is selected,
ordinary module execution can use ready groups but cannot perform a hidden file read
for an absent group. Prepare that group through its loader first.

## Optional upload stream

Call `loader.enable_copy_stream()?` after creating the loader and before any
weight read or staging allocation to select one dedicated upload stream per used
CUDA/HIP owner. CPU loading is unchanged. Selection is explicit runtime policy,
not checkpoint metadata, and cannot change halfway through loading.

The same fixed host slots and final TensorPool backing are used; a separate stream
does not allocate a second weight replica or double the staging budget. Each
unpublished, exclusive full buffer hands off from compute to upload before current
compute is submitted. Its return awaits a recorded source completion point locally,
without inserting a dependency on unrelated later uploads into the compute stream.
Ready
shared weights are never moved away from their users.

Use the [selected-expert pipeline](routed-experts.md#read-ahead-one-selected-expert)
to overlap the next upload with current compute when the device and workload
permit it. A same-stream transfer still serializes with kernels. Setup, native
allocation and eviction can still block; awaited activation transfers retain their
existing backend completion behavior. Cancellation also drains the upload stream before giving back its byte
reservation; uncertain cleanup retains the existing failure/accounting contract.

`loader.stats().copy_streams` reports actual dedicated streams after lazy setup,
one boolean per owner; it remains false for CPU and owners not yet used. The
ordinary owner-stream route remains default. Measure before selecting this mode.
Physical overlap alone is not a throughput qualification: extra event handoffs and
completion work can outweigh the hidden copy time. Keep the owner-stream route
when the same-budget comparison is slower or inconclusive.

## Budgets and readiness

Whole-group admission uses the same byte budgets, protected weights and eviction
rules as [direct streaming](streaming.md). Already-pending replicas count once;
ready members are protected while another member is loading. Final allocations
are obtained from the existing TensorPool, not a second cache.

`slot_bytes * slots_per_owner` bounds staging for each owner that loads nonempty
weights. The profile's `staging_bytes`, when set, caps the combined used owners.
Slots are allocated lazily and retained for the placement lifetime. They are
separate from weight budgets, activations, kernel workspace, metadata and vendor
overhead. Empty weights allocate no staging and issue no payload reads.
Native import admission allows two slots per active read/upload pipeline, so
at most `max(1, slots_per_owner / 2)` imports run concurrently; CPU imports use
one slot each. Other imports wait at the existing loading gates rather than
competing for staging reserved by a pipeline. A one-slot native pipeline remains
supported, with serial reads and uploads.

Large weights are read in chunks, each containing whole scalar values or encoded
blocks. A slot must hold at least one block of the stored format (for example,
34 bytes for GGML Q8_0). Stored encoding and the
independently selected reconstruction dtype are preserved. Placement never chooses
a different quantization or decoding policy.

Packed ranges use disjoint owned regions within that same backing. Exact reads
carry independent completion keys and share the source file's limit across loads:
eight independent seek/read lanes or 32 same-handle positional operations by default.
That limit does not allocate buffers or override host-staging or GPU budgets.

There is no all-reads-before-any-upload barrier. A completed read may start its
upload while the next read fills another slot, including within one large packed
backing. A one-slot configuration drains that upload before reusing its slot.
No new member is
published to consumers until the complete group succeeds. A member shared with a
different, already-complete group remains valid for that group.

## Cancellation and failures

Dropping one waiter does not cancel loads still shared by another waiter. Dropping
the last waiter abandons publication and releases final-weight reservations only
after safe cleanup. Native I/O retains any destination it still accesses; an
immediate retry can return a capacity error until that I/O finishes. The
regular-file fallback retains local buffers and admission until worker completion;
worker threads access only their `Send` staging storage.
Forgetting a waiter can retain reservations indefinitely, never reuse them early.

Short reads, invalid representations, changed source generations and runtime
panics fail the placement without publishing a partial group. Cleanup with
uncertain GPU completion retains ownership and its reservation. Do not retry a
failed placement as though its buffers were valid. Reopen a known-valid source.

`loader.stats()` reports pending replicas, shared requests, abandoned loads, and
staging occupancy. `placement.stats()` includes live and pending allocation bytes,
cache reuse and observed source-read outcomes. A detached cancelled worker can
finish after its waiter disappears; those unobserved completions are not claimed
as complete physical disk-traffic accounting.

## Execution boundaries

Asynchronous payload reads yield to the owned runtime. Upload waits follow their
owner's completion mode: cooperative polling by default, or native waits with
`CompletionMode::Blocking`. Explicit StdFile reads remain synchronous. Directory
probing, source/header inspection, buffer registration, existing native allocation,
and cache eviction can still block. Ordinary input transfers and CPU computation use the unified
async API without promising nonblocking execution. The final GPU use wait records
a stream point. Dedicated uploads are optional, not automatic
multi-stream compute scheduling.

This loader supports immutable file-backed CPU/CUDA/HIP weights with compact
host retention or bounded disk staging. Borrowed-only sources are rejected
rather than silently reinterpreted. Tracked activations may use protected resident or
deferred frozen groups; their saved values remain protected after forward. Streamed
groups still reject tracked execution before load admission. Mutable canonical
state uses the separate [resident training](../training/resident-models.md)
initialization, not this immutable loader. Captured placement remains unsupported.

References: [FuturesUnordered](https://docs.rs/futures-util/latest/futures_util/stream/struct.FuturesUnordered.html),
[shared futures](https://docs.rs/futures-util/latest/futures_util/future/struct.Shared.html),
and [owned-resource lifetime](https://doc.rust-lang.org/std/mem/fn.forget.html).
