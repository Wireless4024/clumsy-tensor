# Decoder state, lanes and prefix reuse

For one request, start with the [cached session example](transformers.md#local-auto-api).
Allocate a lane for the prompt **and** continuation, prefill it once with
`session.forward(&prompt).await?`, then pass only new tokens. Call
`session.reset()` before reusing the lane for an unrelated request. Dropping
the borrow does not reset the lane.

`TokenDecoder` owns positions, page leases, recurrent state and reusable
prefixes. Each `TokenModel` declares its layout and arithmetic.
`AutoTransformerModel` exposes [multi-lane append](#append-and-commit) and
[continuous generation](#continuous-generation-and-service-sessions). A named
browser or stdin session records a conversation, not a permanent lane
reservation. For optional draft models, see [Gemma 4 assisted decoding](#gemma-4-assisted-decoding)
and [DSpark draft scoring](#dspark-draft-scoring).

## Allocate capacity at construction

`DecoderConfig` controls:

| Field | Account |
| --- | --- |
| `lane_count` | Maximum active lanes |
| `max_seq_len` | Maximum sequence positions per lane |
| `block_size` | Tokens per physical page |
| `max_cache_bytes` | Finite byte budget sizing the shared physical history pool and fixed decoder backing; `u64::MAX` selects automatic sizing |
| `cache_mode` | `Resident` (default) keeps KV in its execution allocation; `Host` and `Disk` permit parking with exact lower-tier backing |
| `max_host_bytes` | `CacheBudget::Bytes(n)` limits retained CPU allocations and pending copies. `CacheBudget::Automatic` uses max(64 MiB, twice the decoder allocation) for Host and zero for Disk. Resident always reports zero. |
| `host_backup_policy` | `Early` (default) backs up eligible idle contexts; `Pressure` creates required copies on demand |

For an explicit byte budget, `StateSpec::plan` subtracts fixed codec parameters
and double-buffered recurrent slabs, then divides the remaining bytes by the
encoded cost of one physical page across all history pools. Only whole pages
are allocated. Increasing the lane cap leaves history capacity unchanged unless
it increases fixed recurrent backing. Logical page tables are sized separately.
An explicit budget can also hold more reusable pages than all active contexts need.

Automatic sizing retains the lane/context target, rounded up to complete pages:

```text
lane_count * ceil(max_seq_len / block_size) * block_size
```

Automatic FP8 sizing adds one provisional tail page per lane when page size is
greater than one. Explicit budgets include those operational pages within their
byte limit. Recurrent-only models have zero history pages and still charge their
fixed execution slots. Retained/windowed histories currently keep the absolute
page mapping through the committed position; their window does not reduce this
physical allocation requirement.

Allocation is
checked and performed at construction; a declared limit is not lazy admission
of arbitrarily large state. These accounts exclude weights and temporary
forward workspace. [Weight budgets](streaming.md) are separate, and neither is
a total VRAM/RSS ceiling.

Completed retained generation contexts occupy these same lanes and are evictable
when new work needs capacity. They do not allocate another set of decoder lanes
or permanently reserve a lane for each logical conversation.

[KV formats](../tensors/turboquant.md) determine per-token payload and shared codec
parameters. Sharing reduces occupied pages and repeated prefix computation,
not the physical slab reserved at boot.

`StateSpec::plan` exposes exact persistent requirements before allocation and
retains the physical layout consumed by `StatePlan::allocate`. `LaneStorage::new`
uses the same plan. Auto loading combines it with resident weights before loading
payloads; direct decoder creation and cache replacement also check current
availability. See [persistent allocation preflight](resource-preflight.md).

## Append and commit

`LaneInput { lane, tokens }` supplies only new tokens. Repeating the entire
conversation in a cached lane appends it again.

The decoder validates all requested lanes, reserves writable pages, runs the
model, validates logits, then publishes positions and recurrent state together.
Failure or cancellation preserves committed lane state. Uncommitted bytes may
remain in unused private tails; this is not a physical-memory rollback promise.
All selected allocations precede asynchronous page copies. FP8 partial tails
use provisional copies in every pool sharing the page table; their old pages
remain live until publication. Completed prefix pages are immutable.

`append_capacity` reports the physical demand without mutation. Typed
`CapacityError::Waiting` permits a smaller batch or a retry after other work
releases pages. `Impossible` means an individual request cannot fit the pool.
These outcomes also apply to direct/session/Auto appends; allocation failure
cannot partially publish a batch.

Auto and direct family sessions (`AutoSession`, `decoder::ModelSession`) share
one contract: `forward` returns the final token's logits as the `[1, vocabulary]`
`Logits::Last` row, `reset` discards the request but keeps reusable prefixes,
and `replay_stats` reports native captures and replays. Direct sessions add
`clear`, which also forgets prefixes after a parameter update (Auto uses the
model's `clear`), and `forward_with(tokens, Logits)` or `forward_with_observed`
to select rows explicitly, such as `Logits::All` for scoring every appended
token.
The multi-lane API accepts ordered lane inputs. Cached execution suppresses
gradient recording; ordinary full forward remains a separate model operation.

### Prepared prompt ownership

Projected image prompts use `PreparedLaneInput` and `append_prepared`. The first
chunk binds an immutable `PreparedPrompt` to an empty lane; each later checked
chunk must come from that same prompt and start at the committed token count.
Ordinary appends during prefill must match its remaining logical tokens. After
prefill they append text using the retained family context. Newly supplied text
cannot contain an unbound image placeholder. Direct session and decoder appends
count as supplied text, as does the new suffix after a rewind. In a generator's
own feedback or its committed history, the same ID is an ordinary vocabulary token.
Adding an image requires resetting the lane and prefilling the new prompt.

Prepared context is published with successful numerical state and logits.
Failure or a dropped append future cannot bind it. `fork`, `offload` and
`restore` preserve it; reset, cache replacement and request cancellation release
the lane's ownership. Physical KV positions always count token rows. For a Qwen
image they can differ from rotary coordinates and the continuation delta can be
negative.

Prepared prompts skip token-only prefix lookup and publication: identical token
IDs can carry different images. `submit_prepared` and its sampling variant use
the ordinary continuous batcher, including chunk boundaries inside an image,
and reset the lane on completion. Opt-in [retained generation contexts](#retained-generation-contexts)
can instead keep the completed lane for a later text turn.

The prompt owns independent snapshots of its projected features until its last
handle is dropped. Projectors can reuse the original writable buffers after
`ImageFeatures::new(...).await` completes. Cache offload does not move or release
the original snapshots. Their device-side input memory is separate from the
resident KV budget, as are weights and forward workspace. Detached CPU feature
copies do count toward the common host store, `CacheUsage` and host continuation
admission. Restoring those features admits their native destination bytes before
upload. See [projected image input](transformers.md#projected-image-input)
for preparation and current supported families.

## Exact prefix reuse

`reuse_prefix` can attach cached complete blocks to an empty, enabled,
device-resident lane. Cache identity includes exact token vectors and their
parent prefix. It does not infer equivalence from similar text.

Under allocation pressure, unused cached leaves are reclaimed before their
ancestors, with the oldest release first among leaves. This keeps the surviving
leading blocks reachable regardless of whether a lane, transfer or preparation
releases the final reference. Uncached pages are used first and referenced pages
remain protected. If only unused ancestors of pinned descendants are available,
allocation can reclaim those ancestors to keep the full physical capacity usable;
the pinned data remains valid, but its cached prefix may no longer be reachable.

Global token-only prefix reuse requires pure attention history. Recurrent or
retained windowed state cannot be reconstructed from KV pages alone, so that path
reports zero reusable tokens. Encoded Q8/TurboQuant full-history pages can
participate in ordinary prefix sharing.
Whole-lane retained continuation is separate: it keeps the recurrent/windowed
state and image preparation context instead of reconstructing them from shared
KV blocks.

The continuous batcher leaves the prompt's last token for evaluation so it can
recover next-token logits. Cache metrics therefore report actual reused tokens,
not every token that appears in a previous prompt. Partial pages need not survive
as reusable prefixes.

## Releasing and moving state

| Operation | What remains |
| --- | --- |
| `reset(lane)` | Releases the lane's page references and host snapshot; retains the physical slab and reusable completed prefixes |
| `clear()` | Resets lanes and removes reusable prefixes/execution state; needed when parameter changes invalidate cached results |
| `reset_kv_cache(format).await` | Retains weights, placement and lane configuration; replaces all lane state with an empty cache in the requested format |
| `evict_prefix` | Retires unused suffix leaves; live refs and ancestors of other cached branches remain protected |
| `download` | Independent snapshot in the selected backing tier; device page references remain |
| `offload` | Snapshot first, then release lane page references for reuse |
| `restore` | Publish a complete restored checkpoint only after successful restoration; the lower copy remains as a backup until `evict_host`, the next append or `reset` |
| `fork` | Exact whole-lane continuation through snapshot/copy, including recurrent state |
| Drop `AutoSession` | Releases the borrowed view, without resetting its lane |

Snapshot/offload/restore/fork require `CacheMode::Host` or an attached managed
`CacheMode::Disk` store and preserve the exact
representation of supported BF16, packed Q8_0, FP8 and TurboQuant state.
Resident mode rejects explicit host preservation,
including an empty snapshot, export/import and the snapshot-based fork. CPU
execution in resident mode keeps its execution allocation on CPU and creates
no additional KV backup. Optional stable-prefix capture skips in this mode.
Select BF16 to observe dense cached keys and values; encoded pages do not expose
that representation. Fork is not merely a page-sharing handle, and general
partial-page copy-on-write is not promised.

Reset and compaction do not necessarily reduce device-reported memory. They
make pages available inside a retained slab; native allocator retention is
another independent layer.

### Changing KV format without reloading weights

`AutoTransformerModel::reset_kv_cache(format).await` resets all lanes, including
recurrent state, reusable prefixes and offloaded snapshots. It discards captured
execution and its counters, while preserving eager/replay policy; subsequent
eligible decode can capture again. The replacement uses the same codec and
allocation checks as a fresh cache. `lane_config()` reports the resolved host
limit as `CacheBudget::Bytes(n)`. A reset recalculates an automatic limit from
the new allocation and keeps an explicit limit fixed.
Independent full-sequence `forward` calls keep their original cache
policy; this operation changes the configured inference lanes only.

**Use with care:** do not interleave this reset with related cached forwards.
Await active forward/append calls and finish backward work that depends on the
old cached history first. Continuing the same sequence after reset without
re-prefilling its complete context can produce meaningless results. This is a
destructive context reset, not conversion of a live conversation. Completed
output tensors remain valid.

The replacement is allocated before the old cache is discarded, so errors or
cancellation preserve the old state. Both cache allocations may temporarily
coexist; `max_cache_bytes` bounds the replacement, not their transient sum.
For a KV-only PPL comparison, load weights once, evaluate the baseline, reset
into the candidate format, then evaluate the same token schedule from the start.

## Continuous generation and service sessions

`into_generator(prefill_chunk_size)` transfers the existing decoder into a
greedy `ContinuousBatcher`. Applications submit, cancel and drive `step`.
Pass a `NonZeroUsize` for the prefill limit. Each `GenerationStep::admitted`
entry reports the request ID, lane and reused prompt tokens together as
`Admission { request, lane, cached_tokens }`.

`set_limits(GenerationLimits { ... })` bounds aggregate work per step and queued
input. Defaults are 512 batch tokens, 64 queued requests and 1,048,576 queued
prompt tokens. `prefill_chunk_size` remains a per-request maximum; decode tokens
also consume the aggregate token allowance. The server uses its
`max_pending_requests` as the generator's queued-request count bound. Prepared
feature payload remains a separately admitted input resource.

Resident-mode admission is conservative for all request types. Each admitted request promises
enough physical growth for `min(max_seq_len, prompt_len + max_new_tokens - 1)`
committed tokens; the terminal sampled token is emitted without being appended.
Already shared resident prefixes count once. Empty lanes promise nothing.
FP8 requests reserve one shared operational tail page when needed by the
conservative bound. Early EOS and cancellation release unused promises.
`generation_usage()` exposes future reservations, queue occupancy, pressure waits
and retained-context evictions separately from live page usage.

Queued requests are admitted in FIFO order. Under pressure, optional retained
contexts release their actual references, and admitted requests continue until
capacity becomes available. Rotating lane quanta choose a fitting batch before
restore/append. One spare FP8 page can serve several lanes over successive steps.
A request impossible even alone fails at submission; a full queue returns
`CapacityError::QueueFull`. Resident mode can serialize requests whose declared
output maxima would overcommit the pool.

### Host-backed live scheduling

Host mode can admit several live continuations whose combined final contexts
exceed the device page pool. Admission first bounds their complete future host
copies, including recurrence, prepared features and FP8 window alignment peaks.
Externally held checkpoints and pending producers consume that same capacity.
When this host guarantee does not fit, admission uses the full resident-growth
policy instead. A zero host budget selects that resident-capacity policy and
skips optional capture.

The scheduler selects one request for a useful service quantum before restoring
it. It protects the complete restore plus growth for a prefill chunk or up to
`min(block_size, 32)` decode tokens. Other resident requests can use remaining
capacity while transfers progress. Only a completed, boundary-matching backup
permits parking; pending copies supply no free-page credit. When all useful work
depends on movement, `step` waits for real completion. Service age and request
order rotate quanta; newly arriving short requests do not reset that age.

The request remains the sole owner of the sampler, forced suffix, remaining
allowance and output cursor. Parking preserves committed encoded history and
current recurrent/window state without replaying already emitted tokens. A
restored request uses the ordinary paged attention path. Attention consumes
resident pages; host storage is a backing tier, not a CPU attention backend.

`Early` considers completed retained contexts and limits optional work to one
job and half the host capacity. The second job and remaining headroom serve
required writes/restores. Pressure promotes or joins an existing backup.
A boundary deferred for capacity is reconsidered at the next maintenance check
after backing occupancy falls, its optional byte limit grows, or disk file slots
become available. Each denied reconsideration records the new capacity, so
unchanged pressure stays idle. Publication that only moves reserved bytes to
retained bytes does not count as a release. Submitted optional work stays marked
attempted even if it fails; required preservation can still retry.
`Pressure` omits these speculative submissions. Both policies reuse a complete
lower copy across restore and clean re-eviction. New or modified pages require
new copies; compatible shared immutable page versions use one host object.
Expired pages own independent final allocations, even when their DMA transfers
were coalesced. Optional resident copies and idle retained contexts can be
reclaimed before a required write. Unexpected nonreclaimable host pressure is
reported for the affected request; it does not retire unrelated requests.

Applications drive `maintenance()` while idle and call `quiesce().await` before
retiring the numerical owner. The server does both. Capacity changes are observed
on existing command, transfer or scheduler wakes; dropping an external owner
does not add a separate notification to an already sleeping server.
`TransferRetirement` keeps cleanup reachable through cancelled setup and waits
after the generator drops.
The backing store may survive model destruction. Host mode contains CPU copies
only and never opens a disk cache implicitly. Disk mode uses the same job,
copy-registry and scheduler contracts, with the additional accounting below.
Remote storage remains a separate extension.

### Managed disk backing

Construct `BackingStore::disk(DiskCacheConfig { directory, capacity_bytes,
capacity_files, host_bytes, namespace }).await` and attach it with `set_backing_store` before
using lanes in `CacheMode::Disk`. The namespace identifies immutable model
artifacts and their interpretation; generic model callers must provide that
identity. The attached host capacity must fit the decoder's admitted host budget.

One owner exclusively leases the configured directory. The payload cap covers
that entire managed directory, rather than creating another budget for each
model namespace. Coalesced immutable files own exact encoded history,
parameters and recurrence. A page subview keeps its whole file charged until
the last owner releases it. Expired optional records are reclaimed under
pressure; failed reclamation blocks new writes instead of reporting false free
capacity. Unrelated filenames are left alone.

`capacity_files` is a separate positive bound on managed payload files;
`DiskCacheConfig::DEFAULT_CAPACITY_FILES` is 1024. Unix admission clamps this
bound to the soft process descriptor limit with up to 64 handles left for other
work (half the soft limit when it is below 128), without changing that process
limit. Other platforms use the configured bound. Shared page views and restart
indexes count their common file once. Each export reserves its complete new-file
inventory before submission; pending writes, external checkpoints and in-flight
readers retain those slots until their owners retire. Optional entries and
unpinned copies can be evicted to make room. If the remaining files are pinned,
required preservation returns `CapacityError::BackingFiles` for the affected
request; optional capture may be skipped. The bound does not reserve process
descriptors against unrelated users.

Live admission reserves a conservative future footprint: twice each logical
continuation bound, an additional coalesced-run allowance for each sliding
history, and the actual deduplicated overhang of inherited files. Pending jobs
and externally held checkpoints remain charged separately. Required backup
rechecks the promise before promoting an optional copy; it can discard optional
copies while their resident sources remain valid. This accounts for partial
tails, window expiry and nested prefix forks without promising fictional free
space. The byte cap is an upper bound, not a guarantee that every byte can hold
useful tokens.

Two 4 MiB slots per execution owner allow independent chunks to progress through
D2H and writes, or reads and H2D. Backup processes coalesced records serially;
overlap within each record depends on chunk sizes, checksum/submission costs and
device/I/O timing. Staging slots are handed to queued transfers in registration
order. A returned slot is reserved before notifying its waiter, so continuously
renewed reads cannot overtake an already queued pressure write. Cancelling a slot
acquisition passes its reservation to the next waiter; submitted transfers retain
their slots through file and DMA completion. File registration is lazy. `io_uring` fixed operations are preferred
when available; ordinary native and worker I/O use the same ownership and exact
completion contract. Native copies retain the original pinned slot through the
file operation. The worker fallback can use its own bounded syscall staging,
which is reported as runtime staging-copy bytes. No complete CPU KV snapshot is
required, including when the checkpoint exceeds the entire staging arena.

Parking requires completed, published payload. Transient staging never grants
eviction credit. Restore admits the complete resident destination and useful
service before reading chunks; failure or cancellation cannot publish a partial
lane. The saved copy stays usable after restoration, so unchanged re-eviction
writes zero payload. Mode 3 does not stream attention pages from disk each token:
the running attention working set must still fit its resident budget.

Complete plain-text boundaries may publish bounded optional restart records:
at most 64 indexes of at most 1 MiB each, separate from the payload cap. Startup
validates metadata and per-transfer-chunk checksums with a bounded scanner,
rejecting incomplete or incompatible records. Once a payload is admitted,
later indexes in the same scan reuse its integrity check only when the length
and complete checksum descriptors agree. Conflicting indexes are rejected.
Only admitted files populate this bounded memo; a file checked in a rejected
candidate may be checked again later. Every new cache open starts fresh.
A hit is the longest complete boundary with a new prompt suffix to evaluate,
never an independently chosen
longest history group. This is an optional prefix cache, not durable recovery
of active requests, output cursors or prepared multimodal input. Writes and
renames do not imply `fsync` or power-loss durability.

Restart admission applies both byte and unique-file budgets, skipping records
that cannot fit while considering smaller entries. OS descriptor exhaustion
during payload admission evicts that optional candidate and closes its tentative
handles; already admitted shared state stays usable. Unadmitted payloads are
reclaimed so subsequent writes cannot exceed the physical byte cap. Dropping
initialization's awaiting caller detaches its owned task, retaining the directory
lock and reservations through submitted opens.

Restart format version 2 records each immutable filename once per snapshot and
uses local numeric file references for payload extents. Adjacent ranges merge
only within the same file and encoded part, when both their logical positions
and physical file offsets are contiguous. Live and restored history ownership remains
page-granular. Fragmented backing still consumes more metadata and can exceed
the 1 MiB limit; rejected optional publication leaves the in-process saved copy
usable. Older or unsupported restart formats are discarded as optional cache
entries, without a compatibility reader.

`BackingStore::host_usage()` measures retained CPU payload; `disk_usage()` and
`disk_status()` report file retention and actual fixed/ordinary/worker/standard
routes. Prefix matches and successful prefix restores are separate counters.
`disk_status().files` reports `configured` and effective `capacity`, current
`used` slots (including reservations), `peak`, reservation `admission_failures`,
and payload `open_failures`. Restart skips also increment `rejected_checkpoints`.
These are cache-owned slots, not a count of all process file
descriptors. The server exposes the same object under `cache.disk_store.files`.
Prepared features needed for full model suspension retain their separate host
budget. Numerical parking alone does not serialize those prepared features to
disk.

### Retained generation contexts

`ContinuousBatcher` and `AutoGenerator` expose opt-in retained contexts:

| Method | Result and ownership |
| --- | --- |
| `submit_retained(tokens, max_new_tokens, sampling)` | Retains completed ordinary text and returns request/context IDs |
| `submit_retained_with_checkpoint(tokens, stable_prefix_tokens, max_new_tokens, sampling)` | Also requests a complete numerical checkpoint at a stable text prefix |
| `submit_retained_prepared(prompt, max_new_tokens, sampling)` | Returns a request ID and opaque `GenerationContextId`; successful completion retains the whole lane and its original prepared context |
| `submit_retained_prepared_with_checkpoint(prompt, stable_prefix_tokens, max_new_tokens, sampling)` | Also captures one optional image-complete prefix within the host snapshot budget |
| `resume_context(context, full_tokens, max_new_tokens, sampling)` | Returns `Submitted`, `Missing` or `Incompatible`; typed capacity errors preserve the selected source; a queued/running context is busy |
| `resume_context_with_checkpoint(context, full_tokens, stable_prefix_tokens, max_new_tokens, sampling)` | Resumes compatible state and replaces the stable checkpoint when prefill reaches the supplied boundary |
| `release_context(context)` | Releases matching queued, running or completed state; returns whether anything was found |
| `export_context_host_bytes(context)` | Predicts total owned host snapshot payload after retained-context export without copying; missing handles return `None` |
| `export_context(context).await` | Returns an opaque `GenerationCheckpoint` in the selected backing tier for a completed text or prepared context, or `None` if evicted |
| `import_context(&checkpoint).await` | Restores into a vacant lane and returns a fresh context ID; requires an idle generator |

Use the fully rendered, image-placeholder-expanded prompt for `full_tokens`,
including the completed assistant response, its actual template boundary and the
next user turn. The supplied tokens must extend the lane's exact committed token
prefix or its earlier stable checkpoint, and contain at least one new token.
The complete state takes precedence when both match. Similar text, changed templates and
matching image placeholder IDs alone do not establish compatibility. The context
handle identifies the original prepared image condition; it cannot be used to
substitute another image. Handles are issued by the generator and cannot be
constructed by callers or accidentally match another generator's context.

A stable boundary is a nonempty prefix of the actual prompt tokens and must
include every image span, if present. Host and Disk modes split prefill there
to save the complete numerical state, including recurrence. Each lane holds at
most one such checkpoint in its configured backing tier. Export and import
preserve it with the completed turn when capacity allows. A replacement drops
the old copy before download; insufficient backing or transfer capacity skips
optional capture. A complete export can evict the earlier checkpoint to make
room. Other snapshot errors propagate.
All inference codecs support exact host checkpoints: BF16, Q8_0, FP8 and TurboQuant.
Library callers can set a finite host budget; automatic capacity is the larger
of 64 MiB and twice the physical decoder allocation. Host-mode image serving defaults to
256 MiB per loaded instance and accepts an explicit override. Resident mode
keeps complete-lane continuation but skips these extra checkpoints.

An immediate retained resume follows the same growth admission and cannot bypass
older queued work. `Waiting` leaves its source intact. A caller with complete
input can enqueue fresh prefill and release the old optional context only after
submission succeeds, or advance existing work before retrying. The server uses
this fresh-input path for both ordinary text and already prepared image prompts.

### Complete encoded checkpoints

A detached checkpoint survives destroying its original generator and model.
Its `StateManifest` describes every history and retained window at one common
committed end, every initialized recurrent component, and shared codec parameters.
Page addressing, inactive recurrent slots and replay workspace are reconstructed.
A longer hit in one group is never presented as a complete hybrid-state hit.

| Representation | Saved exactly |
| --- | --- |
| BF16 | Original scalar bits, including signed zero |
| Q8_0 | Scales, codes and dimension padding |
| FP8 | Entire touched pages, including first/final partial pages, headers, scales and padding |
| TurboQuant | Independent K/V codes and norms, plus the exact rotations and centroid tables |

The codecs export compact CPU allocations or immutable file regions without numerical conversion.
Owned export/import plans group adjacent physical pages into bounded runs and
copy directly between the shared encoded slab and registered staging. Individual
DMA chunks are at most 4 MiB, including when an indivisible codec page is larger.
History movement needs no temporary device tensor. The final snapshot owns
the complete payload in its selected tier; bounded staging copies into or out of that backing.
TurboQuant parameters are shared within a manifest and checked against the
destination before any history writes. Token encodings can be reblocked; FP8
requires the same page size because its scale belongs to the complete page.
`host_bytes()` counts actual distinct tensor backing allocations; token/schema metadata and
the caller's continuation are separate. Detached prepared checkpoints also copy
projected features to CPU and retain their position metadata and stable image
anchor. Restoration uploads features through the same bounded owned queue to
the model's `prepared_device`; CPU aliases retain the original host charge.
`import_resources()` declares the additional native feature allocations before
import. Source host backing and fixed staging are already declared separately.

Import validates an opaque `CacheNamespace` as well as the full representation.
Reload through the **same captured `ModelLoadPlan`**. A separately constructed
plan, even for the same path and shapes, has a different namespace and is rejected.
This is process-local immutable-generation identity; it does not hash weight
files. Disk restart uses the separately versioned optional format and immutable
source metadata identity described above; it does not bypass live checkpoint
namespace checks. Generic `TokenModel`
implementations receive a fresh identity by default; the optional
`cache_namespace` hook may share one only for the same immutable weights and
configuration. Mutable/training state must not use that contract.

Import borrows the host copy, reserves private destination pages, validates all
groups and codec plans, and stages recurrent state before publication. An error
or cancellation retains the source. Detached transfer workers release provisional
destinations after actual completion; cancellation does not make in-flight pages
immediately reusable.
Nonempty restored lanes keep their encoded pages private until reset: token
equality does not prove that an existing prefix has the same FP8 scale or bytes.
Fresh ordinary lanes retain normal shared-prefix behavior.

### Owned asynchronous lane transfers

The ordered `download`, `offload`, `restore`, checkpoint and fork methods use the
same transfer owners. Library callers can separate movement from publication:

| Method | Ownership and publication |
| --- | --- |
| `begin_download(lane).await` | Freezes the committed encoded ranges and independently copies initialized recurrent state, then returns an owned job |
| `job.await?.into_result()?` | Obtains the completed result and consumes its job/byte reservation |
| `publish_download(result)` | Installs an already-admitted backup only if the source cache, lane identity and committed end still match |
| `begin_restore(lane).await` | Reserves private pages for an offloaded lane and returns an owned job; the lane remains unavailable |
| `publish_restore(result).await` | Publishes complete history and recurrence together after validating the destination boundary and host budget |

An exported result remains an exact snapshot if its source advances, but cannot
be installed as the backup of that later boundary. Reset, clear or cache
replacement invalidates old publication targets. Transfers retain their original
page owner and generation until the last DMA reader retires, so those operations
cannot recycle pages still in use.

Each `LaneStorage` lazily creates a local queue with two jobs, a payload envelope
of twice the larger of its physical state and resolved host capacity, and two
4 MiB staging slots per distinct execution owner. Native owners have persistent
registered staging and copy streams. Disk transfers reserve their selected byte
views in this envelope; complete file allocations remain charged to the separate
disk budget even when a view uses only a small part. A common `BackingStore` reports ready, pending,
missing and retryable copies. Cancelling a waiter leaves surviving consumers and
producers intact. Reservations precede allocation and follow the final backing
until its last strong consumer releases it; removing an index entry grants no
capacity while an exported checkpoint still owns those bytes.

`CacheUsage.host_bytes` counts unique retained host allocation bytes.
`host_reserved_bytes` counts pending new backing, `transfer_bytes` counts the
separate job envelope, and `staging_bytes` counts fixed staging. Restoring an
existing copy does not charge its host allocation twice. Host and pinned phase
admission includes the complete configured backing/staging envelope plus bounded
recurrent snapshot copies. Weights and model forward workspace remain separate.
`transfer_staging_bytes()` reports the fixed staging allocation;
`transfer_stats()` counts copied bytes and operations.
Exhaustion returns `TransferCapacity` before page reservation or DMA; pools do not
grow silently. An application holding a completed result must consume or drop it
to release admission.

Dropping a job detaches interest while its local worker completes. A detached
restore keeps its destination unavailable until retirement; the batcher skips
that lane and treats it as a temporary progress dependency. Disjoint append and
mapped-page attention may continue. FP8 uses whole-page write footprints because
append can rescale existing rows. Captured execution temporarily falls back to
ordinary kernels during shared-slab transfers, keeping the cached graph for later
use. The generation scheduler adds the host policy described above.

### Manual live request checkpoints

`ContinuousBatcher` and `AutoGenerator` also expose:

| Method | Boundary and ownership |
| --- | --- |
| `export_request(id, acknowledged_tokens, &continuation).await` | Captures an admitted unfinished request after a completed step; clones the caller continuation and keeps the source usable |
| `import_request(&checkpoint).await` | Returns fresh request/context IDs after complete restore; the borrowed checkpoint remains reusable on failure |
| `checkpoint.continuation()` | Reads the saved caller parser/output cursor |
| `checkpoint.emitted_tokens()` | Reports outputs already returned by the generation API and acknowledged at capture |

The saved request includes partial-prefill position, a sampled but not yet
appended token, remaining output allowance, the actual sampler RNG cursor,
forced-token suffix, stop/context policy, image inputs, and future/stable anchor
boundaries. Pending logits, unreported admission events and a mismatched
acknowledgement reject capture. An admitted prepared request that has not yet
received a compute turn is supported. Import preserves FIFO readiness and
recomputes physical growth promises; it does not reuse source page IDs or credits.

Pass a frozen value snapshot of caller state, including any pending output and
parser buffers. The cloneable `ChatStreamDecoder` preserves partial UTF-8 and
spacing state; server reasoning cursors also preserve partial markers and forced
closure state. A shared handle to an actively mutating parser is not a frozen
continuation. This acknowledgement concerns API-returned tokens, **not network
delivery**. The caller decides when to cancel the captured source and resume
the saved continuation. The generator automatically parks numerical requests
within one loaded Host- or Disk-mode engine. The server does not preempt an active HTTP/FIFO
transaction to switch models, migrate token-channel/SSE queues, or replay delivered
socket output.

Checkpoint movement requires Host or configured Disk mode. Remote storage is a
separate capability.

The final sampled token is not committed before completion. That includes EOS,
and also the token that reaches an output/context limit. Do not blindly append
it: the newly rendered conversation determines the actual suffix. Resume checks
compatibility and validates the request before taking over the retained lane.
Missing/incompatible results and validation errors preserve any existing state.
Once submitted, checkout is destructive; cancellation or generation failure
releases that state, without restoring the preceding turn.

Retained contexts are bounded by `lane_count`. New work first uses empty lanes,
then evicts completed contexts as needed; idle conversations do not block ordinary
requests. `is_idle()` ignores retained completed contexts. Cancelling the
completed request ID or calling `release_context` releases its lane. Ordinary
`submit`, `submit_with_sampling`, `submit_prepared` and its sampling variant keep
their existing reset-on-finish behavior.

Resume reports the exact committed positions it skips as cached tokens, including
partial blocks retained with the lane or restored checkpoint. A missing/incompatible context requires
a fresh prepared submission and reports zero reuse. Applications can retain
immutable `EncodedImage` features and prepare them against the new rendered
prompt without rerunning the tower, but that optimization does not constitute
numerical cache reuse. See [the image owner](transformers.md#paired-image-ownership-through-auto)
and [service continuation](../inference/images.md#retained-continuation).

The inference service adds bounded admission and output queues while keeping
model work local. Its named sessions store instructions, ordered messages,
source images and handovers, with features/contexts keyed by loaded instance.
Image sessions use retained contexts for later text turns and do not compact.
Text compaction appends a final summarization request using the existing prefix,
validates a smaller replacement context, then retires obsolete unused prefixes.
Other committed/pending histories and live lanes protect shared pages.
See [sessions and compaction](../inference/sessions.md).

## Gemma 4 assisted decoding

On a single text lane, `TokenModel::forward_drafted` accepts an anchor and
proposed host token IDs together and returns logits for each row. Call
`keep_drafted` with the anchor and accepted prefix before committing. The lane
manager publishes only those rows; rejected rows neither advance the sliding
window nor become visible to shared-KV consumers. FP8's shared scales do not
permit this operation.

For resident E2B-it safetensors text inference, point `ModelLoadOptions::draft_model`
(CLI: `--spec-draft-model`) at the local `google/gemma-4-E2B-it-assistant` directory.
GGUF-layout targets do not support this assistant. Native exports keep a loaded
assistant with its configuration. `Auto` uses it on reload without a donor;
`Drafter::None` skips it and leaves it out of a new export. Without an assistant
`Auto` generates normally; a named incompatible donor is an error. The assistant
reads the target's token embedding, last kept hidden row and sliding/full KV.
It proposes tokens without writing target KV; the target still decides which
tokens the generator emits.

## DSpark draft scoring

[`dspark::MarkovHead`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/dspark.rs) can score a
block of DSpark v2 base logits or greedily propose target token IDs. A reduced
draft vocabulary requires an I64 `d2t` offset for each draft ID. A full
vocabulary uses the identity map if the table is absent; a supplied table
is always decoded. With a
`VarBuilder` at the draft checkpoint root and BF16 logits on the same device:

```rust
let head = MarkovHead::load(&draft_weights).await?;
let proposed_ids = head.propose(last_committed_target_id, &base_logits).await?;
```

[`qwen3_5::Model::forward_speculative`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/qwen/qwen3_5.rs)
checks such a block on one cached Qwen3.5 text lane. The anchor and proposals
run in one forward; each row attends to the committed prefix and the rows before
it, and its DeltaNet recurrence is the single-token one. The block returns every
row's logits and the requested zero-based layer outputs, and retains each row's
recurrent state. `Cache::keep_rows` then keeps the accepted prefix without
another forward:

```rust
let block = model.forward_speculative(&mut cache, &step, &[1, 7, 15, 21]).await?;
// `accepted` counts the anchor and the proposals the target agrees with.
cache.keep_rows(&block, accepted).await?;
cache.storage_mut().commit();
```

The caller owns the page table and starts its next step at the kept end, which
overwrites the attention history of rejected rows. FP8 caches cannot retain a
verified prefix this way; the direct verifier rejects them before writing. Rows are computed together,
so their logits can round differently from one-token decoding; at a tie or
near-tie the block can choose a different token than greedy decoding does.

`keep_rows` takes the block of the latest forward on its cache while that
forward is still staged. It rejects a block from another cache, one that a later
forward overtook, and one already committed, rolled back or reset. Where
[native decode replay](#native-decode-replay) applies, the block is captured and
replayed like a generated token.

An inference load of a dense Qwen3.5 checkpoint that carries `mtp.*` weights
also loads its multi-token prediction head (`Model::has_mtp`), and its generator
[drafts with it](#drafted-rounds). `ModelLoadOptions::drafting` selects that:
`Drafter::Auto`, the default, uses the head when the load can; `Drafter::None`
leaves it out; `Drafter::Mtp` fails the load without a usable head.
`max_tokens` is the most proposals per round, at most
`DraftOptions::MAX_TOKENS`; left unset it is two for the head and four for a
DSpark draft model. Training and rolling loads do not use MTP. On a resident
inference load, MTP requires a full-attention target layer and one MTP layer
that shares the target's embeddings.

A Qwen3.5 GGUF imported without a head can use an external one.
`ModelLoadOptions::draft_model` names a local
dense safetensors file, index or directory, and the load takes that
checkpoint's `mtp.*` tensors as the head and reads no other tensor from it. The
head's weights stay dense BF16 beside the import's quantized ones, in the same
placement. The load then requires a usable head, and it rejects a model that
already has one. Nothing checks that the two files are the same model: a head
from another checkpoint with equal shapes can load but propose poorly.
Native target bundles also accept an external head. Attachment extends the
in-memory weight inventory without rewriting the bundle or converting its weights.

A draft model whose `config.json` declares `speculators_model_type: dspark` is
a DSpark draft model, and `draft_model` then attaches all of it
with `Drafter::Dspark` or `Drafter::Auto` to a dense, HF FP8 or GGUF Qwen3.5
model. [`dspark::Drafter`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/dspark.rs) is a small
Qwen3 decoder stack with the [Markov head](#dspark-draft-scoring) on top. It
reads the outputs of the decoder layers its `aux_hidden_state_layer_ids` name
at every position the model has kept, and proposes a whole block after the
newest token in one pass of its layers, followed by one Markov step per
proposal. A round proposes at most the draft model's `block_size` tokens,
which caps `max_tokens`. Where [native decode replay](#native-decode-replay)
applies, that pass is recorded and replayed like the model's own step, and
counted with it in `replay_stats`. The
draft model shares the target's token embeddings,
keeps its own dense BF16 attention history in every cache whatever
`KvFormat` the model's histories take, and attends to its
`sliding_window` newest positions. In `transformer_layer_config`, the rotary base
comes from `rope_parameters.rope_theta`; a layer-level `rope_theta` is not a
substitute. Its tensors load under the `dspark.` scope
of the model's archive; its target-to-draft mask and confidence head are not
read. A draft model built for another hidden width, vocabulary or layer count
is rejected, and one trained with a different checkpoint of the same shape
can load but propose poorly. When both heads are present, `Auto` selects
DSpark; explicit `Mtp` ignores the embedded DSpark head.
Native exports include the loaded DSpark weights and configuration, so `Auto`
can use them on reload without `draft_model`. Re-exporting a load that skipped
DSpark leaves both out.

The head is one full-attention layer with its own attention history in every
cache. `Model::draft_mtp` gives it, for each position the target has kept since
the previous draft, the token that follows that position and the target's final
normalized hidden state there. A speculative block returns that state when
`config().decoder.num_hidden_layers` is among the requested layer outputs:

```rust
let last = model.config().decoder.num_hidden_layers;
let block = model.forward_speculative(&mut cache, &step, &[last]).await?;
cache.keep_rows(&block, accepted).await?;
cache.storage_mut().commit();
// `shifted` is a step at the block's position whose tokens are the accepted
// proposals followed by the target's own next token.
let kept = block.hidden[0].narrow(0, 0, accepted)?;
let proposed = model.draft_mtp(&mut cache, &shifted, &kept, 4, None::<fn(String, &Tensor)>).await?;
```

Each proposal after the first appends a provisional row to the head's history.
A later call rewrites the rows from its own position on, so supply only rows
the target kept. Every proposal runs the full vocabulary head and is read back
to the host.

A loaded head costs memory whether or not a request drafts with it: its weights
stay resident, and its history is one more beside those of the full-attention
layers (six in the 0.8B and 2B checkpoints), so a cache with a byte budget holds
about one seventh fewer tokens. Lane snapshots do not move between a load with
the head and one without. It also costs time on a lane that never drafts: every
single-lane forward keeps its final hidden rows, and the head reads them once
sixty-four have gathered. `Drafter::None` removes all of these costs.

A caller that drives `draft_mtp` itself has no dedicated route for a prompt's
rows. A prefill reports `model.norm.output` to its observer for every row only
with `Logits::All`, which also runs the vocabulary head on every row, and an
observed cached forward reads back every attention history, which only BF16 KV
supports. The generator keeps those rows itself.

The `*_qwen35_mtp_drafts_match_pytorch` checks in `qwen3_5` compare the head
with a PyTorch composition of it on a tiny seeded checkpoint; the
[manual tests](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_5.md#qwen35-multi-token-prediction)
list the recipe.

### Drafted rounds

A [generator](#continuous-generation-and-service-sessions) whose model has a
drafter advances a lone greedy stream by rounds instead of single steps. A round
appends the pending token, asks the drafter for proposals after it, evaluates
all of them in one speculative block and emits the model's own greedy tokens:
the token after the pending one, then one more after every proposal that
equalled the token before it. Rejected rows are dropped with `keep_rows`, so
nothing is evaluated twice. `GenerationStep::tokens` then holds several tokens
of one request and `processed_tokens` counts the block's rows.

A round emits what single steps would, with one exception. A block's rows go
through one forward, whose rounding differs from a single step's by about one
BF16 step in a logit on the 2B checkpoint. Where the model scores two tokens
that close, a round can choose the other one, and the stream continues from
there. `Drafter::None` keeps single steps. The inference server selects the
drafter with `--spec-type auto|none|draft-mtp|draft-dspark` and the proposals per round with
`--spec-draft-n-max`, or the `spec_type` and `spec_draft_n_max` load overrides.

The generator drafts only when all of these hold; otherwise it takes ordinary
steps:

- exactly one request is running, since several already share each forward;
- it decodes text greedily: no sampler, no prepared image prompt;
- its caller has not asked for `single_steps`, which a caller needs when it
  decides after each token whether to `force_tokens` (the inference server does
  for a request under reasoning control);
- the cache is device-resident, not [host-backed](#host-backed-live-scheduling),
  and does not use FP8 KV, whose shared scales let rejected rows affect the prefix;
- the head has seen the lane's whole prefix. In Qwen3.5, MTP pairs final normalized
  rows with their following tokens; DSpark consumes tapped layer outputs as soon as
  their positions are committed. Both use the same target verification and keep
  the same accepted prefix. Ordinary single steps, including
  [replayed](#native-decode-replay) steps, keep the head up to date, so a retained
  lane can draft when it resumes greedy decoding. After a batched forward or a
  snapshot restore, the lane cannot draft until it starts over at position zero.

Forced tokens take the place of the model's choices inside a round, and stop
tokens and the output and context limits end it at the same token as single
steps. Drafted rounds are not collected as
[workload observations](#observe-workloads-for-later-preparation).

The `*_qwen35_mtp_generation_matches_single_steps` checks compare both
generators token for token on the seeded checkpoint, and the
`*_qwen35_dspark_generation_matches_single_steps` checks do with a seeded DSpark
draft model, where the native ones also require that the draft pass was recorded
and replayed. `external_qwen35_drafted_generation_keeps_the_greedy_tokens` does
on a trained checkpoint with either drafter, and prints the decode rate and the
recordings each run made. The
[manual tests](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_5.md#qwen35-dspark-drafting)
give their commands.

Qwen3.5 and SmolLM3 supply token embeddings and kept layer outputs to the
[DSpark inference head](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/dspark/inference.rs).
The head builds and runs the query; it does not decide which proposals to keep.

[`dspark::training::Trainer`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/dspark/training.rs)
fine-tunes a draft model against its frozen target. The target runs a token
sequence once and reports its tapped layer outputs, its token embeddings and the
token it chooses after every position; the draft model's loss is the
cross-entropy between a query block's scores and those choices, with the token at
each row's position standing in for the proposal before it. Every weight of the
draft model trains and its draft-to-target table stays fixed. Training requires
a one-to-one map so each target has at most one draft label. Pass at least one
anchor with preceding context and a complete query block; `None` means a valid
batch had no draft labels. `Trainer::save`
writes the tensors a drafter loads beside the source's `config.json`, which
`draft_model` attaches like the original; it leaves out the confidence head and
the target-to-draft mask, so other runtimes may not load the result. The
`dspark_train` example trains on Parquet text rows and prints the held-out
agreement before and after:

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --locked --release -p clumsy-transformer \
  --features cuda,parquet --example dspark_train -- \
  /path/to/Qwen3.5-2B /path/to/draft-model train.parquet held-out.parquet /path/to/output
```

`DSPARK_STEPS`, `DSPARK_SEQUENCE`, `DSPARK_ANCHORS`, `DSPARK_HELD_OUT` and
`DSPARK_LR` set the passages trained on, their length in tokens, the blocks
scored per passage, the held-out passages and the learning rate. The target may
be a GGUF file in place of a checkpoint directory; the draft model then learns
from that file's hidden states and choices. A draft model trained on one kind of
text proposes worse on others.

For a frozen SmolLM3-3B target, the
[`smollm3_draft_train` example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/examples/smollm3_draft_train.rs)
initializes a one-step MTP head or a two-token DSpark model and measures agreement
on separate greedy validation continuations. For example, train a DSpark head
for ten minutes with dense AdamW moments and no master copy:

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --locked --release -p clumsy-transformer \
  --features cublaslt,parquet --example smollm3_draft_train -- \
  dspark /path/to/SmolLM3-3B train.parquet validation.parquet output 600s 48 fresh 128 dense-nomaster
```

To run **inference** on an existing SmolLM3 head, load the resident target with
one of these sets of server options. `--kv-format` selects the target's
attention cache (for example, `--kv-format turboquant:6:4`), not the head.
DSpark keeps its own attention
pages in BF16, and MTP keeps one BF16 hidden-state row.

| Head | Load options | Proposals per round |
| --- | --- | --- |
| MTP | `--cache-mode resident --spec-type draft-mtp --spec-draft-model output/mtp.safetensors` | One, from the learned projection and norm |
| DSpark | `--cache-mode resident --spec-type draft-dspark --spec-draft-model output/trained/` | Up to the configured limit or trained block size, whichever is smaller (two for this example) |

In the library, use `ModelLoadOptions::draft_model` for the same paths. A
[native export](transformers.md#self-describing-native-checkpoints) of a load
with an MTP file keeps the head under `mtp.`, and loading that export with the
default drafter (`Drafter::Auto`, `--spec-type auto`) loads the head without a
draft model. The head is `mtp.fc.weight` and `mtp.norm.weight` alone; weights
with any other `mtp.*` tensor describe a head SmolLM3 does not draft with, so
the default drafter without a draft model logs a warning and loads no head, and
`Drafter::Mtp` (`--spec-type draft-mtp`) or an MTP draft model fails the load.
A DSpark draft model does not read those tensors. Native exports keep a loaded
DSpark head. Use `Drafter::Dspark` in the library to reload it without a donor;
SmolLM3 `Auto` does not select it. The inference CLI still requires a donor path
for `--spec-type draft-dspark`.

While a SmolLM3 head is loaded, the target runs every forward eagerly, including steps
that never draft, instead of using
[native decode replay](#native-decode-replay); only the kept rows advance the
head's lane state. A verification block can break a BF16 logit tie differently
from single-step greedy decoding. `Drafter::None` (`--spec-type none`) leaves
the head out; use it when replay or that distinction matters. The training
example's agreement counts are not inference timings.

## Native decode replay

Use [`smollm3_decode`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/examples/smollm3_decode.rs)
to compare launch modes on a supported native model/backend with matching kernel
images. Its positional interface is:

```text
smollm3_decode <model-directory> <auto|eager|replay> <batch> <steps> [repetitions] [prompt-tokens=4]
```

For example, run both modes with the same model, KV format and arguments:

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --locked --release -p clumsy-transformer \
  --features cublaslt --example smollm3_decode -- /path/to/model eager 1 32 3 4
CLUMSY_DEVICE='cuda(0)' cargo run --locked --release -p clumsy-transformer \
  --features cublaslt --example smollm3_decode -- /path/to/model replay 1 32 3 4
```

The example supplies identical token IDs to each mode, separating launch
overhead from different generated trajectories. It reports prefill, capture
and decode timings; preparation and capture are not free.
Explicit replay requires native support and still honors
`CLUMSY_GRAPH_CAPTURE=0`. Multi-token prefill and ineligible calls use eager
execution; SmolLM3 can also replay an eligible single-token prefill.

The [shared decode runner](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/decoder/replay.rs)
captures the ordinary layer forward after embedding. SmolLM3 accepts one token
per active lane and replays only while no draft head is loaded. For Qwen3.5
and Gemma 4, all weights must be resident on one CUDA or HIP device. The
generator replays only a single generated text token
on one lane with an existing prefix. Supplied tokens (including a one-token
prompt tail), observations, image contexts and batched steps stay eager.
A Qwen3.5 [speculative block](#dspark-draft-scoring) replays under the same
conditions; its graph also returns the requested layer outputs and every row's
recurrent state.

Both can replay plain HF BF16 text checkpoints that their loaders accept.
Dense token embeddings must be BF16; individual parameters may be F32 where
the family loader declares them as F32. Qwen also accepts imported GGUF with a
packed token table, including mixed GGML weights, and HF E4M3 weights paired
with F32 scales by the 128×128 block-FP8 importer. Tensorwide FP8, MXFP8 and
native state archives are not selected for this Qwen/Gemma replay path. Weight
format and attention KV format are separate choices.

Only the current signature is retained: lane count, token count, attention
capacity and, for a speculative block, its requested layer outputs. Attention
capacity follows the shared attention plan, independently of physical KV page
size, and is capped by the admitted context limit. Inside the plan's first
bound it is that bound, which preserves the eager attention kernel and split
geometry. Past it a capture reaches ahead to the next power of two, at least
four times that bound (`decoder::attention_replay_capacity`), so a growing
context captures a few times instead of once per bound; attention then splits
its keys by the capacity, and a replayed step can round differently from an
eager forward at the same position. A signature change requires a new capture.
Alternating decode steps with speculative blocks, or changing a block's length
or requested outputs, therefore captures each time. Padded page-table entries
remain unread and allocate no KV pages; past the first bound the split count,
and with it the split workspace, follows the capacity.
The runner refreshes the graph's inputs before launch and returns a logits
snapshot. The decoder, not the graph, publishes each successful recurrent step.

For [Qwen3.5 GGML decode](transformers.md#qwen35-native-decode-paths) without
a draft, the graph can bind both state slots per lane. Each launch gets one
row index per DeltaNet layer instead of copies of the convolution history and
recurrent matrix. The kernels read the committed row and write its partner.
A failed or cancelled step leaves the committed row intact. This requires
four-tap convolution, 128×128 state per head and both paired-slot entries.
Speculative blocks, steps with outstanding transfers and models without
these entries use separate recurrent inputs.

A recording owns the buffers its forward allocated. For a speculative block
these include one recurrent state per DeltaNet layer and row. They are model
forward workspace, not decoder cache, and stay allocated until the cache
records again or drops its recording.

The [compressed native replay checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#compressed-native-replay)
cover Q8_0 and TurboQuant K6/V4 across an attention-capacity transition. They
compare against eager execution, rebind changed physical page IDs during graph
reuse, preserve held output snapshots and check recapture after reset.

For a self-contained generated-feedback comparison, use
[`decode_replay`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/examples/decode_replay.rs):

```sh
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' \
  cargo run --locked --release -p clumsy-transformer --no-default-features \
  --features cuda,ggml,fastrace --example decode_replay -- \
  --prepare --new-tokens 258
```

Supply matching images through `CLUMSY_KERNEL_IMAGES` when they are not embedded.
The initialized one-layer Q8_0 SmolLM3 uses BF16 activations/KV, 16-token pages
and a 14-token prompt. It compares ordinary `AutoGenerator` eager and native
execution in alternating order. `--new-tokens` includes the prefill emission;
the example above measures 257 feedback appends per request, with eight
repetitions by default. Use `--prompt-tokens` and `--repetitions` to change them.
The default 66 emissions provide a shorter replay check. Native replay must
actually occur; unsupported devices or disabled capture are errors.

`--prepare` explicitly searches and then repeats preparation before serving,
showing its invalidation and exact-choice reuse. Preparation runs share device
caches, so their costs are not independent eager-versus-graph measurements.
Serving stays at Heuristic effort and must add no tuning timers or measurements.
Every step emits a JSON sample with elapsed time and capture/replay deltas;
summaries separate prefill, first decode, warm decode and recapture. Timings cover
the generator step including sampling/readback, outside the profiler. The final
token includes ordinary request cleanup. Native allocator usage is sampled after
each completed request outside the timed steps; it includes both resident
models and is separate from decoder KV storage. Compare matched runs rather
than treating it as an exact graph-memory total.

This is an execution fixture, not a trained-checkpoint throughput claim. The
CUDA integration check additionally compares full logits and continued KV state
through 1024 tokens with changing feedback, checks that all seven packed
projections reuse prepared exact choices when a new graph is captured, and
preserves existing two-lane and single-token prompt-tail behavior. Native HIP
and other model/weight configurations need their own numerical and timing checks.

To check Qwen with the actual weight file and matching HIP images:

```sh
CLUMSY_DEVICE=hip:0 CLUMSY_KERNEL_IMAGES=/path/to/images \
CLUMSY_QWEN_GGUF=/path/to/Qwen3.5-9B-Q8_0.gguf CLUMSY_KV_CACHE_TYPE=bf16 \
cargo test --locked --release --no-default-features -p clumsy-transformer \
  --features hip,ggml --lib resident_qwen_decode_replay -- --ignored --nocapture
```

For an HF directory, use `CLUMSY_QWEN_MODEL` with `resident_hf_qwen_replay`
or `CLUMSY_GEMMA_MODEL` with `resident_dense_gemma_replay` instead of the GGUF
variable and test name. `resident_qwen_speculative_replay` and
`resident_hf_qwen_speculative_replay` take the same variables and hold captured
and replayed speculative blocks, prefixes kept from each, and the decode steps
between them to eager execution, by logits and layer outputs. These checks
compare logits and generated tokens to
eager execution on the same backend; they do not establish agreement with an
upstream model or between GPUs.

## Prepare inference before serving

`AutoTransformerModel::prepare_inference` runs representative prefill and actual
greedy feedback using temporary empty decoder lanes. The same API is available
on `TokenDecoder`. Loading the model does not choose a representative workload;
call preparation explicitly before serving:

```rust,ignore
use clumsy_transformer::decoder::PreparationCase;
use clumsy_tensor::{do_tuning, TuningLevel};

let cases = [PreparationCase {
    prompts: vec![prefill_tokens],
    prefill_chunk_size: std::num::NonZeroUsize::new(512).unwrap(),
    decode_steps: 2,
}];
let report = do_tuning(TuningLevel::Parameters, || {
    model.prepare_inference(&cases)
}).await?;
```

Prompts contain real validated token IDs. Feedback uses the preceding logits'
greedy token; EOS does not shorten this fixed preparation workload. A single
lane uses the generated-token route. Multi-lane feedback follows the ordinary
batched route and is reported separately; it does not qualify Qwen/Gemma's
single-lane generated replay. Use at least two feedback steps to exercise a new
graph's preparation and a subsequent eligible replay.

Preparation inherits the current tuning policy and optional
[model profile](../kernels/autotune.md#model-input-coordinate-profiles).
Supply `ModelLoadOptions { tuning_profile: Some(profile.clone()), ..Default::default() }`
when loading to retain the profile through ordinary Auto forward calls, sessions
and generator steps. Loading under `without_tuning` still attaches that explicit
profile; it does not request measurements. Direct `TokenDecoder` users can enter
`profile.context().scope(...)` around preparation instead.
With a profile, each actual prefill chunk/feedback step carries its phase,
new-token extent, batch and existing per-lane KV context. Uniform new-token
lengths provide a scalar input coordinate; ragged steps retain their full lane
facts without inventing a sum or inheriting an unrelated scalar coordinate.
These descriptive decoder-owned facts report exact-family outcomes. Independently,
eligible packed operations can use the profile's bounded actual-row bank. A
root-coordinate prediction requires a proven relationship such as a bound native
`AxisSweep` or the SmolLM3 owner contract below. The helper does not infer a
full-transformer shape graph or use total token count for every operation.

### Shared token tuning

`TokenDecoder` enters one tuning boundary around each validated model execution.
It passes borrowed `TokenWorkload` metadata to `TokenModel::tuning`: route, logits
selection and one `TokenLane` per physical lane. As in `PreparationStep::lanes`,
`lane.shape` holds the role, committed context length and appended token count;
`lane.lane` and `lane.conditioned` identify the binding and prepared input.
Supplied one-token prompt tails remain distinct from generated feedback. These
facts do not require an observer or inherit its sampling limits. Preparation
and drafted rounds stay out of production traffic observations.

The default `ModelTuning::Automatic` uses eligible packed operations' actual M.
For a model that concatenates ragged queries, intermediate products can have
M equal to the sum of query lengths, while a last-logit head has M equal to the
number of lanes. The numerical family computes each coordinate from the actual
invocation. A new model therefore needs no projection declarations to use this
fallback. Retain a `ModelProfile` at construction and explicitly prepare chosen
cases under `do_tuning`; ordinary serving never starts a timing search by itself.

Override the hook only for a proven specialization or opt-out. Return
`ModelTuning::Workload(&retained_profile, extent)` when the model's checked
contract applies, or `ModelTuning::Automatic` to use the common fallback.
[SmolLM3's hook](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/smollm/smollm3.rs) uses its
retained initial-prefill binding in this way.

The hook is metadata-only: construct retained bindings when loading the model,
and perform no I/O, profiling search or profile allocation in it.
`ModelTuning::Exact` disables the automatic sparse fallback for that boundary;
explicit caller operation/root profiles and ordinary exact/heuristic selection
remain valid. Nested boundaries choose their own policy and restore the parent
on completion, error or cancellation. These choices do not override the current
`without_tuning` policy; explicit nested `do_tuning` scopes retain their existing
precedence. Existing explicit operation/root precedence is preserved.

Auto's fresh-state `forward` and `forward_prepared` use the same hook with route
`Forward`, supplied input and context zero. They retain their autograd behavior
and allocate no decoder state for the hook. Raw concrete model forwards do not
enter this decoder/Auto hook; retained module contexts still provide ordinary
actual-M selection. Cached inference retains its existing `no_grad` and
transactional state publication.

The actual-M bank is limited to 64 fixed signatures and 16 measured extents per
signature; see [model profiles](../kernels/autotune.md#automatic-operation-rows)
for eviction and report semantics. This does not expand graph replay coverage:
single-stream capture/replay and existing eager fallbacks keep their contracts.

Sparse predictions can cross a vector/matrix algorithm transition. Those packed
recipes retain their existing scaling and accumulation contracts, so bypass is
not a universal numerical reference for a different selected recipe. Validate
recipes against their matching packed arithmetic and qualify model outputs for
the intended workload; see [packed selection](../kernels/packed-ggml.md#packing-timing-and-reuse).
Anchors near a transition also matter for latency: the nearest measured row
extent does not establish the fastest recipe at an unseen extent.

### Sparse initial prefill

Resident SmolLM3 with its concrete built-in MLP and an attached model profile
retains one automatic workload for single-lane initial text prefill. It applies
when committed context is zero, more than one token is supplied, and the call
requests `Logits::Last`. The configured lane capacity can be greater than one.
Preparation, direct Auto append/session calls and ordinary generator prefill
reach the same retained binding.

The model owns the relationship between executed token count Q and the rows of
its q/k/v/o and gate/up/down projections: each has M=Q. This declaration follows
embedding lookup, normalization, attention's restored row count and residuals;
it is not a claim that the whole transformer was shape-traced. The LM head stays
outside the root binding because last-logit selection reduces it to one row;
an eligible packed head can use its own actual-M profile. Native
packed dispatch still verifies the actual rank, row count, layout, format and
resource compatibility before executing a suggested recipe. Dense and other
unsupported operations keep their ordinary selectors.

Choose valid representative prompts within the decoder's capacity. For example,
prepare 32 and 512 tokens under `do_tuning(TuningLevel::Plans, ...)`, with
a 512-token prefill chunk and `decode_steps: 0`, then serve a fresh 100-token
prompt under ordinary Heuristic policy. Its packed selections can use the
retained anchor recipes, preparing actual 100-token arguments without a new
tuning measurement. Sparse prediction is best effort; anchors can miss an
algorithm transition, so compare held-out lengths with explicit actual-shape
search and real eager-prefill latency.

Later prompt chunks, prefix reuse with nonzero context, multi-lane or mixed
batches, one-token inputs, `Logits::All`, streamed weights and custom MLP recipes
do not enter this root binding. Their eligible packed operations use actual-M
profiles. Existing eager execution and native replay retain their ordinary
behavior. An explicit caller workload for the same model
takes precedence over an automatic one; unsupported boundaries suspend inherited
automatic coordinates. An explicit packed-operation profile keeps its existing
priority. Preparation's descriptive step scopes continue to identify its actual
step, replacing any inherited outer coordinate.

Automatic per-point diagnostics retain the first 64 distinct root extents;
later lengths still select using their actual Q and update aggregate model
counters. They are not rolling workload telemetry. Measured observations remain
separate and grow only when explicit preparation/retuning requests a real search;
the caller controls that preparation budget. Normal Heuristic serving adds no
measured anchors. `PackedProfileReport::last` exposes the actual last recipe and
its provenance without relabelling a prediction as a measurement.

The runnable example creates deterministic Q8_0 weights, prepares the two lengths
and invokes the ordinary generator. It passes canonical weight names and an
explicit SmolLM3 configuration to `AutoTransformerModel::from_archive`, using
`GgufArchive::into_inference_weight_source` for the existing packed inference
policy. The logical weights remain BF16 while eligible products use physical
GGML scales. This does not add automatic SmolLM3 GGUF architecture detection;
ordinary native archives requesting BF16 reconstruction keep their decoded path.
The example needs no checkpoint download:

```sh
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' \
  cargo run --locked --release -p clumsy-transformer --no-default-features \
  --features cuda,ggml --example sparse_prefill
```

Supply matching images with `CLUMSY_KERNEL_IMAGES` when they are not embedded.
CPU (`CLUMSY_DEVICE=cpu`, `--features ggml`) exercises the same owner/scope path
without native tuning or prediction. This initialized fixture is for numerical
and integration checks, not a trained-model throughput claim.

### Preparation lifetime and replay

The helper validates all cases before mutation and invalidates the old native
executable before running them. An eligible new signature goes through the
existing eager forward, where tuning may measure, followed by resource recording
and command capture, where measurement is suppressed. Subsequent compatible
decode launches the recorded executable directly. Normal enabled Heuristic
execution can reuse the warmed exact winners; explicit bypass remains effective.

Temporary requests are reset on success, failure and cancellation. They never
publish reusable prefixes, and existing unused prefixes are protected during
preparation. Other request state and loaded weights remain in place. If the
remaining resident capacity cannot hold the temporary workload, preparation
returns the normal capacity error rather than evicting protected prefixes.

The report separates prefill batches, generated/batched feedback and actual
native captures/replays. The tuning profile separately reports measured, reused,
predicted, heuristic and unenrolled selections. A successful preparation can
therefore honestly report eager-only execution or operations without alternatives.
Dense BF16/F16, unary, reduction and DATA work does not become tunable merely
because it ran inside a model scope.

After later eager retuning, `model.invalidate_replay()` discards only captured
execution; requests, prefixes and parameters remain owned by the model. Calling
preparation performs this invalidation itself. Existing graphs do not consult
Tensor tuning records during replay, so clearing a tuning cache or toggling replay
alone cannot update their recorded choices. Only the final compatible graph is
retained; this API does not create a graph bank for every prepared case.

The self-contained example creates a tiny initialized SmolLM3 and exercises
preparation followed by normal generated-token serving:

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-transformer \
  --no-default-features --example prepare_inference
```

For native execution, use release mode, `--features cuda,fastrace` or
`--features hip,fastrace`, the corresponding `CLUMSY_DEVICE`, and current model
support images through `CLUMSY_KERNEL_IMAGES` when they are not embedded. The
fixture is untrained; it verifies lifecycle and selection behavior, not language
quality or a full-model speedup.

## Observe workloads for later preparation

`decoder::workload::WorkloadObserver` is an optional local handle attached with
`TokenDecoder::set_workload_observer`, `ContinuousBatcher::set_workload_observer`
or `AutoTransformerModel::set_workload_observer`. Keep a clone to take snapshots
outside serving. Auto conversion into a generator retains the attached decoder.
This is independent of `ModelProfile` and tuning effort: even `without_tuning`
can collect traffic when an observer is explicitly attached.

Collection records one successful committed append, including capture and replay.
Failed or cancelled pre-commit work is excluded, and a pending-logit readback
retry does not add another append. A committed append still counts if sampling
later fails or the request is cancelled. Input-token totals are therefore not
emitted-token totals. Preparation and capture-internal forwards are excluded.
Full Auto forwards have a separate outer success boundary. Benchmarks that
should not affect traffic must leave collection detached.

Each sample retains the actual ordered per-lane `(role, context, new_tokens)`
combination, route, logits mode and whether input is conditioned. A one-token
prompt tail remains supplied work; generated lanes in a mixed batch keep their
individual roles. Context is the committed length after prefix reuse and before
the append. Eager, capture and replay counts are distinct; they do not claim that
an operation was measured or that every model supports native replay. No token
IDs, prompt text, lane IDs, tensors or KV contents are retained.

The default policy retains at most 64 joint buckets with at most 16 lanes each,
samples every append, and halves bucket counts every 4096 successful appends.
Context and query lengths are bucketed by powers of two, with zero distinct.
The representative is the latest **actual** joint shape in its bucket. Counts
are decayed sampled frequencies, not exact per-shape lifetime frequencies. When
full, the least frequent bucket is replaced; eviction counts expose this loss.
Oversized lane vectors or shapes beyond the configured context are counted as
omitted, never truncated into a different batch. Lifetime append/input-token
totals remain separate. Configurable hard limits are 256 entries and 64 lanes;
a sampling stride can reduce updates but may alias periodic traffic.

Snapshot and JSON serialization are explicit and do not run in the append path.
Restore with `WorkloadObserver::from_json(expected_identity, expected_policy,
json)`, which checks the schema, policy, geometry and a 2 MiB input limit.
`WorkloadIdentity` includes decoder lane/context/page dimensions and an
application-supplied key for the resolved model, weight/KV formats and runtime
preferences. Update that key when those inputs change; a filename or directory
basename alone is insufficient. Store snapshots as a separate sidecar alongside
runtime preferences if persistence is wanted. There is no automatic CLI/server
collection or saving. No model-file scans or content hashes run per step.

`snapshot.plan(PreparationBudget { ... })` orders retained buckets by recent
sample frequency and applies case, lane, total input-token and prefill-chunk
limits before requesting prompt buffers. The plan retains paired shapes and
reports unsupported and budget-skipped entries separately. It can reproduce:

- Initial supplied prefill with zero context, `Last` logits and no conditioning,
  including unequal prompt lengths, in one batch with the observed queries.
- Generated feedback with one new token per lane and positive contexts,
  including unequal histories. Fresh caller-provided prompts build those exact
  contexts, then one ordinary generated/batched feedback step runs.

Mixed roles, supplied continuation, full forwards, `All` logits and conditioned
inputs remain observable but cannot be lowered by the current `PreparationCase`
interface. They are skipped explicitly. `plan.materialize(...)` requires fresh
model-valid inputs of the requested lengths; it never reconstructs user prompts.
Pass those cases to the existing `prepare_inference` under explicit tuning effort.
The normal vocabulary, live-cache and resource guards still apply. A token-work
budget bounds input work, not elapsed time or exact KV bytes. One selected decode
step does not by itself exercise a second replay; extra warmup needs its own
explicit budget. Empty history or no representable cases requires caller-selected
seed cases.

Use `snapshot.plan_with_seeds(budget, seeds, Some(SeedReservation { max_cases,
max_tokens }))` to prioritize explicit coverage experiments within the same total
budget. The caps are `NonZeroUsize` and `NonZeroU64`, respectively. Pass `None`
to measure seed coverage without giving seeds priority.
Seeds are complete `WorkloadShape` values, visited in caller order; no
operation M is implicitly converted to model Q. Both reservation caps must fit
the global budget. Unused reserved capacity is available to observed entries.
After the priority pass, observations fill remaining capacity in frequency
order. They may independently cover more seed targets than the reservation.

Seed input is bounded to 256 shapes and 64 lanes per shape, with decoder identity
and preparation limits still enforced. Exact duplicate shapes are merged,
preserving ordered lane roles and context/query pairings. Q=8 and Q=9 remain
different experiments even when traffic collection groups them into the same
logarithmic bucket. A seed also present in observations executes once and retains
its real bucket counts. `PlannedWorkload::origin` distinguishes `Observed`,
`Seed` and `ObservedAndSeed`; seed-only counts are zero. The snapshot is unchanged.
`plan.seeds` reports unique covered, unsupported and budget-skipped targets plus
duplicate inputs, separately from observed-entry accounting.

Malformed seed geometry returns an error. Valid but unsupported routes keep the
same explicit exclusions as observed workloads. In particular, single-lane
generated feedback must use `Generated`, and multiple generated lanes use
`Append`, matching preparation's actual routes. Initial queries that exceed the
chunk limit are skipped, not split into a different experiment. The token budget
charges full prompt construction and one feedback token per decode lane.

[Profile refinement suggestions](../kernels/autotune.md#bounded-refinement) can
identify useful operation experiments, but mapping those to model inputs needs
a known coordinate relationship. Single-lane `Last` prefill prepares the head
only at M=1, regardless of prompt length. A fresh `forward(..., Logits::All)`
under explicit tuning can prepare larger head M where the model supports it;
that remains a separate experiment outside this text preparation planner.

Observations cannot select a winner, bypass recipe compatibility, retune serving
or mutate an active graph. They only choose later explicit experiments. Collection
does no filesystem I/O, device synchronization, measurement or graph capture.
It uses bounded host comparisons; warm bucket hits reuse their lane storage.

The self-contained example observes two unequal contexts, restores a snapshot,
adds one explicit seed, and checks preparation without feeding it back into
traffic:

```sh
CLUMSY_DEVICE=cpu cargo run --locked --release -p clumsy-transformer \
  --no-default-features --example workload_observations
```

## Runnable checks and source

### Ragged quality check

The model-agnostic `auto_ppl --ragged` mode compares independently evaluated
windows with packed lanes through the same Auto model and loaded BF16 weights.
It supports SmolLM3, Qwen3.5 and Gemma4 text. For example, with current HIP images:

```sh
CLUMSY_DEVICE='hip(0)' CLUMSY_KERNEL_IMAGES=/path/to/current/gfx1201-images \
cargo run --locked --release -p clumsy-transformer --no-default-features \
  --features hipblaslt,ggml,parquet --example auto_ppl -- \
  /path/to/model --ragged /path/to/test.parquet /path/to/new-report.json \
  4096 512 256 64 2
```

The final arguments are targets, context, stride, scoring chunk and lane count.
The report must not already exist. Both arms use eager execution and BF16 KV;
the single-lane control uses the same allocated cache and model as the packed arm.
Each target is scored once, with unchanged overlap context and an unscored BOS
per Gemma window. Different prefix lengths and final chunks exercise unequal
histories and mixed prefill/scoring batches. Use chunk `1` for token-at-a-time
decode; larger chunks qualify cached chunk execution instead.

Acceptance is packed PPL no more than 1.5% above the single-lane control. Reports
include exact token IDs, windows, per-window losses and lane counts. An HF quality
comparison additionally needs the same checkpoint, tokens, windows, BOS and
scoring schedule on the identified reference backend. This bounded probe does
not replace lane-isolation/reset tests or establish throughput or full-corpus quality.

### Other checks

The [local decode example](transformers.md#run-a-local-numerical-model) exercises
prefill and cached appends without a download. The
[paged tensor example](../tensors/paged-attention.md#run-a-complete-example)
shows physical page mappings without a model.

Sources: `clumsy-transformer/src/decoder.rs`,
`src/decoder/state.rs`, `src/decoder/generation.rs`, and
`clumsy-inference/src/server/engine.rs`.
The decoder-state tests cover accounting and failed/cancelled publication.
Small-model tests cover reset, batching and shared-prefix/branch preservation;
these are separate from full-model accuracy and performance.
