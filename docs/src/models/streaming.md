# Streaming and memory budgets

For bounded concurrent member reads and shared pending loads, use
[concurrent weight loading](concurrent-loading.md). It shares the residency and
admission rules below; the ordinary route requires no file runtime, while model
calls still use the unified async API.

A logical model can have more stored weights than its device cache can hold.
Select `Residency::Streamed` explicitly; an absent weight is data in a source, not
an executable allocation.

| Policy | Loading and eviction |
| --- | --- |
| `resident` | Explicitly materialized; protected from eviction. |
| `deferred` | Loaded on first acquisition, then protected; eventual footprint is reserved. |
| `streamed` | Loaded on demand; completed, unused replicas are eligible for byte-budgeted LRU eviction. |

Resolution checks that protected state plus any indivisible group fits. Admission
reserves every missing member together. It never evicts a needed member to finish
loading another member of the same group.

## Separate memory accounts

Weight budgets cover unique physical replicas per owner. A canonical weight shared
by two groups on one owner counts once; copies on two owners count twice.
`host_cache_bytes` separately limits immutable retained source bytes. Zero means
read from the archive on demand. Transfer slots, activations, metadata, workspace,
native runtime allocations, and driver overhead need separate headroom.
Decoder KV/recurrent state has its own [capacity configuration](decoding.md#allocate-capacity-at-construction).
Weight packing, weight quantization and [KV encoding](../tensors/turboquant.md)
are separate decisions.

The logical cache returns completed backing to `TensorPool` for reuse. Active
leases and escaped Tensor views remain accounted and cannot be recycled. If they
leave insufficient capacity, acquisition returns an error without partial eviction
or unbounded allocation. Forgetting a lease can keep capacity occupied indefinitely.

## Fixed-capacity weight blocks

Set `PlacementProfile::weight_blocks` to pack complete source tensors into separately
allocated, reusable blocks. `None` preserves individual weight allocations.

```rust
use clumsy_nn::{PlacementProfile, Residency, WeightBlocks};
use std::num::NonZeroU64;
let profile = PlacementProfile {
    weight_blocks: Some(WeightBlocks::Fixed(NonZeroU64::new(256 << 20).unwrap())),
    default_residency: Residency::Streamed,
    ..Default::default()
};
```

Packing follows group declaration order and never splits an individual tensor.
A group that fits one block starts a new block rather than spilling merely to fill
the previous tail. Larger groups can occupy multiple blocks; a tensor larger than
the block limit keeps a dedicated exact-size allocation. Owners and residency classes
are kept separate. Canonical aliases use one slot per execution owner.

Dense and registered encoded representations can share a block. Each leaf starts
at a multiple of `max(16, representation alignment)` bytes, retains its own dtype,
encoding, shape and decode precision, and is an ordinary contiguous tensor.
Padding does not become a tensor stride. Encoded headers/scales and restricted
scalar representations are validated before publication. Leaf storage exposes
only that representation's byte extent, while retaining the complete block.
The shared backing is read-only; this is not a mutable training arena.
Packed imports currently require little-endian CPU/CUDA/HIP owners.

The cache reserves, loads, accounts for, and evicts physical blocks. Loading one
member also loads the other members of its block. Full allocation capacity counts
toward the device budget. Host retention and native uploads use only the populated
extent, including necessary inter-member alignment. Native imports zero the unused
tail on the device. Dynamic provider staging instead accounts for the full block
in [resource preflight](resource-preflight.md#host-and-loading-policy).
Resolution checks these physical footprints before reading payload. Use
`Placement::report().blocks` to inspect capacities, `payload_bytes` and canonical member offsets.
An escaped leaf keeps its whole block unavailable for reuse. After all views are
released and submitted GPU work completes, `TensorPool` can reuse an equal-capacity
allocation for different weights without reallocating the device buffer.

Block capacity is a fragmentation/locality choice, not a PCIe transfer size or an
automatically tuned throughput optimum. For example, a caller may choose roughly
one sixteenth of its **weight budget**, leaving separate activation/runtime
headroom. This does not guarantee sixteen allocations will be available on a
fragmented device, and oversize dedicated weights still need to fit. For bounded
uploads independent of block capacity, use `WeightLoader` staging slots; ordinary
loading uses whole-block scratch.

## Whole-layer rolling and selective residency

Qwen3.5 rolling through Auto or the typed loader keeps embedding, final normalization,
output head and other non-layer weights resident on its model owner. Its unit is
a whole decoder layer, including norms, attention/DeltaNet and MLP. Smol's Auto
budgeted path below additionally declares attention/MLP stages and permits
explicit CPU embedding/head placement. MoE uses a complete expert as its minimum
unit and keeps the non-expert backbone resident. Transfer chunks may be smaller
than an executable unit; execution still waits for that complete unit.

`Placement::resolve_rolling(profile, ordered_groups, slots, lengths)` uses explicit
model order, not group-name sorting. It subtracts the resident/protected base from
the weight budget, divides the remainder by the GPU slot count, and selects the
first whole-layer cluster length that fits. Preferences must decrease to one.
At least two slots are required; typed Qwen defaults to four and the server to two.
An insufficient budget fails before payload reads, without spilling the backbone.
Slot allowance is a ceiling, not an allocation or host-payload size.

The compact planner packs within each independent cluster and never into the next
cluster's tail. Canonical shared backings are not duplicated. This schedule chooses
its own compact extents; leave `profile.weight_blocks` unset when resolving
clusters. Rolling and budgeted layouts give private cluster blocks
the largest selected capacity among units with the same shared-backing footprint.
Different layer kinds can reuse allocations without matching tensor shapes.
Canonical shared blocks remain separate and unpadded. Full capacity counts
against admission; source reads, host retention and uploads use populated extents.

Select `resolve_clusters(profile, explicit_windows)` for explicit selective swaps
or independent experts. Unlisted streamed groups remain independent units.
Admission evicts eligible whole units using the same byte-accounted LRU owner.
Only explicitly selected next work is prefetched; no routing prediction is added.

`plan.run(input, wrap, forward)` uses the placement's configured `WeightLoader`
to schedule complete clusters. It retains their leases around
the existing layer operations, with one completion boundary per cluster.
It primes one next preparation before current compute, then polls both.
Advancement waits for current completion and next readiness. `wrap` warms the first
cluster during the last for a subsequent pass. One-expert demand still progresses
when there is insufficient space to overlap. Do not trim after every layer on this
path: completed clusters remain reusable until admission needs their slots.

Qwen exposes this through `Model::load_rolling` using the archive's shared file keys
on Clumsy's owned local runtime; no file-I/O argument is needed. See the
[runtime guide](../runtime/index.md) for executor integration.
`RollingOptions::new(host_budget)` defaults to compact pinned host weights and
four GPU slots. Set `options.source = WeightSource::Disk` for bounded disk
streaming. `options.loading` defaults to two 8 MiB transfer slots independently of
`options.slots`. Leave `options.kv_format` unset for the same attention-cache
default as resident Qwen; select `Some(KvFormat::Bf16)` for a dense reference
comparison. Neither setting changes the recurrent state. Qwen derives four-,
two- or one-layer windows from `layer_types` and available capacity.
`streaming_report()` reports the resolved base, host payload and clusters.
Both GPU completion modes
retain the rolling scheduler and its prefetch/transfer APIs. Blocking completion
can reduce overlap while preserving the same budgets and loading path.

### Diagnostic forwards and perplexity

Use Qwen3.5 whole-layer rolling when the checkpoint exceeds the GPU weight budget
and you need the model's outputs rather than fast generation. For example, you
can collect reference logits or check decoder state using the original BF16
weights without quantizing them.

In single-sequence decode, each new token needs another pass through the layers.
Evicted weights must cross the host-to-GPU link again, even from pinned RAM.
Prefetch can hide some copy time but cannot remove that traffic. Prefer a
checkpoint that stays resident when interactive decode speed matters.

Teacher-forced perplexity (PPL) is a better fit: the corpus supplies the tokens,
so one forward pass can score several next-token predictions with the same layer
uploads. In the [paired PPL example](quantized-models.md#resident-qwen35-and-gemma4-weights),
set `CLUMSY_PPL_BASELINE_WEIGHT_BUDGET` to a GPU weight budget in bytes to roll
the Qwen3.5 BF16 reference from pinned host memory. The quantized candidate
stays resident; the comparison measures quality, not decode throughput.

## Budgeted Auto loading and executable subgroups

SmolLM3 and Qwen3.5 text inference accept `ModelLoadOptions::weight_streaming`:

```rust
use clumsy_transformer::{ModelLoadOptions, WeightSource, WeightStreaming};
use clumsy_transformer::decoder::DecoderConfig;

let options = ModelLoadOptions {
    lanes: Some(DecoderConfig { max_seq_len: 4096, ..Default::default() }),
    weight_streaming: Some(WeightStreaming {
        budget_bytes: 1 << 30,
        slots: 2,
        source: WeightSource::Disk,
    }),
    ..Default::default()
};
```

Pass these options and the GPU owner to `load_with_options` or the pretrained
options API. The hard weight limit belongs to the default owner; it does not
constrain total process RAM. Qwen uses the whole-layer policy above on one device.
Start from a resident placement profile. For SmolLM3, you can additionally set
`placement: "model.embed_tokens=cpu".into()` to keep the tied embedding/head as
one canonical CPU weight, charged separately.

The shared `StreamingUnit` hierarchy describes ordered executable groups and
sequences. `resolve_budgeted` subtracts protected weights, divides the remaining
budget among at least two slots, and greedily packs consecutive fitting whole
units. If a unit is too large it descends through declared children. Smol declares
attention and MLP leaves; an oversized indivisible leaf reports its path,
capacity requirement, available allowance and minimum required weight budget.
The loader never invents an executable tensor slice.

The SmolLM3-3B BF16 example fits three approximately 149 MiB layers per slot:
two approximately 447 MiB slots plus the final norm fit below a 1 GiB GPU weight
ceiling. The CPU embedding/head, KV, staging and temporary work remain separate.
For asymmetric layers such as `[Delta, Delta]` and `[Delta, Attention]`, reusable
capacity is the larger selected extent; padding creates no extra source payload.

`WeightSource::Pinned { budget }` requires the complete compact source to fit
its explicit host limit. Disk mode retains no persistent source cache and uses
bounded transfer slots; ordinary reads can still use OS page cache. These source
modes do not silently fall back. The shared Auto loader configures two 16 MiB
host slots per used owner; this staging budget is separate from GPU weight slots.

Streaming requires eager text inference without adapters, image input or
drafting. Automatic head selection skips attached heads. Smol's decoder groups
share one execution owner. Resident packing's `weight_block_bytes` does not size
these slots. See the [CLI recipe](../inference/serving.md#budgeted-text-weights)
and [placement limits](../inference/limitations.md#weight-loading-and-placement).

## Completion and failures

Placement requires a blocking drain for cancellation and atomic cache reuse:
CPU, CUDA, HIP or native WGPU. A browser queue needs another event-loop turn
and cannot provide this guarantee.

Use `Placement::execute(&device, future)` to run with all groups leased on one
owner. It completes submitted work even when the future returns an error.
For native stream capture or interleaved work, `Placement::prepare_execution(&device)`
holds the same leases until `PreparedExecution::finish` completes the owner once.
Nested group calls reuse those leases. Dropping an unfinished scope drains the
owner before release. Failed completion leaves the placement failed and the
backing protected from reuse. `WeightLoader::prepare_cluster` returns the same
`PreparedExecution` for a cluster.
Loading and completion must stay outside native capture; this scope does not
select inference, gradient recording or permanent residency.

Keeping graph allocations alive is separate from keeping their contents ready.
A future rolling replay must finish each slot's prior readers before replacing
its contents and make the next weights ready before launch. Stable addresses
alone do not provide those dependencies. [Decode replay](decoding.md#native-decode-replay)
requires resident, single-device inference; it does not capture rolling weights or backward.

A group becomes ready only after all required members have been loaded and their
representations validated. A failure publishes no partially ready group. Explicit
trim and release report completion failures; uncertain native storage is retained
rather than returned to an idle pool.

Clean immutable replicas can be evicted without downloading them: the archive or
retained host copy remains authoritative. Mutable runtime state cannot use this
policy without a writeback/version contract. Model source files must remain the
same generation throughout use.

Protected [resident training](../training/resident-models.md) uses one authoritative
mutable store rather than the immutable eviction/reload path. Streamed groups
reject tracked execution; keeping a graph alive must not silently turn an
evictable cache into an unbudgeted training store.

## Packed expert ranges

`Placement::declare_leading_region` binds a contiguous leading-axis slice to a
logical name before construction. It validates shape, physical extent, and encoded
block boundaries, and rejects a source that holds a
[part of a larger value](../training/optimizers.md#values-held-in-parts).
Only that selected range is loaded. Strided or interleaved
formats need an explicit packing/decoding path; a logical slice is not always one
file interval.

## Observing and controlling residency

Use `Placement::stats`, `cache_entries`, and `trim_evictable` to inspect bytes and
release completed, unprotected replicas synchronously. The figures track logical
and physical allocations, not total RSS or total VRAM.

Runnable consumers: [streamed_experts.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/streamed_experts.rs) and
[routed_experts.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/routed_experts.rs). Ordinary acquisition awaits the direct
loading path; concurrent pending loads and explicit selected-expert read-ahead use
the optional loader rather than changing the cache policy automatically.
Bounded export is available even while all device replicas are absent; see
[saving](saving.md).
