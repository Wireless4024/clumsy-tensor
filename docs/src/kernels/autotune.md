# Shared autotuning

`clumsy-kernels` exposes typed operation selection behind its host `autotune`
feature. This feature requires no CUDA/HIP driver or SDK. The native backend
features enable it automatically and supply concrete event measurement adapters.
Selection remains typed from the family through preparation and execution.

## Scope and bypass

Tensor's default policy is `TuningPolicy::Enabled(TuningLevel::Heuristic)`.
It can reuse a saved winner; on a miss it selects the first eligible heuristic
candidate. An enabled scope requests more search effort:

```rust,ignore
use clumsy_tensor::{do_tuning, without_tuning, TuningLevel};

let tuned = do_tuning(TuningLevel::Plans, || model.forward(&tokens)).await?;
let ordinary = without_tuning(|| model.forward(&tokens)).await?;
```

`without_tuning` selects `TuningPolicy::Bypass`. Enrolled operations branch before
accessing their tuning bucket, preparing directly through the family's ordinary
preparation path. This avoids tuning keys, candidate vectors, registry and disk
access, executable fingerprinting and timing setup. The operation still prepares
its ordinary kernel, binds current arguments and retains the normal ownership
guards. Cached winners are neither read nor changed.

Both scopes follow the polled future and restore the outer policy on return,
suspension, cancellation or unwind. Nested scopes temporarily override the outer
policy. Tensor capture reduces enabled effort to Heuristic and preserves bypass;
native resource recording and command capture independently disable measurement.
Tensor enrolls native binary maps, [dense matrix products](#dense-matrix-products), native
[packed GGML products](packed-ggml.md) and
[WGPU BF16 RMSNorm on SPIR-V](../backends/wgpu.md#bf16-rmsnorm-tuning).

`CLUMSY_KERNEL_AUTOTUNE_EFFORT=0` retains cache reuse. It does not request bypass.
`TuningLevel::from_env()` reads effort but does not install a Tensor scope.

## Dense matrix products

On CUDA and HIP, vendor selection still runs first. If it declines,
Clumsy can tune [dense GEMM](alu-gemm.md) for F16, BF16 (including a fused
column bias), raw FP8 and explicitly permitted TF32 on images that support it.
Full F32, F64, scaled and weight-only FP8 do not enter this search.

```rust,ignore
let result = do_tuning(TuningLevel::Plans, || a.matmul(&b, None)).await?;
let next = a.matmul(&b, None).await?; // reuse the recipe, with current data
```

`Heuristic` reuses an eligible winner or uses the ordinary selector without
timing. `Plans` tries up to three distinct recipes, starting with that
selector's choice and keeping a direct alternative to a split. For F16
and BF16 with F32 sums, it keeps a compact masked fallback and uses any
remaining slots for eligible packet tiles, starting with 64×64, before
other general tiles. `Parameters` tries the full eligible menu for the
requested arithmetic. Only `Fast` can change K order
with GEMV or [BF16 split K](alu-gemm.md#split-k-for-bf16). Event timing
includes both the partial sums and the finish. Each trial overwrites the
same fresh output; the winner runs last.

Within a device and NN image, reuse requires matching dimensions, strides,
batch axes, operand alignment, bias layout, dtypes and arithmetic policy.
The record holds an entry name and, for a split, the worker width and plane
count. The host matches these against typed choices for the current views
and checks launch resources and scratch again. Recording or capturing a
graph never starts a search or grows the split workspace.

## Binary mapping recipes

Native Tensor binary arithmetic, extrema and comparisons use
`binary_tuning::BinaryImpl<T, Op>`. Their ordinary contiguous, inline-strided
and full-width strided entries remain the heuristic and bypass behavior.
The serialized operation configuration is part of the key: division policy
and rounding cannot reuse each other's records. Keys also include input/output
dtype, normalized traversal, layout role, work counts and effective-address
alignment. They contain no allocation identity or device pointers.

| Effort | Available choices |
| --- | --- |
| Heuristic | Reuse an eligible winner, otherwise the ordinary three-role selector |
| Plans | Ordinary, scalar workgroup sizes 128/256 with a cap of four workgroups per compute unit, inline grid-stride schedules with one/two values per work-item, and eligible 16-byte packets |
| Parameters | Plans plus scalar workgroup size 256 with caps of 16/32 workgroups per compute unit and size 512 with a cap of four |

Workgroup sizes are preferences; queried device/function limits and small work
can shrink them. Scalar presets apply
to the contiguous and general strided bodies. The ordinary inline entry has a
fixed two-value tile and keeps its full coverage; its separate grid-stride
entries implement capped coverage explicitly.

Packet eligibility is checked against the current bound addresses, equal stored
input/output widths, supported memory capabilities and the prepared layout
proof. A width-changing comparison, unsupported layout or misaligned origin
rejects the packet candidate. Packet IO evaluates the operation's scalar lanes,
preserving its numerical policy rather than enabling custom packed arithmetic.
Unsupported choices and missing optional exports are rejected before submission.

Tensor retains each typed binary cache in a generated signature slot on its
execution owner. Warm dispatch indexes that slot; it does not rediscover the
module or family. The slot array is created only for enabled tuning, and its
indices are never saved to disk. Prepared candidates retain validated native
entry handles and rebind current buffers on every invocation. Repeated search
overwrites one disjoint output; metadata and input/output guards stay live.

New device entries use `_inline_grid_stride1`, `_inline_grid_stride2` and,
where supported, `_packet128` suffixes. Rebuild the selected BINARY image to
make these choices available. Operation/dtype selectors include the matching
variants; the ordinary argument packet and three-entry `BinaryKernel::KERNELS`
array are unchanged. The [binary leaf](https://github.com/Wireless4024/clumsy-tensor/tree/main/clumsy-kernels/binary)
owns eligibility and shared CPU/CUDA/HIP execution. CPU Tensor execution and
dynamic providers keep their existing paths.

## Family and measurement contracts

Implement `autotune::AutotunableImpl` for a serializable configuration type.
The family supplies:

- An exact key that includes the operation's selection-relevant shape, layout,
  dtype and policy facts, plus a versioned `CACHE_FAMILY` name for persistence.
- `heuristic`, which prepares the ordinary fallback without constructing tuning
  keys or candidate vectors. Keep fixed fallback choices in an array or iterator.
- `candidates`, which enumerates distinct configurations allowed at each enabled
  search effort, and `prepare`, which checks eligibility and binds current buffers.
  `candidates` leaves out a configuration that does not apply and `prepare`
  returns `None` for one; an error from either ends the search and reaches the
  caller instead of shortening the menu.
- `run`, which executes the complete operation repeatably, including resets and
  reductions. Repeated trials must not accumulate unintended state.

`TuningCache<I>::execute(runtime, args, options, measurement)` owns the existing
search schedule: four total untimed warmups, a pilot for each surviving candidate,
then three shuffled timing rounds. The median time selects the winner; the
incumbent wins a tie. The selected operation runs last. Preparation and scratch
allocation remain outside timed batches; only one candidate's scratch is live
at a time. Cache entries contain configurations and searched effort, never
invocation pointers, prepared handles or scratch.

For a retained dispatch, `TuningCache<I>::prepare` performs the same selection
but returns the choice and its current bindings instead of running it last.
A cache hit or heuristic selection does not dispatch. A measured search still
runs complete trials under the caller's grants.

The backend implements `Measurement<I>`. `is_available` reports whether the
current execution owner supports timing now; the scheduler asks only for effort
above Heuristic. `measure` executes the complete candidate for the requested
repeat count and returns mean milliseconds per run. It must use the same
execution owner and preserve the family's safety and completion contracts.

`NoMeasurement`, or an adapter returning `false`, reduces effective effort to
Heuristic before selection. A compatible higher-effort winner can still run.
A new selection records only Heuristic effort, so a later request with a timer
can perform the missing search. No new measured result is persisted without
measurement capability. A timer error propagates instead of installing a winner.

CUDA/HIP use `NativeMeasurement<B>` through
`ModuleRuntime::execute_tuned(&cache, args, TuningOptions::new(level))`. Their
event pair is created only for a measured batch. Other execution backends supply
their own adapter to the same core. For direct bypass, call
`execute_heuristic::<I>(runtime, args)` without enrolling a cache or constructing
measurement state.

The [backend SDK](../backends/dynamic.md#optional-tuning) passes invocation policy
through `PrepareOptions`. A registered provider can use this core after the
generic adapter recovers its concrete resources; providers without timers or
shader modules remain valid.

## Compatibility and persistence

At owner/module initialization, construct a `TuningNamespace` from a `BackendKey`,
logical module/variant name, compatibility bytes and executable-identity bytes.
Use deterministic, versioned identities that cover the participating code/ABI,
device capabilities and relevant policy. Runtime catalogue indices and allocation
addresses are not persistent identities. The tuner treats identity bytes as
opaque. Logical module names remain separate even when they share executable bytes.

`ModuleTuning::for_namespace(namespace).cache::<I>()` returns a typed family bucket
shared by compatible owners on this thread. Retain that bucket in the execution
owner so enabled dispatch does not repeat namespace or family discovery. Different
family types have separate buckets; another thread has a separate registry.
Native loaders memoize each image's fingerprint once per slot.

Disk storage is opt-in through `CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR`, observed when
the namespace is first enrolled. The layout is
`<dir>/v3/<backend compatibility hash>/<module>/<executable identity hash>/<family and exact-key hash>.<level>.json`.
Only completed nonzero-effort configuration records are saved. Loading verifies
the exact key and searched effort, tries deeper records first, and prepares the
choice against current invocation constraints. Missing, malformed or unwritable
storage leaves in-memory selection available. A publication failure logs its
path and cause once per process at warning level; it never fails a completed
operation. The `v3` namespace invalidates
earlier selection policies, including searches that omitted an inherited
profile recipe. Older records do not distinguish profiled from ordinary
searches, so all families retune once when requested. Old directories can be
removed. A bounded negative lookup remembers that no usable disk record was
found, including missing, invalid or unreadable records. Repeated predictions
then avoid filesystem probes without becoming exact winners or measurements.
Positive records remain ordinary recipes and are prepared against current
resources. If a disk recipe becomes ineligible and sparse prediction serves the
call, the key remains without an exact winner and disk loading can retry on the
next invocation. At Heuristic effort, ordinary fallback may instead retain a
heuristic record; subsequent calls follow normal cache reuse. Clear the bucket
to force another disk lookup in that case.

`TuningCache::clear()` releases exact records and negative lookup history,
preserving external profiles and their compatible bucket identity. It does not
remove disk files. Call it explicitly to observe records written by another
process; retiring a negative entry also permits a fresh read. There is no
per-invocation timestamp check or directory scan.

## Retention and diagnostics

Retention applies at the owner that allocates each kind of metadata:

| Owner | Default bound | Configuration and inspection |
| --- | --- | --- |
| Typed exact bucket | 1,024 records and 256 negative disk lookups | `TuningCache::set_limits(CacheLimits)` and `stats()` |
| Thread-local namespace registry | 32 idle namespaces | `ModuleTuning::set_idle_namespace_limit`, `namespace_stats`, `clear_unused_namespaces` |
| Generic sparse profile | 16 measured samples | `AxisProfile::set_sample_limit`, `stats`, `clear` |
| Model workload index | 16 partitions | `ModelProfile::with_workload_limits(WorkloadLimits)` and `stats()` |
| Model diagnostic points | 64 live points across all partitions and scope origins | The same construction-time `WorkloadLimits` |
| Model packed banks | 64 actual-row bindings; 16 root bindings per indexed partition | Model statistics and full reports |

Exact records retire lower effort first, then insertion age within an effort
class. A new heuristic can execute without being retained when all slots hold
deeper results. Negative lookups have a separate budget. Zero exact-record
capacity disables retention, not execution or best-effort disk persistence.
Hot cache hits do not update an LRU list.

Live module handles, typed cache handles and sparse profile tokens pin namespace
identity. Therefore the registry's total may exceed its **idle** bound; pinned
and idle state are distinguished in statistics. Enrollment collects idle
overflow; `clear_unused_namespaces()` releases every currently unused namespace.
A changed executable or compatibility identity still enrolls separately.

Model partitions retire in insertion order. Externally retained workload handles
remain usable, but re-registering a retired declaration can create a new indexed
workload. The point budget counts live allocations even in retired handles or
suspended scopes. Once full, selection keeps the actual coordinate and aggregate
coverage without allocating another point report. Construction group/site IDs
are never retired or renumbered. `ModelProfile::clear()` releases indexed runtime
data, resets aggregate selection counts and preserves those IDs; previously
retired external handles remain outside the index.

Sample retirement happens only after successful measurement and final execution.
It preserves the new sample, then retires lower-effort, more distant anchors;
this can retire an older deeper sample at another extent. Zero sample capacity
uses ordinary exact selection without forcing repeated searches for an absent
observation. `PackedRowProfile` also exposes `set_sample_limit`, `clear` and
`stats`, with the same sample policy.

Statistics are computed on request without cloning full observations. Byte
counts estimate known container storage, keys, strings and rankings, including
native packed/binary key heap payloads. They are not allocator measurements:
allocator bookkeeping and unreported generic payloads are excluded. Model bytes
cover indexed state, with live-point counts reported separately; externally held
retired handles and invocation resources are excluded. Shared exact caches are
reported by their own owner, not counted once per model binding. Family authors
can provide `key_heap_bytes` and `heap_bytes` for additional owned payloads.
Busy borrowed buckets are counted and omitted from registry byte/record totals.
Model workload-retirement and point-omission counters cover the model lifetime.
Binding/sample retirement totals cover the banks still indexed in that snapshot;
those histories disappear when their bank retires or is cleared.

## Recipe preferences

`TuningOptions { level, hints: &[...] }` accepts typed recipe preferences. Hints
reorder only choices already admitted to the current search; they cannot
add configurations or skip preparation checks. An eligible cached winner remains
authoritative for an equal/lower ordinary request, and the incumbent stays first
during upgrades. A hint is a preference, not a measured record.

## Sparse shape profiles

An `autotune::profile::AxisProfile` covers one family-defined varying axis and
an inclusive scheduling domain. A `ProfilePoint` separates that actual extent
from the operation's fixed signature. The signature must retain every other
selection-relevant fact: dimensions, dtype, format, numerical policy, layout and
alignment. The family derives this projection from its actual invocation;
parameter names cannot determine whether an axis means rows, batch or tokens.

Create a profile through the retained `TuningCache::axis_profile(fixed, axis,
domain, prediction_limit)` and submit through `execute_profiled`. Native callers
can use `ModuleRuntime::execute_profiled` with the same typed bucket. The bucket
binds the profile to its backend, logical module, compatible executable and
family without repeated namespace hashing. It remains bound across
`TuningCache::clear()`, which clears exact winners only. Profiles and observations
are local to this thread; profile import and disk persistence are not implemented.
The existing exact-winner disk cache retains its separate behavior.

An explicit nonzero profile request records a versioned observation containing
actual candidate medians, ranking, searched effort and the selected recipe. If
the extent lacks an observation at that effort, the same full scheduler runs
with any cached winner retained as incumbent. This fills missing observations
even when tuning happened before the profile was created. Once the observation
and exact record cover the request, the winner can be reused normally. There is
no second search loop or shortened search labelled as full effort.
A search also compares the first currently eligible profile prediction, adding
it once if the requested menu omits it. Only this one inherited alternative can
expand the menu; remaining predictions and caller hints only reorder existing
choices. The eligibility probe releases its scratch before timing, and every
trial and the final selection still prepare against current resources. The
record keeps the requested effort: a Plans search that includes one recipe from
a Parameters observation does not claim to have searched the Parameters menu.
A lower-effort search does not replace a deeper exact record or stored profile
observation. The current call still reports the selection it actually measured.
Each extent retains its highest-effort observation; a successful search at equal
effort refreshes it. Clearing exact winners and then requesting a shallower
search therefore preserves richer sample rankings for later predictions.

Without a search, an eligible exact cache record above Heuristic takes priority.
Otherwise the profile interleaves recipe rankings from the two bracketing
samples, starting with the nearer sample and the smaller extent on ties. It
deduplicates and attempts at most the declared limit (1–16), then uses the
ordinary fallback. A previously cached ordinary Heuristic does not suppress an
explicit profile prediction. Every suggested recipe is prepared against the
current arguments, so layout, packing, scratch, resource and launch coverage are
checked again. No native plan or invocation buffer crosses shapes.

| Outcome provenance | Meaning |
| --- | --- |
| `Heuristic` | Untimed ordinary or singleton selection |
| `ExactCache { searched_level }` | Reused an eligible exact-signature record; no fresh measurement |
| `Prediction { measured_at }` | Executed a recipe suggested by the named sample, checked for this invocation |
| `Measured { searched_level }` | Completed actual timing and final execution at this extent |

Prediction does not insert an exact measured record or a new observation.
Unavailable timers, recording/capture, menus with only one distinct recipe after
augmentation, and failed searches also do not manufacture observations. A retained
singleton search can reuse its exact recipe without repeating an untimed search.
Reuse above Heuristic reports `ExactCache` and still prepares the current
invocation; it creates no observation. A different profile prediction or deeper
requested effort can require a new search. Singleton status is retained only with
the in-memory exact record; a disk record alone does not establish it. A later
real search can promote an unseen extent to a measured sample. Ranked sample
medians are available for inspection;
the current policy does not fit cost curves or interpolate enum values or launch
dimensions. Sparse anchors can miss family crossovers and scheduling boundaries;
compare held-out extents with actual-shape search before treating a profile as
useful for a workload.

### Bounded refinement

`autotune::profile::suggest_refinements(observations, limit)` proposes integer
midpoints between adjacent measured samples that selected different recipes at
the same effort. It visits the widest gaps first, breaking ties toward smaller
extents. The result names the bracketing extents and measurement effort;
`AbsoluteCinema` is treated as its actual `Parameters` effort. It returns no
point for an adjacent integer pair, equal winners, or unequal search efforts.
It does not bridge across an observation with a different effort. Equal winners
at both ends can still conceal an unobserved change between them.

Supply one fixed signature and one axis from one compatible profile. The helper
accepts unsorted observations but rejects duplicate extents and unmeasured or
unsupported representations. Tensor re-exports it under `tuning` on native
backends. It reads observations without changing a profile, measuring a kernel,
or issuing work. Explicitly execute accepted points under `do_tuning`, with a
case/token budget and a finite number of rounds. Keep attempted extents across
sample retirement so eviction cannot restart an experiment indefinitely.

These are experiments, not estimated crossovers or guarantees of improvement.
Additional anchors can worsen held-out choices, including when a narrower
effort menu omits an inherited specialization. Compare coarse and refined
profiles at still-unmeasured points with identical operands and effort. Clear
exact winners while retaining the profile, or collect predictions before an
actual-shape search; an exact hit would otherwise hide sparse selection.
Validate each selected recipe against its numerical contract and include all
packing and reduction stages in timings.

Returned extents retain their original coordinate. Automatic packed reports
use actual operation M; explicit root profiles use their declared root axis.
Neither is implicitly a prompt length or decode batch. The
[workload seed planner](../models/decoding.md#observe-workloads-for-later-preparation)
accepts explicit complete workload shapes when the application knows which
experiment it intends to prepare.

### Packed activation-row scope

With `ggml` and a native backend, Tensor exposes `tuning::PackedRowProfile` and
`with_packed_profile`. The first enrolled invocation binds the fixed signature
and compatible cache. Later invocations vary only `M` in `X[M,K] * W[N,K]`,
producing `[M,N]`; `N/K`, format, reconstruction dtype, activation/output dtype,
strides, logical weight origin and alignment classes stay fixed. Incompatible
signatures, domains and owners return an error. Batched `[B,1,K]` and `[B,T,K]`
are not flattened into the row profile.

The scope follows the polled future. `do_tuning` controls effort and
`without_tuning` returns through ordinary dispatch before profile lookup or
initialization. Other operations keep their existing paths. A scope tries at
most four predicted recipes; access `observations()` and `last_outcome()` for
measured samples and selection provenance.

The runnable example warms four anchors, permits at most two refinement samples,
and uses an unseen extent with fresh input contents:

```rust,ignore
{{#include ../../../clumsy-tensor/examples/packed_profile.rs:profile}}
```

Run it on a native device with eligible GGML images. Use `CLUMSY_KERNEL_IMAGES`
to supply a directory of GGML/NN/DATA images when they are not embedded:

```sh
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' \
  cargo run --release --locked -p clumsy-tensor --no-default-features \
  --features cuda,ggml --example packed_profile
```

For HIP, use `CLUMSY_DEVICE='hip(0)'` and `--features hip,ggml`.

## Model input-coordinate profiles

`clumsy_nn::tuning::ModelProfile` retains optional construction contexts and
reports the families actually reached by ordinary forward calls. Attach it with
`VarBuilder::with_tuning_profile(&profile)` before building modules. `pp()` resolves
child paths to numeric handles during construction. `Linear` retains its handle;
a composite retains `variables.tuning_context().cloned()` and returns it from
`ModuleImpl::tuning_context`. The enclosing forward then covers direct Tensor
operations between child calls. The SmolLM3 MLP uses this boundary for SiLU and
multiply, including its separate gate/up/down projection contexts.

For loaders that create their builders internally,
`clumsy_nn::tuning::with_tuning_profile(&profile, || load())` supplies a dedicated
construction scope. Builders retain it when created, even if loading runs under
execution bypass. Explicit `VarBuilder::with_tuning_profile` overrides that
context; existing builders are not retroactively changed. Auto transformer loads
accept the same profile through `ModelLoadOptions::tuning_profile` and retain a
root execution context for subsequent model, session and generator calls.

### Automatic operation rows

An attached model profile automatically retains sparse samples for eligible
native packed matrix products over the operation's actual activation rows M.
No model projection list or token-to-row declaration is required. Only the
family's checked nonbatched rank-two projection is eligible; a leading batch
axis is never silently flattened. The complete fixed signature still includes
geometry, encoding, reconstruction, strides, offsets and alignment, and reuse
requires the same compatible typed cache. Current resources are prepared on
every invocation.

This bank is independent of KV context and traffic buckets. It retains at most
64 fixed signatures, retiring in insertion order, with at most 16 measured
extents per signature. On sample overflow it preserves the current extent and
retires a shallower, more distant sample first. New bindings enter the bank only
after successful execution; per-site fast handles cannot retain an evicted
binding. Reports expose these profiles as `automatic_packed`, including actual
M, the last successful recipe and provenance, plus binding/sample eviction
counts. Explicit root banks, standalone operation profiles and exact caches use
their own bounds described under [retention](#retention-and-diagnostics).

Explicit `with_packed_profile` selection has first priority. A valid model-root
relationship is next; otherwise the actual-M bank applies. Unsupported families
and batched layouts retain their ordinary exact/heuristic selectors. Only an
explicit measured tuning policy adds observations; default Heuristic serving
can predict without timing candidates or adding samples.

### Explicit input coordinates

The native capture trace records construction sites. Declare a varying
root dimension once, construct an `AxisSweep`, and bind it to a workload phase:

```rust,ignore
use clumsy_nn::tuning::{AxisSweep, WorkloadPartition};
use clumsy_tensor::capture::shapes::InputAxis;

let sweep = AxisSweep::new(
    &captured.trace,
    &[InputAxis { input: "activations".into(), axis: 1, name: "tokens".into() }],
    "tokens",
    1..=2048,
    vec![32, 512],
)?;
let bound = sweep.bind(&profile, WorkloadPartition {
    phase: "prefill".into(),
    context: vec![("kv_context".into(), "0".into())],
})?;

// Current inputs must satisfy the native 100-token specialization.
let result = bound.scope_at(100, core::slice::from_ref(&input), || {
    model.forward_single(&input)
}).await?;
```

The lookup coordinate is the declared input extent. For an explicit flatten of
`[2,tokens,K]`, native shape expressions establish `M=2*tokens`: observations at
32 and 512 input tokens describe actual rows 64 and 1024, and the query at 100
prepares every candidate for 200 rows. Tokens are an ordinary named axis; another
application can declare image width or a different input coordinate. Equal
observed sizes never establish a relationship. `[B,1,K]` and `[B,T,K]` retain
their leading batch dimensions unless the model explicitly flattens them.

The bound wrapper validates each specialization and its actual root input
dtype, shape, strides and offset once at the outer forward boundary. Fixed root
geometry and other declared symbols join the phase/context partition. Current
input contents and buffer addresses may change. The family retains its full
fixed signature and owner/cache compatibility, and checks its proven row relation
on every invocation. Dispatch uses retained workload/group handles rather than
model-path lookup or trace-position matching.

Root-coordinate sparse selection enrolls native packed matmul with a proven
rank-two `M=scale*root` relation. Separate signatures keep gate/up and down geometry,
encoding, reconstruction policy, layout and alignment apart. Other enrolled
binary operations report exact or measured selection at the root
coordinate; they do not gain sparse prediction automatically. An absent or
nonmatching root relation falls back to the eligible operation's actual M.
Batched or unsupported operation axes keep ordinary selection and report that limit.
An explicitly nested `with_packed_profile` takes precedence over model sparse
selection and retains its standalone row-axis meaning.

An execution owner can also declare a `PackedRowBinding` from its own checked
shape contract, registering once through `ProfileContext::workload`. For example,
[SmolLM3 initial text prefill](../models/decoding.md#sparse-initial-prefill) binds
its concrete projections to the real token count without tracing the whole
transformer. The shared `ModelTuning` boundary uses `with_default_workload` to let
such an automatic binding replace
descriptive preparation labels while preserving an explicit caller workload for
the same model. An unsupported owner boundary passes `None` to suspend an
inherited automatic coordinate. Explicit, preparation-step and automatic scopes
share the model's live point budget; aggregate coverage continues for all calls.
Measured sample storage is separate and remains controlled by explicit
preparation effort and profile retention limits.

Predicted family reports include `PredictionCoordinate::WorkloadRoot` or
`PredictionCoordinate::PackedRows`, so an automatic or explicit operation-row
sample cannot be mistaken for an input-token sample.
Each packed signature also reports its last successful recipe, actual root
extent and provenance in `PackedProfileReport::last`. That recipe is diagnostic
metadata; every later invocation still prepares its current resources.

`profile.report()` separates measured, exact-cache, predicted, heuristic and
unenrolled operation counts by group/family, with workload phase, fixed context
and root-coordinate points. These are successful observed selection counts,
not end-to-end model timing or a claim that every operation has been enrolled.
Direct unary work remains unenrolled. Dense matrix selections report
`Matmul` with their actual provenance, including a tuned BF16 bias product.
Ordinary full F32 and F64 `Tensor::matmul` calls report unenrolled `Matmul`;
the fused bias route has no separate unenrolled counter.
CPU numerical execution reports its actual unenrolled paths and does not
initialize a native tuning cache. Absent scopes skip profile bookkeeping;
explicit bypass also skips the bound metadata checks.
Normal Tensor execution validation still applies.

Warm chosen anchors under `do_tuning`, then retain the bound scope for enabled
Heuristic serving. Sparse selection follows the same ranked neighboring samples
and checked preparation described above. Two anchors can miss a family or schedule
transition; a later actual search promotes a predicted point to a measurement.
No cost curve is fitted, and no graph executable is modified by profile lookup.
The runnable `clumsy-transformer` example `profile_mlp` captures a real Q8_0 MLP,
warms 32 and 512 input tokens, and queries 100 with an explicit batch flatten:

```sh
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' \
  cargo run --release --locked -p clumsy-transformer --no-default-features \
  --features cuda,ggml --example profile_mlp
```

Supply matching family images with `CLUMSY_KERNEL_IMAGES` when they are not
embedded. Use `hip(0)` and `hip,ggml` for HIP, or `--features ggml` on CPU to
exercise shape and scope contracts without native measurement.
For actual model prefill and feedback preparation before native capture, see
[inference preparation](../models/decoding.md#prepare-inference-before-serving).

The [host fixture](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/tests/shared_autotune.rs) demonstrates
two CPU operation families and a measurement adapter using only `autotune`.
The [profiling guide](../development/profiling.md#separate-discovery-from-submission)
describes the counters for checking bypass and keeping setup separate from timing.
