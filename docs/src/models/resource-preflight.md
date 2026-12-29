# Component and allocation admission

Model loading checks known resident weight and configured decoder-state backing
against observed GPU capacity before reading weight payloads or allocating those
weights. An insufficient snapshot returns a structured admission error with
requirements, availability and shortfall bytes. Load and phase checks return
`resource::Denied`; separate allocation checks return `MemoryShortfall`. The
inference service reports load failures through its retryable management error
state.

The check is reusable below the service:

| Owner | Responsibility |
| --- | --- |
| Tensor `memory::MemoryRequirements` | Compose additional allocations, aggregate physical devices and evaluate capacity |
| Native driver `allocation_pool_memory` | Query the current pool used by stream-ordered allocations |
| NN `Placement::resident_plan` | Charge resident backing once, crediting existing blocks, idle pool matches and installed LoRA factors |
| NN `resource::Bundle` | Detached component backing, simultaneous phase composition, host/pinned policy and per-device phase peaks |
| NN `Placement::resource_bundle` | Full resident block geometry and declared loading backing, independent of current replica readiness |
| Transformer `StateSpec::plan` | Configured KV, codec parameters and recurrent state, using the same plan for allocation |
| Inference tool transaction | Serialized lease, completed release boundary, fresh child/return checks and rollback |

## Combine plans before materializing

After declaring model groups and resolving placement, a library caller can combine
weights and its own state requirements:

```rust
use clumsy_nn::{Placement, Result};
use clumsy_transformer::decoder::{DecoderConfig, StatePlan, StateSpec};

async fn load_model(
    placement: &Placement,
    state: StateSpec,
    config: DecoderConfig,
) -> Result<StatePlan> {
    let plan = state.plan(config.cache_layout()?)?;
    let mut load = placement.resident_plan()?;
    load.append(&plan.resources(config)?)?;
    let admitted = load.admit(
        &Default::default(), // no retained peer or caller backing
        Default::default(),  // no host cap or device headroom
        |domain| placement.resource_capacity(domain),
        |_, report| println!("{report:?}"),
    )?;
    admitted.materialize(|_, _, _, _| {}).await?;
    Ok(plan)
}
```

Call `plan.allocate().await` when ready to create the cache. State allocation
checks current availability then, including when replacing a live cache.
`Placement::materialize_resident` admits weights on its own. For a combined
load, consume the admission as above instead. Both paths select the configured
loader automatically. Auto loads also include transfer staging and apply the
caller and peer policy before payload reads.

`MemoryRequirements::add` accepts additional backing or explicit caller headroom.
`extend` combines separately planned models or components with checked arithmetic.
`preflight_with` accepts a caller-provided capacity policy, including host-memory
limits; ordinary CPU checks report unmeasured availability rather than verified
unlimited memory.

## Count physical backing and additional demand

NN uses allocation block capacities, including packing alignment and unused
fixed-block tails. Canonically shared weights count once per execution owner.
Ready weights and in-progress loads already own backing and are not charged again.
The TensorPool planner credits each idle block at most once, only for its exact
byte size and execution owner. This inventory is a snapshot, not a reservation;
later imports may trim it to respect their separate local budgets.

Decoder planning includes complete configured page capacity, page rounding,
encoded layout overhead, codec parameters and double-buffered recurrent state.
If any history pool uses FP8, every pool sharing its page table includes the extra
provisional page per lane. Shared producer histories reuse one declaration.
Sliding retention limits live history but does not reduce the physical slab.

For a second model beside an already loaded model, check only the second model's
additional requirements. Observed free memory already reflects the live model.
For two models planned before either allocates, combine their requirements or
serialize admission and materialization. Independent checks cannot reserve the
same capacity for both callers.

KV-format reset allocates its replacement before dropping the old cache. Its
preflight therefore charges the complete new state allocation. Failure preserves
the existing cache under the decoder's transactional replacement order.

## Allocator-aware GPU capacity

`Device::memory_info` remains raw device-visible telemetry. The separate
`Device::allocation_memory` query includes current native-pool statistics when the
owner uses stream-ordered allocation. A retained CUDA pool can have reusable
backing even when OS-visible free memory is low. Synchronous allocation receives
no credit from that pool; HIP's normal policy remains synchronous.

Use `device.memory_domain()` for capacity, `device.same_device(&other)` for
execution and `device.selector()?` only for native selection. Tensor keeps
requirements by owner; `resource::Arena::on(&device)?` records a provider
owner's process-local ID without retaining the device. Capacity is checked once
per native backend and ordinal or per provider and shared domain. Without a
reported domain, owners stay separate. Reuse one owner when sharing cannot be
identified. Aliases across different backends are not detected.

Dynamic providers may report free and total bytes but receive no native pool
credit. WGPU uses a reported PCI address to group owners and has no free-memory
query. To check a known limit instead, supply `memory::Capacity::Budget(bytes)`
to `preflight_with` or `Bundle::evaluate`. For example, for one domain:

```rust
use clumsy_tensor::{Result, memory::{Capacity, MemoryRequirements}};

/// Fails with a `memory::MemoryShortfall`, carrying its report, when the demand exceeds the budget.
fn check(demand: &MemoryRequirements, limit: u64) -> Result<()> {
    demand.preflight_with(|_| Ok(Capacity::Budget(limit)))?;
    Ok(())
}
```

A budget caps the declared backing, including live IDs in a bundle and
headroom. Deduct unrelated allocations first. Tensor's additional-only plan
needs the remaining budget after live allocations. A measured free-space
snapshot already accounts for live allocations. For detached placement use
`|domain| placement.resource_capacity(domain)` to query the initialized owners.

`MemoryReport::verified_fit()` and the NN report's `verified_fit` distinguish
checked fits from unmeasured admission. NN `accepted` means no **known**
shortfall; a verified fit also needs a host cap if host backing is declared.
Query errors propagate. A provider can signal recoverable allocation failure
with `memory::AllocationPressure` (feature `dynamic`); do not infer it from
other errors. Resource checks do not qualify a model or training workload.

Counters are non-atomic snapshots. Pending frees can still be counted in use;
the query does not synchronize the device, trim pools or change retention policy.
Callers should complete their teardown boundary before relying on its released
capacity. Concurrent activity, allocator granularity and fragmentation can still
cause a later allocation to fail. Keep allocation error handling and rollback.

## Detached component bundles and phases

`resource::Bundle` contains allocation extents, component-to-backing IDs and
representation metadata. It contains no Device, Placement, Tensor or pinned
buffer. A component can reference several backing IDs; two components that share
an allocation reference the same ID. Names and equal byte sizes do not establish
sharing. Appending another bundle remaps its IDs as independent allocations.

`Placement::resource_bundle` uses the resolved canonical blocks. A packed block
can cross group boundaries, so selecting either group charges the whole block.
Per-member metadata retains logical shape/dtype and the selected encoded format.
GGML Q8_0 uses 34 bytes per 32 values: two independent `[1, 32]` weights contain
68 payload bytes and can occupy 82 bytes after 16-byte packing alignment. Fixed
block capacity can be larger still. BF16 interpretation does not turn that
storage into a dense BF16 allocation. The F32 factors of a LoRA load are one
backing per owner, `adapter/<owner>`, in the `adapters` component.

A `Phase` selects simultaneously live components. Add explicit components for
request state, intermediates, workspace or transfer overlap. `Bundle::evaluate`
unions backing IDs within each phase, aggregates by physical device, and checks
each phase against one captured capacity snapshot per device. Its peak is the
maximum across phases, not their sum. To represent overlap, put both components
in the same phase. For example, exclusive 88-byte and 128-byte phases peak at
128 bytes; an overlapping phase needs 216 bytes.

The caller supplies IDs of backing that is **still live now**. Those IDs do not
need additional allocation, but remain charged to physical occupancy and host
limits even when a phase omits them. Clear retired IDs only after completed
teardown. A ready placement's additional weight requirement can be zero; its
detached bundle still records the full fresh-load footprint. This distinction is
essential when planning a return after destroying a worker.

Detached evaluation conservatively omits execution-owner TensorPool reuse.
Allocator-aware native pool credit still applies once per device and phase, only
to pooled additional demand. Explicit device headroom reserves raw capacity and
does not spend that credit. Unknown device availability remains visible in the
report; an accepted CPU policy check is not a measurement of free host RAM.

### Host and loading policy

`MemoryPolicy` has three byte-valued fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `host_bytes` | `null` | Cap on declared live CPU and host backing |
| `pinned_bytes` | `null` | Additional cap on the registered subset of host backing |
| `device_headroom_bytes` | `0` | Additional raw capacity required in each used device memory domain |

Zero host/pinned caps prohibit those declared allocations; they do not mean
unlimited. Pinned bytes count toward the host total once, then against the pinned
sub-limit. Extent arithmetic is checked even when availability is unmeasured.

The placement loading component covers configured slot capacity or ordinary
source/upload staging, plus the selected retained-host cache ceiling. Ordinary
staging reserves the largest populated source extent plus the largest upload.
Native uploads use a pageable driver copy of the populated bytes only. Dynamic
providers need two full-capacity host buffers: the zero-extended block and its
owned upload copy. Neither upload consumes the pinned sub-limit.
Configured native loaders with retained pageable sources also include the driver
copy in addition to their retained-source ceiling.
The native resident file loader configures two 16 MiB registered slots per used
owner. Those slots remain owned by the placement after loading and therefore
remain in its retained plan. Synchronous staging/cache amounts are conservative
bounds rather than observed high-water marks.

These are **managed backing limits**, not process RSS limits. Executor file-worker
buffers, OS page rounding/registration overhead, source/archive metadata and
in-memory archive copies are outside the declaration. Model execution activations,
graph capture and attention workspace still need owner-supplied components or
explicit headroom. The artifact child declares bounded current JSON-serialization
workspace and retained artifact string backing; conversation/event copies and
container overhead keep their existing independent bounds.

### Loading and tool transitions

The ordinary resident transformer loader constructs its bundle after placement
resolution, appends the actual `StateSpec::plan` geometry, and enforces policy
before resident payload reads. `LoadProgress` exposes the detached bundle and
admission report, including a denied report. `ModelLoadPlan::resource_bundle`
returns the most recent declaration snapshot; it is not an allocation-free
architecture preview before the first load attempt. Each attempt clears stale
planning observations and constructs its own authoritative plan.

The service retains the successful bundle with the captured immutable selection.
The text-artifact tool composes its child and return-to-text phases from that
geometry. Before release it checks feasibility conservatively while charging the
still-live parent. After acknowledged teardown it checks the full fresh return
and child demand before accepting/publicizing the call. Restoration checks fresh
capacity inside the lifecycle driver, and the loader checks its declarations again
before materialization.

One process-local transaction lease follows the original request admission and
its cleanup clones. Repeated calls under that request reuse it. Later tool
transactions wait in the inference FIFO; no second request slot is acquired for
a child or restoration. A post-release denial publishes nothing and attempts a
freshly checked restoration under the same lease. A denial after publication
keeps the artifact retrievable and leaves a retryable management error. Cancellation
retains the lease until numerical cleanup completes.

Artifact backing belongs to the process store after publication. Its charge
survives request completion and model unload, is included in subsequent loads and
returns, and ends on deletion. Idempotent delivery and a full-store rejection do
not acquire another retained payload charge.

See [serving configuration](../inference/serving.md#phase-memory-policy) and
[release/replay](../inference/responses.md#release-and-replay) for the public paths.

## Scope

These checks are declared-allocation admission, not a total execution-memory guarantee.
It does not plan activations, temporary initialization tensors, kernel modules,
graph capture, attention workspace, optimizer state or later growth. Pinned host
staging is a separate account from GPU memory. Source acquisition and metadata
inspection precede planning; it is not a check before downloading a checkpoint.

Resident materialization covers ordinary and configured loading through
`Placement`. Training and later deferred/group acquisitions retain
their existing admission. SmolLM3 and Qwen3.5 budgeted loading combines the resident base with
configured state before host/resident materialization, but does not check the full
rolling working set against native capacity. It never charges the entire streamed
checkpoint as if all weights were resident.

The host/headroom policy and tool phase path currently require fully resident
inference. Nondefault policies reject streamed/training loads rather than being
ignored. The service still selects one loaded model. Generic component composition
does not add multi-model routing, automatic placement, context reduction or a
reservation against other GPU clients.

Source contracts: [Tensor memory](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/memory.rs),
[NN placement](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/placement/mod.rs),
[decoder state](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/decoder/state.rs).
