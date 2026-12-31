---
name: optimize-kernel
description: >-
  Diagnose and improve a measured Clumsy GPU kernel bottleneck while preserving
  numerical and shared-backend behavior. Use for reference-kernel ports, native
  performance or parity gaps, regressions, launch/layout changes, excess traffic,
  spills, barrier/cache-ordering costs or occupancy issues.
---

# Optimize a measured kernel

1. **Fix the comparison.** In the selected checkout, trace the deciding case from
   dispatch to launch and loaded release image. Match input bits, shape, strides,
   dtype, math mode, operation order and timing boundary (including required packing).
   Reuse a matching baseline. Follow the [numerical reference policy](../../../AGENTS.md#numerical-parity-and-available-hardware);
   time the reference on the **same device and backend**. Use the agreed workload
   target or the [repository defaults](../../../AGENTS.md#aten-first-optimization-and-performance-targets).
2. **Model the dispatch.** From the bound packet and selected worker, separate
   independent outputs, the reduction or recurrence per output, and inputs reused
   across outputs. Write down what one workgroup owns, how many useful jobs reach
   the SMs/CUs and which addresses neighboring lanes read. Count duplicated
   work and bytes against the useful minimum. Compare with the reference's
   partition, not just its thread count. In attention, count visible keys per
   query head, not cache capacity; a long history makes a row expensive without
   creating another independent row.
3. **Test one explanation.** Name what to reduce: idle units in the last pass,
   padded arithmetic, repeated input reads, scattered transactions or exposed
   load waits. Estimate the saving and the tradeoff (e.g. more jobs but less
   reuse). State an observation that would rule out the suspected cause.
   Pick the cheapest check below that distinguishes it; don't run every probe.
   Change one cause at its owner and [rebuild the affected image](../build-and-verify/SKILL.md).
   If a change of stride also selects a different worker, first compare both
   layouts on a common legal worker. Otherwise a dispatch change can look like
   a memory problem.
4. **Decide on output, then time.** Check output against the reference, including
   affected tails, layouts and memory guards. Reject incorrect results. Time warmed
   baseline and trial outside the profiler, interleaving both orders on the same
   allocations when possible. Summarize paired rounds, not a ratio of unrelated
   medians. Counters can explain a result; they cannot turn a tie or regression
   into a speedup.
   When changing ownership and input reuse together, compare the new ownership
   with the original computation before crediting caching or collectives. Keep
   the simplest winning version; discard layers the control shows are unnecessary.
5. **Stop or qualify.** For a large isolated regression among useful gains,
   [diagnose the outlier](#diagnose-a-large-outlier) before rejecting the approach.
   Drop the losing version; retry only if noise could change the decision or new
   evidence changes the hypothesis. Check required cases before
   claiming the target. Report numerical results and runtime ratios per layout,
   device, build and any untested backend. If the agreed workload permits a mixed
   tradeoff, retain its regressions alongside its gains. Stop when the target is
   verified or no evidence supports another experiment.

For dense GEMM, start with the [M, N, K work and traffic model](references/gemm.md#map-the-dispatch-to-work-and-reads).
For a long contraction with few output tiles, [balance split K against panel reuse](references/gemm.md#balance-split-k-against-panel-reuse).
The same reference covers individual reads, vendor contracts, paired measurements,
native scheduling and dtype transfer. Keep commands in the owning backend guides.

**For an ATen port:** Trace the specialization the reference actually ran: who
owns each tile, who loads each operand, how long it is reused and where partials
combine. If a helper forces a reload, change its boundary rather than tuning
around it. Preserve [upstream provenance](../reuse-third-party-code/SKILL.md).
Exercise the shared algorithm on CPU; keep hardware operations in the native
adapter. Name missing capabilities or parity evidence rather than calling a
substitute schedule a faithful port.

When porting an optimized kernel to Rust, preserve compile-time execution
structure as well as formulas: static tensor/copy traversal, predicate
specialization and running base reuse. Const construction, const generics and
`#[inline(always)]` do not
guarantee unrolling. Inspect the executed native path for fixed-round backedges,
guards and repeated coordinate work; estimate the removable fraction before
choosing a targeted expansion. Compare the simplest supported loop hint before
adding a helper or hand expansion. Verify it reached native code: an unchanged
loop means the intervention failed, not that expansion was slower. Expansion can
lengthen address lifetimes and increase hot local traffic. If it loses, discard
it; a rolled loop with a proven-bounded counter is a separate control. Match the
reference specialization, dependency revisions, compiler target and build options.
Qualify any local upstream rebuild against the installed reference's useful work
in the main kernel. Keep its counters separate from whole-operation timing.
Change one missing structure while preserving legal tails, guards and CPU
behavior; fewer instructions still require a paired timing win.

For backward parity, compare identical saved forward tensors first, then check
the complete operation with each implementation's own forward. In attention,
substitute O and LSE separately to distinguish the delta term from probability
reconstruction. Compare final caller gradients as well as raw accumulators;
BF16-before-GQA reduction is a separate rounding boundary. Pin the reference's
actual backend and build options: standalone FA2 and its PyTorch integration can
differ in FMA contraction. A small Fast-versus-old error is not a reference error.

## Diagnose a large outlier

Keep a trial with an unresolved regression unqualified, but distinguish failure
of the approach from a case-specific launch, admission or work-distribution
mismatch. Reproduce the outlier with matched inputs, output checks, timing
boundary and loaded entry. Use the native profiler to locate its excess work;
select the relevant symptom check below instead of running every probe.

Check useful jobs and producer batch size alongside workgroup size, register/shared
limits and executed local traffic. Low occupancy alone does not prove register
pressure or justify launch bounds. Fewer producers can reduce shared-atomic
contention even when occupancy falls; a local-memory allocation does not prove
hot spilling. Estimate the mechanism's avoidable work before choosing a control.

Test one evidence-backed explanation with a stated falsifier and the simplest
control, reusing the loaded image when only legal launch geometry changes.
Remeasure the outlier and ordinary cases with required preparation included.
If the control loses, drop it; do not stack speculative fixes. Retain a narrower
policy only when actual resources or available parallelism justify its boundary
and the affected boundary controls pass, following the
[dispatch review rules](../review-candidate/SKILL.md#reject-benchmark-only-dispatch).
If no supported control resolves the loss, record the tradeoff and reject or
qualify the approach against the agreed workload rather than hiding the outlier.

## Choose a check by symptom

- **Barriers or cache ordering dominate shared work:** Inventory full barriers,
  including aliases and generic helper calls. Trace which memory crosses each
  boundary; repeated `workgroup::barrier()` calls can order global memory even when
  only shared scratch is exchanged. Compare `workgroup::shared_barrier()` only where
  all callers satisfy that narrower contract. Hold barrier count, phase order,
  arithmetic and launch geometry fixed. Inspect the loaded native entry for
  the predicted fence/wait change, then measure the complete operation with
  small, large, tail and grid-stride-reuse controls. Retain required global
  publication at dispatch or grid boundaries and qualify fused callers too.
  Barrier instruction counts alone do not capture cache-ordering cost; use the
  [AMDGPU scope checks](../../../docs/src/development/hip-debugging.md#keep-shared-memory-barriers-local).
- **A sudden size cliff:** Evaluate launch arithmetic on both sides before
  sweeping workgroup sizes. An unsigned difference can wrap before a clamp and
  select the opposite endpoint; see the [row scan](../../../clumsy-kernels/reduce/src/scan.rs).
  Estimate useful I/O, row groups and reduction stages, not just workgroup count.
  Change host and kernel partitioning together, and compare each frozen image
  with its matching planner. An installed reference can share the defect;
  distinguish that result from a comparison against corrected upstream code.
- **A scan dominated by shared phases:** Compare small consecutive register
  fragments and a scan of worker totals before adding cross-workgroup prefix state.
  Count barriers across every tile and inspect vector transfers, register
  retention and the unchanged multi-row path. Form exclusive prefixes by
  exchanging preceding sums, not subtracting a worker's total: subtraction can
  introduce premature NaNs from infinities. A new partition changes F32 rounding;
  check non-dyadic and cancellation inputs against the numerical policy as well
  as exact fixtures, and retain the prefix-read barrier before scratch reuse.
- **A wide scan serialized in one workgroup:** Try ordered partition-total and
  seeded local-scan passes before a global polling protocol. Count both launches
  and scratch initialization in each timed operation and graph replay. Bound
  the partition count independently of input length before repeating earlier
  total reads; a legal grid limit is not a useful work bound. Grow each partition
  beyond that budget, and keep short rows on one launch until the complete pair
  wins. Bind the same device-selected partition metadata to the CPU oracle so
  a different valid Fast grouping does not masquerade as a backend defect. See
  the [bounded scan plan](../../../clumsy-kernels/reduce/src/scan/partition.rs).
  Check tile-rounded partitions on both sides of each changed budget boundary:
  a smaller cap can remove a dispatch spike while doubling serial work per
  workgroup on healthy sizes. Preserve those regressions alongside the peak gain.
- **Too few workgroups or uneven work distribution:** Count independent jobs and the
  longest job before choosing a workgroup size. Compare legal workgroup/grid controls on
  the same loaded entry and allocations; filling more SMs/CUs is not itself a
  latency win. Smaller workgroups under an unchanged grid cap can reduce the
  total work-items and force more serial grid-stride work. For independent workgroup
  jobs, compare a full work grid with the capped grid; see the
  [spectral frame planner](../../../clumsy-kernels/nn/src/spectral.rs). Preserve
  collective participation, scratch ownership and queried grid limits. Separate
  distribution CUs from driver occupancy units and queued workgroups from resident
  workgroups, as in [grid policy and residency](references/gemm.md#separate-grid-policy-from-residency).
  For an unexplained grid-size latency cliff, compare neighboring legal grids
  with guarded empty workgroups while keeping the binary, data and partition packets
  fixed. This can isolate dispatch effects from prefix work; see the reported
  [RDNA4 dispatch-size issue](https://github.com/ROCm/TheRock/issues/9300).
  Match graph/eager submission and completion markers when tracing. Correctness
  replays must also obey the backend's
  [graph publication contract](../../../clumsy-kernels/src/native.rs).
  Separate dispatch intervals from inter-dispatch gaps, and interpret timestamps using
  the backend contract: packet completion is not a kernel-body timestamp.
  Isolate passes to locate sensitivity, then remeasure the complete ordered
  operation; predecessor dispatches can change phase costs, so isolated times
  may not add. Test nearby logical grids before adopting padding: it can move
  a fast case into a slow window, and different entries can need different padding.
  A winning grid control is mechanism evidence, not a general dispatch rule.
  Revisit workgroup size when ownership changes. Count independent workers and useful
  resident subgroups: a larger workgroup can expose more subgroups under a shared-memory
  limit, or reserve idle lanes and reduce the number of useful resident jobs.
  A long dependency chain within one job survives a wider grid; zero or tiny
  workloads do not need padding just to occupy every unit.
  Apply the barrier-scope check above when sharing work across lanes; more workgroups
  can amplify synchronization costs.
  For a cooperative recurrence, keep mutable tile state local through the solve,
  then test immutable-input staging separately; see the
  [triangular solver](../../../clumsy-kernels/nn/src/triangular.rs). A phase-sized
  panel can beat full caching when residency or preload indexing dominates;
  inspect the staging loop as well as its consumer. A narrow band needs enough
  useful row groups as well as a small grid; test both admission boundaries.
  Reuse solved values already in shared state before adding another buffer.
  Remove a barrier only after proving the remaining phases order every
  cross-worker dependency, including storage reuse between grid-stride jobs.
  Branches in one entry share resource allocation, so time an unchanged fallback
  if the new branch raises the entry's register requirement.
- **Packed encoding or append:** Start from the logical codec block or output
  coordinate, then derive the byte writers. Byte ownership can duplicate expensive
  work when a code crosses bytes. Test computing each code once, then packing
  byte-aligned groups with one writer per byte; see the
  [TurboQuant append](../../../clumsy-kernels/nn/src/paged/turboquant.rs).
  Compare bitwise and whole-code packing only when its cost matters; fewer
  exchanges can still perturb the rotation's schedule or live ranges.
  For cheap scalar codecs, compare small lane fragments or paired projections to
  amortize indexing and argument selection; compare the
  [scalar encoder](../../../clumsy-compute/src/encoding/scalar.rs) and
  [Q8 append](../../../clumsy-kernels/nn/src/paged/q8.rs). Preserve independent
  strides, exact arithmetic, guards and packed tails. Keep collective loops
  subgroup-uniform and predicate lane-local work; never add shuffles inside callbacks
  with different trip counts. Measure small and bulk appends separately: fewer
  instructions or a larger register fragment can still reduce useful parallelism.
  Register count is evidence, not a target to fill.
  For partial page updates, compare the occupied extent with allocation capacity.
  Masked loads and stores can leave expensive empty loop iterations. Check the
  native backedge and try shortening the traversal while preserving lane ownership
  and active-value order; see the [FP8 append](../../../clumsy-kernels/nn/src/paged/fp8.rs).
  Keep prior-data scans that determine scaling. Restore identical page contents
  before paired measurements so scale growth does not change subsequent work.
- **Repeated global access in an inner loop:** Hoist loads, conversions and address
  math when both address and value are invariant; keep the guards that make access
  valid. For an exclusively owned reduction, initialize a local accumulator per
  output element, preserve precision, order and empty-loop behavior, and store
  once after the loop. In the scalar [paged backward](../../../clumsy-kernels/nn/src/paged/backward.rs),
  reuse a lane's query and grad across KV positions and accumulate `dq[d]` in FP32
  before scaling; keys and values vary by position, and `dk`/`dv` are shared atomics.
  A local variable is not a register guarantee. Check that the repeated accesses
  are gone from the executed loop, not replaced by scratch reloads. If spills
  increase or occupancy falls, try a smaller fragment.
  Expose a proven full-tile bound, then compare that fixed-bound loop without
  explicit caching. Separate compiler unrolling from retained-value reuse before
  crediting the cache.
- **Repeated gradient publication:** Derive atomic counts from tile ownership
  before changing instruction details. A key-owned attention backward can retain
  dK/dV across queries and publish dQ partials instead. Keep physical-page aliasing
  separate from logical ownership: completed logical gradients may still need
  atomic addition before BF16/GQA rounding. Preserve explicit query-group metadata
  through updates and saved-state snapshots. Accumulating dQ requires zeroing on
  every invocation, including graph replay; a kernel-only benchmark needs fresh
  output slices. Verify retained fragments do not become hot private traffic.
- **Suspected page indirection:** Compare identity-page and direct-address kernels
  on the same contiguous inputs, with identical math, tile and launch geometry.
  Confirm the page lookup/division disappeared in executed code, then check paired
  time. Contiguous storage alone does not remove a generic address path, and total
  integer instruction counts do not measure page chasing. Inspect saved activation
  layout before adding a gather: the training path may already keep contiguous
  K/V. A tied or slower direct probe does not justify an extra packing path.
- **Excess instructions:** Rank hot sites by executed instruction count, counting
  each program address once across inline frames. Keep predicated-on thread counts
  separate. Instruction fractions are not time fractions; source-derived requests
  are not physical bytes, and sums of ratios are not kernel averages. Trace
  arithmetic to a memory operand before calling it address math.
  Inspect actual widths: a bounded `usize` counter can retain low/high register
  pairs and carry/compare work even with a fixed trip count. Keep global pointer
  width, bounded coordinates and shared-address representation separate. Narrow
  proven-bounded coordinates, not pointers; widen *before* a product, sum or loop
  increment can overflow. See [source-correlated profiling](../../../docs/src/development/profiling.md#comparing-optimized-rust-kernels-with-aten).
  For a modular index walk, prove the index and step are below the period and
  their sum fits the index type. Then test addition and one conditional subtraction
  in place of per-term multiplication/remainder, preserving the exact table-index sequence.
  For small fixed transforms, expose shared algebra instead of repeating a generic
  dot product for every output; see the [spectral butterflies](../../../clumsy-compute/src/spectral.rs).
  Hold ownership and input reuse fixed while comparing the arithmetic. Count
  useful lanes: grouping can serialize outputs in partial waves. Keep the existing
  numerical tolerance when operation order changes, and compare each variant's
  graph replay with its own eager result.
- **Matrix publication or shared-bank traffic:** Derive the actual lane-to-cell
  map for both producer and consumer. A contiguous logical tensor can still yield
  scattered atomics or conflicting shared accesses. Cache an invariant physical
  row base across its columns; at a register ceiling, a small shared cache may be
  cheaper than more lane-local state. Reuse dead shared regions only after proving
  their lifetimes and full extents, with workgroup-wide producer/consumer phases that
  also work in CPU emulation. Check executed tag requests, sectors and shared
  wavefronts, then paired time: coalesced publication can win with more instructions.
  Compare a simpler layout or loop-nesting control before crediting a swizzle or
  staging step. A bank-safe producer layout need not be safe for its consumer.
  Choose swizzle source bits from the physical byte row pitch and native matrix
  load mapping; the same shift can conflict when a padded dimension doubles.
- **Spills or load stalls:** Use executed local accesses and loop locations to
  separate one-time setup from repeated hot traffic; frame size and peak liveness
  alone do not identify that cost. Trace a reload back to its stored value and
  forward to its consumer. A shared-memory load can wait on a local address
  reload. Even narrow offsets can spill when kept individually live.
  Compare that representation with a retained base plus immediate offsets,
  proving the lane/layout map before factoring addresses. Check that memory
  abstractions preserve base reuse and the intended address widths in native
  code. Spilled data suggests shortening its live range. For a consumer waiting
  on a global load, try issuing a small group of independent loads before use.
  Check the emitted order and actual scratch traffic.
  Inspect outlined callees, fixed layout/copy constructors and tiny control arrays.
  Constant evaluation or a scalar recurrence can remove metadata/iterator storage
  that inlining leaves in local or shared memory. A runtime
  choice between fragment references can force private arrays even when element
  loops unroll. Try one live fragment or a targeted selector-loop unroll, then
  check for duplicated code and new register spills. Removing the original
  temporary does not qualify the change when timing ties or regresses.
- **Instruction counts do not explain time:** Compare loop unrolling, load widths,
  wait placement, uniform versus per-lane address work and operand live ranges.
  Sharing arithmetic can lose if it replaces wide loads with scalar load/wait
  sequences. Check whether an invariant conditional remains in the hot loop;
  test moving it outside before adding more buffering.
  A change to one layout branch can perturb another branch in the same entry.
  Keep an unchanged-layout control; equal occupancy and no spills do not establish
  equal scheduling or memory behavior.
  For compiler experiments, hold the input to the relevant stage fixed and
  verify that the intended transformation reached the loaded artifact. Use the
  owning backend guide for controls; qualify a result only for measured workloads.
- **Alias information:** Prove the mechanism with a read/store/reread probe and
  an ordinary-alias control before timing a full kernel. Trace metadata to the
  payload loads and their conflicting writes; argument-packet scopes alone do
  not establish input/output disjointness. If lowering also changes load shape,
  hold that shape fixed when attributing a gain to metadata. Do not invent Rust
  reference extents or duplicate kernel bodies to convey an alias promise.
  When ordered IR still fails natively, inspect scalar/vector memory completion
  waits in the loaded artifact and check known backend issues before changing
  the contract. See [NoAlias lowering](../../../clumsy-kernels/artifact/src/native/noalias.h)
  and its focused [compiler probe](../../../tools/test-noalias-plugin.py).
- **Excess tile reads:** Under matched cache conditions, vary only tile order:
  nearby M tiles share B; nearby N tiles share A. Verify every output tile is
  visited once, including tails. Hold the physical grid fixed for this experiment;
  a larger grid changes both concurrency and reuse. If testing a prefetch hint
  instead, hold the copy and pipeline fixed and verify the hint reached the
  executed instruction.
- **Unclear which input causes traffic:** In a scratch probe, suppress the source
  read, not the register after the fetch. Keep math, stores and synchronization.
  Match the probe's normal mode to the original in output and traffic. Compare
  normal, A off, B off and both off; check each mask's expected output and guards.
  Both-off measures residual reads. If A's savings depend on B, report a cache
  interaction, not bytes owned by A. Split a suspect group only into equally
  exercised halves; stop if either mask fails validation or the halves tie.
  Measure any proposed fix with real inputs, not the diagnostic masks.

For commands, use the [CUDA](../../../docs/src/development/cuda-optimization.md),
[AMDGPU](../../../docs/src/development/amdgpu-optimization.md) or
[packed matmul](../../../docs/src/development/quantized-matmul-tuning.md) guide.
Keep a lesson here only if it changes what to try, verify or stop doing on a future
kernel. Keep one-off shapes, timings and rejected trials in the task note.
