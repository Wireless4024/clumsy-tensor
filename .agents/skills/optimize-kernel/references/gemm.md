# GEMM diagnosis and transfer

Use this reference for dense GEMM launch, address, staging and dtype changes.
Start from a measured gap; choose one experiment that can explain it.

- [Fix the numerical and memory contract](#fix-the-numerical-and-memory-contract)
- [Map the dispatch to work and reads](#map-the-dispatch-to-work-and-reads)
- [Balance split K against panel reuse](#balance-split-k-against-panel-reuse)
- [Measure paired experiments](#measure-paired-experiments)
- [Separate grid policy from residency](#separate-grid-policy-from-residency)
- [Trace each operand from load to use](#trace-each-operand-from-load-to-use)
- [Remove demonstrated address and storage work](#remove-demonstrated-address-and-storage-work)
- [Read CUDA execution evidence](#read-cuda-execution-evidence)
- [Read HIP execution evidence](#read-hip-execution-evidence)
- [Transfer mechanisms and qualify their scope](#transfer-mechanisms-and-qualify-their-scope)

## Fix the numerical and memory contract

Record input/output storage types, multiplication precision, accumulator type,
reduction scheme, final conversion, alpha/beta and epilogue. Trace the selected
entry and matrix instruction or ALU fallback. A storage dtype alone does not
identify the arithmetic: distinguish full FP32 from TF32, F16 storage from F16
accumulation, and a native matrix path from software emulation.

Record the workspace budget/requirement and selected algorithm as well as the
requested compute type; inspect that algorithm's actual arithmetic contract.
FP32 accumulation within split-K partials does not guarantee an FP32 reduction
between those partials. Preserve the existing parity gate; report a relaxed
reference separately. Use `NumericalPolicy::Fast` only for an explicitly allowed
arithmetic relaxation, not to excuse a traversal bug. Check general-input error
separately from an exactly representable bounded oracle; a sparse exact case
does not establish the dense reduction's numerical behavior.

Match strides, physical B layout, leading dimensions, input bits and actual
addresses after view/guard offsets. An aligned allocation base does not preserve
its alignment after an arbitrary byte offset. Check the pointer passed to each
implementation and keep that offset fixed between variants. If alignment itself
is the hypothesis, vary it alone and record any vendor algorithm change.

Identify the loaded library and version. For AMD, distinguish direct hipBLASLt,
rocBLAS's selected backend and a frontend preference for rocBLAS. Test routing
knobs such as `ROCBLAS_USE_HIPBLASLT` in fresh processes and confirm the route
with validation-only traces. Do not infer the fastest route from a remembered
flag value or attribute a different algorithm's time solely to API overhead.
Keep algorithm search, validation and allocation outside operation timing;
include packing or reduction launches that the operation actually requires.

## Map the dispatch to work and reads

Start with the **bound** [GEMM packet, selector and worker](../../../../clumsy-kernels/nn/src/gemm.rs).
Recover the actual batch count `b`, `A[M,K]`, `B[K,N]`, strides and selected tile
`BM × BN × BK` after any folding or transposition. M and N give independent output
coordinates. K is the dot product **inside** each job, not another grid axis
unless the reduction is explicitly split. Check the actual grid cap and loop.

For a nonempty unsplit product with one job per output tile, set `R = ceil(M/BM)`,
`C = ceil(N/BN)` and `P = ceil(K/BK)`. Compare two eligible tiles on paper:

| Count | What to change if it dominates |
| --- | --- |
| `J = b × R × C` jobs, each visiting `P` panels | Shrink BM or BN to spread work. Increasing K alone keeps the same units busy longer. |
| `b × M × N × K` useful multiply-adds vs `J × BM × BN × P × BK` for fully padded execution | Fit the short axis first. Discount work the kernel actually skips; masked stores alone save no multiplies. |
| A: `b × M × K × C` elements read | Widen **BN** to reuse each A value across more columns. |
| B: `b × K × N × R` elements read | Increase **BM** to reuse each B value across more rows. |
| Output: `b × M × N` elements written once | Check for avoidable partial writes, rereads, conversions or a separate epilogue. |

These are logical requests if each job loads its valid inputs once, **not DRAM
bytes**. Multiply by each storage width separately. Broadcast can repeat the same
addresses. Account separately for packing, scales and scratch. Increasing BK can
reduce loop trips and barriers but does not remove a repeated A or B panel across
jobs. Budget `stages × BK × (BM × staged_A_bytes + BN × staged_B_bytes)` for the
two panels before padding, plus the live accumulators per lane.

Example: widening a 128×64 output tile to 128×256 on a full 8-by-16 tile grid
changes 128 jobs to 32. Each A element is requested 4 times instead of 16;
each B element is still requested 8 times. For equal input widths and `M = N`,
input bytes halve, but at most 32 units can work on those jobs. Predict which matters
before profiling. Compare nearby job counts and vary K independently to see
when steady-state reuse pays for setup and the final stores.

For a single row, a padded square may waste most of its math. Check the
[cooperative vector path](../../../../clumsy-kernels/nn/src/gemm/vector.rs), also
with `N = 1` viewed as a transposed product. Follow the shorter weight stride:
lanes can walk K together or cover adjacent columns. Count terms per lane before
paying for a tree reduction. With more rows, count how many times the workers
stream the weights again; sharing them in one tile can win back that traffic.
Changing the reduction order needs numerical permission and a cancellation test.

## Balance split K against panel reuse

Splitting a long K creates jobs; widening an output tile trades jobs for reuse.
Count **after both decisions**. With `s` disjoint K partitions, `J` output tiles
give `s × J` first-pass jobs before grid caps. Each job reads only its K range,
so don't multiply the input requests above by `s`. For example, with two
partitions and an even number of column tiles, pairing adjacent tiles brings
the count back to `J` jobs, halves A requests and leaves B requests unchanged.
Check both sides of the pairing threshold, including a short final tile.

The [BF16 split worker](../../../../clumsy-kernels/nn/src/gemm/split.rs) writes
one F32 plane per partition. Budget `4 × s × b × M × N` bytes of global
workspace, written once and read once, separately from each workgroup's
shared panels. Time the multiply and reduction separately to locate the cost.
To decide whether splitting pays, time the complete sequence, including any
required initialization, against an unsplit control. Don't add separate medians.

**Panel depth is not reduction order.** A deeper panel can group the same
matrix steps in the same order within each partition. For equal partitions
of whole panels, check `K % (s × BK) == 0`, not just `K % BK == 0`. If each
half has an odd number of K16 steps, keep the eligible K16 copy rather than
moving a term across the split to fill K32.

If repartitioning is allowed, use a [cancellation probe](../../../../clumsy-kernels/tests/gemm.rs)
that distinguishes the trees. In one dot product put `−2²⁵` in the first
quarter, `+2²⁵` then `1` in separate steps of the second, and zero elsewhere.
With ordered F32 accumulation, two halves give `1` (the large terms cancel
first); four quarters give `0` (adding `1` to `2²⁵` loses the unit).

## Measure paired experiments

Load baseline and candidate into one process and use the same buffers, stream,
launch geometry and input bits when the harness permits. Warm both. Alternate
A-B-B-A phases, each timing a batch of launches with GPU events. Define a cycle's
`A_i` and `B_i` as the mean of its two phases per variant; summarize
`median(B_i / A_i - 1)` for a candidate change and `median(custom_i / vendor_i)`
for the reference ratio. Keep raw phases and directional consistency. Label
separate time medians explicitly; their ratio need not equal the paired result.

Use [shared GPU admission](../../../../AGENTS.md#numerical-parity-and-available-hardware)
and match power policy. Profile only to resolve a concrete ambiguity, then accept
performance from warmed runs outside the profiler. A single replayed capture is
not another timing study. For a small ambiguous change, repeat only if the
variation could change the decision; do not keep sampling until a win appears.

Change one of grid, tile decomposition, stage count, tile order, address factoring,
or loop policy at a time. State the expected native effect and a falsifier first.
Once a simpler change produces the intended schedule, do not layer a second
prefetch or copy abstraction onto it without remaining evidence. Keep mixed
workload tradeoffs explicit; do not replace whole-candidate results with the best
intermediate result from each layout.

Separate **selection** from **execution**: compare the ordinary selection with
the fastest measured legal choice, then that choice with the matched vendor.
If both custom times agree, changing the ranking cannot close the gap within
that menu. Eligibility comes first: a faster tile that cannot address a panel,
fit the launch or resolve in the loaded image is not a candidate.

## Separate grid policy from residency

Query the actual loaded function with its workgroup size and dynamic shared
allocation. Inspect registers, allocation granules, static/dynamic shared bytes,
local/private storage and resident workgroups before interpreting occupancy. Keep
these distinct:

- The hardware units used for work distribution.
- The units returned by a driver occupancy query.
- The number of simultaneously resident workgroups.
- The number of queued workgroups and the logical tiles per persistent workgroup.

For one equal-duration job per block and one resident block per unit, `S` units
need `ceil(J/S)` passes on a full grid. Estimate slot fill as
`J / (S × ceil(J/S))`. Just over one pass can be worse than just under it.
This is a diagnostic model, not measured occupancy. Recompute for the loaded
resource limits, grid-stride trips and unequal edge costs. For split K, use
the actual first-pass job count and check the reduction grid separately.

Use an existing explicit-grid option to test a residency-sized, current or full
grid before adding planner infrastructure. A larger grid can improve work
distribution while losing operand reuse; a resident-sized grid can leave useful
scheduling flexibility unused. Trace the actual tile recurrence and estimate the
remaining work per workgroup before claiming a tail-wave saving. Check both B layouts
and a larger working set before promoting a grid rule.

For a different subgroup decomposition, count aggregate fragment loads, copies
and barriers per workgroup per K panel, not just work per work-item. More resident subgroups can
duplicate operand reads or add issue work. Reject a slower decomposition even
when registers fall and occupancy rises. Treat compiler launch bounds as a
separate experiment: verify the metadata and emitted code changed in the intended
way before timing. A maximum-thread annotation does not establish every logical
coordinate fact that a copy loop needs.

## Trace each operand from load to use

1. **Requests or transactions?** For each input, sketch the byte addresses of
   adjacent lanes in one load. Row-major B is contiguous along N; physically
   transposed B is contiguous along K. The same logical reads can touch very
   different numbers of sectors. If requests match the model but transactions
   do not, fix lane ownership or packet width before adding more reuse.
2. **Interior or tail?** Check [packet admission and gather](../../../../clumsy-compute/src/nn/tile.rs)
   separately for A and B. An odd pitch or a shifted batch origin can turn
   *every* panel into scalar gathers. Hold shape and legal tile fixed; vary one
   operand's alignment at a time, then both. Distinguish this from a final
   partial K panel. Hoist a decision only if panel steps and valid extents prove
   it remains true. Keep zero fill, valid-only stores and mixed packet/scalar cases.
3. **Bytes or waits?** If transactions are already efficient, inspect the first
   dependent instruction. Packing or storing A can force a wait before B even
   issues. Try a bounded group of independent gathers before their stores, or
   consume a completed panel while the next loads are in flight. Verify the order
   in native code and check registers, spills and timing on both layouts. Keep
   all participants through publication and slot reuse; test zero, one, odd and
   even panel counts so the pipeline fills and drains correctly.

## Remove demonstrated address and storage work

Factor an affine address into a uniform panel origin and invariant lane/round
displacements when the existing contract permits it. Preserve pointer-width
arithmetic and widen before overflowing products or sums. Check whether repeated
stride products left the hot loop, and whether their longer live ranges increased
register demand or changed scheduling. A lower instruction count can still lose.

If a full-panel copy retains impossible guards, trace which range fact the compiler
lacks. Expose already-required workgroup/lane bounds at the unsafe configured worker,
using the existing assumption mechanism. Verify the planner and every caller
already satisfy them. Do not assume away a legal tail or add a stronger contract
to a generic execution primitive merely to optimize one configured worker.

For a small fixed fragment/packet array that becomes addressable private storage,
inspect dynamic indexing and iterator state. Try constant-indexed value selection
or `#[rustc_unroll(full)]` on the specific loop whose expansion removes that
addressability. Keep inlining and loop expansion separate; do not unroll large
tables indiscriminately. Zero allocator spill counts do not rule out addressable
operand arrays. An unroll annotation can leave the native function unchanged;
check the artifact before attributing a result to it. Literal packet selection can
also enable expansion of a neighboring compute loop, so inspect that loop as well.
Verify private storage and executed scratch accesses, then timing: removing
private traffic does not repair extra instructions or lost lookahead.
Use the [AMDGPU storage guide](../../../../docs/src/development/amdgpu-optimization.md)
to distinguish these cases.

Recompute the consumer's shared-memory bank groups whenever tile geometry
changes, even if global loads still coalesce. For example, an unpadded BF16 A
panel has a row pitch of `2 × BK` bytes. Doubling BK changes the spacing between
lanes reading adjacent rows even when each still reads eight values. Map the
actual fragment-load lanes. If the predicted conflicts could explain the gap,
hold geometry fixed and compare layouts.
Preserve packet alignment, panel extent and the producer/consumer mapping.
Preserve any paired-read displacement used by the consumer; removing producer
conflicts while breaking a consumer's constant second-half offset is incorrect.
Exercise the map's bijection and packet preservation on CPU, then verify native
bank services/conflicts. A swizzle that fits one packet size or fragment layout is
not automatically valid or beneficial for another dtype's product.

## Read CUDA execution evidence

Follow [CUDA optimization](../../../../docs/src/development/cuda-optimization.md)
and [native profiling](../../../../docs/src/development/profiling.md#comparing-optimized-rust-kernels-with-aten)
for commands. Inspect the changed function's PTX/SASS and loaded resources.
Distinguish static instruction records from executed warp instructions and
predicated-on thread counts. Separate entry/tile-origin work from the repeated
K loop before describing additional hot-loop work.

When totals are similar but time differs, compare uniform versus ordinary
register arithmetic, load/tensor interleaving, dependencies, live ranges and
operand reuse. Instruction-slot distance is evidence of scheduling order, not
measured latency. A change to one layout specialization can alter another within
the same entry, so keep that layout as a timing/resource control. Equal residency
and zero local bytes rule out some explanations, not every scheduling regression.

Use counters that cover the emitted instructions. A generic shared-load metric
can omit LDSM; query supported metrics and use the LDSM instruction metric
`smsp__inst_executed_op_ldsm.sum` when appropriate. Relate tensor activity,
eligible warps, scoreboard/barrier stalls and memory services to the predicted
mechanism. Do not interpret a stall ratio per issue-active cycle as a percentage
of elapsed time. Distinguish L2 request/miss counts from DRAM bytes, and check
absolute work as well as normalized rates.

## Read HIP execution evidence

Preserve the distinction between physical CUs and driver multiprocessors on RDNA
WGP-mode devices. Inspect the actual wave/CU/WGP mode, installed runtime version
and occupancy-query units before forming a whole-device capacity. Older runtime
calculators can differ in WGP LDS scaling, allocation rounding and mode
normalization. Check the version-matched implementation when its answer conflicts
with resource arithmetic; do not apply an unexplained factor of two. Use physical
CU counts for a CU-based distribution policy and driver units for a query whose
result is defined per driver unit. Existing [GridCap policies](../../../../clumsy-compute/src/launch.rs) express that
distinction; an occupancy estimate alone does not justify replacing a measured
persistent grid or changing ordinary work to a cooperative launch.

For PMC setup, follow [Enable AMD hardware counters](../../../../docs/src/development/profiling.md#enable-amd-hardware-counters).
Identify the physical device, hold its shared lock through the power-mode change,
capture and restoration, elevate the sysfs writer with `sudo tee`, read back the
selected value and restore the saved mode even on failure. A plain non-root
write failure does not establish that the container cannot change the mode.
Confirm nonzero instruction counters on a known executing kernel before using an
all-zero capture as evidence; an individual stall counter may legitimately be zero.

Record the mode. `profile_peak` and `profile_standard` are diagnostic operating
conditions, not transparent observer settings: they can change relative kernel
performance. If favorable PMCs contradict normal-mode timing, compare unprofiled
baseline/candidate pairs in each mode to separate the power-mode effect from the
profiler effect. Accept performance in the intended operating mode and restore
the previous setting. Keep normalized wait fractions separate from absolute
cycles or counts; a fraction can rise while the whole kernel becomes faster.

## Transfer mechanisms and qualify their scope

Trace the neighboring dtype's actual product, operand representation, instruction
capability, staging, accumulation and epilogue before copying a policy. Separate
full-precision FP32/F64 paths from reduced-precision matrix paths. Reuse a shared
memory/execution/product adapter when two real callers share the same contract;
add a small private policy only where independently useful choices must differ.
Do not add a public tuning API or extra entrypoint merely to express an experiment
already possible through an existing typed worker or launch option.

If a larger tile raises register allocation even for the small-tile branch,
compare fixed geometries selected on the host. A grid-uniform branch still
shares the kernel's resource budget.

Require a measured marginal benefit for each additional specialization. Fix
avoidable work in the common loader and rank the existing legal tiles first.
Compare the proposed menu with the same menu minus that entry, not just with
the old default. Show a repeatable win over the best remaining legal choice
on a real workload, with paired times, variation and a reason (for example,
panel reuse versus idle SMs). Check nearby shapes, tails and both layouts for
regressions. Report the effect on ordinary dispatch, image bytes and tuning
cost. If a shared implementation matches it, use that instead.

For a neighboring format with the same lane map and accumulator, hold the
schedule fixed first. Use the same values, exactly representable in both formats.
Compare native instructions, registers and paired time. Investigate a gap common
to both types at the shared schedule before adding a dtype-specific policy.
On images without the matrix instruction, count the expanded conversions and
scalar steps per unrolled tile. Compare rolled K steps and register widening
before materializing a wider buffer. Check image size and spills as well as time.
Keep common entry names for equivalent native and widening paths. If a large
tile is too expensive to emulate, omit it from that build and select from the
[loaded image's exports](../../../../clumsy-kernels/src/family_facts.rs), not
from the card model. A newer GPU can load an older image.

Scope retained policy by its mechanism, such as packet layout, tile geometry or
instruction capability, rather than a tested card, exact matrix size or a dtype
label that hides those facts. Measure each affected layout/backend. Reuse
unchanged artifacts and existing checks; do not turn a narrow predicate change
into an unrelated dtype or model sweep.

For grouped tile order, prove complete-strip and trailing-strip coverage exactly
once, then execute a complete group followed by a partial group, with multiple
N tiles and a nontrivial physical-grid stride. A one-column domain
or fewer tile rows than a group can leave the new map unexercised. Explicitly
instantiate the changed product in the CPU test if ordinary host dispatch uses
a different backend emulator. Check independent bounded-oracle results, guards
and varied-input baseline parity; distinguish sampled oracle checks from full
output comparisons. Match the retained native image to the qualified source and
report untested architectures without imposing a tested-device allowlist.

Trace ordinary public dispatch as well as explicit benchmark entry selection.
A qualified worker can remain unreachable from the default operation. Connect it
through the existing resource/entry probe, preserve owner, capture and vendor
ordering, and observe an actual public-operation launch. Optional entry or
geometry rejection can fall back; image, ABI and enqueue failures must propagate.
