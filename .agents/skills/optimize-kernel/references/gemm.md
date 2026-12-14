# GEMM diagnosis and transfer

Use this reference for dense GEMM launch, address, staging and dtype changes.
Start from a measured gap; choose one experiment that can explain it.

- [Fix the numerical and memory contract](#fix-the-numerical-and-memory-contract)
- [Measure paired experiments](#measure-paired-experiments)
- [Separate grid policy from residency](#separate-grid-policy-from-residency)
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

## Separate grid policy from residency

Query the actual loaded function with its workgroup size and dynamic shared
allocation. Inspect registers, allocation granules, static/dynamic shared bytes,
local/private storage and resident workgroups before interpreting occupancy. Keep
these distinct:

- The hardware units used for work distribution.
- The units returned by a driver occupancy query.
- The number of simultaneously resident workgroups.
- The number of queued workgroups and the logical tiles per persistent workgroup.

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

For shared-memory conflicts, derive the bank-group addresses used by the actual
fragment-load cohort from lane mapping and row pitch. Test a layout change whose
predicted service/conflict count is large enough to explain the measured cost.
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
