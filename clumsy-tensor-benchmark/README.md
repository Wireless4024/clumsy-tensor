# Clumsy's Tensor Benchmark

Clumsy-only exported-kernel inventory and benchmark runner. Kernel loading,
allocation/binding checks, retained resources, launch planning, execution and
device timing belong to `clumsy-tensor` and its existing backend owners. This
crate supplies workload recipes, measurement protocols, records and queries.
It does not contain a second driver or a copy of the kernel argument ABI.

## Current coverage

The inventory enumerates **every export declared by this build for the selected
backend**. It is not a claim that every entry has been exercised. All 48 forward
F32/F64 arity families have executable recipes, including comparisons (U8 output),
bound parameters, FMA and all four integer-mask where signatures. Selection
defaults to add; use `--operations` or `--all-forward`.
The first optimization domain is forward F32/F64 non-GEMM. Other dtypes,
backward operations and GEMM remain visible in the catalogue, not measured by
this sweep. No kernels are optimized here. The separate
[native LibTorch baseline tool](../tools/libtorch-kernel-baseline.md) collects
references for these workloads; the other exported entries remain pending.

Sum reductions are selected explicitly with `--operations sum-all,sum-rows,sum-columns`;
`--all-forward` retains its existing 48-family arity scope. These recipes use the
production `PreparedReduce`, typed sum export and launch plan, not a second reduction.
Input shapes are `[elements / columns, columns]`, with 256 columns by default.
Full sum outputs a scalar; row/column sums retain the reduced axis as one.
`--sizes` counts input elements for sums. Native full sums use `FullSumPlan` and
the `clumsy_sum_all_*` entry, with retained partial scratch for larger inputs.
The existing graph timer encloses both launches; results report the executed
entrypoint and optional `second_launch` as well as the first `launch`. Each
launch reports `workgroup_count` and `workgroup_size` in X, Y, Z order.
Device identity distinguishes `compute_unit_count` from the driver's
`multiprocessor_count` (see [launch facts](../docs/src/kernels/launch.md#hardware-facts-versus-compiled-function-resources)).
Large F32/F64
CUDA/HIP columns and large F32 CUDA/HIP rows use the production `ColumnSumPlan` and `clumsy_sum_columns_*`,
including both passes when needed. Other row/column scheduling retains
`clumsy_sum_to_*`. Stride-2
inputs preserve the two-dimensional shape and have a one-element storage offset.
The native reference calls `at::sum_out` in the input dtype on the saved view.
Its declared mixed-error budget is the existing sum budget from
`tools/pytorch-parity.md`: F32 `atol=1e-4, rtol=1e-5`; F64 `atol=1e-11, rtol=1e-12`.
No reduction tree, accumulation dtype or tolerance is changed after measurement.

The focused sum matrix is 36 cases: both dtypes, `--sizes 4Ki,1Mi`, the three
sum operations, and `--layouts contiguous,transpose,stride2`. This covers one,
few and many output jobs with reduction extents from 16 to 1,048,576. Preparation,
input generation and output allocation remain outside timing.

Extrema are selected with `--operations min,max,argmin,argmax`. Each operation
runs full, axis-zero and axis-one reductions on the same two-dimensional layouts
as sums. F32/F64, `--sizes 4Ki,1Mi` and `--layouts contiguous,transpose,stride2`
produce 144 cases. Every backend uses the production `ExtremePlan` and its typed
entries, including retained scratch and both launches when partitioned. Values
retain their input dtype; arg outputs are U32.
The native reference runs `at::amin_out` / `amax_out` for value-only work and
`argmin_out` / `argmax_out` with native I64 output. Correctness alone downloads and
range-checks those indices before U32 serialization; timing includes no cast kernel.
The finite saved-input matrix requires bit-exact comparison. NaN propagation,
signed-zero equivalence and lowest-logical-index ties are separately checked at
the reduction/Tensor owners; no first-NaN-payload or value signed-zero promise is imposed.

Softmax forward is selected with `--operations softmax --layouts contiguous`.
`--columns` sets the last-axis width and each requested element count must be a
multiple of it. `softmax-v1` saves dense two-dimensional F32/F64 logits in [-8,8],
with the same output shape and numeric `axis=1`. Tensor and benchmark execution
share `RowKernel::softmax`; actual selected entry and launch are saved in each
record. The native reference is `at::_softmax_out(output, input, 1, false)` on
the identical saved input, without dtype promotion. The unchanged mixed-error
budgets are F32 `atol=1e-7, rtol=1e-5`, F64 `atol=rtol=1e-12`; qualification is
not bit-exact. Allocation and input preparation are outside timing. This does
not add softmax to the existing 48-arity `--all-forward` selection.

The focused softmax matrix uses widths 32, 128, 256, 1024, 4096, 16384, 33 and
1025; each has one row, four rows and approximately one million elements, for
48 cases across both dtypes. Public Tensor tests separately cover empty shapes,
width boundaries, nonfinite classes, small exponentials, strided/offset inputs
and repeated prepared CUDA graph output with canaries.

RMSNorm and LayerNorm forward are selected together with
`--operations rms-norm,layer-norm --layouts contiguous`. The input shape is
`[elements / columns, columns]`, with `--columns` setting the last-axis width.
The `rms_norm-v1` / `layer_norm-v1` recipes save F32/F64 input in [-1,1], a
column weight vector in [0.5,1.5], LayerNorm bias in [-0.25,0.25], and `eps=1e-6`.
They bind the production `NormArgs` and typed normalization entries, so their
launch plans are the same ones used by Tensor. `--all-forward` is unchanged.
The native reference calls the actual returning `at::rms_norm` / `at::layer_norm`
APIs on identical saved input/weight/bias bits. Graph timing excludes host
allocation work but includes all device work selected by those APIs, including
statistics outputs or multiple launches; there is no synthetic out-copy wrapper.
Mixed-error budgets remain F32 `atol=1e-6, rtol=1e-5`, F64 `atol=rtol=1e-12`.

CUDA LayerNorm Pytorch/Fast distributes the logical Welford workers
across a workgroup while preserving their input partition, update formulas and
reduction tree. Empty logical groups need no physical subgroups.
The [RMSNorm planner](../clumsy-kernels/reduce/src/rows/rms.rs) uses a workgroup
per row for F32 widths of at least 128 and F64 widths of at least 8192. Its
size depends on both the row count and width. Shorter rows use the subgroup
path. The statistics are input-dtype `mean(x*x)` followed by `rsqrt`, not Welford.
Aligned F32 rows use the existing `Simd128` abstraction for 16-byte packet IO;
the width and every participating pointer must preserve alignment. Misaligned
offset-contiguous views and irregular widths retain scalar IO. LayerNorm's four
packet values still undergo sequential reference Welford updates. Its bounded
F32 count increments directly, avoiding integer-to-F64-to-F32 conversions.

Cross-entropy forward is selected with `--operations cross-entropy --layouts contiguous`.
The `cross_entropy-v1` recipe uses F32/F64 logits in [-8,8], shaped
`[elements / columns, columns]`, and contiguous I64 labels
`(row*17 + seed%columns)%columns`. It binds the production `CrossEntropyArgs` and
typed forward entry, returning one loss per row without class weights, ignored
labels, smoothing or batch reduction. The native reference calls the actual
returning `at::cross_entropy_loss` with `reduction=None`, including all selected
device work rather than a replacement log-sum-exp kernel. The fixed existing
cross-entropy budgets are F32 `atol=1e-6, rtol=1e-5` and F64
`atol=1e-11, rtol=1e-12`. Saved logits and label bits are shared by both backends.
Labels are valid by construction; allocation, preparation and the separate
Tensor label-validation/readback are excluded from these prepared device timings.
This does not qualify end-to-end Tensor latency, backward, other label dtypes or
exceptional/invalid labels. `--all-forward` retains its existing arity scope.

CUDA forward uses a workgroup per row from 4096 classes: 256 work-items for F64 and
width 4096, 1024 for wider F32. Aligned F32 rows divisible by four use `Simd128`
loads; offset-contiguous and irregular rows retain scalar loads. Both paths keep
input-dtype max/exp-sum/log arithmetic and the shifted loss formula. Narrow CUDA
rows, backward and other backends retain their existing schedules. The shared
subgroup and workgroup reductions also serve softmax without changing its reduction sequence.

Sort/argsort are selected with `--operations sort,argsort --layouts contiguous`.
The `sort-v1` / `argsort-v1` recipes use the production typed `RowSortArgs`
entries on F32/F64 rows of `--columns` elements. Inputs are saved finite values
in [-8,8]; the fixed recipe is stable ascending. Sort writes values only;
argsort writes U32 indices. Native references call the actual returning
`at::sort` and `at::argsort` stable APIs, including their sorted-value and I64
index work. I64-to-U32 checked serialization occurs only after correctness
execution on the host, never in timing. Finite outputs/indices must match exactly.
These timings do not imply identical output traffic: ATen sort also produces
indices, and native argsort carries I64 rather than U32 indices. Existing
Clumsy bit-total ordering for NaNs and signed zeros is a separate contract,
not claimed as native sorting parity by these finite fixtures. Preparation,
allocation and readback remain outside device timing; `--all-forward` is unchanged.
CUDA F32/F64 rows of 2–4096 columns use one workgroup per row over injective
integer-transformed keys. Rows up to 128 columns use a comparison network
with 64 work-items; rows of 129–4096 columns use 128 work-items with 2–32
register-held keys each and stable four-bit LSD radix passes. Packed per-item
counters feed a workgroup prefix scan; counters and bank-padded key/index
exchange reuse shared memory across uniform workgroup barriers. Original columns break equal-bit
argsort ties in the short network, and stable radix passes preserve those ties
in longer rows. Keys-only sorting does not allocate an index tensor. Wider rows,
other dtypes and other backends retain the serial implementation.

Data copy is selected with `--operations copy`; it does not change `--all-forward`.
F32/F64 sources use production `PreparedCopy`, typed data exports and their launch
policy, writing a separate contiguous destination without dtype conversion.
The 16-case `--sizes 4Ki,1Mi` matrix covers contiguous, transpose, stride-2-with-offset
and row-broadcast sources, with one production entry per case. The native reference
uses `output.copy_(input)` on the exact saved view and requires bit-exact output.
This compares complete device copy operations, not necessarily two kernel launches;
allocation, metadata upload and input preparation are outside timing.

Data fill is selected with `--operations fill` and uses only contiguous output,
with no input backing. F32/F64 at `--sizes 4Ki,1Mi` gives four cases. The recorded
scalar is 1.25; the production fill export is compared bit-exactly with ATen
`output.fill_(value)`, with allocation outside timing. This representative finite
nonzero value does not qualify other scalar values or dtypes.

Indexing reads are selected together with `--operations index-select,gather`.
Both use production `PreparedIndex`, I64 indices, F32/F64 values and separate
contiguous outputs. Each requested source layout runs axes 0 and 1 on a 2D shape
with 256 columns by default (`--columns` overrides this). Source and output shapes
are equal in this representative matrix; index_select has an axis-length vector,
whereas gather has one index per output. Contiguous indices follow
`(floor(i/2)*17 + seed%bound)%bound`, deliberately repeating valid positions.
`--sizes 4Ki,1Mi --layouts contiguous,transpose,stride2` gives 48 cases.
The saved source/index backings, views and axis feed native ATen
`index_select_out`/`gather_out`; comparison is bit-exact. Timing measures the
production read kernel with indices valid by construction. It excludes allocation,
metadata upload and the separate Tensor index-validation kernel/readback, so it
is not end-to-end Tensor API latency. Invalid/sentinel indices, strided indices,
backward and update operations are outside this qualification.

Scatter is selected separately with `--operations scatter`. It uses production
`PreparedIndex` with F32/F64 source/base values, contiguous I64 indices and a
separate contiguous output. Sizes count base/output elements. Source and index
shapes match the base except that the selected axis has `max(1, base_axis/2)`
elements; source and base both use the requested layout. Each lane rotates its
source-axis coordinates by `seed%base_axis`, giving unique destinations and,
when the base axis has more than one element, untouched base values to check.
`--sizes 4Ki,1Mi --layouts contiguous,transpose,stride2` gives 24 cases across
axes 0 and 1. Native ATen `scatter_out(output, base, axis, indices, source)`
consumes the exact saved source/index/base backings and requires bit-exact output.
Both timed operations produce the complete separate output on every invocation,
including untouched base values. ATen copies the base; Clumsy can fuse winner
selection with output production. Preparation, allocation and Clumsy's separate
Tensor validation/readback remain excluded.
Duplicate overwrite is checked separately by the Tensor indexing tests against
Clumsy's deterministic last-source-position-wins contract, not against ATen's
unordered duplicate writes. Sentinel indices, additive updates, backward and
other dtypes are not qualified by this baseline.

Additive indexing uses `--operations scatter-add,index-add` with the same
source/base shapes, layouts and unique rotated destinations as scatter.
Scatter-add has one I64 index per source element; index-add has one I64 index
per source-axis position, shared by all lanes. The 4Ki/1Mi F32/F64 matrix has
48 cases. Native `scatter_add_out` and `index_add_out` (alpha=1) consume the saved
backings and include the base copy in every timed invocation. Clumsy produces a
separate output from the base. Scatter-add may use a base-copy pass followed by
unordered atomic updates; index-add retains source order.
Unique destinations require
bit-exact results: each touched value receives exactly one addition.
This does not qualify repeated-destination arithmetic against ATen's accumulation
order. CPU/CUDA/HIP tests separately check exact, order-independent duplicate
scatter-add sums and source-order cancellation for index-add. Tolerances are unchanged.
Allocation, metadata upload, validation/readback, sentinels and other dtypes remain
outside this kernel-level baseline.

Cases:

- Flat inputs through both contiguous and strided entries where exported.
  FMA/where each have one export supporting both layouts, not two role variants.
- Strided entry with RHS (binary), multiplier/true branch (ternary), or unary input transpose, stride-2 plus a
  one-element origin, or row broadcast. The transpose/broadcast shape uses 256 columns.
  `--columns` selects another width, which must divide each requested element count;
  for example `--columns 257 --sizes 4112,1052672`. Arity flat/stride-2 cases are unchanged.
  Nondefault column counts are saved in case metadata; omitted counts preserve
  existing serialized cases and identities.
- F32 and F64; seeded uniform inputs in `[-1,1)`, recreated independently for
  each case. Sqrt/rsqrt/reciprocal/log/powf and division denominators use `[0.25,2)`;
  rounding uses `[-4,4)`. Comparisons use signed integer-valued grids with
  equal and unequal pairs. Where masks cycle through 0/1/2 (and -1 for I64).
- Representative typed parameters: UAdd/USub 0.25, UMul/UDiv 1.25, ELU alpha
  1.25, affine `(mul=1.25, add=-0.25)`, Powf exponent 1.75, Powi exponent 5.
  Configured policies/activation variants use actual compiled defaults, saved
  in `parameters`. This is not an exhaustive parameter or special-value grid.
- Output element counts: **4Ki, 64Ki, 256Ki, 1Mi, 4Mi, 8Mi, 16Mi, 32Mi, 64Mi,
  128Mi, 256Mi**. Ki/Mi mean powers of two, not bytes; 256Mi is 268,435,456
  elements. A two-entry family's complete matrix contains 110 cases.
  `--all-forward --sizes 4Ki,1Mi` produces 940 cases, covering 182 exports.

The largest F64 stride-2 FMA case requires 10GiB of live device payload, plus runtime,
module, allocator and graph overhead. `--max-allocation-bytes` records cases
above an explicit budget as `blocked`; it never substitutes a smaller tensor.
Correctness also needs host space for downloaded backing allocations. These
recipes are a starting matrix, not comprehensive shape/stride or numerical
edge-case coverage.

## Build and run

Run from the workspace root. No Python/PyTorch dependency is needed.

```sh
cargo build --locked -p clumsy-tensor-benchmark --features cuda
B=target/debug/clumsy-tensor-benchmark

# No device execution: enumerate built exports and artifact hashes.
$B inventory --backend cuda --output target/kernel-bench/catalogue

# Short development runs, kept separate.
$B run --mode timing --sizes 4Ki,1Mi --repetitions 32 --samples 5 \
  --output target/kernel-bench/add-timing-smoke
$B run --mode correctness --sizes 4Ki,1Mi \
  --output target/kernel-bench/add-correctness-smoke

# Export every forward family at representative sizes for native reference checks.
$B run --mode correctness --all-forward --sizes 4Ki,1Mi \
  --export-assets --output target/kernel-bench/forward-correctness

# Full planned size sweep, Clumsy timing only.
$B run --mode timing --output target/kernel-bench/add-sweep
```

For HIP, build with `--features hip` and select `--backend hip`. Build the
native family images for the selected GPU first, as described in
[HIP setup](../docs/src/backends/hip.md). Keep `CLUMSY_HIP_FORCE_STREAM_ORDERED`
unset; graph timing does not need stream-ordered allocation.

Native CUDA/HIP runs accept `--kernel-images <directory>` to prefer prebuilt
images through the existing device loader. Use its named bundle files, such as
`unary.gfx1201.hsaco`, `binary.gfx1201.hsaco`, `ternary.gfx1201.hsaco` and `data.gfx1201.hsaco`. This permits A/B image comparisons
with one host executable; the loaded image hashes remain part of execution
identity. Omitted modules retain the loader's normal fallback behavior, so check
the recorded hashes before treating a run as the intended variant.

Each output directory must be **new**; existing records are not overwritten or
appended to accidentally. Omitting `--output` generates a directory under
`target/kernel-bench`. Other useful controls are `--ordinal`, `--dtypes`,
`--layouts`, `--seed`, `--warmup`, `--samples` and `--repetitions`; use `run --help`.
Build optimization of the host harness is separate from optimization of the
embedded device images. Records fingerprint the actual harness and selected
images; do not identify a build by the checkout's commit alone.

### Independent correctness and timing

`--mode timing` never performs numerical readback/checking. It warms the ordinary
prepared invocation, primes its timing resources, then retains raw samples of
device time for a serial batch, divided by the recorded repetition count. Loading,
input generation, binding, allocation, graph creation/upload and priming are
outside the measured interval. CUDA/HIP use events around graph replay.
Device scheduling and any queue gaps remain inside it, particularly
important at 4Ki. This is **not** per-dispatch latency or end-to-end API time.
Logical GB/s counts the recipe's logical reads and output write using their
actual dtypes, not measured DRAM traffic;
broadcast/cache reuse can make it misleading as a physical bandwidth estimate.

`--mode correctness` runs one invocation and downloads its real input/output
backings. For add, independent host scalar addition in the input dtype checks every
output bit, with mismatch counts, a first mismatch and backing hashes retained.
It is labelled `local_host_scalar_add`, **not PyTorch parity**, and does not
establish mathematical accuracy for other operations. Other forward collection checks
only output finiteness and records that no local mathematical reference was
used. A passing local collection alone is **not numerical parity**.

Native LibTorch qualification requires exact bits for arithmetic/copy/selection,
rounding, square/cube, affine/FMA and comparisons. Inexact operations
require finite outputs and `abs(actual-reference) <= atol + rtol*abs(reference)`
for every element: F32 uses `atol=1e-6`, `rtol=1e-5`; F64 uses both `1e-12`.
These fixed budgets are saved with each case and included in its identity.
Collect and pass the independent reference checks before performance comparison.

`--export-assets` additionally saves exact input backings and output under the
correctness run's `assets/`, with byte lengths and hashes in each result. It
requires `--mode correctness` and an explicit `--output` in owned scratchpad
space. The PyTorch tool reconstructs the recorded layouts from those bytes,
then collects separate correctness/timing runs and compares them with the suite.
No numerical readback or asset export is added to timing mode.

These modes can be scheduled as independent jobs, without timing waiting for
correctness. **Reserve the physical GPU externally. Never run them concurrently
on the same physical GPU**, including different ordinals that alias a device.
Different GPUs or already-downloaded host-only validation can run independently.
There is no automatic interprocess GPU reservation in this crate.

Timing remains numerically unqualified until separate passing evidence matches
its `validation_key` and execution provenance. The key includes the actual
harness/image identity, backend/device description, case, seed/generator,
layouts/dtypes, parameters, launch and numerical contract (including any fixed tolerance); it
excludes timing protocol and run ID.
For `supplied_ptx`, the retained bytes can be a locally assembled cubin
(`executable_image`) or the PTX sent to the driver (`jit_input_only`).
Driver JIT input does not fingerprint the generated machine code.
The current device description uses ordinal/name/GPU
facts, not a UUID or driver-version attestation: inspect that provenance before
cross-machine or driver-upgrade comparisons. The report does not automatically
promote timings to correctness-qualified results.

### Backend growth

`--backend cuda|hip` and feature flags keep case/result meanings shared.
CUDA and HIP use native events around retained graph replay through the same
Tensor preparation/timing owner. Results identify `cuda_graph_device_time` or
`hip_graph_device_time`. There is no host-clock fallback.
HIP records the actual retained HSACO hashes,
processor/runtime, advertised pool capability and selected allocation policy.

Ordinary HIP owners use synchronous `hipMalloc` / `hipFree` because
stream-ordered pool churn can corrupt data on the affected gfx1201 configuration.
`CLUMSY_HIP_FORCE_STREAM_ORDERED=1` remains a diagnostic opt-in when supported.
See the [allocation policy](../docs/src/development/troubleshooting.md#hip-allocation-policy).

Graph timing uses retained, preallocated buffers. Allocating before capture
does not require enabling stream-ordered allocation, and graph timing support
does not establish cooperative-kernel safety on every AMD processor.
Add numerical recipes here using the same preparation interface. Do not add another module
loader or launcher to this crate. Backend-specific unsupported exports remain
visible through the built artifact inventory.

## Record layout and later queries

- `run.json`: schema version, run/build identity, selected runtime images and
  device, protocol context, planned count and capabilities.
- `artifacts.jsonl`: one embedded artifact inventory per module.
- `inventory.jsonl`: one export per line, with ABI and recipe coverage.
- `cases.jsonl`: requested cases, including ones subsequently blocked.
- `timings.jsonl` **or** `correctness.jsonl`: one completed/blocked/error record
  per case. Timing records retain all sample means and exact repetition counts.
  An incomplete file is visible as observed results fewer than planned cases.

JSONL is the durable format; no database server or generated index is required.
The built-in report streams lines, so the inventory can grow without loading
the whole dataset:

```sh
$B report target/kernel-bench/add-sweep
$B report target/kernel-bench/add-sweep --entry clumsy_add_f64_strided
$B report target/kernel-bench/add-sweep --status blocked

# Ad hoc streaming projection with jq, if installed.
jq -c 'select(.case.dtype == "f64" and .status == "measured") |
  {entrypoint, layout:.case.layout, elements:.case.elements,
   median_us:.timing.median_us, validation_key}' \
  target/kernel-bench/add-sweep/timings.jsonl
```

Keep regenerable development runs under `target`. For a retained baseline, copy
the **whole reviewed run directory** into the task's owned
`.agents/scratchpad/<slug>/kernel-baselines/<baseline-id>/` and leave it immutable.
Keep associated timing/correctness run directories together; retain both
manifests rather than mixing rows under another run's manifest. Baselines contain
records/hashes by default, not multi-gigabyte input/output tensors. Later
query/index formats can be derived from these files.
When exporting reference assets, retain the `assets/` directory too. Reusable
tools belong in Git; baseline JSONL, binary assets and logs stay in scratchpad.
