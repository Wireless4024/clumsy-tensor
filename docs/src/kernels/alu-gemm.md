# Dense GEMM architecture

`clumsy-compute::nn::gemm` owns computation. `clumsy-kernels-nn::matmul`
owns concrete kernel exports, launch plans and shared-memory allocation.
`clumsy-tensor` owns dtype policy, layout validation and backend dispatch.
The same compute workers are used by the exported kernels, not duplicated
behind a second kernel implementation.

## Building blocks

`Dense<T>` supplies matrix dimensions, strides, batch metadata and typed
memory handles independently of the NN argument ABI. The reference traversal
works with native global pointers. Dense workers that stage tiles with `TiledCopy`
request 128 B of L2 read-ahead. This is a cache hint, not a wider load or a
padding requirement. The same copy call works on CPU, CUDA and HIP; a backend
may ignore the hint. Workers that do not stage via tiled copies are unchanged.

`AluGemm<T, SUBGROUPS, SUBGROUPS_N, SUBGROUP_M, SUBGROUP_N, BK, STAGES>` derives logical tile
geometry. Each worker owns its actual scratch constants, including padding
and auxiliary state;
the kernel entrypoint allocates from those constants. In particular, direct-A
and overlap transpose A into padded rows and therefore need more than the
packed operand footprint.

`MmaGemm<Atom, SUBGROUPS, SUBGROUPS_N, MR, NR, BK, STAGES>` derives geometry from
`MmaAtom::M/N/K` and `Input` storage width. Native atoms cover TF32/F32,
FP16 with FP16 or FP32 accumulators, BF16/FP32, and E4M3FN/E5M2 with FP16
or FP32 accumulators. Narrow storage stays narrow in global/shared memory;
packed register fragments feed the actual native instruction. CPU atoms are
mathematical/layout oracles, not bitwise models of hardware reduction order.
Unsupported device targets have no native atom implementation.

The concrete forward ALU exports also cover FP64/FP32, BF16 with FP32
accumulation, and FP16/E4M3FN/E5M2 with FP32 or FP16 accumulation. Storage and
register arithmetic are separate policies. Inputs and output currently share
one storage dtype; FP8 scaling and mixed input/output storage are not added.
These exports can be loaded and benchmarked directly. `operation::linalg::gemm`
dispatches the narrow forward modes on CPU/CUDA/HIP, and ordinary `matmul`
takes dense F16, BF16, F8E4M3FN and F8E5M2 with the default policy. See [ALU precision variants](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/benchmark-alu-gemm.md)
and [native MMA benchmarks](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/benchmark-mma-gemm.md).

## Workers and dispatch

- `arithmetic`: storage, decoded operand, accumulator and final conversion policy.
- `alu`: storage-generic 64x128 forward tile with K16 panels on CPU/CUDA/HIP
  and K8 panels for FP64 shaders, with an 8x4 output fragment
  per work item, aligned storage transfers, transposed A shared layout, two ordered
  K steps and workgroup-local shared barriers. Arithmetic pairs remain two
  independent adjacent output columns. The FP64 and FP16/FP32 workers, the
  dedicated BF16, F16/F16 and raw-FP8 `_bt` exports, and the BF16 shader entry also stage
  dense transposed B directly into the same shared panel at M>=64 and N>=128.
- `alu::small`: a separate 8x16x16 BT worker with one row and four columns per
  work item in a 32-item workgroup. It stages BF16, F16 with F32 or F16 accumulation,
  and raw FP8 with the same arithmetic policies. Automatic selection uses the
  [packed small-tile policy](../features/clumsy-kernels.md#packed-small-bt-policy).
- `reference`: common batched/strided traversal with the selected FMA accumulation mode.
  Empty K initializes positive zero.
- `fallback`: shared 64x64 FMA tiles for row-major A and row-major or transposed
  dense B. Staging reads B in physical order without a separate transpose.
  The transposed panel uses an XOR bank mapping shared by its producer and
  consumer, preserving the consumer's constant second-half displacement.
  The tile handles edges, K tails and unaligned logical input origins.
- `fragment`: 64x64 register-fragment worker retained for small/skinny F32.
- `direct`: aligned complete 64x128 F32 tiles with row-major A. CUDA and HIP
  also stage dense transposed B directly from its N×K storage. Both layouts use
  FP32 FMA; neither requires an operand copy or TF32 conversion.
- `overlap`: two-stage direct-A loading for the large long-K band.
- `splitk`, `fused`: bounded independent-K partitions with ordered F32
  reduction, optionally performed by the last arriving workgroup.
- `mma`: storage-generic matrix worker, with typed atoms, swizzled shared
  layouts, asynchronous copies and a physical grid stride. Distinct M-tail
  entries zero-fill missing activation rows and mask output stores.

Eager GPU FP64 without a qualifying vendor route probes the existing typed ALU
tile for supported dense layouts. The probe retains the reference fallback for
a missing optional entry or insufficient launch resources. Capture, batching,
unsupported layouts and empty K keep the established reference route. The
operation preserves its input-owner, transfer and autograd behavior.

Nonbatched F32 without a qualifying vendor route uses the host `clumsy_kernels::gemm` operation.
GEMM binds `NN` on the device's stream with `with_module` and calls
`ModuleRuntime::execute_tuned::<GemmImpl>(&cache, args, TuningOptions::new(level))` with the typed
family bucket retained by that execution owner. The runtime handles CUDA/HIP
submission; GEMM owns the tile checks, split counts and reduction.
`AutotunableImpl` declares typed keys, candidates, heuristic preparation and complete
execution; `TuningCache<I>` shares a [backend-independent search loop](autotune.md)
with other operation families. Concrete CUDA/HIP adapters supply native event
timing. The thread-local registry groups native records by backend, versioned GPU
facts, module name and a fingerprint of that module's loaded bytes (driver JIT
input for CUDA PTX). Compatible execution owners on the same thread reuse the
same records; replacing a module invalidates only that module's lookups. The
cache keeps one `{searched_level, parameters}` per exact M/N/K, pair of input
stride vectors and input/output alignment classes. Storage and accumulation are
always F32 in this family; the output is contiguous. Buffers and scratch are
bound afresh, not part of the record. `gpu.module_tuning(&NN)?.cache::<GemmImpl>()`
gives typed access to these records (`borrow().get(&key)` or `borrow_mut().clear()`).
Keep this typed bucket across calls to avoid rediscovering its module and family.
Prepared GEMM candidates retain validated native entry handles for all their
stages, so measurement repetitions do not resolve names or ABI metadata again.
Arguments and scratch are still rebound for each new invocation, and launch
planning still consults current work and resources.
By default records live only in memory. Set `CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR`
to a private writable directory before starting the process to reuse tuning
across runs. For example, set it to `"$HOME/.cache/clumsy/tuning"` on a tuning
run and again on a later effort-0 run. JSON files live under
`<dir>/v3/<backend compatibility hash>/<module>/<executable identity hash>/<signature hash>.<level>.json`.
The shared selection policy uses the `v3` directory; older cache files are
ignored and may be removed. See [persistence](autotune.md#compatibility-and-persistence).
The signature includes the operation family's policy version. Only completed
nonzero search levels are saved, never timings, buffers or scratch. On a memory
miss the tuner checks the deepest saved level first, verifies the choice and
prepares it against the current buffers. Missing or malformed files are misses;
unwritable storage leaves in-memory tuning available. `clear()` affects memory
only; remove the directory to discard the saved results.

With the inference CLI's default logger, set `RUST_LOG=clumsy_kernels::autotune=debug`
to see the operation signature, candidates ranked by median GPU microseconds per
invocation, and the selected winner. Only measured searches log a summary.
Cache hits and untimed heuristic choices stay silent. Eligible
[packed GGML products](packed-ggml.md) use the same scheduler and logging contract.

To tune a model, run its ordinary forward once on representative inputs:

```rust,ignore
use clumsy_tensor::{do_tuning, TuningLevel};
let level = TuningLevel::from_env()?.unwrap_or(TuningLevel::Plans);
let output = do_tuning(level, || model.forward(&tokens)).await?;
```

`from_env()` reads `CLUMSY_KERNEL_AUTOTUNE_EFFORT` (`0`, `1`, `2`, or `9`).
Unset returns `Ok(None)`; an invalid value is an error. Only the caller chooses
a default: the example uses `Plans`, while `clumsy-inference` uses `Parameters`.

`do_tuning` scopes effort across directly awaited operations, not other futures on
the thread. Outside the scope and during graph capture the tuner reuses a
valid winner or falls back to the heuristic without timing. Native graph
resource recording follows the same rule. Vendor dispatch keeps its own policy;
packed GGML has its [own enrolled recipe family](packed-ggml.md).

For an explicit bypass, use `without_tuning(|| model.forward(&tokens)).await`.
It prepares and runs GEMM's ordinary heuristic directly, without a tuning key,
candidate vector, cache lookup, fingerprint, disk setup or timer. It also ignores
existing winners. Nested scopes override the outer policy while their future is
polled; capture preserves explicit bypass. Effort 0 remains cache-enabled.

| Requested level | On a miss in native nonbatched F32 GEMM |
| --- | --- |
| `Heuristic` (0, default) | Take the first usable direct, fragment, shared or reference kernel without timing. |
| `Plans` (1) | Compare eligible kernels, including split-K with two partitions, with and without fused reduction. |
| `Parameters` (2) | Compare split-K with 2, 4, or 8 partitions. Tile geometries are compiled into the kernel entries. |
| `AbsoluteCinema` (9) | Same search and cached result as `Parameters`; no extra timing. |

An equal or lower request runs the cached winner without timing, even at level
0. A higher request compares the incumbent once alongside the new candidates
and updates the same record. If the winner no longer prepares (for example
because its scratch no longer fits), selection uses the current request.

CUDA compares eligible reference, shared, fragment, direct, overlap and split-K
implementations, including split-K with a separate or last-workgroup reduction. Input
and output alignment, exact 256-work-item participation, layouts and loaded
function resources constrain eligibility. Split-K scratch remains bounded to
128 MiB; out-of-memory rejection retains nonsplit choices. Counters are zeroed
on the same stream before **every** fused invocation, with partials and counters
alive through completion. Timings include reduction/counter initialization,
not compilation or allocation. A measured search starts with four untimed
operation runs **in total**, cycling through shuffled eligible candidates.
Two candidates warm up twice each; with sixteen, four distinct candidates warm
up once. Every eligible candidate then gets a timed pilot and three timed batches,
with the order reshuffled each round. The median batch time per invocation decides
the winner. Trials reuse the same inputs and overwrite the fresh output, and the
winner executes last. Prewarm the requested level before latency-sensitive
work or native graph capture.

HIP uses the same cache and reads the compiled wave width from the loaded code
object. A specialized F32 worker is eligible only if the shape, layout and
alignment fit, its entries are present, their launch plans are supported, and
any required scratch is available. Batched requests use the general traversal, the [batched Shared64 route](../features/clumsy-kernels.md#batched-f32-policy) or a qualified vendor route. New operation
families provide their own keys, candidate set and repeated-execution contract;
they do not duplicate timing or add another backend submission path.

`linalg::gemm` permits TF32 through the regular MMA or vendor implementation
and retains full-F32 fallback on unsupported shapes or backends. Vendor kernels
use their native conversion without parity-only input packing. F32 and F64 have one FMA recurrence. Performance
tiles, split-K and vendor schedules may produce different rounded sums.

## Native MMA policy and launch tuning

`Gemm::reduced_precision` permits TF32 for F32 storage on supported NVIDIA
hardware; it does not require a lower-precision emulation on AMD. Full F32 and
F64 remain ALU in the custom implementation. `reduced_accumulator_precision` selects the explicit FP16
accumulator for FP16/FP8, while BF16 always accumulates in FP32.
Custom CUDA images targeting SM80 through SM89 round TF32 inputs to nearest
with ties away from zero. Building the image with `clumsy-compute/strict-math` keeps ties-to-even;
other custom targets also use ties-to-even. Accumulation remains FP32.
Neither the custom nor vendor route overrides a full-F32 request.

`clumsy.gemm.mode=Alu|Mma` selects the custom implementation at build time;
`Mma` is the default and retains the same capability/geometry fallback rules.
The optional `cublaslt` and `hipblaslt` Tensor features prefer their vendor
library first, then use this custom selector for unsupported modes or layouts.
Build without those features for direct custom-kernel comparisons. See
[vendor GEMM](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/vendor-gemm.md) for routing, numerical contracts and measurement commands.

The low-level `matmul::select` resolves one typed `MatmulChoice` before
launch. Unsupported targets, remaining batch axes, strides, alignment and incomplete N/K panels
fall back to the storage-specific ALU export. M need not fill a tile when the
selected image supplies the corresponding `_m_tail` entry. Explicit entries may use software
atoms. Automatic HIP dispatch instead reads the loaded NN image's native dense
atom flags: FP16, BF16, E4M3FN and E5M2 with F32 accumulation can use WMMA.
FP16 also requires the single-stage FP16 export; an unavailable tile or an
explicit FP16 accumulator uses ALU. The gfx12 wave32 half-input path keeps whole
16×16 FP32 accumulators through K and narrows only at the final store.
Automatic HIP FP16/F32 and BF16/F32 dispatch normally prefers a 64×128 tile with a single 12 KiB
shared-memory panel for either B layout. HIP copies are synchronous, and the
workgroup need only synchronize that panel before consuming or reusing it.
This preference also applies to large BF16 projections. Callers can request the
128×128 `Large` tile explicitly when N/K panels fit and the loaded function can launch.
On gfx12 wave32, the `Wide` FP8/F32 worker uses all 16 columns of each WMMA
for both E4M3FN and E5M2. A transposed B supplies consecutive K values per
lane; a row-major B supplies four adjacent columns, gathered into four
fragments. Both keep FP32 partial sums until the final FP8 store.
NVIDIA native atoms require SM80 for
TF32/FP16/BF16 and SM89 for FP8. An FP8 atom also depends on the image's PTX
level: the FP32-accumulator atom is an instruction from 8.4 and the
FP16-accumulator atom from 8.7. Between the two, the FP16-accumulator atom runs
the FP32 instruction and rounds to FP16 once per atom; below 8.4 both are the
software atom. Every level exports the same entries. A software atom and an
instruction may round a sum differently, so results are not bit-identical
across levels. The processor does change the entries: an image for a processor
without a storage type's instruction, below SM80 for TF32/FP16/BF16 and below
SM89 for FP8, exports only that type's Compact tile and its `_m_tail` entry,
and an image below SM89 exports no paged FP8 attention. Those are the entries
where a software atom at every matrix site multiplies the code. The low-level selector checks CUDA SM capability; the owning
`ModuleRuntime::dense_kernel` additionally checks the selected image's native
matrix flags and loaded function before choosing a native entry.

CUDA can prefer the 128×128 `Large` tile for long-K TF32, F16/F32, BF16/F32
and transposed E4M3FN/F32 projections when the output has enough tiles to fill
the SMs. Automatic selection checks the loaded function before launching: a
missing entry or insufficient function resources let it try the next tile,
then ALU. Explicit kernel launches still report their own planning errors.
For row-major FP16/BF16 inputs with FP32 accumulation, CUDA prefers `Compact`
when halving the N tile provides two workgroups per SM and `Wide` cannot.
CUDA's TF32, FP16 and BF16 `Large` workers visit eight M tiles per
B panel before moving along N, so nearby workgroups can reuse the weights in L2.
Both B layouts use this traversal. FP16/BF16 `Wide` and `Deep` workers factor
the swizzled B address into panel origins and invariant packet displacements.
An incomplete final group keeps row-major tile order. Grouping changes tile
ownership without changing the K reduction order or the physical grid.
Automatic selection tries eligible complete tiles before padded candidates,
preserving an existing Wide route when Large alone would need M padding.
An explicit `MmaTile` overrides this geometry preference. The independent
`MmaLaunch { workgroup_count }` setting controls the grid: zero caps the grid
at four workgroups per compute unit, and a positive count requests that exact
grid subject to validation. Each workgroup loops over the remaining logical
tiles. Changing the count cannot change the required workgroup dimensions,
shared allocation or instruction shape. For the three-stage native
BF16 `Wide` tile, transposed weights use a `u32` traversal when M, N, K
and the logical tile count all fit. The host passes that entry a `MatmulArgs<T>`
packet with `u32` dimensions. The shared MMA worker uses the packet's `Dense::Dim`
for tile and K-panel arithmetic. The `WideMatmulArgs<T>` entry therefore
traverses in `u64`; neither entry narrows storage strides or addresses. The
ceiling M-tile count, rather than a floor division of output length, must fit
the coordinate type.

### M edges and image compatibility

`Mma<STAGES>` retains the complete-tile contract. `Mma<STAGES, true>` supplies
the same arithmetic with an M edge. Every missing A row is zero-filled for
each K panel, and only rows below M are published. K is unchanged: valid
outputs do not acquire extra reduction terms. HIP's direct global A loads
remain available on complete tiles; an edge uses the padded shared A panel.

The entry names are distinct because a supplied or archived image can be older
than its host. An old symbol does not prove that its worker masks M. The
runtime caches actual tail exports from the selected executable, independently
of a multi-target embedded archive's union symbol table, and probes only
present tail entries. Missing tail entries retain the ALU fallback. Old typed
plans still reject incomplete M, including explicit launches.

### Built-in coverage and scalar fallbacks

The [kernel capability page](../features/clumsy-kernels.md#gemm-routes) records
which shape, layout and storage conditions reach a cooperative worker or the
serial-per-output reference path. An ALU selection alone does not imply a
scalar dot: staged ALU, Shared64, MMVQ and MMQ cooperate across lanes.

`PreparedMatmul` preserves the logical output shape and omits execution batch
axes only when every output batch dimension is one. For example,
`[1,M,K] @ [K,N]` retains output shape `[1,M,N]` and binds one matrix with no batch
table. Native arguments, borrowed traversal and uploaded metadata describe the
same execution domain. Real and zero batches keep their axes; native preparation
does not fold them into M. Matrix strides, logical origins and `Gemm` precision
permissions remain unchanged, so eligibility for an existing MMA entry can change
the rounding schedule only under its existing numerical contract.

The forward Tensor binding uses that metadata with the original views and
offsets, so the ALU route still handles broadcasting and empty K. Narrow modes
require both inputs on the same device and reject graph capture; their backward is first-order. Inputs and output share one storage dtype;
mixed operand types and a distinct output dtype are not supported. Scaled FP8 operands use `operation::linalg::scaled_mm`.

Shared allocation is dynamic and derived from the same compiled geometry used
by the worker. The three-stage Deep configuration requests 72 KiB and has been
validated on SM89 through the normal opt-in allocation path. It is an explicit
tuning option, not the RTX4080 default: its lower occupancy/register pressure
tradeoff lost in the initial measurements.

## Earlier custom/vendor baseline measurements

The following tables preserve the measurements from before the later dense-GEMM
address, staging and traversal optimizations. They are historical baselines,
not estimates for the current kernels; repeat a matched comparison for a
current workload.

The gap depends on batch size as well as dtype and layout. With **2 GiB of input
activations**, the custom RX 9070 XT forward projection took **6.76×** hipBLASLt
time for FP16 and **6.60×** for BF16 with the default `Wide` tile. On the RTX 4080, both took less than 3×
cuBLASLt time. For workloads sensitive to these gaps, enable the matching `hipblaslt` or
`cublaslt` feature so supported operations can use the vendor route.

### Forward projection with 2 GiB of input activations

One GEMM computes `A[M, 4096] × W[11008, 4096]ᵀ`. At **M = 262,144 token
rows**, the FP16 or BF16 input occupies exactly **2 GiB**, the weights **86 MiB**,
and the output **5.375 GiB**. Each launch processes the full matrix with FP32
accumulation. For comparison, M = 4,096 uses 32 MiB of input and the same weights.

| GPU | Input | 32 MiB input: custom/vendor | 2 GiB input: custom | 2 GiB input: vendor | 2 GiB input: custom/vendor |
|---|---|---:|---:|---:|---:|
| RX 9070 XT | FP16 | 4.43× | 1,170.9 ms | 173.1 ms | **6.76×** |
| RX 9070 XT | BF16 (default `Wide`) | 4.34× | 1,162.9 ms | 176.3 ms | **6.60×** |
| RX 9070 XT | BF16 (explicit `Large`) | 3.18× | 552.4 ms | 176.7 ms | **3.13×** |
| RTX 4080 | FP16 | 2.54× | 307.3 ms | 125.9 ms | 2.44× |
| RTX 4080 | BF16 | 2.62× | 293.2 ms | 126.9 ms | 2.31× |

Both HIP half-input kernels use native wave matrix multiply-accumulate (WMMA)
with FP32 accumulation. The default single-stage 64×128 tile uses 12 KiB of
shared memory; the explicit BF16 128×128 tile uses 48 KiB.
These measurements cover the forward multiply only, not a training step or
an FP8 projection with a 2 GiB input.

### Smaller dense shapes

On the two shapes below, none of the 20 HIP or 18 CUDA cases exceeded 5×
vendor time.
Each entry is **custom kernel time / vendor operation time** (lower is better).
The projection is **M×N×K = 512×4096×4096**; the other shape is **1024³**.
B is stored row-major or transposed, as indicated. All cases accumulate in FP32.

| GPU | Input mode | 1024³, row B | 1024³, transposed B | Projection, row B | Projection, transposed B |
|---|---|---:|---:|---:|---:|
| RX 9070 XT | Full FP32 | 0.87× | 2.14× | 0.94× | 2.31× |
| RX 9070 XT | FP16 | 2.07× | 1.73× | 2.03× | 1.38× |
| RX 9070 XT | BF16 | 2.35× | 1.83× | 2.04× | 1.35× |
| RX 9070 XT | FP8 E4M3FN | 1.30× | 2.67× | 0.99× | 2.55× |
| RX 9070 XT | FP8 E5M2 | 1.33× | 2.57× | 0.93× | 2.49× |
| RTX 4080 | Full FP32 | 1.32× | 1.45× | 1.42× | 1.63× |
| RTX 4080 | TF32 | 1.48× | 1.58× | 1.39× | 1.45× |
| RTX 4080 | FP16 | 1.66× | 1.57× | 1.36× | 1.30× |
| RTX 4080 | BF16 | 1.65× | 1.59× | 1.40× | 1.29× |
| RTX 4080 | FP8 E4M3FN | — | 1.67× | — | 1.24× |

Among these smaller shapes, the largest ratio was the transposed-B E4M3FN
1024³ GEMM on HIP: **42.1 µs vs 15.8 µs**. With the larger
**4096×11008×4096** transposed-B projection, HIP E4M3FN took **4.803 vs
1.352 ms (3.55×)**, E5M2 **4.848 vs 1.392 ms (3.48×)**, and full FP32
**60.08 vs 24.30 ms (2.47×)**. The full-FP32 kernels kept their tile sizes
and FMA instructions; limiting K-panel synchronization to shared memory
avoided system-wide cache writebacks and invalidations.

These are warmed device timings from November 28, 2026, not end-to-end Tensor
latencies. Each pair used the same GPU, input buffers, output dtype and layout.
The benchmark checked sampled outputs and buffer guards and timed repeated
launches after vendor algorithm selection (32 MiB workspace cap). It excludes
setup, host transfers and dispatch overhead. The results cover these dense,
unbatched cases only; a dash means no matched comparison was measured.

## ALU-only NVIDIA performance target

The standalone [cuBLASLt baseline](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/benchmark-cublaslt-alu.md) uses
pedantic FP32 computation, excludes tensor-operation implementations, verifies
FP32 FMA capability flags, checks outputs, and times eligible heuristic choices.
Use the same shapes, numeric mode and workspace budget for comparisons.
The baseline does not promise every narrow-storage/accumulator combination.

## AMD RDNA4: peak FP32 needs dual issue

The RX 9070 XT has 4096 stream processors and an advertised boost up to
2.970 GHz. Its published FP32 vector peak is 48.7 TFLOP/s, close to the RTX
4080's approximately 49 shader TFLOP/s. Counting one FMA as two operations:

- One FP32 FMA per lane per clock: `4096 * 2 * 2.970 GHz = 24.33 TFLOP/s`.
- Two independent FP32 FMAs per lane per clock: `4096 * 4 * 2.970 GHz = 48.66 TFLOP/s`.

These are arithmetic ceilings at the stated frequency. Real clock, loads,
barriers, occupancy, address work and dependencies reduce sustained GEMM rate.
The published FP16 vector peak is also 48.7 TFLOP/s; do not double the dual-issue
FP32 peak again merely because half arithmetic is packed.

**Qualify the FP32 inner loop for VOPD.** RDNA4 VOPD is wave32-only and requires
independent operations. FMAC destinations must have opposite VGPR parity;
corresponding source operands must satisfy the VGPR bank restrictions. GFX12
also allows the same VGPR with the same operand size in the corresponding source
positions, so sharing an A operand between two output columns can work. Scalar
source/literal limits also apply. Inspect actual physical registers after LLVM
allocation, not just source-level pairs or a count of all `v_dual_*` opcodes.

The decisive pattern is:

```text
v_dual_fmac_f32 ... :: v_dual_fmac_f32 ...
```

Inspect the main K loop, odd-K tail and scalar fallback separately. A paired
instruction in the fallback does not establish pairing in the tiled loop.
Compare workers with the same loads, geometry and synchronization when measuring
the effect of pairing. Packed `v_pk_fma_f16` is a separate half-ALU mechanism;
matrix `v_wmma` is outside this ALU baseline.

For a loop with D paired-FMA instructions and S single-FMA instructions, report
`2D / (2D + S)` as the fraction of FMA updates paired, weighting repeated paths
by their execution counts. Schedule independent output accumulators to expose
pairing while preserving each output's K order. Missing VOPD can halve the
arithmetic ceiling; it cannot explain an arbitrary multi-millisecond slowdown.

Sources: [RX 9070 XT specifications](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070XT.html),
[RDNA4 ISA section 7.8](https://docs.amd.com/api/khub/documents/uQpkEvk3pv~kfAb2x~j4uw/content),
[NVIDIA RTX 4080 announcement](https://www.nvidia.com/en-us/geforce/news/rtx-40-series-graphics-cards-announcements/).
Use `llvm-objdump-23 --disassemble IMAGE.hsaco` for these LLVM 23 GFX1201 artifacts.

## Shared scratch: layout and backend provisioning

The ALU entry describes one `LaunchShared<T>` region through
`matmul::alu::scratch::<T>()`. The device views that region and the checked host
plan requests the same `end()` byte count. A/B storage remains narrow in shared
memory. The CPU/CUDA/HIP 64x128x16 geometry requires 25,088 bytes for FP64,
12,544 for FP32, 6,400 for FP16/BF16, and 3,328 for FP8 per tiled block.
The FP64 shader uses K8 panels and 12,544 bytes. The two-stage F32 overlap
shader also uses K8 panels and 12,544 bytes, while retaining its complete-K16
input admission. Both keep their accumulators live across panels and preserve
the ordered contraction.
Reference paths for unsupported strides, remaining batch axes or K=0 request
zero shared scratch.

BF16/F32, F16/F16 and raw E4M3FN/E5M2 with F32 or F16 accumulation have separate `_bt`
exports so adding transposed staging does not alter the native compilation of
their ordinary NN/reference entries. The automatic selector tries eligible
native MMA first, then an eligible transposed-weight entry, then the ordinary ALU entry.
Separate `_bt_small` exports cover the smaller-output policy, including F16/F32,
without changing the reference or wide-tile bodies. The optional entry is checked
against the selected executable, including an embedded archive's selected target, and its
actual function resources. Missing
optional exports or unsupported launch geometry retain the ordinary fallback;
image, ABI and invalid-work errors propagate.

### Cooperative BF16 GEMV

Under `Fast`, an unbatched BF16 projection can use
[cooperative GEMV](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/nn/gemm/alu/gemv.rs)
for **1–7 input rows** when native MMA declines, or **one input row** on the
[inline shader route](../backends/spirv.md#work-items-and-workgroup-values).
The input `[M,K]` and weights `[N,K]` must have
contiguous rows and 8-byte-aligned origins. K must be at least 1024 and
divisible by four. Each of the M × N outputs gets a 256-thread reduction
across K, with workgroups reused if the grid is capped. The reduction changes
the F32 addition order and rounds once to BF16. No rows or columns are padded.

### Staged transposed weights

Wide BT worker legality requires dense unbatched A with strides [K,1], B with strides
[1,K], positive K, M>=64 and N>=128. N/K need not be tile multiples. Each input
independently uses packed loads only when its stride and view alignment permit
them. The guarded scalar-copy path handles other element-aligned views. Only
actual K terms participate, in the original order: F32 accumulators remain F32,
and F16 accumulators still round after each fused operation before the final
storage conversion. Automatic F16/F16 wide selection additionally applies the
[packed wide work budget](../features/clumsy-kernels.md#packed-wide-f16f16-policy);
explicit launches retain the complete legal domain. After native MMA declines,
smaller outputs can use the
8x16x16 worker under the [packed small-tile policy](../features/clumsy-kernels.md#packed-small-bt-policy).
Its `small_scratch::<T>()` plan allocates 1,024 bytes for BF16/F16 or 640 bytes for
FP8 and requires exactly 32 work items per workgroup. The default grid contains one workgroup
per logical output tile, clamped to the device's grid limit; explicit smaller
grids reuse scratch through grid-stride traversal. The worker also implements
masked scalar copies for direct low-level launches. Cases outside automatic
admission and remaining batch axes retain the ordinary ALU reference path.

`LaunchShared` supports aligned offsets and multiple typed regions via
`first`/`after`; its base is 16-aligned. The worker accepts a `Memory` handle,
so its arithmetic does not own an allocation API. Global staging uses four
contiguous storage elements when row strides and `MemoryInfo::is_aligned_by`
prove alignment: SIMD128 for FP32, two SIMD128 groups for FP64, u64 for half
storage and u32 for FP8. Masked scalar staging handles other alignments/tails.
A is transposed into padded K-major shared rows. Widened FP8 retains scalar
inner-loop B byte loads to avoid unpack overhead; its global staging is packed.
Every adapter must uphold the worker's alignment and publication/reuse barriers.

| Backend | Provisioning | Limits and accounting |
| --- | --- | --- |
| CPU | Caller-owned 16-byte-aligned stack array passed as a pointer | Uses the worker's compiled element count; the array stays live through the call and requires no `alloc` feature. |
| CUDA | Launch-sized shared region; actual bytes in `LaunchConfig::dynamic_shared_bytes` | The configured function maximum and device opt-in ceiling are separate. Static plus dynamic bytes must fit; driver overhead also affects occupancy. |
| HIP/AMDGPU | Launch-sized LDS base plus the dynamic byte count in the module launch | Fixed LDS metadata excludes the additional dispatch allocation. Query the loaded function/device limits. |
| Shader | A `shared_memory!` declaration of the worker's compiled element count | FP64 ALU and F32 overlap use K8 panels to fit the [16 KiB default](../backends/spirv.md#workgroup-memory-and-barriers). See [shared execution shader entries](../features/clumsy-kernels.md#shared-execution-shader-builds) for the current surface and capability requirements. |

CUDA allocations above 48 KiB require a dynamic declaration and explicit opt-in.
`Modules<Cuda>::set_max_dynamic_shared_bytes` sets that function
attribute and refreshes cached resources; call it before planning a kernel that
needs the larger limit. The configured maximum is not the amount allocated on
every launch. Current ALU tiles fit the default; future larger tiles/stage counts
can use the same region/plan contract. The CUDA runtime test
`lazy_modules_load_external_ptx_on_first_use_and_configure_dynamic_shared` now
stores and reloads the last 512 bytes of a real 64 KiB allocation after checking
that planning rejects it before opt-in.

Source: [CUDA shared-memory opt-in](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html).

## Verification

```sh
cargo test --release --locked --offline -p clumsy-compute \
  --test gemm_components --test gemm_policy
cargo test --release --locked --offline -p clumsy-kernels-nn \
  --features std,alloc --test gemm_tf32
cargo test --release --locked --offline -p clumsy-tensor \
  --test matmul --test gemm_policy --test alu_gemm --test tf32_gemm
cargo xtask cuda --family nn --sm 89 --ptx 8.8 --release --line-info
CLUMSY_BUNDLE_SMS=89 cargo test --release --locked --offline -p clumsy-tensor \
  --features cuda,clumsy-kernels/bundle \
  --test matmul --test gemm_policy --test alu_gemm --test tf32_gemm \
  -- --include-ignored --test-threads=1
cargo xtask amdgpu --gfx gfx1201 --family nn --wave 32 --plugin require
CLUMSY_BUNDLE_SMS=89 cargo test --release --locked --offline -p clumsy-kernels \
  --features cuda,hip,bundle --lib autotune::tests
CLUMSY_BUNDLE_SMS=89 cargo test --release --locked --offline -p clumsy-tensor \
  --features cuda,hip,clumsy-kernels/bundle --test gemm_autotune \
  -- --include-ignored --test-threads=1
```

The `hip` host build embeds every family's image: `--family nn` rebuilds one of a set that `--all-families` [published first](../backends/hip.md#build-images-for-your-gpu).

Compare rebuilt old/new images using identical launches and interleaved CUDA
event measurements before consolidating production-selected variants. Check
FP64-oracle error and unchanged arithmetic separately from timing; noisy
measurements are not proof of a speedup or regression. Tensor tests exercise
real dispatch, including newly consolidated shapes, unaligned fallbacks and
repeated split-K counter reuse. Component tests are not full-model quality or
end-to-end inference performance evidence.
