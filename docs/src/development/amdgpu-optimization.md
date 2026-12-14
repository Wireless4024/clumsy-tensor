# AMDGPU kernel optimization

Start here when choosing where to optimize a HIP/AMDGPU kernel. The findings
below cover synchronization scope, private storage, register pressure and loop policy; use
[CUDA kernel optimization](cuda-optimization.md) for the NVIDIA side of shared
kernel changes.

Private arrays and unrolling can change register pressure dramatically. Inspect
compiled allocation and scratch use before adding another scheduling workaround.
Two opposite problems need different fixes: a large table scalarized into too
many live registers, and a small accumulator forced into addressable private
memory. Neither "unroll everything" nor "keep everything rolled" handles both.

## Where to optimize

| Evidence in the affected entry | Inspect first | Candidate owner/change |
|---|---|---|
| Shared phases surrounded by global cache ordering | Full barrier call sites, their memory dependencies and native fences | [Check barrier scope](hip-debugging.md#keep-shared-memory-barriers-local); retain execution barriers and global publication boundaries |
| Large private frame despite few register spills | LLVM `alloca`s, frame objects and dynamic private addresses | Lane/container access and fragment selection, before changing tile sizes |
| Private storage disappears but LDS grows | `.group_segment_fixed_size` and the entry's LDS loads/stores | Remove addressable control tables before crediting the private-memory reduction |
| Private-pointer null tests around mutable state | Optional-reference construction and consumption after inlining | Guard lane membership directly and mutate through a callback |
| A whole accumulator stays allocated for one runtime-indexed read | The index and whether selection returns a value or an address | Constant-indexed value selection for a small fixed set of fragments |
| Spills grow when a table or operand loop unrolls | Live table/operand sizes and register-allocation MIR | Limit that loop's expansion or place genuinely dynamic tables in suitable memory |
| Allocation improves but runtime gets worse | Executed work, operand traffic, dependencies and occupancy | Reject the slower schedule; a smaller frame is not the performance objective |

Use [HIP debugging](hip-debugging.md) for metadata, disassembly and source
attribution, and [iteration builds](../kernels/build-configuration.md#selecting-device-kernels-for-iteration)
to rebuild the affected family while reusing unchanged runners/support images.
Before collecting RDNA3/RDNA4 PMCs, follow the
[hardware-counter setup](profiling.md#enable-amd-hardware-counters) to select a
profiling power mode and restore it after the capture.

## Small control arrays can become LDS

A small array used only to enumerate fixed steps can survive inlining and an
unroll hint. On AMDGPU, its temporary storage can become LDS: zero private bytes
and zero VGPR spills then hide an allocation and repeated memory instructions.
Inspect `.group_segment_fixed_size` alongside private storage and register counts.

For a shuffle reduction with distances `16, 8, 4, 2, 1`, compare an array iterator
with a bounded `u32` counter that starts at 16 and halves after each step. Verify
that the rebuilt entry removes the distance-table loads, stores and iterator
bookkeeping while retaining every required shuffle and maximum operation. The
same principle applies to smaller logical groups that encode several blocks per
wave. Keep the lane grouping and launch policy fixed when measuring this control.

`ds_bpermute_b32` still contributes to LDS instruction counters even when the
kernel requires no addressable LDS storage. Distinguish those exchanges from
table loads and stores; a zero LDS allocation does not imply zero LDS
instructions. Use executed counters and paired timings to decide how much the
removed table mattered. Remaining paged-address and scale work can dominate, so
buffering multiple values per lane is a separate experiment.

## Uniform argument addresses

Runtime indexing into a kernel argument's pointer or stride arrays can turn
argument reads into vector global loads. Trace a suspicious `global_load` back
to its address: an access derived from the kernel argument base is different
from an input tensor load. A source-level match that selects values from fixed
indices may still be folded back into a selected address followed by one load.
The source spelling alone does not establish scalar argument access.

When a small fixed set of projections shares coordinates, consider processing
those projections explicitly with constant indices. The paged Q8 append adapter
uses separate K and V instantiations and shares their token/head/block
decomposition, slot lookup and output offset. Each projection retains its own
input strides, scale and codes. This gives the compiler fixed argument offsets
that it can load with `s_load` and retain across the work loop.

Check that the new code actually removes argument-derived vector loads. Measure
executed scalar and vector memory instructions, register counts and paired
runtime; keeping both projections' parameters live can change resource use.
Static instruction counts may include duplicated loop paths, so use executed
counters to distinguish duplication from additional work on a given input.
Keep pointer and stride widths required by the memory contract.

## Large private tables

### Symptom

An AMD entry sits at the VGPR cap (`.vgpr_count` 128, or 256 once the
workgroup size is declared) with thousands of `.vgpr_spill_count`, its code
object is twice the size it should be and compiles for a minute and a half,
while ptxas fits the same source in far fewer registers with no spills. The
zstd body entry on gfx1036: 1852 spills at 256 VGPRs, 1.5 MB, 90 s; on gfx1201
3491 spills.

### Mechanism

AMDGPU's unrolling preferences raise the unroll threshold to 2700
(`-amdgpu-unroll-threshold-private`) for any loop that indexes a private
array with its counter, so that the loop unrolls completely, every index
becomes a constant, and SROA turns the array into registers. That is a win for
a four-element array; for `[SymbolTransform; 36]` it is 72 live VGPRs, and
the three tables built before the sequences are encoded (36, 53 and 32
symbols) are 242 registers before anything else is counted. The boost applies
to arrays small enough for the backend to consider scalarizing, which is what
makes per-symbol tables the trap: a 512-entry `u16` state table stays in
memory either way. NVPTX applies LLVM's generic threshold, keeps
the arrays in local memory and allocates 168 registers.

The precise attribution came from the machine IR after register allocation
([HIP debugging](hip-debugging.md)): nearly every spill of the body entry was in
`fse::Encoder::try_new`'s per-symbol loop, in the `Option<Encoder>` it
returns, and where `sequences::choose` builds a `Field` holding an `Encoder`
by value.

### Rule

- `cargo xtask amdgpu` passes `-Cllvm-args=-amdgpu-unroll-threshold-private=300`,
  LLVM's generic threshold, for packages whose kernels build tables in private
  arrays: `clumsy-misc-kernels` by default, any package with
  `--unroll-threshold-private 300` (0 keeps AMDGPU's). With it the body entry
  spills 179 at 256 VGPRs, the fused frame 314 instead of 13173, the object is
  795 KB and compiles in 36 s; gfx1201 goes from 3491 to 773. This table-building
  result is not a reason to change every tensor family's default: inspect and
  measure the affected entries.
- Before adding a device-side table builder, read the notes of the AMD image
  ([HIP debugging](hip-debugging.md)). The discriminator is not the numbers themselves
  but their response: rebuild with `--unroll-threshold-private 0` and 300 and
  compare `.vgpr_spill_count`, and compare the entry with ptxas's register
  count for the same source; a spill count that collapses with the threshold
  is this trap.
- In code, a table the kernel only reads with dynamic indices wants to live in
  memory the compiler cannot scalarize: a `LaunchShared` region, a `Memory`
  scratch buffer, or an array filled by a loop whose bound is not a constant.
  Fully unrolled constant-trip loops that write each element of a small array
  are the shape to avoid when the array is then passed by value.
- Declaring the workgroup size (`--flat-work-group-size`, the plugin's
  `amdgpu-flat-work-group-size`) is the other half: it doubles the VGPR budget
  on gfx10 for workgroups of 256 lanes or fewer, but it does not remove the
  demand, so both are needed. With the plugin on, `cargo xtask amdgpu` declares
  1024 lanes for the reduction family and 256 otherwise unless overridden.
  `--flat-work-group-size 0` leaves unmarked entries at LLVM's default.
  [Entry-local launch bounds](../kernels/launch.md) take precedence.

## Small matrix tiles: remove accidental addressability

The BF16 attention path exposed a different problem: small accumulator fragments
that should scalarize remained part of a large private state object. The useful
optimization owners were below the attention algorithm:

- `clumsy-compute/src/subgroup/slot.rs`: returning `Option<&mut T>` from mutable
  slot access introduced private-pointer null tests after inlining. The
  `Slot::with_mut` callback tests the existing active flag and creates the mutable
  reference only inside that guard. This preserves in-place updates and avoids
  reading inactive `MaybeUninit` payloads. It is an observed code-generation
  problem, not a rule that all `Option` values or references are expensive.
- `clumsy-compute/src/matrix/row.rs`: `RowEngine::narrow` used
  `c[column / 16]`. That dynamic address kept the enclosing state allocation
  alive. Selecting fragment **values** through a fully unrolled, constant-indexed
  loop removed the large state object while retaining the same conversion.
  Selecting a pointer/reference instead can leave the addressability problem
  intact.

On gfx1201, these two changes removed the private-pointer tests and then the
304-byte D64 / 448-byte D128 state allocations. Small padding allocations and
register spills remained. The allocated VGPR count stayed at 256 even though
private storage and runtime improved: the headline register count alone would
have missed the gain.

This is not a reason to expand large tables into registers. Use constant-indexed
selection for a small fixed fragment set; use the large-table diagnosis above
when scalarization itself creates excessive live state.

## Separate loop policy from inlining

`MatrixEngine::for_each` and `for_each_mut` take `const UNROLL: bool` for full
versus disabled tile/value-loop unrolling. Their implementations and callback
adapters remain always-inline. Inlining exposes the operations; unrolling decides
how much loop work is expanded. Changing one is not a substitute for the other.

Treat fragment selection, accumulator traversal, and the outer QK/PV product
loops separately. A small selection loop may need full unrolling to eliminate
dynamic addresses while a product loop benefits from staying rolled to limit
live operands and code growth. The shared attention path keeps AMD's PV chunk
loop rolled without changing CUDA's full-unroll policy.

Do not accept a loop hint merely because VGPR spills disappear. Rolling the
matrix accumulation loop reduced spills in the attention probe but materialized
operand arrays and made native execution slower. Inspect the new frame objects
and measure the actual workload before retaining that change.

## Compare the reference and validate the effect

- Inspect the actual ATen dispatch and installed generator revision, not just
  the API name. The inspected AOTriton attention generator uses an ordinary
  block loop with an optional early V load, not blanket full unrolling. Its
  native tile distribution and live operands matter as much as loop hints.
- Compare like-for-like resource accounting. Code-object VGPR metadata and a
  profiler's rounded allocation count need not match. Private-frame bytes,
  register-spill counts and static scratch-instruction counts are different
  quantities; none alone measures executed scratch traffic.
- Trace a large frame through optimized IR and register-allocation/frame MIR.
  Distinguish addressable aggregates, alignment/padding, operand buffers and
  register spills before choosing the source edit. A separately lowered MIR
  probe can differ from the production code object; verify the final image too.
- Verify the predicted allocation/instruction change, then compare native
  runtimes on identical saved inputs with unchanged arithmetic and tolerances.
  Preserve the shared CPU/CUDA/HIP algorithm and check CUDA performance when
  CUDA hardware is available; otherwise record that gap. Cross-compilation is
  not native execution evidence.
- Keep correctness, improvement over the old kernel, and ATen acceptance
  separate. For ATen comparisons, report every target case and layout:
  Aim for Clumsy/reference runtime **at most 1.25** on a best-effort basis;
  **up to 1.5 is acceptable** for both contiguous and strided layouts.
  Time both implementations on the same device/backend, using a ROCm reference
  for HIP performance. Report regressions against the previous Clumsy kernel too.
  Reduced private storage does not close a remaining numerical or runtime gap.

PyTorch CUDA remains the preferred numerical-parity reference. A faithful ATen
port from a ROCm-only machine may be submitted even when CUDA parity is
unavailable or parity with PyTorch ROCm cannot be established. Run the checks
available locally and report mismatches and unverified surfaces. See the
[repository parity policy](https://github.com/Wireless4024/clumsy-tensor/blob/main/AGENTS.md#numerical-parity-and-available-hardware)
and [performance targets](https://github.com/Wireless4024/clumsy-tensor/blob/main/AGENTS.md#aten-first-optimization-and-performance-targets).
