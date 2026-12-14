# CUDA kernel optimization

Start here when choosing where to optimize an NVIDIA kernel or checking that a
shared CPU/CUDA/HIP change preserves CUDA performance. Use
[Profiling](profiling.md#comparing-optimized-rust-kernels-with-aten) for matched
Nsight Compute captures and [CUDA debugging](cuda-debugging.md) for optimized
line information and artifact loading. The corresponding AMD findings are in
[AMDGPU kernel optimization](amdgpu-optimization.md).

## Where to optimize

| Evidence in a matched native comparison | Inspect first | Candidate owner/change |
|---|---|---|
| More executed instructions than the reference | Per-address SASS counts and matching source/PTX | Remove the demonstrated coordinate, conversion, selection or loop work at its owner |
| More global requests/sectors for the same useful bytes | Lane mapping, strides, packing and vector loads/stores | Data movement and execution layout, not an unrelated arithmetic rewrite |
| More local-memory traffic or spills | Live fragments, accumulator lifetime and launch constraints | The measured source of register demand; do not merely force a lower register limit |
| Low achieved occupancy or high stalls | Grid size, resident blocks, registers, shared memory and dependencies | Change the limiting resource or dependency only after identifying it |
| A diagnostic build behaves differently | Executable sections, resources and actual loaded image | Build/assembler configuration before changing the algorithm |
| Slightly different timings with no clear cause | Exact before/after counters under matching replay/cache settings | Establish whether work or resource usage changed before another timing run |

## Establish the actual comparison

For GGML Q8_1 activation packing, use the
[side-by-side CUDA benchmark](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/clumsy-ggml/README.md).
It checks identical packed bytes before measuring the two pack kernels.

1. Trace the version-matched ATen dispatch, specialization and math primitives.
   Compare the same dtype, layout and saved input bits under unchanged numerical
   criteria. An algebraically equivalent expression is not necessarily the same
   floating-point operation.
2. Verify the runner and the loaded device images, including support families.
   Rebuild only the affected family during iteration; an old embedded image is
   not evidence for a source change.
3. Inspect the production launch before selecting a profiler kernel filter.
   In the saved short D64 BF16 attention case, CUDA selects
   `clumsy_bf16_d64_n128_native`, while HIP selects `clumsy_bf16_d64_n64_native`.
   The selection owner is `clumsy-tensor/src/paged.rs`; matching a name from the
   other backend can miss the entry that actually executes.
4. Match the timing boundary, including required packing, append or combine work.
   A main-kernel capture explains that entry, not necessarily the entire
   operation. Host annotation intervals alone are not device execution times.

## Diagnose before repeating timings

For a suspected regression, compare exact baseline and candidate images with
Nsight Compute before repeating timing runs or requesting clock changes. Keep
launch geometry and replay/cache settings comparable, and inspect:

- Executed warp instructions, predicated-on thread instructions and opcode mix.
- Global/local memory requests, sectors and actual transferred bytes; distinguish
  measured traffic from theoretical source counters.
- Registers, shared memory, spill traffic, achieved occupancy and grid size.
- Active/elapsed cycles and the dominant scoreboard, barrier, wait and throttle
  stalls.

Follow source, generated PTX and assembled SASS to locate where excess work
appears. Do not label every difference a Rust compiler problem. Sum each SASS
address once per launch; inline source frames can attribute the same instruction
more than once. The [ATen comparison recipe](profiling.md#comparing-optimized-rust-kernels-with-aten)
also covers reference libraries without line information.

Runtime remains the performance gate. Identical instruction totals alone do not
prove identical performance: dependencies, resource limits and memory behavior
can differ. Conversely, a tiny timing difference alone does not establish a code
regression. Missing counter permissions or artifacts are a verification gap, not
a reason for speculative source changes or repeated timing runs.

## Encoded KV staging

A smaller KV cache can still spend more time decoding its shared tiles. Profile
the compiled storage specialization as well as the common matrix body. The
[Q8 adapter](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/nn/src/paged/q8.rs) and
[TurboQuant adapter](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/nn/src/paged/turboquant.rs) each
stage eight BF16 coordinates into one sixteen-byte shared segment.

A scalar decoder interface can repeat block preparation for every coordinate.
Check the emitted scale loads, conversions and block-address calculations before
assuming the optimizer shares them. For Q8_0, an eight-aligned segment stays
within one 32-value block, so the block cursor and prepared F32 scale can be
shared. Preserve the codec's F16-scale-to-F32 reconstruction followed by one BF16
rounding; rounding the scale to BF16 first changes the values.

For low-bit-first codes with widths from one through eight, an eight-coordinate
origin is also byte-aligned. A segment needs only
`ceil(min(8, dim - col) * bits / 8)` payload bytes. Two named u32 words can
retain those bytes while the codes are consumed, without a dynamically indexed
temporary array or repeated wide coordinate products. Keep global slot/head
addressing wide. Prove the bounded coordinate arithmetic separately, and never
assume packed vector strides permit aligned wider loads or reading past a
partial final segment. Preserve zero-norm read suppression and all existing
floating-point rounding boundaries.

Compare the simpler unchecked scalar extraction before crediting packet reuse.
Remove checked indexing only where the unsafe staging contract proves the first
and crossing byte are present; keep the safe host codec's checks. Exercise every
bit width, every partial-segment length and minimally aligned storage against
an independent decoder. Inspect native local accesses and live state, then
require paired timing gains for decode and prefill, including the eight-bit
case where payload-byte reuse cannot help.

Count predicated-on thread loads separately from executed warp instructions:
replacing branches with predication can increase the latter without increasing
active byte reads. Likewise, a raw slice can lose an explicit global address
space, but changing `LD` to `LDG` is not by itself evidence of a speedup.
For TurboQuant, report the complete query-transform, attention/combine and
inverse-transform chain separately from attention on an already rotated query.

## Dense basis rotations

A small rotation matrix can fit in cache while its lane mapping still makes
the transform slow. When adjacent lanes own adjacent output coordinates,
query rotation reads different rows of the row-major rotation at each K step.
At width 128, those F32 loads are 512 bytes apart. High L1 hit rates do not
remove the cost of processing many separate requests. Inspect per-PC sectors
and requests before attributing the gap to arithmetic or register spills.

The [TurboQuant rotation worker](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/nn/src/paged/turboquant/rotation.rs)
stages consecutive physical matrix elements into swizzled shared tiles and
reuses them through the existing Compact TF32 atom. Query preserves physical
`[N,K]` staging for the contiguous-K matrix load; inverse rotation stages
`[K,N]`. The shared layout and its byte pitch belong together: doubling a panel
pitch without changing its swizzle can introduce bank conflicts. An LDSM
instruction can also require several *ideal* wavefronts; compare actual with
ideal counts before calling its displayed N-way value a conflict.

Keep scalar and matrix implementations in separate entries when they need
different register budgets. A uniform branch inside a large matrix kernel
still gives the scalar path that kernel's static register allocation. The
[selection helper](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/nn/src/paged/turboquant.rs)
uses numerical policy, instruction capability and available tile parallelism;
the Tensor caller also checks the selected image's native TF32 capability.
The tiled entry retains masked rows, columns and K tails, arbitrary input
strides, and the original output conversion boundary.

Check invariant address work inside staging loops. The input base
`(row / heads) * token_stride + (row % heads) * head_stride` simplifies to
`row * head_stride` when `token_stride == heads * head_stride`. Check that
product for overflow and retain the general mapping otherwise. A wide PTX
division can expand into reciprocal, conversion and correction instructions;
inspect its executed native path rather than charging those instructions to
floating-point operand conversion.

Register limits should target an actual residency threshold. On a device with
65,536 registers per SM, four 128-thread blocks fit at 128 registers per thread;
144 allocated registers permit only three. The tiled rotation entries use
`max_threads=128, min_blocks=4`, which the artifact layer turns into CUDA
launch bounds. This is per-entry guidance, not a global assembler cap. A few
setup-to-epilogue spills can be worthwhile if they improve occupancy; inspect
where local accesses execute and measure the result. A decode grid containing
only a few CTAs cannot benefit from raising the resident-block limit.

A scalar producer can also serialize a global load with its immediate
conversion or shared store. Explicit unrolling may expose independent loads,
but it can lengthen address lifetimes and introduce much more spilling.
Retain it only after inspecting the resulting code and measuring both small
and large workloads. Tensor-core arithmetic alone does not remove those
producer dependencies.

## CUDA/CuTe ports through NVPTX

CUDA/CuTe templates can encode static tensor/copy traversal, specialized
predicates and reuse of running addresses. A Rust translation can preserve the
formulas while losing that structure through generic traversal or memory
adapters. Const construction, const generics and `#[inline(always)]` alone do
not guarantee that the NVPTX output unrolls a fixed-round copy. Inspect its
executed backedges and coordinate work before selecting a local unroll control.
Compare the exact CUDA specialization and dependency revisions, and qualify a
locally rebuilt reference against the installed reference's useful work before
using its machine code to explain an operation-time gap.

Distinguish addressable source aggregates from register-allocation spills. A
small array-literal iterator can survive in local memory even with
`#[rustc_unroll(full)]`; a shuffle loop may then load its distance from the stack
and maintain a wide iterator index. Dynamic indexing into an argument's arrays
can also materialize the enclosing argument packet in the stack frame. Trace
`LDL`/`STL` offsets to the stores that initialize those objects before changing
register limits. Constant-index selection or explicit fixed steps are separate
experiments, not guarantees of faster code.

For cooperative encoders, compare executed warp instructions as well as local
traffic. Giving a whole warp work that one thread previously owned can multiply
addressing and validation work. Lower register use only permits more resident
blocks; the host grid policy must also supply them. Check actual launch geometry
and achieved occupancy, then measure both small appends and large batches. More
occupancy does not necessarily repay the extra instructions.

For shared matrix loads, inspect where fragment offsets are applied relative to
shared-to-generic address conversion. The order changes the expressions seen by
LLVM and ptxas. A separate integer offset and conversion for every fragment can
hide common bases. A read-only pointer view of the shared base before mapping
fragment offsets can expose lane bases with immediate displacements; the
[BF16 backward key loads](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/nn/src/paged/flash/bf16_backward.rs)
use this representation. Prove the lane/swizzle map and preserve the memory
access contract before changing that boundary. Generic pointer arithmetic can
also widen, so inspect both PTX and the executed SASS rather than assuming the
pointer view is faster.

A pointer view alone may still leave an affine displacement hidden inside
bitwise coordinate construction. For example, the 64-column BF16 shared atom
uses only the low three row bits in its swizzle, so translating a row by 32 adds
exactly 4096 bytes. Expressions such as `(row | lane) << 7` and
`((row | 32) | lane) << 7` can nevertheless survive as separate address values
when the bit ranges are disjoint. At a concrete layout owner, test moving the
proven whole-row translation onto the source cursor before mapping the remaining
coordinates. Compare the original shared-memory adapter first; a generic pointer
conversion is a separate control. This rebasing law does not hold for arbitrary
`Mapping` implementations. Check the expected base-plus-immediate operands in
native code and account for any replacement spills in other phases.

Trace native local reloads to their producer and consumer. A matrix load can wait
on a spilled shared address even when its matrix data remains in shared memory.
Even 32-bit shared offsets can spill when held independently across surrounding
matrix work. Full unrolling can extend those lifetimes, and narrowing a loop
counter can introduce new running addresses. For a proven-bounded tile offset,
keep the global base wide and inspect the emitted carry chain after narrowing;
even a narrow result boundary can leave more separately retained address words.
Reject a losing change even when the intended unroll or width reduction reached
the native artifact.

Rust lexical scope is not a command to release a physical GPU register.
[`drop` has no effect on `Copy` values](https://doc.rust-lang.org/core/mem/fn.drop.html),
and LLVM's [lifetime markers](https://llvm.org/docs/LangRef.html#memory-use-markers)
describe allocated objects, not the register lifetimes of every derived address.
Distinguish data that must survive until a later consumer from invariant addresses
the compiler has chosen to retain. Change actual dependencies or the number of
distinct address values; do not add fences or volatile operations merely to mimic
source scopes. Peak liveness, allocated registers and frame size can stay unchanged
while hot local traffic changes. Conversely, fewer hot reloads can move a dependency
onto another critical load without improving caller time.

## Compiler controls and flag precedence

Keep three stages separate: Rust and bitcode-linker IR optimization, final LLVM
NVPTX code generation, and NVIDIA `ptxas` assembly. Both Clumsy and a CUDA reference
can use `ptxas` while presenting it with different PTX. The `llvm.nvvm.*` intrinsic
names do not mean that NVIDIA's libNVVM optimizer ran. Replacing `llc` with
[libNVVM](https://docs.nvidia.com/cuda/libnvvm-api/index.html) requires compatible
NVVM IR; it is not an arbitrary LLVM-bitcode interchange.

Inspect the selected toolchain's `llc --version` and `llc --help-hidden`, and the
selected assembler's `ptxas --version` and `ptxas --help`. Hidden options and
defaults change across versions. Record the effective commands at each stage.
`rustc -C llvm-args=...` configures rustc's LLVM process; it does not itself add
arguments to the separate final `llc` process launched by `llvm-bitcode-linker`.
The [scheduler setup](cuda-debugging.md#cuda-scheduler) explains wrapper selection;
[`clumsy-kernels/artifact/src/nvptx_linker/driver.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/artifact/src/nvptx_linker/driver.rs)
owns its final flags.

The wrapper explicitly selects `-pre-RA-sched=list-ilp`, enables the later machine
scheduler, and sets its direction to top-down. In the pinned LLVM,
`-nvptx-sched4reg` changes the target's default SelectionDAG preference to register
reduction. An explicit `-pre-RA-sched=list-ilp` bypasses that default choice, so
merely appending `-nvptx-sched4reg` does not select a different scheduler. To test
that heuristic in isolation, replace only `list-ilp` with `list-burr`, keeping
machine scheduling unchanged. With the default SelectionDAG selector in an optimized build,
`-nvptx-sched4reg` selects `list-burr`. See LLVM's
[scheduler selection](https://llvm.org/doxygen/SelectionDAGISel_8cpp_source.html)
and [scheduler implementations](https://llvm.org/doxygen/ScheduleDAGRRList_8cpp_source.html).
This heuristic does not predict the GPU's final physical register allocation.

Choose a control from an observed mechanism:

| Evidence | Isolated control | What still needs checking |
|---|---|---|
| Scheduling extends address or fragment lifetimes | Replace the SelectionDAG scheduler, or change the machine scheduler's direction in a separate trial | Hot local accesses, dependency order and paired time after assembly |
| Loop-strength reduction introduces extra address recurrences or loses immediate offsets | `llc -disable-lsr` as a diagnostic; `-lsr-drop-solution` is a narrower policy control | Whether the relevant loop changes and whether recomputing addresses adds more work |
| PTX is fixed but native optimization expands register demand | `ptxas --register-usage-level=N`, when supported | Actual spills and time; the default is 5 in CUDA 13.3, and NVIDIA marks the behavior experimental across releases |
| A lower register count could increase resident blocks | `ptxas --maxrregcount=N` | Calculate the occupancy threshold first; shared memory or block limits may prevent any gain |

Lower register-usage levels inhibit optimizations that aggressively increase
register usage; they do not impose the register cap of `--maxrregcount`. NVIDIA's
[assembler-control documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compile-time.html#ptxas-specific-options)
also describes `--allow-expensive-optimizations` and `-O`. The former already
defaults on at optimization levels 2 and above. Keep numerical switches fixed
while testing scheduling or allocation.

[LLVM issue 233612](https://github.com/llvm/llvm-project/issues/233612) provides a
reduced shared-address LSR failure and several controls. Its non-power-of-two ring
is a specific reproducer, not a diagnosis for every shared-memory kernel. A
smaller frame or fewer local loads can still lose if address recomputation or
dependencies become more expensive.

For quick iterations, preserve the matched optimized bitcode and replay final
`llc` with one changed control; for an assembler trial, preserve the PTX instead.
First reproduce the accepted native code with the original settings. Preserve
the builder's [unused debug-label cleanup](cuda-debugging.md#4-verify-the-generated-information),
target, optimization level and line-information mode. Independent image builds
must run concurrently; finish them before unprofiled timing. Check numerical
outputs, the loaded native instructions and paired raw/caller boundaries. A
single kernel's tuning result does not qualify a default for every family.

## Lessons from shared attention

- Keep loop-unrolling policy independent of inlining. The shared
  `MatrixEngine::for_each` / `for_each_mut` traversal policy does not require
  outlining the implementation or its callback adapters. AMD's PV loop can stay
  rolled while CUDA retains full unrolling, without duplicating the algorithm.
- An AMD storage fix need not improve CUDA. Check its effect when CUDA hardware
  is available; otherwise record the verification gap. The
  active-guarded slot mutation and constant-indexed fragment selection changes
  removed large AMD private allocations. The paired CUDA D128 captures instead
  showed unchanged executed opcode mixes, global/local traffic, spill traffic,
  registers and launch resources, with comparable occupancy and stalls.
- Compare executable sections and resources rather than whole-file hashes when
  explaining code-generation differences. Hashes establish which artifact was
  loaded; changed bytes alone do not establish added executed work.
- Preserve the in-place accumulator updates, arithmetic and tolerances. CPU
  execution of the shared algorithm and native HIP correctness do not substitute
  for native CUDA correctness and performance evidence.

## Other recorded CUDA lessons

- **Diagnostic information can change optimization.** Line-only builds can
  perturb ptxas output even at the same optimization level. The
  [debug-label investigation](cuda-debugging.md#4-verify-the-generated-information)
  explains the conservative cleanup and the executable-section comparison.
  Do not benchmark a different diagnostic artifact as though it were production.
- **Coordinate reconstruction and index width can add real work.** The
  [extrema source/PTX/SASS comparison](profiling.md#separating-source-choices-from-compiler-stages)
  traced division-based coordinates and wider loop counters. Repairs belong at
  their execution/indexing owner and must preserve CPU logical coordinates and
  valid large-index behavior; blindly narrowing every index is not a fix.
- **Fewer registers can mean more spills.** Launch constraints reduced a
  compiler-control kernel's register count while introducing stack/spill traffic.
  A compile-only resource improvement is not a native performance result.
- **Source changes can produce identical machine code.** Check emitted and
  executed work before attributing a speedup to a boolean-expression or inlining
  rewrite. Stop an experiment that does not change the hypothesized cost.

## Acceptance

Keep correctness, improvement over the previous Clumsy kernel and the ratio to
ATen separate. On matched hardware and workloads, aim for a Clumsy/reference
runtime ratio of **at most 1.25** on a best-effort basis; **up to 1.5 is
acceptable**. These defaults apply to both contiguous and strided layouts.
Report each target case and layout, including regressions, rather than averaging
away failures. See the
[repository performance policy](https://github.com/Wireless4024/clumsy-tensor/blob/main/AGENTS.md#aten-first-optimization-and-performance-targets).

PyTorch CUDA is the preferred numerical reference. Preserve approved tolerances
and identify both execution backends. A faithful ATen port from a ROCm-only
machine may be submitted when CUDA parity is unavailable or parity with
PyTorch ROCm cannot be established, with available checks, mismatches and
remaining gaps reported. This permits contribution; it does not turn missing
CUDA evidence into a CUDA pass.
