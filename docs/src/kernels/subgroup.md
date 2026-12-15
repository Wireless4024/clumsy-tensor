# Subgroup collectives and cooperative copies

A grid contains workgroups of work-items. Within a workgroup, a subgroup
cooperates through its lanes. Choose the value type by which participants
need to keep state between phases.

## Values and execution domains

| Type | On a device | On CPU |
| --- | --- | --- |
| `Simd128<T>` | Several stored values owned by one work-item | One packet |
| `workgroup::Workgroup<S, WIDTH>` | The calling work-item's state | `WIDTH` states, with phases visiting the active items |
| `workgroup::WorkgroupValue<T, W, LANES>` | The caller's subgroup-local `T` | One `T` for each of `W` subgroups |
| `subgroup::SubgroupValue<T, LANES>` | One `T` if the caller's lane participates | `LANES` optional lane values |

For a stateless phase use `WorkItemDomain::for_each_item`. For persistent
per-item state use `Workgroup::phase`, which supplies a `WorkItem` with
local coordinates. Both APIs pass `u32` work-item IDs, independent of tensor
size. Keep local calculations in `u32` and widen before combining them with
potentially large row offsets or strides. `Workgroup::subgroup` gathers a value from each item for
a collective and writes the result back. `first_subgroup` limits work through
the group to its first subgroup. These state types are not launch arguments.

The private `Slot<T>` stores an active flag separately from a `MaybeUninit<T>`
payload. Active slots always contain initialized T; inactive payloads are never
read or formatted. Maps, zips and collectives preserve the domain directly,
outside payload control flow. This avoids losing valid-domain correlations to
`Option<bool>` niches and loop-carried tags across convergent calls. Invalid
domain checks remain in the shared implementation.

LANES defaults to `subgroup::DEFAULT_LANES`: the AMD build's selected wave width,
32 on CPU, NVIDIA and in a shader. Explicit `SubgroupValue<T,32>` remains 32.
`WorkgroupValue` and `TiledCopy` use the same default, including AMD wave32/64.
The sealed `Width<LANES>: SubgroupWidth` capability admits 32
and 64 on CPU/AMD, and only 32 on NVIDIA and in a [shader](#shader-subgroups). `LaneMask<32>` is u32; `LaneMask<64>` is
u64. Lane IDs, source indices and the result of `elect_first` remain u32. A
`SubgroupValue<T,64>` type is rejected during NVIDIA compilation; no two-warp
emulation exists. `subgroup::FULL_MASK` remains the fixed 32-lane convenience; generic
code uses `Width::<LANES>::FULL_MASK` or `SubgroupValue::<T,LANES>::FULL_MASK`.
`SubgroupValue::full_mask()` holds that mask in every lane: the members argument of a
collective over the whole subgroup. It takes its width from that collective.

Select the target default with `SubgroupValue::<u32>::splat(1)` or an annotated
`SubgroupValue<u32>` value. Specify an explicit width with `SubgroupValue::<_,32>::splat(1)`
or a local `type Group64<T> = SubgroupValue<T,64>`. Unconstrained constructors may
need type/width annotations. A shuffle's power-of-two segment width does not
change the subgroup size. Every `SubgroupValue` nested in `WorkgroupValue`
must use the same `LANES`. The latter requires `W` complete subgroups, with
`W * LANES` at most 1024.

On AMD, construction checks `subgroup::native_width()` against LANES. The query folds
according to the compiled kernel's wave mode. `clumsy-kernels-artifact amdgpu`
and `cargo xtask amdgpu` default to `--wave auto`: a standalone compile-only probe
reads the selected compiler's native width from HSA metadata for each GPU target.
The builders pair that mode with the cooperative default, or use an explicit
`--wave 32` or `--wave 64` override, and reject mismatched final kernel metadata.
The workspace's raw Cargo target configuration still explicitly selects wave64.
Without `clumsy_amdgpu_wave`, the Rust cooperative default is 64, not necessarily
the selected compiler's native default.
Raw wave32 builds must pass `-Ctarget-feature=+wavefrontsize32,-wavefrontsize64`
and `--cfg 'clumsy_amdgpu_wave="32"'` to the complete device dependency graph,
and `-Clink-arg=-plugin-opt=-mattr=+wavefrontsize32,-wavefrontsize64` to its
LTO link, or linked bitcode helpers such as Compute's atomics stay calls.
Choosing a Rust type does not switch hardware mode or emulate two 32-lane subgroups
inside one wave64. Compile separate kernel specializations before runtime
selection and launch complete waves of the selected extent. Rust currently warns for the forwarded wavefrontsize32/64 target
features and does not reliably expose them through target-feature cfg. The
fixture builder records the flags and validates actual code-object metadata.

Fixed-wave32 algorithms require `--wave 32` on a wave32-capable target; `auto`
does not infer an algorithm's width requirement from its Rust types. Construction
mismatches panic on the device, including in optimized builds; this is not a
build-time algorithm compatibility check. Unused fixed-width helper definitions
do not impose a crate-wide restriction.

`SubgroupValue::from_mask` names subgroup lanes, not compacted indices. Missing lanes
are not zero values. `map`, `zip`, `restrict`, `select`, and `for_each` preserve
explicit lane domains; mismatched domains are diagnosed by the CPU oracle.
Callbacks are lane-local and must not contain collectives. Cross-lane work uses
methods on `SubgroupValue` outside those callbacks. `WorkgroupValue` callbacks
are subgroup-local; workgroup barriers belong between complete phases.
The CUDA block barrier uses the compiler-visible convergent `_syncthreads`
intrinsic. Raw barrier assembly can be duplicated into
divergent paths; an underfilled-copy synccheck regression test guards this case.
AMD uses release fence, `llvm.amdgcn.s.barrier`, acquire fence. Subgroup synchronization
uses the same ordering around `llvm.amdgcn.wave.barrier`. The Rust atomic fences
conservatively cover system scope and all address spaces; execution barriers
alone have no memory effect. No compiler-only fence is substituted.

CPU reference execution is sequential, without host worker threads or a
simulated scheduler. With `alloc`, workgroup state lives on the heap;
subgroup lane arrays stay inline. CPU validation cannot prove GPU convergence,
race freedom, or correct placement of waits/barriers.

## Shader subgroups

`SubgroupValue` uses **32 logical lanes** in a shader. The device chooses the
hardware subgroup size for each pipeline. The [WGPU provider](../backends/wgpu.md#shader-ownership-and-extension)
selects between two [records](../backends/spirv.md#logical-and-hardware-subgroups):

- The hardware record requires whole, aligned 32-lane segments in workgroup
  invocation order. A hardware subgroup of 64 holds two independent logical
  subgroups. `subgroup::lane_id()` is the hardware lane modulo 32. Shuffles
  stay within a segment; ballots use that segment's 32-bit word.
- The portable record groups 32 consecutive workgroup invocations, even on a
  device with 16 hardware lanes. `lane_id()` is the invocation index modulo
  32. Collectives exchange through workgroup memory between two barriers.

In **both** records every invocation of the workgroup must reach every
collective in the same order and in uniform control flow. An idle subgroup
uses an empty mask instead of branching around a collective or returning early.

`SubgroupValue::sync` has no shader form, because LLVM's shader backend has no
barrier of subgroup scope; order memory with `workgroup::barrier()`.
The raw scalar `subgroup::*` collectives are rejected in a shader as well.
`WorkgroupValue` and `workgroup::Workgroup` have shader forms that keep the same rule:
see [work-items and workgroup values](../backends/spirv.md#work-items-and-workgroup-values).

## Collectives

The portable API provides index/up/down/XOR shuffles, ballot/any/all/uniform
votes, bitwise match-any/match-all, lowest-member election, and masked subgroup
synchronization at either supported native extent. A physical wave64 can select
aligned 32-lane segments with `shuffle::<32>` while retaining 64-bit membership.
XOR preserves PTX's rule allowing a source in an earlier segment when its lane
operand exceeds the segment width; a source beyond the segment's upper end
selects the calling lane. Operands wrap to the native extent.

`shuffle_control` retains the exact packed PTX operand/clamp fields and in-range
predicate on `SubgroupValue<T,32>` only. AMD32 computes the same source/predicate and
performs native indexed exchange. Portable width-level shuffles do not encode
wave64 through the PTX five-bit fields.

`ShuffleValue` is the retained sealed, padding-free 1/2/4/8-byte transport
contract. Existing integer, floating, packed FP16/FP8 types and current packed
FP4/FP8-quads/E8M0 encodings are registered. Ordinary padded FP4 scalars are not
implicitly added to arbitrary-bit shuffle decoding. Pointers/references and
arbitrary Copy structs are not accepted.

Shuffles exchange register values; they do not replace memory barriers.
Every named live lane must reach the same operation with compatible membership.
Sparse groups must select participating source lanes. AMD and shader members must execute
convergently; the mask/barrier cannot reconverge missing divergent participants.
Raw scalar `subgroup::*` CUDA collectives intentionally panic on CPU and are absent
on AMD. Use SubgroupValue for portable algorithms. `subgroup::lane_id()` returns zero on
CPU; `subgroup::native_width()` returns zero because the CPU has no native wave.

Integer group reductions (wrapping sum, min/max, AND/OR/XOR) retain the original
SM80+ native contract. These methods are available on CPU for reference execution
and on SM80+ CUDA; a call on SM70 is rejected at compile time. AMD implements exact
masked integer reductions with native broadcast sequences. Floating reductions
remain explicitly written shuffle trees, with no substituted rounding order.
Copy completion's blocking fallback, on AMD and pre-SM80 CUDA, is independent of these reductions.

AMD32 uses the `llvm.amdgcn.wave.shuffle.i32` lowering. AMD64 currently
uses a uniform `readlane.i32` broadcast traversal followed by per-lane selection:
LLVM23's general wave64 shuffle crashes when compiling gfx1036. Each active caller
visits the same ballot-derived candidate lanes, even for disjoint member masks.
Membership is applied within the selection/reduction. Passing a per-caller
varying lane directly to readlane would violate its uniform-source contract.
This is one native wave64, with no LDS or cooperating second wave. Matching and
masked reductions use the same broadcast mechanism at both widths. Performance
of these sequences is unmeasured; no single-instruction reduction claim is made.


### Offline CUDA cooperative build

Before the CUDA and AMD fixture scripts below, build their shared flag query
once with `cargo build --release --locked -p xtask --target-dir target`; see
[device compiler flags](build-configuration.md#device-compiler-flags).

`python3 tools/build-cooperative.py sm_89` builds the subgroup, tile, staged-copy,
and integer fixtures for the CUDA driver (`tools/check-cooperative-cuda.cpp`).
It writes `target/cooperative-cuda/sm_89/cooperative.cubin` without running a GPU.
This image does not qualify decimal arithmetic. Use `tools/build-decimal-cooperative.py`
for the separate decimal image and its helper-call and stack checks.

### Offline AMD cooperative build

The script needs Python 3.11+ to read the workspace manifest's patch table.

```sh
python3 tools/build-cooperative-amdgpu.py --gpu gfx1201 --wave 32 64
python3 tools/build-cooperative-amdgpu.py --gpu gfx1201 --wave 32 --bigdecimal
```

The first command builds the 30 ordinary cooperative entries plus the two
required-plugin static-LDS entries at each width. `--bigdecimal` adds nine
decimal controls in this standalone experimental fixture; it does not enable
decimal Tensor family exports. The compute implementation is always available. Outputs
are under `target/cooperative-amdgpu/<gpu>/wave<width>/`; each invocation replaces
that width's fixture image. The builder checks final entry names, native width,
LDS lowering, broadcasts and barriers without running a GPU.

Every AMDGPU build in this workspace defers machine-code generation to the LTO
link (`-Clinker-plugin-lto` in the Cargo config and in the production builder),
so the ordinary fixture lowers no decimal code and builds at both widths. The
`--bigdecimal` build, which exports decimal entries, encounters the
register-scavenging diagnostic at both wave32 and wave64 on the tested
toolchain; see the
[LLVM frame-index investigation](../development/hip-debugging.md#wave64-frame-index-compilation-failure).
Production family catalogues do not export decimal entries. Follow the
[LLVM host setup](../getting-started/installation.md#llvm-23-build-host) before
building; offline compilation does not establish runtime correctness.

## Tiled copies and rings

`memory::TiledCopy<T, W, BYTES, LANES>` partitions whole 4/8/16-byte transactions across
W complete subgroups of LANES work-items (`subgroup::DEFAULT_LANES` by default). The 64-lane CPU
partitions and persistent phases are tested. AMD builds the same tiled and staged-copy
API at its native wave32/64 width, with launch-sized shared views (`LaunchShared`); its
copies block, as they do on CPU and older CUDA targets.
The shape and transaction origins count stored T elements;
source/destination Mapping outputs are bytes. The adapter explicitly rebinds
memory handles to u8 before offsetting. It never divides a byte offset and loses
an irregular displacement.

Uniform transaction rounds and predicated missing work preserve the original
work-item order. Empty shapes perform no layout evaluation or memory access.
Pitched and vector-preserving swizzled source/destination layouts can differ.
CPU and assertion-enabled GPU paths validate per-transaction contiguity.
Sixteen-byte synchronous transfers load `Simd128<u8>`, retaining vector access
rather than relying on a same-sized ordinary array to vectorize.

`CpAsync::staged::<1|2|3>(steps, issue, consume)` retains the original schedule:
prefill up to S-1 slots; issue the next batch before consuming the oldest; wait
for exactly 0/1/2 newer committed groups; publish with a workgroup barrier; consume;
barrier before reuse. The drain decreases the pending-group count. Zero steps
execute no callback, copy, commit, wait, or barrier. Callbacks must not manipulate
the completion domain themselves. Resources and collective participation remain
unsafe caller obligations. CPU, AMD and pre-SM80 CUDA copies block; their commit/wait hooks
are no-ops, but the same issue/consume order is evaluated.

There is no new public completion trait. A private GroupOps test seam records
commit/wait ordering without pretending that synchronous CPU copies test races.
