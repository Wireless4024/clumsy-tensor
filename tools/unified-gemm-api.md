# Unified ALU/MMA GEMM API

The core const-shape interface, common launch controls and host custom selector
are implemented. Each exported preset has a separate compiled
entry point; shape is absent from the device argument ABI. The existing ALU and
MMA arithmetic bodies remain specialized.

Advanced Tensor provider options below remain a follow-up proposal.
FloatExpansion GEMM is deferred; any later default expansion exports are limited
to x2 and x4.

## Decision

Use one operation and dispatch contract over specialized ALU and native-MMA
workers. Share matrix views, arithmetic selection, eligibility, launch planning
and workspace requirements. Keep each worker's register fragments, K loop,
staging, barriers and instruction selection under that worker's control.

The current workers already traverse output tiles with a physical-grid stride.
There is no need to emulate an NVIDIA MMA fragment in the optimized ALU worker
to share scheduling or expose the same invocation surface.

## Keep three choices separate

1. `Gemm` determines numerical policy. Preserve its two public booleans.
2. A provider/custom-engine choice determines which implementation may execute.
3. A compiled configuration and launch tuning determine tile/resource use.

Implemented custom launch tuning is `clumsy_kernels::nn::matmul::GemmLaunch`.
Its `workgroup_count` field is zero for automatic planning, or an exact
workgroup count for both ALU and MMA. `matmul::select_with_mode` explicitly selects the
custom engine preference and `matmul::select` uses `clumsy_config`'s `GEMM_MODE`.
Both return a `MatmulChoice` exposing the same typed kernel/work interface.

The following advanced Tensor provider options are a **follow-up proposal**,
not current crate declarations (except for `GemmLaunch`):

```rust
pub enum GemmProvider {
    Auto,    // Existing enabled-vendor-first behavior, then custom dispatch.
    Custom,  // Only Clumsy's compiled/generic workers.
}

pub struct GemmLaunch {
    pub workgroup_count: u32, // 0 = automatic; otherwise exact custom grid.
}

pub struct GemmOptions {
    pub provider: GemmProvider,
    pub mode: GemmKernelMode,
    pub launch: GemmLaunch,
}
```

The implemented refactor preserves today's routing and `clumsy_config` behavior.
`GemmKernelMode::Mma` means prefer eligible MMA with ALU fallback, and `Alu`
controls the custom route. Neither suppresses an enabled vendor attempt.
For now, custom qualification launches the exported typed kernels directly;
future `provider=Custom, mode=Alu` would expose that choice through Tensor.

When those Tensor options are added, an explicit nonzero custom grid must require
`provider=Custom`; a vendor call must not silently ignore it. Current grid
overrides apply to direct custom launches. Split-K/multi-launch recipes need a
separately defined grid meaning before accepting that override. A strict
Vendor-only selector can be added with an explicit unsupported-work error contract.

Keep existing `Tensor::matmul_with(rhs, Gemm)` as the ordinary surface. Advanced
host dispatch takes execution options separately. The first refactor should
not expand the numerical policy struct or change Tensor's public call sites.

## Typed compute surface

`GemmDispatch<Alu>` and `GemmDispatch<Mma>` are thin, monomorphized facades.
`GemmWork<Math, View, Workspace>` binds the arithmetic, a borrowed matrix view
and a by-value workspace handle. The shape preset is an enum const parameter.
Only shape needs an explicit generic argument on the dispatch method:

```rust
use clumsy_compute::{F16, nn::gemm::{Alu, Shape, GemmDispatch, GemmWork,
    arithmetic::Widen}};

// args implements Dense<F16>; shared implements writable Memory<F16>.
// The caller satisfies the selected worker's unsafe launch/storage contract.
unsafe {
    GemmDispatch::<Alu>::dispatch::<{ Shape::Wide }>(
        GemmWork::<Widen<F16, f32>, _, _>::new(&args, shared));
}
```

The ALU invocation above stages dense row-major B or uses the strided reference.
The exported ALU kernels use the same worker selection, with a scratch provider
invoked only for tiled work. Only `GemmDispatch::<Alu>::wide_f16_f32` admits a
transposed-B tile; it fixes both the storage and the accumulator type.

The corresponding portable MMA invocation (native atoms when available) is:

```rust
use clumsy_compute::{F16, mma::FloatMma,
    nn::gemm::{Mma, Shape, GemmDispatch, GemmWork}};

// Native input views are Global<F16>; shared is writable Memory<u32> with
// the async-copy capability required by this worker.
unsafe {
    GemmDispatch::<Mma>::dispatch::<{ Shape::Wide }>(
        GemmWork::<FloatMma<F16, f32>, _, _>::new(&args, shared));
}
```

`GemmInvocation<Engine, SHAPE>` carries each implementation's bounds. In
particular, the MMA invocation requires global input views and its existing
`AsyncCopyTarget<Global<u8>>` capability. The facade does not impose that
capability on ALU or on future scalar implementations. Memory handles are
nonowning and `Copy`; CPU callers keep aligned stack arrays alive while passing
their pointers to the shared workers.

GPU calls use a one-dimensional grid `[positive_x, 1, 1]` and the configuration's
exact block dimensions. Cooperative invocations are uniform within the block
and bind the same matrix view and exclusive scratch region.

`Alu` adapts the existing primitive workers and reference traversal.
Retain the full-specialization boundary for a later generic scalar path.
Primitive policies retain `Widen<S,A>` / `Half<S>` and the optimized ALU body.
Keep implementation selection outside the K loop. No trait objects or dtype
branches are needed inside that loop.

Keep `Dense<T>` initially. It already carries copyable memory handles, dimensions,
strides, batch metadata and output storage without imposing a raw pointer.
A/B/output currently share storage type T. Independent accumulator precision
does not require mixed input/output storage types. Add mixed storage only when
a concrete caller needs it.

Do not make `TileStorage`, `VectorElement`, paired accumulators, `MmaAtom`, or
native pointers universal requirements. Those belong to implementations that
use them. In particular, `AluMath` is useful for the two-output primitive worker,
but is not the universal arithmetic abstraction for future large scalar types.

## Compile-time shape and separate kernel entries

Use the existing nightly enum-const facility, already enabled by
`clumsy-compute`, instead of introducing a runtime device selector:

```rust
use core::marker::ConstParamTy;

#[derive(Clone, Copy, Debug, Eq, PartialEq, ConstParamTy)]
pub enum Shape { Compact, Wide, Large, Deep }

// The method's shape parameter is `const SHAPE: Shape`.
// Shape::Wide is a value, so the call uses `::<{ Shape::Wide }>`.
```

The Rust [adt_const_params documentation](https://doc.rust-lang.org/unstable-book/language-features/adt-const-params.html)
documents this facility. It is already part of this crate's nightly contract;
there is no reason to replace the enum with numeric tags for this API.

Each cooperative exported entry fixes an enum value and calls that specialization. The host
can keep a runtime Shape enum to choose the compiled entry, but Shape is absent
from the kernel argument ABI. A device-side runtime match over all variants is
not part of this design. Compile-time matching is suitable for metadata; the
actual worker implementation must exist for the selected engine, arithmetic,
shape and target. A missing implementation is a compile error for strict typed
dispatch. Do not instantiate every native alternative and rely on dead-code
elimination to make unsupported instructions legal.

Shape identifies a preset whose full configuration is resolved with the engine
and arithmetic. In the MMA family, all four presets use four native subgroups
and normally three stages (128 work items on CUDA/wave32, 256 on wave64); native HIP
BF16/F32 and FP16/F32 use a single-stage entry when auto-selecting Wide. HIP can
prefer Large for [transposed BF16 projections](../docs/src/kernels/alu-gemm.md).
Compact is 64x64, Wide/Deep are 64x128 and Large is
128x128. K-panel width is 64 bytes for Compact/Wide/Large and 128 bytes for Deep,
so K in elements depends on storage width. Preserve these meanings.
ALU's Wide preset maps to a 64x128x16 tile with 256 work items; other
optimized ALU presets require actual implementations before gaining exports.
Do not imply that matching M/N makes ALU and MMA share their full configuration.

Every entry's planner derives tile divisibility, workgroup dimensions, shared bytes
and alignment from the same fixed configuration used by the worker. Runtime
workgroup-count tuning remains independent. Auto selection lives on the host and
chooses an eligible compiled configuration; there is no device-side Auto shape.
Only intentional dtype/precision/shape combinations need exported entries.

## Native capability and fallback

An explicit device-side `GemmDispatch<Mma>` runs the shared tiled MMA algorithm.
Its atoms use native instructions on supported targets and software fragment
operations on CPU or unsupported GPUs, including HIP. Staging, fragment layout,
accumulation state and stores stay in that one algorithm; software execution
does not substitute a different whole-GEMM ALU worker.

`MmaAtom::IMPLEMENTATION` describes the atom's compiled instruction path.
Automatic selection requires qualified native
MMA and otherwise chooses the matching ALU arithmetic. CUDA qualifies by the
device's SM alone, so an image built below the
[PTX level its FP8 atoms need](../docs/src/kernels/alu-gemm.md#native-mma-policy-and-launch-tuning)
runs those MMA entries on software atoms. In particular, HIP
F32 with TF32 permission uses full-F32 ALU, not software TF32. Explicit portable
TF32 uses the image's input conversion. Plans still validate tile, wave,
shared-memory and artifact requirements before launch.

Ordinary `GemmKernelMode::Mma` preserves its existing permissive semantics.
It can select another eligible compiled tile or the ALU implementation before
launch. Invalid buffers, arithmetic overflow and native execution failures stay
errors. Broadly catching launch errors and retrying another implementation
would be a behavior change, not part of a mechanical API refactor.

## Numerical contract

Resolve arithmetic before selecting a provider or kernel. Preserve:

| Storage/request | Accumulator contract |
|---|---|
| FP64 | FP64 |
| Full FP32 | FP32, no implicit TF32 conversion |
| FP32 with reduced input permission | TF32/F32-accumulator path where qualified; full FP32 fallback remains allowed |
| BF16 | FP32 |
| FP16 | FP32 or explicitly selected FP16 mode |
| FP8 E4M3FN / E5M2 | FP32 or explicitly selected FP16 mode |

Storage, operand conversion and accumulator representation remain distinct.
Narrow storage need not be widened in global or shared memory. The existing
`Half` worker packs two independent output columns, not two terms from one
reduction. Keep that arithmetic grouping.

F32 and F64 use the canonical FMA recurrence. Custom TF32 follows the
[image's rounding policy](../docs/src/kernels/alu-gemm.md#native-mma-policy-and-launch-tuning); vendor
TF32 owns its native conversion. There is no nonfused override, separate RNA
GEMM API or parity-only vendor prepacking. Dtype and accumulator names do not
promise identical reduction order across performance implementations.

MMA is not a promise of bitwise equivalence to a scalar ordered-FMA loop.
NVIDIA's [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma)
leaves accumulation order and some rounding behavior unspecified for several
floating MMA forms. Keep the existing numerical acceptance contracts; do not
relax them during this refactor.

## One authoritative requirements description

`GemmConfig<Engine, Storage, SHAPE>` provides `REQUIREMENTS` (tile dimensions,
workgroup dimensions, stage count, exact shared bytes and alignment) and a typed
`SHARED` region. For example:

```rust
use clumsy_compute::{F16, nn::gemm::{Alu, Shape, GemmConfig}};

type C = GemmConfig<Alu, F16, { Shape::Wide }>;
let requirements = C::REQUIREMENTS;
// The export obtains its shared view from C::SHARED; the host planner uses
// requirements.shared_bytes and requirements.workgroup_size from the same definition.
```

Compile-time assertions tie every native worker's actual tile, workgroup size and
shared extent back to this configuration. The planners and exports consume the
same metadata. The shared ALU selector calls the non-tiled reference directly
when neither tile layout is eligible; the export does not select a second time.

Further capabilities belong beside that description as their implementations
are added:

- Supported edges/batches/layouts and required native collective participation.
- Arithmetic identity and target/instruction requirements.
- Actual workgroup allocation kind, byte extent and alignment.
- External arithmetic workspace layout per launched scalar worker.
- Any operation-level global workspace needed by a multi-launch recipe.

Host planning and the device entry must consume the same description. Reuse
`LaunchShared` region arithmetic. Its `end()` includes offsets and alignment;
the packed operand footprint excludes padding and cannot substitute for the
real allocation size.

Current sizes, derived from the implementations:

| Worker/storage | Threads | Exact workgroup bytes |
|---|---:|---:|
| ALU FP8 | 256 | 3,328 |
| ALU FP16/BF16 | 256 | 6,400 |
| ALU FP32 | 256 | 12,544 |
| ALU FP64 | 256 | 25,088 |
| MMA Compact | 4 native waves | 24,576 |
| MMA Wide (HIP BF16/F32 or FP16/F32, single stage) | 4 native waves | 12,288 |
| MMA Wide | 4 native waves | 36,864 |
| MMA Large | 4 native waves | 49,152 |
| MMA Deep | 4 native waves | 73,728 |

The other MMA variants use three stages; their K panels are sized in
bytes. Deep therefore requires 72 KiB. A planner must check the exact loaded
function, apply a supported CUDA dynamic-memory opt-in before final validation,
and distinguish static allocation from additional dynamic bytes.

Arbitrary geometry const parameters are not proof that a worker exists.
`AluGemm<...>` currently describes more geometries than the fixed optimized
`alu::run` implements. Offer executable dispatch only for implemented configs.

Workgroup count is runtime-tunable; workgroup dimensions, tile size and stages
select compiled variants. Preserve each preset's required workgroup size.
Share tile-index arithmetic only where useful; preserve each
worker's collective convergence and async-copy completion ownership.

## Deferred expansion and arithmetic scratch

FloatExpansion GEMM is outside the first implementation. Focus on primitive
ALU/MMA dispatch and preserve the existing scratch hooks. If expansion GEMM is
added later, default exported artifacts cover x2 and x4 only (for each supported
base scalar). Larger limb counts require an explicit opt-in/export; x128 is not
a default kernel or an acceptance prerequisite for this refactor. Generic
arithmetic support and the default exported artifact set are separate decisions.

Cooperative tile staging, scalar arithmetic temporaries and operation-level
global workspace have different sharing and lifetime rules. Keep them separate.
Memory views do not need Copy, and cloning a view does not grant exclusive
ownership of the underlying storage.

A future generic scalar reduction explicitly calls the existing operation hook:

```rust
accumulator = unsafe {
    Fma(policy).scalar_with_scratch(a, b, accumulator, scratch)
};
```

Allocate or bind one scratch region per launched scalar worker; reuse it across
K and across subsequent outputs assigned to that worker. Operations initialize
what they read, so scratch can start uninitialized or dirty. Calling `Fma.scalar`
would instead create its local `MaybeUninit<Self::Scratch>`. Native primitive
scratch is zero-sized; keep the optimized register arithmetic unchanged.

Future planning must cover every launched worker's scratch slot and checked
alignment/size arithmetic. Keep the facade generic over its view/workspace types;
this deferral does not introduce SIMD, raw-pointer or Copy-owner requirements.
Do not turn the primitive `Gemm::mode(DType)` catalogue into a universal admission
check for later trait-based scalar implementations. Truly unbounded owned values
still require a later limb/result-storage interface; that work remains deferred.

## Runtime ownership and crate boundaries

| Layer | Responsibility |
|---|---|
| clumsy-compute | Math policy, views, worker/spec requirements, typed ALU/MMA dispatch and generic scalar traversal |
| clumsy-kernels / NN | Concrete kernel exports, typed argument ABI, loaded-function planning and custom candidate selection |
| clumsy-tensor / device owners | Allocation guards, stream ordering, vendor handles, operation orchestration and per-device caches |

A unified host plan represents a complete operation recipe. Split-K may allocate
or reset scratch and launch a reduction; one LaunchConfig cannot describe it.
Keep cached choices free of invocation pointers; bind fresh arguments and retain
temporary owners and access guards for the existing stream-ordered lifetime.

Preserve the host batch metadata slice separately from `WideMatmulArgs::axes`, which
may be a device pointer. Preserve existing fallback distinctions: custom tuning
can reject preparation before launch, while the vendor batch adapter can return
unsupported after earlier batches executed and then recompute the complete
output on the same stream. Do not relabel both as "nothing has executed".

## Compatibility and remaining work

Delivered: the enum-const facade, native-capability gate, shared configuration,
common custom launch type, separate compiled entries and neutral host selector.
Tensor's custom branch now launches the common selected kernel; vendor ordering
and the older specialized FP32 tuner are preserved.

`matmul::mma` reexports `MmaTile` and `MmaLaunch`.
`MmaTile` names the same enum as compute's `Shape`. Plan through the
selected ALU entry with
`kernel.plan(args, &GemmLaunch::default(), &LaunchContext { gpu, function })`.
The entry determines which layouts use shared memory: FP16 storage alone does
not distinguish the FP32- and FP16-accumulator workers.

Remaining follow-ups are advanced Tensor provider/grid options, measured grid
and compiled-variant tuning, a native AMD MMA implementation, and optional x2/x4
expansion workers. No new primitive kernel family or
general vendor/MMA autotuner is introduced here.

Acceptance includes batches, transposed B, tails, K=0 zero-fill, empty output,
both precision flags, FP32 historical override, separate shape entry points,
exact grids and resource limits. A shared API is not itself a throughput
improvement. Existing native register counts, spills, shared sizes and benchmark
behavior are the preservation targets for its first implementation.

## Checking changes

Run the focused host checks from the checkout root:

```sh
cargo test --release --locked -p clumsy-kernels-nn --features std,alloc \
  --test gemm_dispatch --test alu_gemm --test mma_gemm --test matmul
cargo test --release --locked -p clumsy-compute --features alloc \
  --test gemm_components --test gemm_policy
cargo test --release --locked -p clumsy-compute --features alloc --doc nn::gemm::dispatch
```

For native execution, build matching NN images and follow the
[ALU](benchmark-alu-gemm.md) or [MMA](benchmark-mma-gemm.md) commands.
Keep vendor features disabled when checking custom dispatch. Verify exact
launch geometry, scratch requirements, arithmetic policy and layout fallbacks
on the selected backend.

## Source anchors

- [Policy and existing configuration](../clumsy-compute/src/nn.rs)
- [Dense view](../clumsy-compute/src/nn/gemm.rs), [typed dispatch and configuration](../clumsy-compute/src/nn/gemm/dispatch.rs)
- [ALU arithmetic](../clumsy-compute/src/nn/gemm/arithmetic.rs), [ALU worker](../clumsy-compute/src/nn/gemm/alu.rs), [reference traversal](../clumsy-compute/src/nn/gemm/reference.rs)
- [MMA worker](../clumsy-compute/src/nn/gemm/mma.rs), [atom/fragment API](../clumsy-compute/src/mma.rs)
- [ALU export/planner](../clumsy-kernels/nn/src/matmul/alu.rs), [MMA export/planner](../clumsy-kernels/nn/src/matmul/mma.rs), [common host selector](../clumsy-kernels/nn/src/matmul/selection.rs)
- [Launch-sized regions](../clumsy-compute/src/memory/launch.rs), [operation scratch](../clumsy-compute/src/ops.rs), [expansion workspace](../clumsy-compute/src/dtype/float_expansion/scratch.rs)
- [Current F32 tuning family](../clumsy-kernels/src/gemm.rs), [tuning ownership](../clumsy-kernels/src/autotune.rs)
- [Tensor dense routing](../clumsy-tensor/src/nn/dense.rs), [vendor batches](../clumsy-tensor/src/device/vendor.rs), [CUDA vendor preparation](../clumsy-tensor/src/device/cuda.rs)
