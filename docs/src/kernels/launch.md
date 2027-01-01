# Kernel arguments and launch policies

Launch preparation combines hardware facts, the selected compiled function's
resources, and parameter-dependent requirements. Validate the actual image/argument
ABI before dispatch rather than trusting a stale host-side estimate.

## Hardware facts versus compiled-function resources

The driver probes `Gpu` once when opening a context. `subgroup_size` counts
the lanes in a CUDA warp or HIP wave. On HIP the loaded function takes this
width from the selected image, which can differ from the device default.
`max_workgroup_size` limits each axis; `max_work_items_per_workgroup` limits
the product. The runtime queries `KernelResources` on first resolution and
caches it beside the function. It contains the function's own work-item limit,
registers per work item, static shared and local memory use, and configured
dynamic shared-memory limit.

Work-distribution policies use `Gpu::compute_unit_count`: SMs on CUDA and physical CUs on
AMD. Linux HIP matches the device's PCI address to its ROCr agent; non-ROCr
platforms use HIP's physical multiprocessor attribute. Occupancy and
`*_per_multiprocessor` limits use `Gpu::multiprocessor_count` in the driver's
units instead. On HIP the driver can count WGPs rather than physical CUs.
Planning by CU does not switch a WGP-mode kernel into CU mode.

Device construction need not eagerly resolve every entry. A supplied image
uses its own compiled resource limits, including the actual function work-item
limit. No device/function attribute queries occur on a warm policy call.
Function handles remain private. `Modules::set_max_dynamic_shared_bytes` is the one
API that changes an attribute (the entry's dynamic shared-memory limit, up to the
probed opt-in ceiling); it requeries and replaces the cached resources so later
plans validate against the configured limit.

The relevant CUDA contracts are [device attributes](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html)
and [function attributes / launch](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html).
The configured function dynamic-memory limit is different from the hardware
opt-in ceiling. This implementation does not silently opt in to more memory.

## Extend the existing kernel attribute

`#[clumsy_compute::kernel]` emits the native entry, the bare `entry_name::KERNEL`
and `entry_name::TYPED`, a `clumsy_compute::TypedKernel<Argument, Work>`. Its
host-side `abi()` describes the by-value argument block; `Work` is not passed
to the device. A standalone `unsafe extern "C" fn(Argument)` can inspect the
same ordered list via `KernelSignature::PARAMS`, without the attribute. Type
names are diagnostic labels; lookup uses the entry's export name and ABI.

`entry = Role` also implements `Entry<Role, Work>` on the argument packet,
with `KERNEL` selecting that same typed descriptor. Use `entry = ()` for a
packet with one operation. Packets shared by several operations use distinct
role types, such as average and maximum pooling; these tags add no packet
field and do not change the native argument layout. Generic callers state the
packet's `Entry` bound separately from scalar arithmetic bounds. The concrete
export declarations still determine which dtype and role combinations exist.

CUDA represents an ordinary aggregate as one parameter at offset zero. An
external entry may instead declare individual by-value parameters.
`TypedKernel::from_cuda_parameters` takes their field layouts and offsets in a
`#[repr(C)]` host argument record, in PTX declaration order. For example, a
`u32` followed by a 64-bit device pointer occupies offsets 0 and 8. The
launcher passes an address for each value; it does not pass the entire record
as one parameter or include padding after the last field. The CPU adapter still takes the record
as one argument. HIP accepts only the single-aggregate form.

An optional attribute binds an ordinary host Rust function:

```rust,ignore
#[clumsy_compute::kernel(launch = crate::binary::plan,
    work = clumsy_compute::raw_tensor::MapWork)]
```

The policy signature is:

```text
fn(&Argument, &Work, &LaunchContext<'_>) -> PlanResult
```

Annotate that function and its shared planner helpers with
`#[clumsy_compute::kernel(plan)]`. This form preserves their host signatures,
attributes and bodies while excluding them from NVPTX, AMDGPU and SPIR-V
builds. It accepts generic safe functions and emits no entry or descriptor.
Use `plan` alone; `launch = path` and the other entry options remain on the
exported kernel function.

`LaunchContext { gpu, function }` borrows the selected function's device facts
and current cached `KernelResources`. Typed policies and `LazyWork::launch_plan`
use this same view. The native launcher constructs it for each planning call,
so a retained entry sees a configured resource update on its next plan without
another driver query. The context owns no function handle or allocation and
does not cross the device argument ABI.

Work defaults to `()`, as in the actual data entries:

```rust,ignore
#[clumsy_compute::kernel(launch = fill::plan)]
```

The policy is not called by a GPU work item and is not emitted into the device
entry body. CPU dispatch invokes the same existing CPU algorithm and does not
run a GPU policy. Unknown/duplicate attribute keys and a work type without a
policy produce macro diagnostics. A descriptor without a policy still supports
CPU dispatch; GPU planning returns `LaunchError::MissingPolicy` instead of
inventing geometry.

The variants of `LaunchError` in `clumsy-compute/src/launch.rs` distinguish
invalid work from an entry that does not fit the device or loaded function.
Native candidate probing may continue after `InvalidGeometry`; missing policies,
invalid argument/work packets and planning arithmetic overflow reach the caller.
Validate packet-specific conditions separately from backend, wave and resource
constraints so a malformed packet cannot be treated as an unsuitable candidate.

Use `max_threads` to bound one native entry at compile time. Use the same
constant as its launch plan. Add `target_registers_per_thread` to guide the
compiler's register allocation, in 32-bit registers per CUDA thread or VGPRs
per AMD lane (not scalar registers):

```rust,ignore
#[clumsy_compute::kernel(max_threads = 128, target_registers_per_thread = 128)]
pub unsafe fn my_tile(a: TileArgs) { /* ... */ }
```

Both values are positive integer constant expressions. The thread limit is at
most 1024 and is required for a register target. Neither chooses a tile or a
launch shape. The compiler hint is not a register cap or a residency guarantee.
For the example above:

- On SM89, four 128-thread blocks at 128 registers per thread share the SM's
  65,536 registers. The PTX header requests `.minnctapersm 4`.
- On gfx1201 wave32, the budget fits five 24-VGPR allocation units. The LLVM
  hint is 12 waves per SIMD. In WGP mode the four waves of a 128-thread group
  run across four SIMDs, so this corresponds to 12 groups per WGP, not four.
  The calculation uses the entry's target, wave width and CU or WGP mode.

Relax or omit the target if local or private memory traffic increases. For
example, a 128×256 tile across 256 threads needs 128 F32 accumulators per
thread before any operands. It can keep `max_threads = 256` alone.

The macro emits an assembly comment only in the target's GPU entry; bounded
kernel crates need `feature(asm_experimental_arch)` on their device targets.
`xtask cuda`, CUDA packaging and runtime PTX compilation translate the comment to
`.maxntid` and (if requested) `.minnctapersm`; raw `rustc` PTX alone contains
only a comment. On AMD the `amdgpu` LLVM plugin sets function attributes
before code generation, overriding `--flat-work-group-size` for that entry.
With `--plugin off` the AMD comment has no effect. Unmarked entries keep their defaults.

The complete executable attribute example is in `TypedKernel`'s rustdoc and
`clumsy-compute/tests/launch.rs`. Generic entry export matrices remain ordinary
Rust macros; the attribute does not infer derivative rules, tile algorithms,
dtype coverage, or module registration from a function body.

The three explicit binary mappers construct `work::LazyFnWork`: statically typed
execution and planning callbacks share the traversal's policy. Calling
`launch_plan(&LaunchContext)` calculates a fresh plan from the actual native
device/function resources.
The internal `work::MapPolicy` owns contiguous dtype/work thresholds and the
general-strided rank policy. Traversal captures only the relevant widths or
rank and supplies the count when planning; the external-axes projection uses
the same policy without reading device metadata. These are fixed internal
policies, not an autotuner configuration interface.
Prepared unary strided, FMA and conditional-selection mappers also bind their
schedule once in a shared work constructor. Host planning uses its planning
callback; execution receives the same schedule from its execution callback.
The unary work keeps its device-dependent grid cap, while the two ternary
mappers keep full two-element tile coverage.
`LazyWork` caches neither the result nor runtime resources; a prepared dispatch
may retain the resolved plan alongside its kernel and bindings.
The host `launch = plan` adapter checks the supplied work count. Full-width
strided planning uses the mapper's count/rank projection so device-resident
external axes are never borrowed as host slices. The unit-returning entry
executes the map with unsafe `execute()` and needs no launch context.
Construction and planning never run tensor work. `Skip` and arithmetic overflow
remain explicit outcomes; fixed tiles reject incompatible limits rather than
silently shrinking their workgroup or dropping coverage. No additional attribute
syntax, closure transport, or kernel ABI is needed.

The bare code descriptor remains available for existing metadata consumers.
The concrete binary `arguments::Kernel<A>` name is an alias to the common typed
descriptor; `BinaryKernel::KERNELS` holds one `Kernel<BinaryArgs<L, Out, Op, R>>`
per execution role, with the operation carried in the packet. Cached runtime
selections still reject a different layout before any CPU entry invocation.
No host enum, discriminant, policy pointer, or work summary crosses the CUDA ABI.

## Parameter-dependent planning

`LaunchPlan::elementwise(work, context)` names the default linear
grid-stride policy: a preference of 256 work items and a cap of four workgroups
per compute unit, with the existing small-work and resource-limit shrinking.
`work` counts the entry's logical jobs; it can describe spatial positions,
chunks or subgroup-expanded work instead of output scalars. `LaunchPlan::linear`
accepts an explicit workgroup size preference and cap. Each constructor
receives the same `&LaunchContext` after its policy inputs:

```text
elementwise(work, context)
linear(work, preferred_workgroup_size, cap, context)
fixed_workgroup(work, workgroups, workgroup_size, dynamic_shared_bytes, context)
subgroups(work, subgroups_per_workgroup, requested_workgroups, dynamic_shared_bytes, context)
```

`LaunchPlan::fixed_workgroup` validates an exact one-dimensional grid and full
workgroup, including dynamic shared memory. It never shrinks the participants or
clamps an explicit grid request. `LaunchPlan::subgroups` uses a fixed number of
native subgroups per workgroup and clamps an automatic grid only to the device's
axis limit. The family still chooses supported subgroup sizes and any compute-unit
cap. Both constructors skip zero work; family admission checks that must
precede an empty return remain in the entry's planner.

An entry may add `admit = path` to its `#[kernel(...)]` attribute. That pure
predicate takes the argument packet by reference and returns
`Result<u64, LaunchError>` containing logical work. The generated host-only
`entry::dispatch_checked` calls it before CPU dispatch and returns immediately
for zero work. The GPU policy calls the same predicate explicitly. Checked
dispatch remains unsafe: the predicate does not establish pointer validity or
any other part of the entry's contract that it does not inspect.

The entry's typed descriptor carries the predicate as well. A dynamic device
has no native driver facts for a launch policy to plan with, so its launch is
sized from this count; an entry without the predicate is unsupported there. See
[kernels on dynamic devices](../tensors/custom-operations.md#kernels-on-dynamic-devices).

`LaunchDecision` is `Skip` or `Run(LaunchPlan)`. A plan contains the actual
`LaunchConfig { workgroup_count, workgroup_size, dynamic_shared_bytes, cooperative }`
and an implementation-specific `work_items` count. The two arrays give the
number of workgroups and the work items in each along X, Y and Z. Dynamic
shared memory is bytes per workgroup in addition to the compiled static allocation.

A cooperative launch keeps the entire one-dimensional grid resident so a
grid-wide barrier can complete. The driver reports how many workgroups the
loaded function can keep resident. `workgroup_count[0] == 0` requests all of
them. Asking for more than fit, or a function that keeps none resident, yields
`LaunchError::InvalidGeometry`. `Modules::plan` returns the resolved grid. A
HIP device without cooperative
launches (the gfx1036 APU reports none) runs the plan as a normal launch of
that grid, and the plan it returns says `cooperative: false`; a CUDA device
that reports none fails the launch with the driver's error rather than hang.

`Modules::plan` exposes an entry's actual plan without submitting it.
`Modules::launch` uses one common submission path for any typed entry and returns
the decision it submitted. The existing binary/fill/copy entry points are thin
adapters around that path. The adapter validates stream/context identity, the
entry's argument layout, workgroup counts and sizes, total work items per workgroup,
and configured shared-memory limits. CUDA queries the loaded function; HIP checks
the selected processor's code-object metadata. HIP also counts an axis's work
items in 32 bits. `Gpu::max_grid(axis, workgroup_size)` applies that constraint
to `max_grid_dim[axis]` on HIP and returns the raw driver limit on CUDA.
Grid-stride launch policies clamp to it, and prepared planners compare against it. Embedded entries are also checked
against the selected backend variant's symbol table when present; HIP requires one for an embedded
entry. A supplied image is checked against its own ABI, not the embedded table.
The module may be a catalogue family or one another crate declared with
`Module::new(name).with_variant(Variant::new(backend)...)`; Tensor's `CudaDevice::launch`/`plan`, `HipDevice::launch`/`plan`
and `Device::launch`/`plan` on the owner enum forward to this path on the
device's own stream, so external kernels order with tensor operations.

For host-side discovery, annotate a `fn() -> Module` with
`#[clumsy_kernels::module(default)]` or `#[clumsy_kernels::module(override)]`.
`clumsy_kernels::catalogue::with_module` looks up the name passed to `Module::new`;
its callback receives the logical `ModuleId` and descriptor. Resolve one backend
with `catalogue::with_variant(module, BackendKey::CUDA, |id, variant| ...)`,
then read an optional variant's typed payload with `variant.get_artifact::<T>()`.
Revisit the logical descriptor with `id.with(...)`. Discovery itself does not
load an image. Attach NUL-terminated PTX to
`Variant::new(BackendKey::CUDA).with_ptx(...)` to participate in CUDA's eager
preparation and disk cache. CUDA and HIP resolve built-in names through the same
catalogue on first use with a lazy device.

Registration roles apply separately to each `(module name, backend)` pair.
Each pair permits one default and one override; duplicate defaults or duplicate
overrides are errors. An override replaces the entire variant, including its
artifacts and entry metadata. An omitted entry is unsupported and does not fall
back to the replaced variant. Native representation fallback, such as PTX when
assembly is unavailable, stays within the selected variant. Direct descriptors
created with `Module::new` keep their own variants even if the same name is
registered; `Module::registered(name)` opts into catalogue resolution.

Repeated native execution can retain the validated entry returned by
`Modules<B>::resolve`, with the driver's `Cuda` or `Hip` backend, then call `plan_resolved`
and `launch_resolved`. `ModuleRuntime` offers the same methods with the concrete
backend carried by `ResolvedKernel`. Resolution checks the selected executable
and host ABI once; another incompatible descriptor must resolve separately.
The entry keeps its executable alive and rejects a different resolving owner,
including another owner using the same device context.

Retaining an entry does not freeze its launch decision. Each submission still
plans from current arguments, work and resource limits. CUDA resource updates
are shared with retained entries; HIP uses the selected image's wave width.
Tensor's prepared custom-kernel path retains these entries while keeping its
existing buffer guards and completion lifetimes. Ordinary name-based launch
continues to resolve on each call.

Planning cannot certify pointer ownership, barriers, tile coverage, aliasing,
or algorithm-specific scratch size. The entry owns those rules and submission
remains unsafe. A custom policy result is still hardware-validated. No automatic
synchronization, tuning-on-miss, configuration database, or deep data copy is
introduced by planning.

### Linear policies and qualified entries

Scalar fill and copy prefer 256 work-items per workgroup and cap the grid
at four workgroups per compute unit. Binary scalar mapping starts with that
policy. General strided mapping above rank four prefers 128 work-items and
eight workgroups per compute unit. Large contiguous F32 binary runs allow up
to 32 workgroups per compute unit. Unary mapping prefers 128 work-items.
For prepared scalar CUDA F32 matrices with both extents greater than one,
unary caps the grid at the reported maximum workgroups per multiprocessor,
except for transposes, which use a tighter size-dependent cap.

These are scheduling preferences, not hardware limits or occupancy guarantees.
`LaunchPlan::linear` rounds small jobs up to a whole subgroup when one fits,
respects smaller limits and clamps the grid to the device's legal range.
Zero work returns `Skip`.

Data's scalar fill/copy loops and ordinary scalar arity roles have one job per
stored element. `RawTensor::map2_work` describes the element count and packet/tail jobs;
the stock policies check the count against the arguments and never dereference
input, output or metadata pointers. See [Raw tensors](raw-tensors.md). CPU's
wider SIMD cascade does not size GPU launches.

For a contiguous F32 binary operation with 4,096 elements, the launch on the
tested CUDA GPU is sixteen workgroups of 256 work-items. A 17-element fill uses
one workgroup of 32, not 256. These are geometry choices, not measured speedup
claims.

### External metadata stays on the correct processor

Host preparation shares `clumsy_compute::prepared_axes::PreparedAxes`
across unary, binary, copy, unary backward and indexing. It owns flat, inline or
external geometry without data addresses. Unary and binary normalize iteration
axes independently of the logical output shape; copy and backward preserve their
raw axes, and indexing keeps the selected axis. Each family constructs its native
inline payload during preparation. External words contain dimensions followed by
element-stride planes and must stay alive until CPU use or metadata upload ends.

Native arguments use `clumsy_compute::element::packet::Axes`
for flat, inline and externally borrowed geometry. `ROWS` is the number of inline
planes: dimensions, one stride plane per input, and two optional divider planes.
Unary uses `Axes<4>`, binary `Axes<5>` and ternary `Axes<6>`, each with capacity
six. Copy uses `Axes<2, 4>` for its four-axis inline entry; external-only entries
use capacity zero and occupy a tag plus a pointer. External metadata retains its
family's plane order, including indexing adjoints' separate bounds plane.

The tag carries preparation proofs explicitly. Binary needs a bounded logical
count while retaining wide offsets; unary and ternary additionally require
bounded input spans before narrow decoding. Ordinary projection uses the shared
coordinate decoder. A flat packet means identity offsets. An external packet of
rank zero has no single meaning: the shared coordinate decoder
(`offsets_unchecked`, reached through `Axes::offsets` in unary backward and index
validation and through `RawTensor` in binary strided entries) reads it as a
scalar domain with every offset zero, while cast, checked cast and the ternary
entries read any rank-zero packet as dense over the element count. Each family
constructor produces the form its own consumer expects. Rebinding an external
address reads no metadata.

Native argument layouts follow this representation, so host consumers and
family images must come from the same build; identical entry names do not imply
byte-compatible argument records.

Tensor's native binary adapter computes `Prepared::work_for::<Lhs,Rhs,Output>()` from host-owned
metadata before rebinding the external axes pointer to the uploaded device
buffer. The shared `MapWork` contains numeric counts and
layout-proof facts. The policy checks its element count and effective input/output
alignment, but never dereferences input, output, or device metadata pointers.

`kernel_with_work` checks the element count against that proof and selects
contiguous first, prepared inline-strided when eligible, or full-width strided.
All three call scalar arithmetic without auto-packing. Inline-strided uses the
mapper's fixed tile of 128 work-items with two elements each; the other roles use capped grid-stride
jobs. Full-width strided accepts inline or external metadata. The unsafe caller
still supplies matching layout facts.

Enabled [binary tuning](autotune.md#binary-mapping-recipes) also exposes the
existing inline grid-stride schedules and guarded packet IO as separate entries.
`BinaryLaunchWork` is host-only: it pairs a checked recipe with the mapping proof
without changing the device argument ABI. Scalar workgroup/grid presets reuse the
ordinary contiguous/general-strided bodies through a checked typed policy.
They cannot cap the fixed inline tile's grid. Packet planning counts complete
packets plus scalar tails and validates effective addresses before execution.

Raw binary callers pass `args.kernel()` and `MapWork::scalar(args.len)` to the
common typed `Modules::launch` for conservative scalar work. Prepared callers pass
`args.kernel_with_work(&work)?` and that same checked `work` value to the typed
launcher. Build these host facts before rebinding external metadata to device
addresses.

For future tiled/reduction kernels, Work can hold a different prepared summary.
The policy can use GPU capacities and the selected function's actual resources
to choose a tile and scratch requirement. Subgroup participation and cluster
launches require explicit algorithm/API contracts; the common submission path
is a normal `cuLaunchKernel`, or `cuLaunchCooperativeKernel` for a plan that
asks for it.
