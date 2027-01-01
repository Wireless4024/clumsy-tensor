# clumsy-wgpu-backend

A separately linked implementation of the public `clumsy-kernels::backend` SDK.
It registers the `wgpu` descriptor on native hosts, owns WGPU resources, and executes
the SPIR-V or WGSL entries that `cargo xtask spirv` builds from the existing Clumsy
kernels through the linked LLVM/SPIR-V path. Tensor uses its ordinary dynamic device, allocation,
transfer, and operation contracts; this crate introduces no WGPU dispatch branch
inside Tensor.

Building this crate needs nightly Rust; the [installation guide](../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

## Selection and current support

For [browser WebGPU](../docs/src/backends/wgpu.md#browser-webgpu), enable Tensor's
`wgpu` feature and call `Device::webgpu().await?` in a Web Worker. This opens a
WGSL-only device without the native registry or synchronous discovery.

On native hosts enable Tensor's optional `wgpu` feature, or depend on this crate independently and
link it with `extern crate clumsy_wgpu_backend as _;`. The latter works with
Tensor's generic `dynamic` feature; the separate
[`wgpu-backend-example`](../tools/wgpu-backend-example/README.md) demonstrates it.
Select `CLUMSY_DEVICE=wgpu` or `CLUMSY_DEVICE='wgpu(adapter=0)'`.

The native provider accepts `adapter=<ordinal>` and `features=<all|none>`, separated
by a comma, each at most once; an empty argument string is `adapter=0,features=all`.
`features=none` disables both optional shader features and [pass timestamps](../docs/src/backends/wgpu.md#prepared-kernel-timing).
It selects a portable record where one exists; entries without a compatible record are refused.
The ordinal indexes the enumerated discrete/integrated hardware adapters: the
Vulkan ones, or the Metal ones on an Apple platform that offers no Vulkan 1.2
or newer adapter.
Software adapters are excluded. This ordinal need not equal another API's ordinal
for the same physical GPU. Initialization [negotiates the buffer and compute-workgroup
limits](../docs/src/backends/wgpu.md#device-limits) from the selected adapter. It
requests `wgpu::Features::PASSTHROUGH_SHADERS` (exported as `SHADER_PASSTHROUGH`) only on a Vulkan 1.2 or newer
adapter, and there also the optional shader features that adapter offers (`OPTIONAL_SHADER_FEATURES`: 16-bit and
64-bit integers, 16-bit and 64-bit floats, and [BF16 cooperative matrices](../docs/src/backends/spirv.md#bf16-cooperative-matrices)
where the Vulkan device supports the required tile). Each [record](../docs/src/backends/spirv.md#entry-records) of a shader entry
lists what its SPIR-V declares. An entry runs the first record the device grants; one with no such record reports
that it cannot run there instead of reaching the driver. The provider does not request WGPU's `SUBGROUP` feature,
which needs more operations and stages than a record declares and lets every pipeline's subgroup size vary; a record
that uses logical subgroup operations is granted from the driver's own properties and from a
[subgroup order check](../docs/src/backends/wgpu.md#shader-ownership-and-extension).
`adapter_info` and `device_features` inspect the
already initialized erased owner, without opening another device.

| Contract | Current implementation |
| --- | --- |
| Storage | Exact physical format, logical byte extent, and requested alignment; private padding to a minimum of four bytes |
| Host transfer | Owned upload, partial byte-range write, and exact byte-range readback |
| Kernel launches | Any embedded family entry through `Operation::Kernel`, with the entry's own packet; `supports` answers from the named module's embedded entry table |
| Retained dispatch | Pipeline, bind group, and grid retained through the public erased SDK |
| Numerical behavior | Native shader F32 arithmetic; F16 and BF16 values [converted in software](../docs/src/backends/spirv.md#current-profile-and-numerical-policy), except for [BF16 matrix tiles](../docs/src/backends/spirv.md#bf16-cooperative-matrices) and F16 entries that run their [native record](../docs/src/backends/spirv.md#entry-records) in 16-bit floats where granted |
| Timing | `Prepared::time(n)` uses one compute pass with `TIMESTAMP_QUERY` where available |
| [Autotuning](../docs/src/backends/wgpu.md#bf16-rmsnorm-tuning) | BF16 RMSNorm on SPIR-V can compare two row grids during preparation. The default never times a launch. |

Semantic binary and matmul operations, a kernel launch that names no module
or an entry its module lacks, encoded arithmetic, and optional wide arithmetic
return an unsupported capability. Raw
byte transfers preserve a declared encoded representation without interpreting
it. Tensor's generic transfer policy determines whether an operation may run on
another device.

Allocations must fit both the device's maximum buffer and storage-binding limits.
Requested alignment must fit its storage-offset alignment guarantee. All shader
bindings name entire root buffers at binding offset zero. A physical resource
view offset and an operation's relative byte origin are added in scalar metadata;
they do not need to satisfy WGPU's binding-offset alignment.

## Shader entries and packets

`cargo xtask spirv` discovers generated wrappers across every kernel family,
uses their source-owned eligibility and workgroup declarations, and
publishes two archives per module in the workspace image store,
`target/kernels/images`, the same directory as the HIP images:
`<module>.portable-u32-f32.spv.tar.zst` with one SPIR-V module per record of
an entry, a `.wgsl.tar.zst` beside it with the translations, and a receipt
that records the entry table and both archives' hashes. It needs the prerequisites in the
[artifact builder guide](../clumsy-kernels/artifact/README.md#build-spir-v-and-wgsl).

`clumsy-kernels` embeds the selected archives (or the ones in
`CLUMSY_KERNEL_BUNDLE`) as each module's WGPU variant, the way it embeds HIP
images, with each entry's workgroup width and binding access from the receipt.
This crate registers no module of its own. The archives stay compressed in the
binary; the provider extracts one when its module first loads using the same
libzstd decoder as native kernel archives. The bundled zstd C library requires
a C compiler for the consumer's target, including cross builds. With no store, the crate
still builds and transfers still work; loading a module then fails with the
command to run.

```sh
cargo xtask spirv --locked
cargo build --locked -p clumsy-wgpu-backend
```

The provider defaults to SPIR-V on native targets, plus WGSL on Apple for
Metal. On `wasm32` it defaults to WGSL alone. To choose exactly what to embed, disable defaults and enable `spirv`,
`wgsl` or both. A bundle needs the shared receipt and only the selected
archives. Other dependencies can add formats through Cargo feature unification.

```sh
cargo build --locked -p clumsy-wgpu-backend --no-default-features --features wgsl
cargo build --locked -p clumsy-wgpu-backend --no-default-features --features spirv,wgsl
```

Vulkan 1.2 or newer uses SPIR-V as built when the module carries it. Otherwise
the provider loads WGSL, even on a passthrough adapter. Only translated entries
are available in that case. There is no per-entry fallback between archives.
If neither archive is usable, transfers still work but loading the module fails.

An Apple target also builds WGPU's Vulkan backend, so by default a Mac with
MoltenVK receives SPIR-V and MoltenVK translates it for Metal. Without
MoltenVK the provider opens Metal with the embedded WGSL. This crate does not
bundle MoltenVK; see
[Apple platforms](../docs/src/backends/wgpu.md#apple-platforms) for how it is
found and what that route leaves unestablished.

Each entry is a real kernel export: its packet is the kernel's own argument
struct, encoded with [`ShaderArg`](../clumsy-compute/src/shader_arg.rs). Its
views take storage bindings 0 upwards in field order and the packet bytes take
the next binding. The provider implements no semantic operation, so Tensor
launches an operation's family entry as a kernel operation, with the packet
Tensor binds. Entries are one-dimensional; their grid-stride loops
cover the elements left when the group count is capped at 65535 or a lower
device limit.

Before selecting a record or probing subgroup ordering, the provider checks
each entry's workgroup width and binding count against the opened device's
limits. An incompatible entry reports an unsupported capability while its
compatible siblings remain loadable.

An `Operation::Kernel` carries the module's descriptor, the packet, the
resource behind each view in field order and the entry's logical work. The
provider answers `supports` from that module's embedded entry table, without
extracting or compiling a shader. Ordinary launches report incompatible entries
at preparation. `KernelPacket::requirement` also checks device grants, the
packet and the fresh output size before a caller commits to a later pass.
Tensor builds the operation from the binding
callback of an ordinary `Kernel` call, the same callback a native device uses.
A direct SDK caller encodes a packet whose view handles hold byte offsets:

```rust,ignore
let module = data_module();
let copy = CopyArgs::<u8>::new(input_relative, output_relative, len);
let packet = KernelPacket::new(&copy, &[input_index, output_index])?;
let operation = packet.operation(Some(&module), "clumsy_copy_u8", len as u64);
```

View offsets in the packet are bytes within each supplied resource view. The
provider adds each view's physical offset. It cannot see what a kernel
accesses, so the resource must end below 2^31 bytes from the view's origin on,
and keeping accesses inside the resource is the caller's contract. The entry
returns without running when it cannot rebuild its packet, so the provider
refuses such a launch first: a view misaligned for its element, or a value
outside the shader profile's range. It launches enough workgroups for the
logical work, up to the device limit.

Read-only views require initialized read access and writable views require
write access. Read-only views may share a root, so `x.add(&x)` is supported. A
writable view cannot share a root allocation with any other view, even when the
ranges are disjoint, as the portable WGPU storage-usage rules require. Packed
stores preserve neighbouring bytes with atomic masked word updates. Private
physical padding is initialized by WGPU and never exposed as extra logical data.

WGPU's own copies need four-byte offsets and sizes. A partial upload at another
offset goes through the provider's built-in byte copy,
[`copy_bytes.wgsl`](src/copy_bytes.wgsl), which does not depend on the store.
It is WGSL on every adapter, so WGPU still translates that one shader.

An external module packages its own archives the same way: its build script
calls [`ModuleBuilder::shaders` with its choice of formats](../clumsy-kernels/artifact/README.md#build-spir-v-and-wgsl) on what
`spirv --name <module>` published, and `clumsy_kernels::include_module!` yields the WGPU variant. That
variant is built by `unsafe Variant::with_shaders`, whose entry table gives
each entry's one-dimensional workgroup width, one writable flag per view and,
for each embedded SPIR-V record, the version, capabilities, extensions, execution
modes, optional `bf16_mma` dimensions and `workgroup_bytes`. The latter must count all workgroup variables
in that record, rounding each up to 16 bytes before adding them.
The provider builds the bind group layout from that table: the views numbered
from zero, then a read-only packet. It skips records that exceed the device's
workgroup storage grant. `wgsl_workgroup_bytes` holds the storage of the last
record for each embedded translation. For SPIR-V the provider selects the first compatible record.
Its capabilities must fit the enabled features and the Vulkan driver must
honor its float-controls execution modes. The provider reads those properties
through `ash` because WGPU does not expose them.
A record that declares subgroup operations also needs the driver to
report them for compute shaders. Except for whole-subgroup matrix tiles,
hardware subgroups must hold whole 32-lane
logical subgroups, and the device must pass the [order check](src/subgroup_order.rs)
at the entry's workgroup size.
Passthrough SPIR-V reaches the driver
unvalidated, so the modules' validity and their agreement with the table are
the author's contract, along with semantic correctness. For the WGSL form,
WGPU checks binding types and access against the layout, nothing more.

## Completion and ownership

Consumer resources remain local `Rc` owners. Prepare performs resource recovery,
codec checks, module loading, and binding once. Repeated dispatch enqueues the
retained pipeline/bind group/grid without provider or catalogue lookup, resource
downcasting or metadata encoding/upload. [Ordinary dispatches and small fresh
uploads can share a submission](../docs/src/backends/wgpu.md#addressing-access-and-completion).
Enable [`fastrace`](../docs/src/development/profiling.md#wgpu-passes) to separate
host encoding and submission time from GPU pass durations.
Runtime registration is coalesced once per device per invocation, including the
first reuse of a device returned from a previous invocation.

Uploads own their bytes. Whole uploads may initialize private trailing padding;
partial unaligned uploads go through the built-in byte copy rather
than a host read/modify/write. This preserves neighboring logical bytes even when
distinct byte writes share a physical word. Readbacks copy an enclosing aligned
range into private staging and return only the requested bytes.

In a browser, WebGPU callbacks wake the waiting worker for queue completion
and readback. Normal `nested(...).await` exit waits for the queue; cancellation
leaves submitted resources with WebGPU instead of blocking the event loop.

Native transfer waits drive nonblocking `Device::poll(Poll)` on their execution thread.
A queue callback records the boundary captured when a completion future is
created; later submissions do not extend that wait. `CompletionWake` schedules
another cooperative poll while pending. This active waiting can consume a CPU
core when no other work is runnable; WGPU has no private completion thread.
Dropping a transfer releases or cancels its staging map, while WGPU retains
submitted command resources.

On native hosts the runtime's [teardown registry](../clumsy-runtime/src/teardown.rs) retains the
pending commands, native device and admission reservation independently of awaiting tasks. It
retires abandoned owners during execution and drains registered work at the end
of each invocation. Normal `nested(...).await` completion polls cooperatively;
`block_on` exit and dropped nested sessions provide a synchronous safety drain.
A device returned by the root stays usable and registers again on later use.
Outside a Clumsy runtime, including under `block_on_bare`, final-owner Drop drains
synchronously. A completed drain skips the repeated wait. Native destruction
and reservation release run on the execution thread, after local handles and
caches are released. Unproven cleanup retains native ownership on error.
Finishing native destruction before returning also avoids detached teardown
racing process exit, as described in
[WGPU issue 8365](https://github.com/gfx-rs/wgpu/issues/8365).
Native device opening is synchronous. WGPU uses `clumsy_runtime::block_on_bare` to resolve
adapter enumeration and device creation without installing another runtime. Allocation,
module loading and dispatch preparation return local futures through the SDK.
Error scopes are all closed before awaiting their results, so other local tasks
cannot inherit those thread-local scopes. Repeated work uses the caller's executor.

Native WGPU 30.0.1 still performs adapter/device creation and shader/pipeline
compilation synchronously. Its native setup/error futures currently resolve
immediately; awaiting error results does not preempt native compilation.
Shared-device admission in `wait` mode also uses a synchronous file lock during
opening. These cold-path limits are separate from cooperative GPU completion.
GPU/runtime errors propagate instead of selecting another provider.

## Development GPU coordination and validation

This crate uses the same `DeviceReservation::from_env` facility as native drivers,
acquired before adapter enumeration. This is optional coordination for development
jobs sharing a machine, defaults to off, and stays off for normal workloads.
See [development device locks](../docs/src/getting-started/environment.md#queue-gpu-jobs-across-checkouts)
for configuration, physical-card mapping and multi-card limits.

CPU unit gates check the bind group layout built from a declaration, the
SPIR-V module check, the built-in byte copy's workgroup width and view origin
admission. The ignored `tests/transfers.rs` gate exercises partial
uploads at byte origins 1, 2, and 3, queued adjacent byte updates with dropped
completion futures, final-owner shutdown after a submitted write, exact unaligned
readback, and complete backing canaries
through the erased SDK. Tensor's ignored `wgpu_backend` integration
tests cover registered selection, binary, unary, selection, fused multiply-add,
cast, fill, copy and random-number launches, device packing of wide views, sums,
extrema, softmax, LayerNorm, RMSNorm and matrix products with their gradients,
scaled FP8, GGML decoding, cached rotary and attention, refused operations and
packets, byte transfers, retained replay and transfer cancellation. The ignored `native_` unit tests in `src/device.rs`
cover local callback execution, live outputs, runtime reuse, waiter-free replay,
nested cancellation, external-executor teardown, record selection and the subgroup order check. They open the adapter
`CLUMSY_DEVICE='wgpu(adapter=N)'` names, the first one when it is unset, and
choose their own feature sets; a selector for another device fails them. Run native gates serially under the shared admission
key on a hardware adapter; the separate consumer is the public linkage
demonstration.
