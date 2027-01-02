# Backend SDK and provider registration

The `clumsy-kernels/backend` feature exposes a host SDK for independently linked
execution providers. A provider implements associated concrete `Device`,
`Buffer`, `Module` and `Dispatch` types. `Adapter<B>` supplies the local erased
interface used by a consumer. The feature requires neither a native driver nor
the `autotune` feature, and the SDK has no Tensor dependency.

Tensor's `dynamic` feature connects that SDK to `Device::Dynamic`, dynamic
allocations, semantic operations and prepared kernel execution. It enables
`clumsy-kernels/backend` without selecting a provider or depending on a WGPU
type. CPU, CUDA and HIP keep their concrete device and dispatch paths.
The [separate example provider](https://github.com/Wireless4024/clumsy-tensor/tree/main/tools/backend-sdk-example)
registers a transfer/matmul-only owner and another owner with F32 Add and one
kernel entry. Its concrete resources stay private, and it has no Tensor or
native-driver dependency. These CPU-backed implementations exercise the public
integration contract; they do not establish accelerator execution or performance.

The separate [`clumsy-wgpu-backend`](wgpu.md) crate implements this SDK for native
Vulkan and Metal and for [browser WebGPU](wgpu.md#browser-webgpu). Tensor's `wgpu`
feature links it. On native hosts an application can instead use only `dynamic`
and anchor the provider directly.
Its shader entries come from the existing Compute/kernel LLVM artifact path.
The provider owns its concrete buffers, pipelines and local completion/teardown
owner; it rebases each kernel packet onto its buffers and refuses one the entry
cannot decode. Tensor has no WGPU-specific allocation or
dispatch variant.

## Use a provider from Tensor

On `wasm32` the SDK supports `Adapter::new` around an initialized device, not
linker registration or synchronous discovery. Tensor uses `Device::webgpu().await?`
to request the browser adapter and device.

On native hosts enable `clumsy-tensor/dynamic`, add the provider crate as a dependency, and retain
its registration in the final executable:

```rust,ignore
extern crate clumsy_backend_example as _;

use clumsy_tensor::{Device, Tensor};

let owner: Device = "example-dynamic".parse()?;
let x = Tensor::from_slice_on(&[1f32, 2.], &[2], &owner).await?;
let y = x.add(&x).await?;
let host = y.to_device(&Device::Cpu).await?;
assert_eq!(host.as_slice::<f32>()?, [2., 4.]);
```

`Device::from_str` and the explicit startup helper `Device::from_env` accept a
linked provider's name or `name(arguments)`. For example, a provider linked
as `acme` could accept `CLUMSY_DEVICE='acme(adapter=0)'`. Tensor removes the outer selector
syntax and passes the enclosed arguments unchanged, including spaces, nested
parentheses and newlines. `Device::dynamic(name, arguments)` passes those two
parts directly. The provider owns argument validation and hardware initialization.

Built-in names resolve first, including their malformed-selector and
disabled-feature errors. Selecting CPU/CUDA/HIP does not construct the dynamic
provider registry. `Device::list` and `DeviceSelector` describe native hardware;
they do not enumerate provider-specific devices or invent native ordinals for
them. Querying a dynamic owner's native selector returns an error. Use
`Device::memory_domain()` for [capacity accounting](../models/resource-preflight.md#allocator-aware-gpu-capacity).

Reuse or clone an initialized owner for a group of tensors. Transfers to that
same owner can reuse storage. CPU upload/readback preserves physical storage
format, logical layout and element origin, including encoded backing and checked
dense reinterpret views. Cross-owner preparation follows Tensor's existing
[transfer policy](../runtime/transfers.md); adding a provider does not enable
implicit transfers or computation fallback.

## Register a descriptor, initialize later

A backend crate registers a factory returning a descriptor:

```rust,ignore
use clumsy_kernels::backend::DynamicDevice;

#[clumsy_kernels::register_backend]
fn provider() -> DynamicDevice {
    DynamicDevice::of::<MyBackend>()
}
```

`MyBackend` implements the unsafe `backend::Backend` trait. Its `KEY` is both
its provider selection name and its catalogue backend key. The public distributed
slice is exactly `DYNAMIC_DEVICES: [fn() -> DynamicDevice]`.
`with_providers` calls these factories once per thread and freezes their
descriptors into a name-sorted boxed slice. A duplicate name is an error, cached
for that thread. Factories must return stable keys and must not recursively
query the registry while it is being built. They do not open hardware.

The final executable must anchor the dependency explicitly; a dependency entry
alone does not guarantee linker retention:

```rust,ignore
extern crate clumsy_backend_example as _;

let device = clumsy_kernels::backend::initialize("example-matmul", arguments)?
    .ok_or_else(|| anyhow::anyhow!("provider is not linked"))?;
```

`initialize` copies the descriptor out of TLS, then calls its initializer with
the exact argument string. Whitespace and provider-specific syntax are preserved.
An unknown name returns `Ok(None)`; duplicate registration and initialization
failures return errors. Tensor converts an unknown dynamic selection into an
error. Its built-in selectors bypass this registry.

Each initialization creates a separate execution owner. Equal provider names or
hardware ordinals do not make their resources interchangeable. The adapter
resolves its key to an optional catalogue `BackendId` once; a semantic-only
provider can have no catalogue row. Allocation, prepared execution and destruction
retain their owner directly and do not rediscover it through the registry.

## Capacity and allocation errors

Providers can return a stable, backend-local `Backend::memory_domain` shared
by owners spending the same capacity. It grants no access to another owner's
buffers. `Backend::memory_info` can report current free and total bytes, or
`None` if unmeasured. Propagate a failed query as an error. WGPU uses a PCI
address when reported and leaves availability unmeasured: a storage-buffer
limit isn't free memory.

Use `AllocationPressure` as error context only for a recoverable shortage.
WGPU attaches it to a scoped out-of-memory error on a healthy device, not to
validation, internal, device-loss or shader admission errors. Inspect the
typed error, not the diagnostic text.

## Physical storage and logical views

`BufferSpec` declares a lowered physical `Format`, byte extent and alignment.
`Format::Dense(DType)` describes ordinary scalar storage;
`Format::Encoded(QuantizedFormat)` carries an existing block-codec identity.
The backend may pad a physical allocation internally, but must expose the
requested logical byte extent and format with at least the requested alignment.

`ResourceView` identifies a checked range of an erased buffer: root allocation,
byte origin, extent, access role and initialization declaration. Byte origins
need not align to a scalar width; the backend admits or rejects its alignment
requirements. `TensorSpec` separately supplies the value dtype, logical layout
and logical element offset. Its physical format must match the recovered
allocation. A checked dense reinterpret can use a different value dtype: U32
storage viewed as F32 retains `Format::Dense(U32)`, while its logical span is
measured in F32 values. An encoded view keeps its codec header/base and
expresses an offset within the decoded values separately. A narrow physical
format does not force its reconstruction dtype to match that storage width.

Dense spans and physical ranges are checked before typed preparation. Encoded
header/geometry validity remains part of the caller and codec contract; byte
length alone cannot establish it. The SDK does not decode or repack storage
implicitly. Backends must reject formats or precision policies they cannot
implement.

## Semantic operations and kernel entries

| Handoff | Descriptor | Backend responsibility |
| --- | --- | --- |
| Binary | Operation identity, declared configuration, prepared traversal, three tensor descriptions | Implement or reject the complete operation and its configuration. |
| Matmul | Existing `PreparedMatmul`, `Gemm` precision policy, three tensor descriptions | Select its implementation before any native kernel or vendor choice. |
| Kernel entry | The module's descriptor, the entry's packet, its view list and its work count; the loaded module at preparation | Derive bindings from the resources, rebase the packet's views and launch enough work. |

`supports(&Operation)` admits work from descriptors before allocation, transfer
or resource recovery. A provider may accept only matmul and return false for
binary/kernel work. The adapter reports `UnsupportedOperation` for declined
preparation; loader, preparation and execution failures remain ordinary errors.
Tensor checks semantic support after shared shape/dtype validation and before
copying mixed-owner inputs or allocating the output. It returns capability errors
directly and executes an unsupported operation on the CPU only as the
[last resort](../runtime/transfers.md#automatic-input-transfers) the
auto-transfer permission arms, for the operations listed there. A real
loader or execution failure is not retried against another backend.

Binary handoff preserves the built-in identity, prepared broadcast traversal and
configured values. Tensor recognizes concrete built-in operation types; an
arbitrary `BinaryOp` instance is not reduced to its enum identity. Div passes
`[Value::U32(policy as u32), Value::U32(rounding as u32)]`, using Compute's `Policy`
and `Rounding` enums. Other built-in binary operations have no parameters.
Backends must reject any configuration they cannot implement. Matmul receives
the existing `PreparedMatmul` and the caller's `Gemm` precision permissions before
native kernel or vendor selection.
Encoded semantic admission preserves Tensor's storage, capture and gradient
checks; codec support comes from the provider independently of native export
features such as `ggml`.

`binary::Prepared::traversal()` borrows normalized axes as
`[dimension, lhs_stride, rhs_stride]`. `nn::PreparedMatmul::traversal()` exposes
matrix dimensions/strides and borrowed batch metadata. Both are pointer-free
views of the existing validated preparation state, with no new traversal
allocation or device-packet binding.

`Operation::Kernel` launches a registered entry with its own argument packet
in the [shader argument form](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/shader_arg.rs):
the packet's bytes in the host `repr(C)` layout, with each view field holding
the view's byte offset within the resource that backs it. `KernelPacket`
builds it from a packet value, `views` lists the view fields in binding order
with their resources, and `work_items` is the entry's logical work from its
admission predicate. `module` is the descriptor of the module that holds the
entry, when the caller names one: a backend whose entries live in its module
variants answers `supports` from that variant before the module loads, and
one that implements its entries itself ignores it. A backend derives its bindings or addresses with
`KernelOperation::rebased` and never reads a native pointer. A backend that
hands the bytes to a shader also calls `KernelOperation::decodes` on the
rebased packet, because an entry that cannot rebuild its packet returns
without running.

For a required later pass, `KernelPacket::requirement` includes the size of
its fresh output. Check static device limits in `supports` for these queries:
the caller may have to refuse the whole operation if that pass cannot run.
This does not reserve storage or replace preparation.

Tensor reaches these entries through the ordinary `operation::kernel::Kernel`
surface: `allocate`, `allocate_mut`, `write_into` and `prepare_into` invoke the same binding
callback as CPU/CUDA/HIP and encode the packet it returns. The entry needs a
packet with a shader argument form and an `admit` predicate; see
[kernels on dynamic devices](../tensors/custom-operations.md#kernels-on-dynamic-devices).
The provider's `supports` and the entry's admission predicate are checked
and the module loads before any fresh output is allocated; a provider may
still decline an entry when it prepares the launch. Built-in unary operations,
selection, fused multiply-add, casts, fills and copies launch their family's
entries the same way, with the packet the native devices bind. F32 softmax
uses the same forward row entries as CPU/CUDA/HIP. An F32 sum with
multiple outputs binds its dimensions and strides as an initialized input
on the source device, uploaded only after the provider offers the entry.
A full F32 sum carries axes inline; an F32 sum over no elements fills the
outputs it has with positive zero instead. For BF16 or F32 rows of at least
128 values, `rms_norm` tries the workgroup entry without a bias slot. For
shorter rows, F64, or an unavailable workgroup entry, it uses the regular
entry and binds the read-only weight to the unused bias slot. F32 `layer_norm` takes the
input, weight and bias on one owner. For nonempty rows the device must offer
all entries selected by the [row layout](wgpu.md#supported-execution): the
vector entry or both moments and affine. In the two-pass case Tensor checks
both offers before allocating the result and statistics buffers, then submits
moments before preparing affine, so even preparation trials can read the statistics.
Input and weight gradients use those same statistics, not a second estimate.

Each of these built-in launches is admitted before allocating its result,
except for copies into fresh storage, which allocate the destination first
and admit each copy after. Native multi-entry preparation is unsupported on
Dynamic. `Prepared::time(n)` delegates to the provider's optional `Backend::time`
on the retained command. Return `Ok(None)` without running it if timing is
unavailable, as the default does. Otherwise time all `n` repetitions on the
device and complete the measurement before returning, as in
[WGPU](wgpu.md#prepared-kernel-timing). Tensor's
[dynamic backend test](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/dynamic_backend.rs)
shows the full calling pattern for the example provider's `example_scale`
entry: the packet, its `admit` predicate and the binding callback.

`load_module` selects only this backend's complete variant. A module with none
fails with the error from `Backend::missing_variant`, which a provider
overrides to name where its variants come from. A direct
`Module::new(...).with_variant(...)` keeps its own variant even if a namesake is
registered. `Module::registered(...)` uses the catalogue winner. A failed load
does not try another variant. Semantic binary/matmul preparation does not require
a module, so a partial backend can use `Module = ()` and the default unsupported
loader.

## Ownership, completion and replay

Devices, buffers and prepared dispatches use local `Rc` ownership. No `Send`,
`Sync` or executor requirement is imposed. Device opening is synchronous.
Allocation, module loading and preparation are awaitable, as are transfers and
synchronization.
The erased SDK uses `LocalFuture<'a, T>` (`Pin<Box<dyn Future<Output = Result<T>> + 'a>>`).
Allocation, module loading and transfers retain their inputs in owned `'static`
futures. Module loaders recover owned artifact data before returning, so catalogue
borrows never cross an await. Preparation may borrow operation metadata until its
future completes; the prepared command retains what repeated execution needs.
`upload` accepts owned bytes and does not allocate until polled. Its allocation
stays unpublished until `Backend::write_fresh` succeeds. This defaults to a
whole-buffer `write`. The buffer has never been used, so the backend can stage
its initial contents with the first consumer. It must preserve staging and
device resources until their last use, including cancellation or enqueue errors.
The caller's executor drives these futures; the SDK never starts a nested runtime.

Raw `prepare`, `run`, `write` and `readback` are unsafe: initialization and access
roles describe the caller's grants, and do not acquire storage locks. The caller
must retain or reacquire the corresponding read/write guards for each use, with
the required ordering through completion. The backend must retain queued work
or order resource destruction safely after dispatch/future drop. Retained object
lifetime alone does not grant write access or establish completion.

Tensor holds Storage read/write guards across each transfer future and across
semantic preparation and submission. Dropping a preparation or transfer future releases its
guard while the provider remains responsible for any work it already queued.
A prepared kernel invocation keeps its input reads and exclusive output writes
until it is dropped, so another Tensor alias cannot mutate or read a writable
destination during replay.

At preparation the generic adapter checks owner and concrete wrapper types and
recovers concrete resources once. The prepared dispatch retains the backend's
typed invocation, buffers, module and device. Repeated `run()` calls invoke the
typed backend without provider lookup, resource downcasts or module discovery.
Backend command encoding may still occur. With `fastrace`, the
[discovery counters](../development/profiling.md#separate-discovery-from-submission)
include resource recovery attempts; a replay-only interval should leave them
unchanged.

## Optional tuning

`PrepareOptions` carries the invocation's `TuningPolicy` independently of timing
capability. Its default is enabled Heuristic effort, matching the existing
Tensor policy. A backend with no alternatives can ignore enabled tuning. Bypass
must take its ordinary path before cache enrollment, key/candidate construction
or measurement setup. Tensor forwards its current `do_tuning` or `without_tuning`
scope into semantic and kernel preparation. Preparation may execute complete
tuning trials, under the same input/output access grants as later runs.

After concrete resource recovery, a timing-capable backend can use the same
typed `AutotunableImpl`, `TuningCache` and `Measurement` core as native backends.
The SDK does not erase the family key or candidate type. See
[shared autotuning](../kernels/autotune.md) for unavailable timers, exact-key
persistence and namespace compatibility. The example provider's optional
`autotune` feature demonstrates this handoff with deterministic mock measurement;
it makes no native performance claim.

From the repository root, run the separately linked consumer with:

```sh
cargo test --locked --release -p clumsy-backend-example --test consumer
cargo test --locked --release -p clumsy-backend-example --features autotune --test consumer
cargo test --locked --release -p clumsy-tensor --no-default-features \
  --features dynamic,fastrace --test dynamic_backend
```

## Current capability boundary

Provider registration does not imply support for every Tensor operation. The
semantic bridge exposes binary and matmul descriptions. Built-in unary
operations, fills and copies, selections, fused multiply-adds, casts, random
fills, dropout and replay gradients, row sorting, indexing, and a binary operation the
provider does not declare run through their family's kernel entries where
the provider's module publishes them. The same applies to the
[supported reductions and normalization](../features/clumsy-tensor.md#reductions-and-normalization),
[class-index cross-entropy](../features/clumsy-tensor.md#sorting-indexing-and-loss),
[dense matrix products](../features/clumsy-tensor.md#matmul-routes),
including products of decoded weights, FP8 encoding and
[quantized decoding](../features/clumsy-tensor.md#quantized-storage), cached
rotary and forward [dense and paged attention](../features/clumsy-tensor.md#paged-attention).
A compiled shader alone does not admit a Tensor operation.
What a provider declines is the CPU's
to compute when
[implicit transfers are permitted](../runtime/transfers.md#automatic-input-transfers),
for the operations that page lists. Explicit
kernel entries provide an additional path through each entry's own packet.
`example-matmul` deliberately has no shader module or timer; `example-dynamic`
adds dense F32 Add and its example kernel entry. Encoded transfers work without
claiming encoded numerical execution by these providers.

Ordinary supported Add/matmul preserve Tensor's forward-capture and gradient
metadata rules. Actual backward execution still needs the provider to implement
the operations used by that derivative, or the same permission for the ones that
take the last resort; a gradient accumulated in place always needs the provider.
Native graph capture and a complete accelerator training surface are not
supplied by this generic integration.
