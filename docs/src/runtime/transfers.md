# Moving tensors between devices

Use `Tensor::to_device(&destination).await` for explicit movement. Same-owner values can
reuse their existing backing. Cross-owner movement is explicit by default, even
when both owners refer to the same physical GPU ordinal.

For **logical dense values**, `clumsy_tensor::bytes::to_le_bytes(&input).await?`
packs the view in row-major order; `bytes::from_le_bytes(&data, dtype, &dims, &device).await?`
creates independent storage. Neither serializes gradient history.
`bytes::read_le_bytes(&input, room).await?` packs into the allocation of `room`,
a `Vec<u8>` whose contents it discards, and returns it. A card
[fills memory that was used before](completion.md#borrowed-transfers) several
times as fast as new memory, so a caller that reads values of one size again
and again hands the buffer of the read before to the next. For physical
encoded blocks use [`quantized::encoded_bytes`](../tensors/quantization.md).
To count the allocations retained by a set of views, use
`clumsy_tensor::memory::retained_bytes([&input, &view])?`.

## Dynamic provider transfers

With the `dynamic` feature, `Tensor::from_slice_on`, `bytes::from_le_bytes`, and
`to_device` use the selected provider's format-aware buffer interface. Upload
passes owned staging bytes; readback returns owned bytes after completion. Tensor
keeps its storage read guard across a transfer, and the provider retains concrete
resources or orders their release through completion and cancellation. Dropping
a future cannot leave a borrowed host pointer in device work. The provider defines
whether completion or cancellation blocks.

Movement preserves the complete storage range, physical encoding, logical layout,
view dtype, and logical origin. Dynamic-to-native and cross-provider movement use
completed CPU staging. Same-owner movement shares the original Tensor as usual.
Read-only dynamic storage regions retain their root allocation and physical byte
origin; they must keep its physical format. Form a differently typed storage region
on CPU before uploading it. Ordinary dense dtype views remain separate metadata.

The byte-only `TensorPool::acquire` cache and registered `HostBuffers` upload streams
are native facilities. `TensorPool::load_bytes` and `load_bytes_capacity` can validate
and upload a Dynamic representation directly; those buffers are not recycled by
the byte-only pool. See [registered providers](../backends/dynamic.md) for the public
resource and completion contracts.

## Updating existing allocations

`TensorMut::set_slice(&values).await` copies into the existing allocation and
completes when those values are available. It preserves the destination's
identity, shape and tracked-leaf role. Several independent writes can be joined:

```rust
futures_util::future::try_join_all([
    first.set_slice(&first_values),
    second.set_slice(&second_values),
    third.set_slice(&third_values),
]).await?;
```

That array form uses the same scalar type for all slices. Use `try_join` or
`try_join3` for futures with different scalar types. Cooperative CUDA/HIP owners
submit each copy as its future is polled and yield while completion is pending.
Blocking owners retain their configured completion policy. CPU writes complete
inline; Dynamic providers use their own awaitable write operation.

Use `upload_many` to stage several separately allocated destinations together:

```rust
use clumsy_tensor::{Upload, upload_many};

upload_many(&mut [
    Upload::new(&mut indices, &index_values)?,
    Upload::new(&mut weights, &weight_values)?,
]).await?;
```

Descriptors borrow the sources and mutable handles until completion or drop.
Construction checks scalar types and element counts. Submission checks the common
execution owner, disjoint backing and every write grant before changing values.
The native batch packs a 16-byte header, 16-byte descriptors and individually
16-byte-aligned payloads into one host staging allocation, uploads it once, then
launches the shared DATA scatter entry with one pointer. Byte tails and unaligned
destinations remain supported. Offsets and lengths are checked U32 byte quantities;
packets outside that domain use ordinary joined writes. A single nonempty region
and Dynamic providers also use ordinary writes. Empty batches do no transfer.

The [owner's cache](completion.md#borrowed-transfers) must fit the **whole packet**.
For example, eight 512 KiB inputs take 4 MiB plus 1,040 bytes: one header and
64 descriptors, one per 64 KiB of work. This fits the default 32 MiB cache.
With an 8 MiB cache the packet exceeds the 4 MiB per-request limit and needs
temporary staging. Either way it stays one upload and one scatter, not a series
of 64 KiB uploads.

Successful completion proves every copy finished. Cancellation or a backend
error can leave changed values; the operation does not roll back a batch. Native
cancellation drains submitted work before releasing staging or destination
permissions, and forgetting a future retains those resources. These mutation APIs
are outside graph capture. Native allocation, registration and last-owner
destruction can still block; in particular, HIP's ordinary synchronous allocation
policy can add a stream wait when the temporary scatter packet is freed.

## Direct producer uploads

Use `HostBuffers::regions(device, bytes, limit)` for variable-size producers
sharing [one mapping](file-io.md#stable-buffers-and-disjoint-regions), or `new`
and `with_copy_stream` for a fixed number of slots. These explicit budgets do
not grow on exhaustion. Select a CUDA/HIP owner at setup to register the host
memory once, then write final output directly into a typed lease:

```rust
use clumsy_tensor::{Device, HostBuffers};

let buffers=HostBuffers::with_copy_stream(Device::cuda(0)?,1024*1024,2)?;
let mut tokens=buffers.acquire::<u32>(1024*1024/4)?;
{
    let mut output=tokens.writer();
    // Have the tokenizer emit its final IDs here, rather than into an output Vec.
    for token_id in [101,2023,2003,102] {output.try_push(token_id)?;}
}
let count=tokens.len();
let tensor = tokens.upload(&[count]).await?;
```

`try_extend(iterator)` also writes directly; it does not collect into a `Vec`.
The writer exposes only its initialized prefix as a mutable slice. Capacity is
fixed, overflow returns an error, and recycled capacity is neither cleared nor
interpreted as values of the new element type. Upload consumes the lease and
copies only the produced prefix to exact-size GPU storage. There is no extra
CPU-to-CPU staging copy or per-use pin/unpin. A tokenizer that only returns a
`Vec` still needs an output-sink interface to use this path directly.

`HostBuffer<u8>` also implements the runtime's `IoBuf` and `IoBufMut`. For
example, receive one [tagged message](index.md#tagged-host-messages) into a
freshly acquired GPU staging slot, checking the payload before upload:

```rust
let slot = buffers.acquire::<u8>(4096)?;
let (received, slot) = endpoint.recv_tagged(1, slot).await;
anyhow::ensure!(received? == 4096, "incomplete tensor");
let tensor = slot.upload(&[16, 256]).await?;
```

Host registration belongs to the GPU transfer pool, not the network provider.

The slot is released after DMA completion, independently of the resulting Tensor.
Pool exhaustion returns `HostBufferCapacity`; it neither grows nor waits. Keep
the pool alive to reuse its registration. `FileLoadBuffers` and `FileLoadCapacity`
remain compatibility names for the same pool and exhaustion error, so file reads
and producers can share one bounded budget. CPU pools support typed writing and
file reads, but `HostBuffer::upload` rejects them rather than silently adding a host
copy.

Normal upload completion is awaitable, including on a dedicated copy stream.
Both `CompletionMode::Cooperative` and `CompletionMode::Blocking` use this API;
the former cooperatively polls completion, while the latter returns a completed
transfer ticket after a native wait. Copy streams inherit their owner's policy.
The mode does not disable transfers or prefetch and does not guarantee overlap.
Pool setup, native allocation, driver calls and last-owner destruction are not a
hard nonblocking guarantee. Dropping an in-flight future drains DMA before
releasing its memory; a failed completion proof retains the affected resources.
Forgetting it keeps the slot leased. Existing borrowed-slice constructors remain
available and retain their best-effort/synchronous native upload behavior.

For repeated uploads of one dense CPU value, use
`PinnedTensor::from_tensor(&input, &device).await?`. It snapshots the logical view
in immutable memory registered for that CUDA/HIP owner. Later writes to `input`
cannot change the snapshot.

## Reusable readback and shared CUDA/HIP transit

`HostBuffers::share_with` registers the same allocations with the other native
backend. Prepare it while all slots are idle. Streams and execution owners on
one backend share its registration until the last user releases it. All handles
share one byte budget and exclusive leases; their byte counts are not additive.
Dual registration depends on platform support and can fail. There is no fallback
to a second host allocation plus a CPU memcpy.

```rust
// input belongs to CUDA. Reuse these buffers across transfers.
let source=HostBuffers::new(input.device().to_owned(),1024*1024,2)?;
let target=source.share_with(Device::hip(0)?)?;
let output = source.transfer(&input, &target).await?;
```

The full backing is copied through fixed-size chunks, preserving layout, absolute
offset, encoding, decode interpretation and autograd. Source DMA completes before
the target reads the same host bytes; there is no middle CPU payload copy.
Ordinary CUDA/HIP `to_device` uses the same implementation but prepares request-sized
registration per call. Each request currently processes one chunk at a time, so
completion wake latency can limit throughput with small slots. Extra slots permit
separate concurrent requests, not automatic pipelining of both DMA legs.

For a contiguous dense tensor whose logical bytes fit one slot,
`source.download::<u32>(&tensor).await` reads its logical offset/extent
directly into a typed lease. `host.as_slice()` borrows completed values without
creating a `Vec`. `host.rebind(&target)` selects the other registration without
copying, after which `HostBuffer::upload` can upload the initialized prefix.
This manual observation/re-upload is detached; use the full buffered transfer
when preserving tensor metadata and autograd is intended.

Readback requires buffers on the source's compute stream, created with
`HostBuffers::new`, not `with_copy_stream`. Shared source aliases do not permit an
exclusive stream handoff. CPU readback and typed conversion of encoded or
noncontiguous views are rejected rather than silently copied or converted.
Destination allocation, setup, cancellation and last-owner destruction retain
the blocking limitations described above.

## Automatic input transfers

```rust
use clumsy_tensor::transfer;

// Configure the thread once, for example at application startup...
transfer::set_auto_transfer(true);
// ...or for one scope; the guard restores the previous setting when dropped.
{
    let _permit = transfer::auto_transfer_scope(true);
    // supported mixed-owner operations here
}
```

This per-thread switch defaults to false and grants permission only. It selects
no device, creates no runtime, and does not affect explicit movement. Like
`Tensor` itself it is thread-local: a new thread starts disabled and never sees
another thread's setting, so configure worker threads that need it.
`transfer::auto_transfer_from_env()` arms the calling thread when
[`CLUMSY_AUTO_TRANSFER`](../getting-started/environment.md#application-and-model-settings)
is exactly `1`; `Device::from_env()` calls it.

| Operation | Destination when implicit movement is permitted |
| --- | --- |
| Binary arithmetic, `map_binary`, matmul | Left operand's execution owner. |
| Convolution, normalization, class-index loss | Input/logits execution owner. |
| `where_cond` | True-value branch owner; the mask does not select execution. |
| `index_select` / `gather` | Source value owner. |
| `scatter` / `scatter_add` / `index_add` | Base value owner, even though source values are separate arguments. |
| In-place `set` / `add_assign` | Existing destination owner and allocation; writes remain nondifferentiable. |
| Placed module/group | Its explicitly resolved owner, independently of the switch. |
| Unary operation or metadata view | No new destination is selected. |

Preparation validates avoidable shape, dtype, and supported-entry errors before
copying. Noncommutative operands are not reordered. Original inputs are unchanged;
no transfer-result cache can hide later source mutation.

Dynamic binary and semantic matmul routes query provider admission after shared
validation and before implicit transfer. A declined binary operation whose
refusal stands reports unsupported work without copying its inputs. Other
families require their own provider route; the table does not grant every
Dynamic backend all of these operations.

The same permission arms a dynamic device's last resort. An operation the device
declines is then computed by the CPU: the inputs move there, each with its whole
storage and not only the view, the CPU's kernels run it and the result moves
back to the device. That round trip costs far more than a launch, so the first
time each kind of refusal takes it logs a warning through the `log` crate.
Without the permission the refusal stands and names the switch.

These return one fresh tensor and take the last resort:

- unary and binary operations, comparisons, `to_dtype`, `contiguous`/`copy`,
  `shape::cat`/`shape::stack`, `shape::gather_rows` and `creation::full`;
- `sum`/`mean`, `min`/`max`, `argmin`/`argmax`, `softmax`, `cumsum`, `argsort`
  and `sort_values`;
- `where_cond`, `clamp`, `index_select`, `gather`, `scatter`, `scatter_add` and
  `index_add`;
- `layer_norm`, `rms_norm`, `loss::cross_entropy` and `linalg::solve_lower_unit`;
- dense `sdpa` attention in its causal, windowed and noncausal forms;
- matrix products and `quantized::dequantize`;
- convolutions, pooling, upsampling and `im2col`/`col2im`.

These keep the refusal under either setting:

- a tracked input, whose backward would run where its forward did;
- dense matrix product derivatives, even when a supplied seed or direction
  has a layout the forward product did not need;
- a capture session, in which no value changes owner;
- in-place `TensorMut` operations such as `set` and `add_assign`, custom `Kernel`
  launches and the paged KV caches with their attention, which write storage
  the device holds. The `set_slice` and `upload_many` copies under
  [Updating existing allocations](#updating-existing-allocations) are the
  provider's own write, not one of these;
- `sdpa_fp8`, which `sdpa` over an encoded input also is, and `Fma`: no last
  resort is wired for them;
- a format whose decoders the build leaves out, which the CPU lacks too;
- random numbers, dropout, the spectral transforms and explicit index selection
  (`operation::reduction::extreme_index` and `extreme_index_on_owner`);
- an operation that reports something other than a capability refusal, such as
  dense BF16 `matmul` with bias, `linalg::scaled_mm` or `quantize`.

The [helper](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/execution/dynamic.rs)
`last_resort` states the rule.

## Explicit preparation

`transfer::prepare_inputs(inputs, &device).await` borrows already-compatible inputs and
prepares incompatible ones through the existing `to_device` route. Model placement
uses this explicit path rather than relying on the global switch.

Ordinary transfers preserve view backing/layout semantics. A small view can copy
its full retained parent; call `copy().await` to pack the view first when that is the
intended operation. Streamed expert ranges are separately checked source ranges,
not permission to change all view semantics.

Cross-vendor CUDA/HIP movement uses a host bridge. Peer transfers are not implied
by the existence of native event APIs. Native driver `Buffer::handoff` moves an
exclusive complete allocation between streams of the same concrete owner using
recorded event dependencies. Shared clones, owned subviews and weak allocation
references reject a handoff; raw `wait_event` alone grants no buffer access.
This does not turn ordinary Tensor aliases into independently transferable stream
views. The file loader uses handoff only while final weights remain unpublished.
Tracked CPU/CUDA/HIP transfers record an ordinary producer edge. Captured cross-owner
movement remains unsupported; no silent detach or numerical CPU fallback substitutes
for an unsupported path.

For a complete executable consumer, see [auto_transfer.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/auto_transfer.rs).
For explicit source/destination ownership through asynchronous DMA, use
[file buffers](file-io.md) and [completion](completion.md).

## Gradients across owners

`to_device` preserves a tracked value's declared cotangent precision. Backward returns
its logical gradient to the original concrete owner. Same-owner calls preserve the
handle and tracked identity without another producer, allocation or copy. Independent
contexts on one physical GPU still count as different owners and use the staged route.

Dynamic transfers preserve graph metadata through the same Tensor boundary, but
backward still needs every derivative operation on its selected execution owner.
A transfer- or matmul-only provider is not thereby a complete training backend.

Automatic preparation records the same transfer edges as explicit movement. A pure
operation records its prepared operands, so its local derivative executes on one
owner; the transfer edge returns each contribution afterward. Broadcast gradients
are reduced locally **before** reverse movement. Disabling the thread's permission
after forward does not prevent backward through already recorded transfers.

Forward preserves the whole backing/layout/origin. Its derivative is a logical value,
not a gradient over unrelated parent bytes. Reverse movement packs a strided or
partial-backing cotangent when necessary, using the existing copy operation; it does
not narrow the gradient dtype to the forward dtype. This also preserves supported
graph-producing derivatives and incoming-seed dependencies. Numerical policies,
model update ordering, saved-value mutation obligations, and failed-window behavior
are unchanged. This is not streamed mutable-training or peer-DMA qualification.

For custom operations, call `transfer::prepare_inputs` **before** `operation::invoke`
when the implementation requires a common owner. That keeps preparation edges visible
outside the opaque forward's suppressed tape. The custom VJP returns gradients for
its prepared inputs, and the recorded transfers route them to the original leaves.
A custom operation that deliberately owns mixed-device execution must implement its
own declared VJP contracts; the raw kernel binder does not implicitly move operands.

## Complete mixed-owner training example

[mixed_device_training.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/mixed_device_training.rs) fits an affine function using ordinary Tensor operations.
Activations execute on the first selected owner, weights remain on the second, and
bias remains on CPU. Updates consume gradients on each original parameter owner and
reuse `GradStore` destinations. It is not the separate custom-MLP/checkpoint example.

```sh
cargo run --locked -p clumsy-tensor \
  --example mixed_device_training -- cpu cpu
cargo run --locked -p clumsy-tensor --features cuda,hip \
  --example mixed_device_training -- cuda hip
```

Replace `cuda hip` with any compiled CPU/CUDA/HIP pair. Compatible numerical images
are required on every execution/gradient owner. Inputs and output bits are transported
unchanged; ordinary floating-point kernels retain their existing backend contracts.

```rust
{{#include ../../../clumsy-tensor/examples/mixed_device_training.rs}}
```
