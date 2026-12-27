# Async execution and transfers

`to_device().await` is the clearest example of why Tensor operations have an
async interface. Moving a value across devices can take much longer than
submitting a kernel. While a native transfer completion is pending, the caller
should be able to keep servicing I/O and other work on the same runtime thread.

For example, inside an async function with an existing contiguous, dense CUDA/HIP
F32 tensor:

```rust
use clumsy_tensor::Device;

let cpu_value = gpu_value.to_device(&Device::Cpu).await?;
let values = cpu_value.as_slice::<f32>()?;
```

The readback waits for DMA completion before exposing CPU values. With the default
`CompletionMode::Cooperative`, its completion future queries the event and yields
while pending. Other scheduled local tasks can progress during that wait. The source
allocation and host staging slot remain alive until the GPU has finished using
them.

## Automatic transfers use the same path

Supported operations can also prepare inputs from another execution owner:

```rust
use clumsy_tensor::transfer;

// Configure once at application startup.
transfer::set_auto_transfer(true);
let difference = left.sub(&right).await?;
```

Here the left operand selects execution. If needed, the right operand is copied
to that owner before subtraction, using the same `to_device` path. Operand order
and original inputs are preserved. Operation-specific validation happens before
avoidable transfer work, and temporary prepared values stay alive through
submission.

Automatic transfer is a per-thread permission, disabled by default, like the
thread-local `Tensor` it moves; `transfer::auto_transfer_scope` bounds it to a
scope. It does not select a preferred device. Explicit `to_device` and placement-driven input
preparation work independently of that switch. Other families have their own
destination rules: for example, `where_cond` uses the true-value branch, while
an in-place write uses the existing destination. The
[transfer guide](../runtime/transfers.md) lists these rules and the
[auto-transfer example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/auto_transfer.rs)
is a complete consumer.

An execution owner is more specific than a physical GPU ordinal. Cloning a
device handle retains the owner; independently constructing another context on
the same GPU creates a different owner. A same-owner `to_device` only clones the
Tensor handle and does not wait for prior work.

## Await has an operation-specific meaning

| Operation | What successful completion means |
| --- | --- |
| Ordinary same-owner CUDA/HIP arithmetic | Work has been validated and submitted; there is no unconditional completion wait after every kernel. |
| GPU-to-CPU `to_device` | Readback is complete and the resulting CPU values can be read. |
| CUDA/HIP `Tensor::from_slice_on` and `bytes::from_le_bytes` | Borrowed values have been copied through owned staging and the upload is complete, following the owner's completion policy. |
| Owned upload through `HostBuffer::upload` | DMA has finished using the host lease; the slot can be reused. |
| CPU arithmetic [forked across Rayon](#forked-cpu-arithmetic) | Every output value has been written; the executor could run other tasks meanwhile. |
| `device.cooperate().await` | A CPU scheduling checkpoint has completed; GPU owners complete immediately without waiting for submitted work. |
| `device.synchronize().await` | Work up to the recorded stream point has completed. |

Small constructor uploads, existing-allocation writes, readbacks and CUDA binary
layout tables share 32 registered 64 KiB host slots per GPU owner. The slots remain warm
until that owner is released; larger transfers or requests beyond the slot limit
use temporary staging, except that `bytes::to_le_bytes` and
`bytes::read_le_bytes` have the card write a contiguous value straight into the
buffer they return. Admission for resident models and image phases reserves
the 2 MiB retained capacity once per distinct execution owner.
See [borrowed transfers](../runtime/completion.md#borrowed-transfers) for the
driver APIs and cancellation lifetime rules.

CUDA binary operations with flat or inline layouts need no table upload.
For an external table, the cooperative Clumsy runtime can queue the copy and
kernel together on the owner's stream, then reclaim the pinned slot in a local
task. Without an available slot or a local scheduler, the caller awaits the
upload under the owner's completion policy. Graph recording also awaits the
upload; capture checks and reuses the recorded table.

There is a current implementation limit here: ordinary CPU-to-CUDA/HIP
`to_device`, including that route through auto-transfer, uses the borrowed-slice
upload implementation and waits synchronously. Same-backend transfers between
distinct owners stage through host memory and retain that upload limitation.
GPU readback and the shared CUDA/HIP transit path follow each owner's completion
policy, cooperating with the executor in the default mode.
For reusable, owned upload buffers, use `HostBuffers` and
`HostBuffer::upload`. The
[storage routes](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/storage.rs)
and [driver upload implementation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/resource.rs)
make this distinction explicit.

Async also does not make CPU arithmetic, native allocation or host registration/unregistration
preemptible. Dropping an in-flight completion can drain GPU work synchronously
to keep its buffers alive until they are safe to release. Selecting
`CompletionMode::Blocking` when creating a CUDA/HIP owner changes its wait behavior
while retaining the same transfer APIs. These limits belong beside the
example so that the async signature is not mistaken for a universal latency
guarantee.

## CPU cooperative checkpoints

An async signature does not by itself suspend synchronous CPU work. CPU unary
and binary arithmetic, ordinary/configurable/quantized GEMM, and custom
operation/kernel entrypoints call `device.cooperate().await` before acquiring
storage guards or binding raw pointers. Both `Device` and the borrowed
`DeviceRef` returned by `tensor.device()` expose this method. CPU owners delegate
to `clumsy_runtime::cooperate()`; GPU owners complete immediately without
submitting or waiting for work. FP8 GEMM checkpoints also separate
activation encoding from multiplication. A queued peer can therefore access the
same storage before the compute operation begins, without holding a read or
write guard across the scheduling point.

On native hosts the scheduler keeps the immediate path small: no allocation, queue lock
or wake while there are no ready peers and its allowance remains. It yields
when a peer is ready, after 32 checkpoints, or when its approximate 1 ms elapsed
budget expires. A yielded checkpoint finishes on its next poll and forces a driver turn
between task batches. That driver turn matters even when the ready queue is
empty: socket readiness and timers may not have been dispatched yet. On another
executor the checkpoint uses the ordinary self-waking, one-poll yield.

On `wasm32`, every checkpoint yields once. `nested` returns control to its
caller at that boundary; `block_on` keeps driving the queue synchronously.

The native elapsed budget uses a private Quanta clock. A backward reading exhausts the
window, and driver service rebases the next window from a fresh sample. The count
cap forces a turn even if the clock stops advancing. Public timer deadlines keep
using `std::time::Instant`; the faster clock is not a process-wide replacement.
A synchronous kernel or counter drift can exceed the advisory elapsed allowance.
These checkpoints cooperate between operations without preempting a matrix multiplication.
Reductions, standalone conversion/quantization, indexing, convolution/pooling,
optimizer/RNG paths and handwritten synchronous loops have independent dispatch
owners and are not all checkpointed. `Prepared::run` and `operation::reduction::extreme_index`
retain their explicit synchronous APIs. Long custom CPU loops can place their
own `tensor.device().cooperate().await` checkpoints between chunks, after
releasing storage guards.

## Forked CPU arithmetic

Tensor applies a [measured or fixed fork threshold](../kernels/build-configuration.md#cpu-fork-threshold)
to these CPU mappings:

- Unary operations on contiguous inputs.
- Binary operations on contiguous inputs or views whose strides and broadcast
  axes fit the inline packet. After dropping singleton axes and merging adjacent
  axes, a strided packet needs at most six axes, 32-bit sizes and strides, and
  no more than 2,147,483,647 output elements.
- `where_cond`, tensor `clamp` and `Fma` forwards with three contiguous inputs
  of the same shape. Broadcast and strided calls stay inline.

Unary and binary operations must be `Copy + Send + Sync + 'static` so workers
can share them. A custom callback is never replayed for timing.

For a calibrated mapping, the first call on a thread maps a prefix to
disposable output once to warm it, then twice to measure it. Tensor compares
the estimated inline time for the **whole** mapping with twice the time to
fork and join two empty shares. The first call on a pool can therefore
suspend with input grants held even if the real mapping runs inline. Half
the crossover count sets the grain; this estimates when two shares pay off,
not the best number of workers.

[`fork_rayon`](../runtime/index.md#cpu-preparation-on-rayon) runs the same
traversal for every [worker share](../kernels/raw-tensors.md#cpu-launches).
Each share takes disjoint ranges of the work, including any scalar tail.
The executor can serve other tasks until every share has finished.

Which worker maps which block follows the machine's caches. The fork hands the
shares out [by cache domain](../runtime/index.md#cpu-preparation-on-rayon), and
a share is a fixed block of the elements, so the workers of one last-level
cache can map the same stretch on launches with the same partition. The
cores that first write a fresh output can read it again on the next such
launch. With the default memory policy on a machine with several memory
nodes, this first touch also decides where untouched pages live. Tensor
pins no thread: where the process may run stays with the operator's `taskset`,
cpuset or NUMA daemon, and under a placement inside one domain every block goes
to that domain's cores. A view that starts at an offset, an allocator that
returns pages another launch placed, or a launch of few shares that different
workers pick up breaks the match; the result is still correct and only loses
the locality.

The fork uses the selected Rayon pool, by default the runtime domain's pool
or the global pool when there is no domain. A call made on a worker of that
pool forks in place and returns complete.

The suspension has consequences that inline arithmetic does not have:

- All operands stay read-granted across the await. A task that writes one of
  them meanwhile gets `TensorError::StorageBorrow`; reads are unaffected.
- Dropping the pending operation skips the shares that have not started and
  blocks the dropping thread until the running ones return: up to the rest of
  each running share, and longer when a waiting worker runs other Rayon jobs
  first. The operands and the output are released after that.
- A panic in a unary or binary operation on a worker becomes an error from the
  await. The built-in ternary entries use the C ABI, where panics abort.

The threshold ignores what one element costs, so an expensive operation below
it still blocks the executor for its whole mapping.
[The fork owner](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/execution/parallel.rs)
holds the storage owners behind the fork's completion barrier.

## Local ownership avoids a thread handoff requirement

Tensor headers, device contexts and loading state use local ownership such as
`Rc`. The numerical API does not require moving a Tensor or its GPU owner into
a `Send + Sync` worker service just to overlap a transfer with I/O.

Applications enter Clumsy's owned local runtime with `run`, `block_on` or the
main/test macros. Numerical APIs do not start a hidden runtime; callers already
inside it await the methods directly. Default file operations require this
runtime; see the [runtime guide](../runtime/index.md) for executor integration.
`clumsy-inference` uses the same runtime for local model loading, generation,
HTTP socket readiness and stdin handling. The regular-file fallback and metadata
use bounded worker jobs with `Send` storage; original buffers, Tensor and native
resource owners remain local. io_uring may also use internal kernel workers.

See [completion](../runtime/completion.md),
[native ownership](../runtime/resources.md) and
[inference execution](../inference/execution.md). The
[completion implementation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/completion.rs)
shows the event query, cooperative wake and retained-resource cleanup.
The [native driver design](native-driver.md) explains why CUDA and HIP share
this resource surface. [Runtime and I/O](runtime-and-io.md) covers the io_uring
design, file adapters and Linux DMA-BUF reads.

## Owned buffers make bounded loading possible

Weight loading applies the same ownership rule to a pipeline. A staging slot
belongs to the file read while it is being filled, then to the upload until DMA
completes. Only then can another read reuse it. The allocation can stay
registered across many transfers.

Eligible resident Transformer loads use this bounded pipeline by default, even
without default Cargo features: two 16 MiB slots per CUDA/HIP execution owner.
Both GPU completion modes use the same loader and packing policy. Blocking mode
can reduce overlap but retains transfer and prefetch support. CPU and memory
sources keep their ordinary imports; explicit lazy placement profiles keep their
own policy.

The file loader admits a bounded set of disjoint reads. As reads complete, it
can submit uploads while other reads remain pending. A prepared group is
published only after its required bytes have been validated and uploaded.
The next group can be prepared while the current group executes, with both
futures polled by the same local executor.

There are two separate forms of overlap:

| Overlap | What enables it |
| --- | --- |
| Host I/O and pending GPU work | Owned buffers and cooperatively polled futures, with independent work actually scheduled. |
| GPU copies and GPU computation | Suitable device resources and stream ordering; the loader can use a dedicated copy stream. |

The loader explicitly drives independent reads and transfers together; an async
signature alone does not do that scheduling. Sequential awaits can still overlap
device work if an earlier Tensor operation returns after submission and a later
await handles I/O. Staging slots remain unavailable until their actual DMA
completes. The bounded slots and completion owners are what make the pipeline safe.

The [file import implementation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/pool/loading.rs)
and [group loader](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/placement/streaming.rs)
show these two levels. Read [file I/O](../runtime/file-io.md) and
[grouped loading](../models/concurrent-loading.md) for application recipes.
Backend choice matters: some regular-file paths perform synchronous reads when
polled, so the available overlap also depends on the selected file backend.

[All design chapters](index.md).
