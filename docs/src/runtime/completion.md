# Waiting for GPU work

The shared CUDA/HIP driver provides a local `Completion` future for a recorded stream point.
It represents work already submitted, not later work subsequently added to a stream.

| API | Use |
| --- | --- |
| `stream.completion()?` | Record a point and obtain a future. |
| `event.into_completion()?` | Consume a recorded event so it cannot be rerecorded. |
| `completion.retain(value)` | Keep owned resources and return them only after success. |
| `completion.wait()` | Explicit native wait without an executor. |
| `completion.queue()` | Leave cleanup to the local Clumsy runtime. Starting native capture on the same stream finishes outstanding queued events first. |

## Waiting modes

Each CUDA or HIP execution owner has immutable `DeviceOptions { completion }`.
`CompletionMode::Cooperative` is the default. Default GPU constructors read
`CLUMSY_GPU_COMPLETION=cooperative|blocking` once when creating the owner; an unset
value selects cooperative mode and an invalid value is an error. Explicit options
bypass that environment lookup:

```rust
use clumsy_tensor::{CompletionMode, Device, DeviceOptions};

let device = Device::cuda_with_options(
    0,
    DeviceOptions { completion: CompletionMode::Blocking },
)?;
```

Use `Device::hip_with_options` for HIP. These constructors use the same
immutable options and bypass the completion environment lookup. Clones retain
their owner's policy, as do CUDA/HIP streams created from that owner. Different
owners can use different policies in the same binary. CPU execution ignores
`CLUMSY_GPU_COMPLETION`. The setting does not change native context scheduling
flags or allocation policy.

For an existing backend-enabled application, select the initialization default
without rebuilding:

```sh
CLUMSY_GPU_COMPLETION=blocking ./my-application
```

Default archive and NPY file reads still require Clumsy's owned file runtime in
both modes; see [file I/O](file-io.md).

### CUDA/HIP event completion

Each `Device<B>` shares up to 32 idle completion-event handles among its streams
for `record_event`, `completion`, and cooperative transfers. The limit is on idle
handles, not outstanding operations. Each recording marks a point on one stream.
Once a query or host wait confirms completion and the caller releases the event,
another stream on the same device owner can reuse the handle. Separately opened
device owners never share handles, even on the same GPU. Timing events, standalone
`Device::new_event` handles, and events used for GPU-side waits are not pooled.

The first cooperative poll queries the event immediately. By default a pending
event requests another poll through the task's waker; each poll queries again.
To leave time for other host work between driver queries, try
`CLUMSY_GPU_POLL_GAP_NS=500` with `clumsy_runtime::run`, `nested` or `Runtime::new`.
With an explicit builder, use `.gpu_poll_gap(Duration::from_nanos(500))` instead.
An unset variable or a zero gap keeps the default behavior.

With a nonzero gap, the runtime checks pending events once each in a shared pass.
It runs ready host tasks between passes; an unrelated wake does not re-query a
registered event. With nothing ready, the runtime spins and continues servicing
I/O rather than sleeping for the gap. The gap is a **minimum between passes**,
not a bound on how soon a waiter resumes. Either policy can use a full CPU core.
Outside the Clumsy runtime, cooperative completions keep the default self-wake
behavior. No per-event timer or notifier thread is required.

Native events, contexts, buffers and their `Rc` owners stay on the owning thread.
Already-ready completions need neither a runtime nor a scheduled wake. Scheduling
hints never establish GPU completion; only the event query does.

With `CompletionMode::Blocking`, polling intentionally performs a native wait.
Owned transfers wait during submission and return an already-completed ticket
without creating an event or scheduling a wake. Both modes expose the same
completion, transfer, loading and prefetch APIs under their normal Cargo capability
features. Blocking mode can reduce overlap; it does not select another loader or
file backend. Neither mode inserts a wait between all ordinary Tensor operations.
`Completion::wait()` remains an explicit native wait in either mode.

## Borrowed transfers

The driver provides asynchronous convenience methods over owned staging:

| API | Ownership and completion |
| --- | --- |
| `stream.clone_htod_async(values).await?` | Copies borrowed values into registered staging, retains the destination, and returns it after upload completion. |
| `stream.memcpy_dtoh_async(source, output).await?` | Retains a source view, reads into staging, and copies the requested prefix into `output` as the read of each extent completes. |
| `stream.clone_dtoh_async(source).await?` | Returns a complete typed host vector after readback. |
| `stream.download_raw_async(source, dst).await?` | Unsafe readback into uninitialized host memory; consumes an owned `Buffer<B, u8>` view whose extent defines the copy and is the length of `dst`. |

These methods use the execution owner's completion policy. A borrowed host
destination is never passed to DMA. A transfer longer than its staging crosses
an extent at a time. A readback that one staging slot holds leaves its
destination unchanged unless it completes; a longer one that fails or is
cancelled may leave the extents it had read. Forgetting a future retains the
submitted owners. The raw method takes its destination as a raw slice and
refuses one that is not as long as the source before it reads. It requires
that destination writable whenever the future is polled, and valid
representations for any subsequently exposed type.

Each Stream convenience call registers staging of its own: one slot as long as
the request, up to 8 MiB, and a second one for a longer request whose
completions are awaited, so that one extent crosses while the other is
copied. Native allocation, registration and unregistration can block;
unregistration can also wait for other work submitted while the copy was
pending. Reuse a caller-owned `TransferPool` when registration lifetime and
overlap with subsequent work must be controlled.
The `Completion` event itself still covers only its recorded stream point.

`stream.read_into(source, host).await?` reads with no staging, into host memory
the read owns until it is over: the spare capacity of a `Vec<u8>`, which holds
at least the source. The driver registers the memory 32 MiB at a time and the
card writes it, the next extent being registered while this one is filled.
The vector comes back with the bytes after what it held. Dropping the future
waits for the card before the memory is released. Forgetting it keeps the
memory, and so does a read whose completion could not be proved. Registration
pins the memory and gives each page of it a frame, which blocks for as long as
writing new pages would.
Memory that was used before is pinned in a small part of that time, and a card
then fills it at the rate of its link, so a caller that reads again and again
keeps its buffer.

`TransferPool::clone_htod_async` and unsafe `TransferPool::download_raw_async`
provide the same upload and raw readback operations using the caller's retained
pool. Slots return to that pool after completion; registrations remain until
its owners are released. Capacity and slot exhaustion fail without growing the
pool. Static capture replay reuses its recorded upload without leasing a slot.

Tensor execution owners lazily register one host mapping for ordinary
`from_slice_on` and `bytes::from_le_bytes` uploads, existing-allocation writes,
packed uploads, readbacks and
[CUDA binary layout tables](../design/async-execution.md#await-has-an-operation-specific-meaning).
Clones share the mapping. Independent owners have separate budgets even on the
same GPU. Each retains [32 MiB by default](../kernels/build-configuration.md#ordinary-gpu-transfer-cache);
CPU owners reserve nothing. An exact request may take up to half the budget
(16 MiB by default). Reservations round up to 8 KiB units; only the requested
bytes cross the bus.

Requests too large for the cache or its largest free run never wait for a lease.
They use temporary staging outside the retained budget, except that
`bytes::to_le_bytes` and `bytes::read_le_bytes` read contiguous values straight
into the buffer they return. A failed submission is an error, not a cache miss.
Explicit buffers, transfer queues, loaders and gang credits have their own
budgets; none borrow an apparently idle peer's memory.

`Device::transfer_staging_bytes()` reports that planned capacity before first
use. Admission for resident models and image phases includes it once per distinct
owner as both host and pinned memory. Weight-only placement bundles remain
separate from executor I/O reservations.

Static async uploads preserve capture preparation and replay checks. Nonempty
readback during native graph capture is rejected. The synchronous `clone_htod`,
`memcpy_htod`, `clone_dtoh`, `memcpy_dtoh` and `download_raw` APIs retain their
existing blocking contracts.

## Shared allocation range transfers

`Buffer::lease_read` owns immutable byte ranges and `Buffer::lease_write` owns
one exclusive destination range. Ranges are relative to the buffer view; slices
retain the same allocation and producer event. A sparse read lease cannot be
sliced across an unclaimed hole. Taking a lease fails while a pointer guard is
still being used to enqueue work.

Use `TransferPool::download_leased` or `upload_leased` to copy those ranges on a
persistent copy stream from the same device execution owner. The copy stream
waits for the event recorded after the home stream's producers. Overlapping
writes remain excluded while a read lease exists; a write lease excludes both
readers and writers until retirement. Unrelated byte ranges may continue on the
home stream. Ordinary buffer transfers retain their existing stream checks.

Tensor `ReadRange` and `WriteRange` retain both the tensor and its range
permission. Paged kernels declare their actual append rows and mapped attention
pages; ordinary whole-storage operations conservatively reject a conflicting
lease. Private encoded destinations are prepared through the codec owner.
Native graph replay cannot launch through outstanding range claims; the decoder
temporarily uses ordinary kernels while retaining its cached graph.

`TransferQueue` combines fixed staging pools, persistent native copy streams and
bounded local jobs. Reserve the complete retained payload before preparing
ranges, then spawn the owned operation through the permit. Awaiting `TransferJob`
returns a result that still holds admission until consumed or dropped. Dropping
the job handle detaches interest: the worker continues to drive submitted
completions and retain its buffers. This avoids draining a pending copy on the
request's cancellation path. The queue does not make local GPU resources
`Send` or `Sync`, or decide which KV pages should be evicted.

`download_chunks` visits each completed staging chunk synchronously, allowing
coalesced transfers to fill independently owned final pages without another
whole-run temporary. `upload_with` gathers independent host pages synchronously
into one staging chunk before submission, preserving coalesced physical uploads.
`upload_value` restores immutable dense CPU tensors into
private native destinations through the same staging slots. `idle().await`
supports multiple cleanup waiters and includes detached jobs and unconsumed
results. Policy owners must consume their results before waiting for retirement.

Runtime `BufferAllocation` identifies and retains the original stable host
mapping independently of its temporary split regions. GPU registration follows
that mapping and survives until its last owner retires. This identity is also
available to [registered file I/O](file-io.md#optional-registered-file-io), which deduplicates registrations by that identity; KV disk transfers are not implemented here.

## Ownership and failure

Retained values must be owned and `'static`; a raw pointer or borrowed staging
slice is not an ownership contract. Pending drop drains submitted work before
release. If completion cannot be established, cleanup records the error and retains
the affected owners. An error never returns a successful payload.

Forgetting a future may leak memory or consume bounded capacity indefinitely, but
must not free or overwrite bytes still in use. Native final-owner destruction can
also wait, so dropping a pending operation is not a nonblocking cancellation API.

Scheduled wakes own no GPU resources. The driver does not make local GPU state
`Send` or `Sync` to implement waiting.

## Selecting without dropping the GPU operation

Keep the operation in the caller's scope and select on a mutable borrow. Selecting
a channel branch drops that borrow, not the operation or its retained resources:

```rust,ignore
let mut completion = stream.completion()?.retain(buffer);
let result = loop {
    tokio::select! {
        result = &mut completion => break result,
        Some(message) = receiver.recv() => {
            handle_message(message); // Must not block the executor.
        }
    }
};
```

The application supplies the channel and selects its own work policy. A closed
channel disables the `Some` branch. Returning from this owning scope, dropping
`completion`, or canceling the containing task while it is pending still drains
synchronously. To ignore an unwanted result without that blocking drop, keep
driving the same operation to completion and then discard the result. Selection
does not abort submitted CUDA/HIP work. No inference loop or cleanup service is
provided by the completion API. Tensor `TransferQueue` supplies the separately
bounded local job owner described above when a caller needs detached interest.

## Verification

For production-scheduler CPU and fairness measurements on Linux/CUDA, the ignored
`cost::cuda_runtime_completion_cost` test uses the same completion fixture:

```sh
CLUMSY_DEVICE_LOCK=wait \
CLUMSY_COMPLETION_CUDA_IMAGE=/path/to/completion.cubin \
cargo test --locked --release -p clumsy-gpu-driver --features cuda \
  --test completion cost::cuda_runtime_completion_cost -- \
  --ignored --exact --nocapture
```

It calibrates approximately 0.1, 1 and 10 ms pending work, then fixes those
iteration counts. Ready controls and alternating await/native-wait trials use
one explicit Cooperative device. Pure waits count polls but read wall, owner
thread CPU and process CPU clocks only at boundaries. Cold lock admission,
device opening and module loading are timed separately. Raw `COST` rows include
submission time and native event duration; their different boundaries do not
isolate GPU-to-host notification latency.

An additional experimental `sleep1us` arm deliberately sleeps the owner thread
after pending polls. A separate control reports the actual duration of that
requested OS sleep and the thread's timer slack. This is a diagnostic comparison,
not a runtime policy or an asynchronous deadline implementation.

The mixed cases add a runnable peer, a 1 ms timer and an already-open 4 KiB file
read, both in standalone Clumsy and under current-thread Tokio. Their CPU cost
includes peer/I/O work and is separate from pure completion cost. Successful
drop, pending drop and nested cancellation verify release and runtime reuse.
Pending CUDA completion drop is a synchronous native drain; it is separate from
the WGPU teardown registry. These checks do not measure WGPU shader compilation
or device-loss recovery.

Read mixed-case fields together: `peer_gap_us` starts when the peer first runs,
so zero turns can accompany a zero gap despite a blocked peer. `io_us` measures
the read after its timer fires; timer lateness and the before-completion flags
show delayed admission. Wait CPU/wall measurements end before joining those
probes. `OUTER_PEER` covers the whole nested invocation, including setup and
cleanup, and does not by itself prove progress during the GPU wait.

Use repeated fixed single-stream traces for inter-token tails; a completion
microbenchmark cannot establish them. The existing `decode_replay` example
retains per-step timings, context, capture/replay counts and generated IDs for
eager and graph execution. Compare completion modes with the same prepared
recipes, images and inputs, and report that model fixture's scope.

Runnable consumer: [completion.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/examples/completion.rs). Source:
`clumsy-gpu-driver/src/completion.rs` and `resource.rs`.
The manual [completion_latency.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/completion_latency.rs) comparison records native
event time, host submission/polls, executor wakeups and process CPU time. Build
the trusted `clumsy-gpu-driver/tests/completion_kernel.cpp` fixture for your GPU,
then pass `cuda|hip`, its image path and an optional trial count. Event timing is
read after completion; it is not inferred from host spans. A shorter polling
cadence trades more queries for less delayed observation, not faster GPU kernels.
Its custom executor and per-poll/wake instrumentation are diagnostic overhead;
use the runtime test above for the ordinary scheduler's CPU cost.
Use a CUBIN (`nvcc -cubin`) for the CUDA fixture and an HSACO (`hipcc --genco`)
for HIP, targeting the GPU that will execute it. If supplying raw PTX to the
unsafe driver module loader, include a trailing NUL: the native in-memory loading
API receives a pointer without a byte length. A text file read into a byte vector
does not add that terminator.
References: [Rust Future](https://doc.rust-lang.org/std/future/trait.Future.html),
[Rust forget](https://doc.rust-lang.org/std/mem/fn.forget.html), and
[CUDA events](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html).

## Cancellation and recycling

File-read cancellation and GPU completion have different retirement points.
See [file I/O cancellation](file-io.md#cancellation-and-source-lifetime) and
[concurrent loading](../models/concurrent-loading.md#cancellation-and-failures)
for buffer retention, abandoned work and cache publication. Cache eviction
eligibility alone does not establish that in-use backing can be overwritten.
The [placement cache](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/placement/cache.rs)
owns reservation checks and safe retirement.
