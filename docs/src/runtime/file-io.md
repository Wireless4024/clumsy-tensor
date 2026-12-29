# Reusable file I/O and uploads

`clumsy-runtime` owns the common file-I/O interface: `fs::File`, exact
`ReadRequest`/`WriteRequest` operations returning `IoCompletion`, the `read_batch`
and `write_batch` streams, and stable owned byte regions. Archive parsing,
placement and tensor loading retain the same file
key. GPU registration and transfer completion remain in `clumsy-gpu-driver`.
The runtime understands bytes, not model groups or quantization formulas.

## Backend selection and shared admission

| Backend | Contract |
| --- | --- |
| Default `File` with Linux io_uring | Owned positional reads and writes on Clumsy's local runtime. |
| Default `File` with `Poll` | Bounded workers perform positional I/O through `Send` staging buffers; local owners remain on the runtime thread. |
| Explicit `StdFile` | Synchronous positional operations behind the async interface. |

`clumsy_runtime::run` and `block_on` create the owned local runtime. The main/test
macros delegate to `run`. `Backend::Auto` attempts io_uring on Linux and selects
`Poll` when unavailable. `Runtime::builder().backend(Backend::IoUring).build()`
requires native support; choosing `Backend::Poll` forces the fallback.
`Runtime::backend()` reports the selected backend, and `fallback_reason()`
explains an automatic fallback.

`File::open`, `OpenOptions::open`, reads, writes and metadata require an active
owned runtime. Outside it they return a clear I/O error. Opening and metadata
use `Send`-only worker jobs. The regular-file fallback also uses bounded blocking
workers, with staging copies on the owning thread so arbitrary `!Send` buffers,
`Rc` owners and permits never cross threads. Explicit `StdFile` remains usable
without a runtime. Archive and NPY file loading use the owned runtime in both GPU
completion modes. `CompletionMode` changes GPU waiting behavior independently of
the file backend.

See the [runtime guide](index.md) for application entry points and executor
integration. Default files retain their opened descriptor; a path is not reopened
for each request.
With no operation in flight, a key may be used by successive owned runtimes on
the same thread. New operations use the active driver, while failed submitted
operations are not silently replayed elsewhere.

`OpenOptions::read_concurrency` bounds per-file admission. Cloned keys, direct
reads, writes and both kinds of batches share that allowance; cloning never reopens a path, duplicates
the handle pool or creates more permits. The limit controls admission, not buffer
allocation, worker capacity, staging budgets or GPU capacity.

## Transfer a byte region

Use `transfer(source, destination)` when the same code should accept embedded
bytes and opened file regions. The **source** sets the exact length. An owned
host buffer needs enough capacity, not a matching length. Only its requested
prefix is filled; use `report.completed_bytes`, not a reused buffer's length.

```rust,no_run
use clumsy_runtime::{fs::File, transfer};

async fn load(file: &File) -> std::io::Result<Vec<u8>> {
    let region = file.region(4096, 8192)?.checked(file.metadata().await?)?;
    let done = transfer(region, Vec::with_capacity(8192)).await;
    done.result?;
    Ok(done.destination)
}
```

`transfer(&bytes[..], buffer)` uses the same interface without a file or
runtime. A file region uses the opened adapter and can opt into
[registered host reads](#optional-registered-file-io) with `.registered(...)`.
Host reads retain the original file flags.

For file output, `transfer(source, output.sink_at(offset, &pool))` borrows
one `ReadBuffers` slot at a time and returns `WouldBlock` if none is free.
Keep the file ranges disjoint. A failed read never forwards its incomplete
chunk; previously written chunks are not rolled back. The completion returns
both owners, delivered and staged byte counts, and physical file I/O counters.
Check `result` before treating the destination as complete.

The [byte transfer interface](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/transfer.rs)
does not turn a device descriptor into a host pointer or a tagged message
into a seekable file. See [native DMA-BUF reads](#linux-dma-buf-reads) and
[tagged messages](index.md#tagged-host-messages) for those interfaces.

## Exact keyed reads and writes

`ReadRequest::new(key, file, offset, buffer)` owns an exclusive destination.
`request.read().await` returns it on success or error. `read_batch(requests)` accepts
a finite list across one or several files and yields completions in completion
order, retaining each caller-provided key. Every completion reports the requested
extent, observed progress, physical I/O counters, submission status and result. Exact success means the
whole extent was filled; short progress is continued until completion or an error.
The lower-level `AsyncReadAt` and `File::read_batch_at` still permit partial reads.

`.checked(metadata)` validates the opened generation before and after a read.
Length and modification-time checks detect changes, not arbitrary content edits
that preserve metadata. Model sources must remain immutable. Path replacement
does not redirect an existing key to a different file generation.

`WriteRequest::new(key, file, offset, buffer).write().await` writes the initialized
extent of its source and returns the same owner. `write_batch` has the same
completion-order and admission behavior as reads. Both exact operations continue
short progress and interrupted calls. EOF is an incomplete read; a zero-byte
write with bytes remaining is `WriteZero`. Errors retain the actual completed
byte count. Writes can affect a file before an error or cancellation and are not
rolled back. Exact completion does not imply `fsync` durability.

## Stable buffers and disjoint regions

`clumsy_runtime::buf::ReadBuffers::regions(bytes, limit)` leases independent
regions on one stable mapping. Choose a multiple of 8 KiB for `bytes` and a
maximum exact length `limit` within it. The local allocator takes the smallest
contiguous free run that fits. Returning adjacent regions coalesces them without
moving live bytes. `try_acquire` never shortens a request: an excessive length
is an error, and exhaustion or fragmentation returns `None`. `try_acquire_up_to`
offers a streaming prefix bounded by the request, limit, largest run and half
the free units (at least one unit when available). Neither waits for an owner
that might never return.

`ReadBuffers::new(slot_bytes, slots)` reserves numbered slots instead. Aligned
slots share a mapping; strides that would break alignment use separate mappings.
Only a numbered pool can wait in `acquire_async`, for pipelines that drive the
outstanding work. Use `try_acquire` when progress is not guaranteed.
Old bytes are not automatically cleared: a successful exact read must fill its
requested extent before the consumer treats it as valid.

`ReadBuffer::split_at` consumes one view and creates exclusive non-overlapping
regions. Children cannot widen into their siblings. Independent requests can fill
these destinations concurrently without a whole-allocation write lock. `join`
restores adjacent views of the **same** lease. Ranges are relative to the backing
mapping. The last view returns that reservation, not its independent neighbors.

## Optional registered file I/O

Create `RegisteredBuffers::new(pool.allocations())` inside the runtime to register
the original mappings once. Attach it to exact requests with
`.registered(&registrations, FixedIo::Prefer)` or `FixedIo::Require`. Ordinary
requests retain their existing backend selection. Registration does not allocate
another payload buffer or grant byte access; the request still owns its region.

| Request policy | Eligible native registration | Unavailable or ineligible registration |
| --- | --- | --- |
| No registration attached | Ordinary io_uring | Worker fallback or explicit Std |
| `FixedIo::Prefer` | Native `ReadFixed` / `WriteFixed` | Ordinary route selected before payload submission |
| `FixedIo::Require` | Native `ReadFixed` / `WriteFixed` | Error with the original buffer, without ordinary payload submission |

Fixed support is optional even when ordinary io_uring works. Setup probes fixed
opcodes and sparse registration/update support through the actual kernel calls;
registration can also fail because of native resource or locked-memory limits.
`unavailable_reason()` records setup failure. Each operation checks the active
runtime and the complete buffer extent again. A preferred downgrade records its
reason in `IoCompletion.io.last_fallback`; a failed published operation is never
replayed through another route. Empty requests are successful no-ops under both
policies, including at an otherwise invalid offset.

The ring shares a bounded table of 1024 entries. It deduplicates the same
`BufferAllocation` identity and splits mappings larger than 1 GiB into reusable
registration regions. A boundary crossing produces bounded short operations,
which the exact request continues. Split host views do not register individual
pages. Registering host buffers does not itself enable `O_DIRECT`, fixed files,
SQ polling, or storage-to-GPU reads.

`registration_stats()` reports ring-wide attempts, successful registrations,
errors, current/peak regions and bytes, and release failures. Registration bytes
refer to the existing backing: do not add them to a GPU pool's pinned bytes when
both registrations describe the same allocation. Dropping an owner makes unused
entries reclaimable; submitted targets retain their registration leases. Failed
removal retains the mapping and index until teardown and cannot be reused.

`IoCompletion.io` and `RegisteredBuffers::io_stats()` distinguish fixed, ordinary
native, worker, and Std payload operations. They count published SQEs or actual
worker/syscall starts, target completions, bytes, errors, and registration-boundary
splits. `staging_copy_bytes` counts explicit runtime copies: write staging is
counted when prepared; read staging only when delivered to its destination. An
abandoned worker read may complete without that final copy. These counters exclude
kernel/filesystem copies and GPU DMA. A native fixed count alone is not proof of
successful I/O; inspect its completion and the exact request result too.

## Linux DMA-BUF reads

For a readable block device that supports DMA-BUF I/O, use an exclusive export
such as `hip::Buffer<u8>::export_dma_buf()` inside an io_uring runtime.
With an aligned export of at least 2 MiB:

```rust
let file = clumsy_runtime::fs::OpenOptions::new()
    .read(true).direct(true).open(path).await?;
let destination = file.register_dma_buf(export)?;
let bytes = 2 * 1024 * 1024;
if destination.read_at(0..bytes, 0).await? != bytes {
    return Err(std::io::ErrorKind::UnexpectedEof.into());
}
drop(destination); // Release the export before giving the device back its bytes.
```

Reuse the registration for disjoint ranges relative to the exported view.
It shares the file's concurrency limit and the ring's sparse table with host
registrations. A cancelled operation may still own its range. See the
[registration and read contracts](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/fs/dma_buf.rs).

The kernel needs extended DMA-BUF registration support. The open target must
support DMA-BUF I/O, not just `O_DIRECT`; ordinary filesystem files may fail
registration even when direct host reads work. Respect the target's alignment
requirements. Errors never trigger host staging. This interface needs no CPU
mapping and makes no guarantee about internal copies or PCIe routing.

## File to GPU

For bytes that need no representation checks, pass a `Buffer<_, u8>` on the
pool's stream. The same destination accepts an embedded `&[u8]` instead of a file.

```rust
let source = file.region(offset, bytes)?;
let done = clumsy_runtime::transfer(source, pool.destination(buffer)).await;
done.result?;
let buffer = done.destination.buffer;
```

Open a regular **buffered** reader for automatic fallback. On Linux with
io_uring, the adapter can obtain a separate read-only `O_DIRECT` handle via
the retained descriptor, check alignment and register a HIP export. Otherwise
it reads and uploads one pooled slot at a time. Explicit `O_DIRECT` sources
still impose their alignment constraints on host reads. `report.fallback`
records rejected preparation, `report.io.dma_buf` counts native operations,
and `report.staged_bytes` counts bytes read into host slots. No failed native
request is replayed through staging.

Use `.with_io_options(options)` on the destination to force staging
(`Portable` or `Staged`) or require native delivery (`Auto` provider and
`DirectRequired` policy). `FixedIo::Require` requests registered **host**
reads, not DMA-BUF. [Archive loaders](providers.md) keep their own validation
and portable policy.

`TransferPool` registers the same stable mappings once. Its `HostSlot` implements
the runtime's owned-buffer traits and can also split/join. A runtime request
consumes the slot or region; the returned completion owns it for validation and
upload. Upload/download then consumes it and an equal-length device-buffer view.
`TransferPool::allocations()` exposes those same original mappings for
`RegisteredBuffers`. Fixed file I/O and CUDA/HIP host registration share one
backing and one slot budget. GPU `IoReport` forwards the runtime's physical
counters separately; fixed host I/O still reports `PortableHost` and `direct=false`.
An exact file request rejected before payload submission reports `NotSubmitted`.

```text
read into reusable registered bytes
    -> validate representation
    -> upload from the same region
    -> establish GPU completion
    -> release or reuse that region
```

Native io_uring can fill the supplied region directly. The owned runtime's
regular-file fallback uses worker storage before copying into the supplied
destination on the owning thread; the loader does not
create another persistent model copy. GPU completion retains host
bytes, registration and device storage. With `CompletionMode::Blocking`, owned
uploads wait during submission and return completed tickets without event/wake
overhead. The same loader consumes these tickets in either mode; overlap depends
on waiting behavior and available work. Successful raw I/O alone does not
establish a valid Q8 tensor.

`HostBuffers` lazily registers the backing mappings on first file use, separately
from GPU registration. Both model loading and `TransferQueue` prefer fixed I/O;
an unavailable registration or another runtime selects ordinary I/O before
submission. A submitted operation is never replayed through another route.

Packed tensor loads split reusable bounded staging, upload completed chunks while
other reads are pending, and recycle only after DMA completion. Retained-host
loads fill final compact backing rather than keeping a second pageable payload.
Neither mode publishes a tensor or group before all required reads, validation
and transfers succeed.

The runnable [owned_pipeline.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/examples/owned_pipeline.rs) accepts a backend,
file, range size, job count, and slot count. It reuses host slots and disjoint views
of one final device allocation, prefers native fixed I/O, and prints the observed
route/copy counters and any registration setup failure. Its CPU path uses one
stable reusable slot. For model-level admission and shared pending loads,
use [concurrent weight loading](../models/concurrent-loading.md).

## Storage tracing

The optional `fastrace` feature follows library feature forwarding into
`clumsy-runtime`; applications still choose `fastrace/enable`, a reporter and
root spans. Logical file operations emit `storage.open`, `storage.metadata`,
`storage.duplicate`, `storage.read`, `storage.write`, `storage.flush` and
`storage.read_exact` and `storage.write_exact`. Archive/placement loading spans supply their parent context.

`io.scope=caller_wait` means the interval includes admission, worker queueing,
staging/copies and completion observation. `io.backend` distinguishes native
`io_uring`, worker fallback and explicit `std`. Open, metadata and duplication
use `worker` even when native reads/writes are available. These intervals do not
measure physical disk service or worker execution separately. Paths and contents
are not recorded by the runtime.

A dispatched blocking job emits a `runtime.blocking_job` child under the active
trace parent. Its start marks the dispatch attempt after admission.
`worker.started` and `worker.result_ready` are timestamped on the worker around
the closure, the latter **before** sending its result. `runtime.collected` is
timestamped on the local runtime when it receives that result. The parent
`storage.metadata` span ending with `completed` or `error` marks caller
observation. A cancelled parent can end before its worker finishes. Match
trace/span parent IDs, not `runtime.job_id` alone (it is local to a pool).
Missing markers are not zero durations. These clocks measure host wall time,
not CPU time, kernel io_uring completion, or time on the storage device.

Byte transfers report `io.direction`, `io.offset`, `io.requested_bytes` and known
`io.completed_bytes`. `io.status=completed|error|cancelled` describes the caller's
result. Partial exact reads can carry a completed-byte count and an error; they
do not publish an exact success. Dropping a started pending future records
cancelled without claiming rollback or physical completion. A never-polled
runtime future has no span. Exact requests retain one logical interval across
short-operation/interruption retries and worker chunks; read generation metadata checks
can remain visible as children. Flush stays nondurable and does not drain
abandoned requests: `storage.flush` carries `io.durable=false`.

Owned GPU transfer tickets separately emit `gpu.transfer.wait` with waiter
outcome and `io.cleanup=none|drained|retained`. Actual CUDA/HIP copy submissions
can emit `gpu.completion` records with `gpu.kind=transfer`, `copy.h2d|copy.d2h`,
`gpu.direction`, `gpu.bytes` and native `gpu.elapsed_ns`. A cancelled waiter can
therefore coexist with a completed DMA record. Logical D2D staging is shown as
its actual D2H/H2D legs.

Host summaries group lifetimes by operation name. Use raw `--trace` properties
or a JSON Lines recording when distinguishing backend or outcome. With a
tracing-enabled inference binary, `CLUMSY_TRACE_FILE=./trace.jsonl` enables file
output without console span output; it can accompany `--trace-summary`. The
filename must be fresh and its parent must exist. For example, after recording:

```sh
jq -c 'select(.name | startswith("storage.")) |
  {name, duration_ns, properties}' ./trace.jsonl
```

Properties remain ordered pairs, and `duration_ns` is still caller-wait host
time. File output streams all records delivered to the reporter independently
of bounded summary capacity. The runtime does not read this environment variable
itself; application reporters opt in. See the
[JSON Lines guide](../development/profiling.md#stream-raw-records-to-json-lines)
for file status and the
[profiling guide](../development/profiling.md#storage-io-and-gpu-copies)
for bounded aggregation, late GPU completion and drain/flush ordering.

## Cancellation and source lifetime

Dropping a stream abandons its results. The owned io_uring driver retains
submitted regions, descriptors and permits until the target CQE establishes
completion; a cancellation CQE alone does not release them. Fallback workers
access only their staging storage; the runtime retains the original local buffer
and permit until worker completion and performs any destination copy locally.
A destination no longer accessed by I/O can be released immediately. After DMA
submission, completion retains both the region and registration. Forgetting a
lease can keep a slot unavailable; uncertain completion retains owners rather
than returning their memory for reuse.

For I/O policy selection and reports see [file I/O policy](providers.md).
