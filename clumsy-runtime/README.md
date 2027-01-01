# Clumsy's runtime

A local cooperative executor with owned-buffer I/O. Linux uses io_uring when
available; a bounded worker pool provides asynchronous file I/O otherwise.
Application buffers and local admission permits stay on the runtime thread.
Finite blocking work uses the file workers; CPU preparation can use Rayon
independently.

Building this crate needs nightly Rust; the [installation guide](../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

**[Embedding guide](../docs/src/runtime/index.md)** ·
**[Runtime design](../docs/src/design/runtime-and-io.md)** ·
**[File I/O](../docs/src/runtime/file-io.md)** ·
**[Resource ownership](../docs/src/runtime/resources.md)**

## Start here

Default `File` operations need a driven Clumsy runtime. At a synchronous
boundary, call `run` or `block_on`. For example, with a readable `weights.bin`,
this reads up to 4096 bytes and prints the actual count:

```rust,no_run
use clumsy_runtime::{AsyncReadAt, Runtime, fs::File};
use std::path::Path;

let mut runtime = Runtime::builder()
    .task_budget(64)
    .blocking_workers(2)
    .blocking_capacity(8)
    .build()?;

runtime.block_on(async {
    let file = File::open(Path::new("weights.bin")).await?;
    let (result, bytes) = file.read_at(Vec::with_capacity(4096), 0).await;
    let count = result?;
    println!("read {count} bytes");
    assert_eq!(bytes.len(), count);
    Ok::<_, std::io::Error>(())
})?;
# Ok::<_, std::io::Error>(())
```

Already inside an async application? [Await `nested`](../docs/src/runtime/index.md#embed-in-tokio)
in the outer root future or a local task. The wrapper is `!Send`; `tokio::spawn`
cannot take it. Another executor alone does not install the Clumsy driver.

## Choose the execution boundary

On `wasm32-unknown-unknown`, `Backend::Auto` selects `Backend::Browser`.
For a dedicated Web Worker, keep a [`BrowserTask`](src/browser.rs) on the
worker and pass `BrowserTask::start` a local future and a function that posts
a message to the worker's own `MessageChannel`. Call `turn` once per message.
`None` means wait for another notification, not poll in a loop. The
[Tensor example](../clumsy-tensor/README.md#run-on-the-browser-cpu) shows
both a page reply waking the task and `cooperate` yielding to JavaScript.

With an existing local executor, await `nested` instead. `block_on` drives
local tasks synchronously but panics rather than parking for a browser event.
The native services below (OS readiness, timers, file workers, networking,
gangs and CPU domains) aren't available in the browser.
The portable [window types](src/window.rs) do not require those services.
In the [browser mesh example](../clumsy-tensor/examples/browser_mesh/README.md),
JavaScript delivers peer messages to the worker; Rust decides the step.

Clumsy runs ambient Rayon submissions inline unless you install a pool. In a
[shared-memory build](../clumsy-tensor/README.md#add-two-rayon-workers),
prepare dedicated compute workers first and call
[`browser_rayon::init`](src/browser_rayon.rs) once on the runtime worker
before using Rayon. This waits for the compute workers to enter Rayon. Their
`BrowserTask` notifications must post back to the runtime worker, not poll the
future on the compute worker. The pool outlives individual Clumsy sessions;
terminate the workers together when discarding the shared memory.

| Need | Entry point and contract owner |
| --- | --- |
| Drive local futures synchronously | [`run`, `block_on`, `Runtime`](src/blocking.rs) |
| Block on one independent future without runtime setup | [`block_on_bare`](src/bare.rs) |
| Embed in another async executor | [`nested`](src/embedded.rs), [`Runtime::nested`](src/blocking.rs) |
| Spawn a future with a join handle or without one | [`spawn`, `spawn_detached`](src/task.rs) |
| Poll a detached callback with an owner-thread-only `LocalWaker` | [`spawn_local_detached`](src/task.rs) |
| Yield between synchronous CPU operations | [`cooperate`, `yield_now`](src/cooperative.rs) |
| Submit finite `Send + 'static` host work | [`run_blocking`](src/worker.rs) |
| Submit to a separate CPU compute pool | [`spawn_rayon`, `spawn_rayon_on`](src/rayon_task.rs) |
| Fork work into shares across that pool and join it locally | [`fork_rayon`, `fork_rayon_on`](src/rayon_fork.rs) |
| Give a runtime its own CPUs and pool, or name a pool for a submission | [`RuntimeBuilder::cpus`](src/blocking.rs), [`PoolSelector`](src/pool_selector.rs) |
| Keep a domain's memory on its own memory nodes, or ask where pages are | [`RuntimeBuilder::memory_policy`](src/blocking.rs), [`pages`](src/pages.rs) |
| Wait for timers or time out a future | [time APIs](src/time.rs) |
| Retain native work through cancellation and runtime exit | [`Teardown`, `register_teardown`](src/teardown.rs) |

Both detached APIs print the spawn site if polling panics. For debugging,
`CLUMSY_RUNTIME_DETACHED_PANIC=1` also propagates that panic to the caller
driving the runtime. See the [task contract](src/task.rs).

Use `block_on_bare` only for independent initialization. It preserves the
enclosing context but installs no scheduler, driver or teardown scope.
Waiting for tasks, timers or I/O that need the blocked thread can deadlock.

Normal nested completion drains accepted runtime work asynchronously.
Dropping a pending session can block to keep buffers alive. For responsive
cleanup, [cancel the inner work and keep awaiting the session](../docs/src/runtime/index.md#how-waiting-and-shutdown-work).

The local teardown registry accepts `Rc` native owners. It polls retired
resources during execution, drains every registered owner's accepted work at
exit, and preserves application owners returned by the root. Each invocation has
a fresh registry. Cleanup uses independently pollable native operations, without
new Clumsy tasks, timers or I/O. See [resource ownership](../docs/src/runtime/resources.md#runtime-owned-teardown)
and the [API contract](src/teardown.rs).

Cooperative checkpoints do not preempt a running synchronous kernel.
Call them before taking storage guards or binding kernel pointers. Scheduling
budgets, wake behavior and timing limits belong to [`cooperate`](src/cooperative.rs);
the [Tensor execution guide](../docs/src/design/async-execution.md#cpu-cooperative-checkpoints)
lists the numerical paths that use it.

For [finite blocking work](../docs/src/runtime/index.md#finite-blocking-preparation),
`run_blocking` shares the bounded file-worker pool. Never wait inside one job
for another in the same pool: all workers could end up waiting. Shutdown
drains accepted work and cannot interrupt a running closure.

## CPU work on Rayon

Keep Tensor and device owners local. Move only owned `Send + 'static` data into
[`spawn_rayon`](src/rayon_task.rs) and await its `RayonTask` locally. Submission
is eager and independent of file-worker capacity. Bound outstanding work:
dropping the handle may skip queued work but does not interrupt a running job.
Clumsy shutdown does not drain ambient Rayon or an adopted pool; a runtime
that built its own pool waits for it.

Use [`fork_rayon`](src/rayon_fork.rs) to split one operation into shares.
Dropping its `RayonFork` skips unstarted shares and **waits for running ones**.
Never drop a running fork or block on it from a worker of its own pool: it can
wait for itself. See [CPU preparation](../docs/src/runtime/index.md#cpu-preparation-on-rayon)
for pool selection and scheduling, and the
[dataset guide](../docs/src/training/datasets.md#pipeline-ownership-and-cancellation)
for ordered, bounded record preparation.

A runtime built with [`RuntimeBuilder::cpus`](src/blocking.rs) is a domain: it
owns a pool pinned inside those CPUs, and work submitted on its thread runs
there. Its memory policy can keep large blocks on the memory nodes of those
CPUs. See [Domains and pool selection](../docs/src/runtime/index.md#domains-and-pool-selection).
[`Topology::snapshot`](src/topology.rs) reports the machine's CPUs, caches and
memory nodes beside the CPUs, memory nodes and quota this process may use, as
plain data. See
[Read the machine](../docs/src/runtime/index.md#read-the-machine).

## File backends and owned buffers

| Selection | Behavior |
| --- | --- |
| `Backend::Auto` | Probe Linux io_uring at construction; use staging workers when unavailable |
| `Backend::IoUring` | Require native support; fail construction if unavailable |
| `Backend::Poll` | Use bounded staging workers |
| Explicit `fs::StdFile` | Synchronous standard-library I/O without a runtime |

Inspect `runtime.backend()` and `fallback_reason()` to see the selected path.
A submitted write is not replayed on another backend after an error.
With `IoUring`, standalone `block_on` waits directly for a completion, bounded
by the next timer deadline. The ring also watches socket and off-thread wake
notifications. An [embedded session](src/embedded.rs) instead lets its helper
wait for readiness; the outer executor never parks on the ring during service.

Owned read/write calls return the buffer with the result. Cancellation does not
undo a submitted operation. The runtime retains buffers, descriptors and permits
until its backend's completion boundary. Read the precise contracts before
implementing a buffer or extending a driver:

| Contract | Source owner |
| --- | --- |
| Stable addresses, initialized prefix and aliasing | [`IoBuf`, `IoBufMut`](src/buf.rs) |
| Positioned transfers, short I/O and exact-read helpers | [I/O traits](src/io.rs) |
| Exact bytes from memory or a file region into an owned buffer, file or GPU destination | [`transfer`](src/transfer.rs) · [example](../docs/src/runtime/file-io.md#transfer-a-byte-region) · [GPU selection](../docs/src/runtime/file-io.md#file-to-gpu) |
| Opens, cloning, offsets and nondurable flush | [`File`, `OpenOptions`](src/fs.rs) |
| Published submissions and target-completion retirement | [io_uring driver](src/uring.rs) |
| Worker-owned staging and local buffer retention | [fallback driver](src/blocking_io.rs) |

Device-only memory does not satisfy `IoBuf` just because it exposes a descriptor.
On Linux, [`buf::DmaBuf`](src/buf/dma_buf.rs) owns an export and its allocation
lease. `AsFd` borrows the descriptor; `offset()` and `num_bytes()` identify the
permitted range, which may be smaller than the backing object. `write_from_host`
copies through a temporary mapping if supported.

For a supported Linux block device, open with `fs::OpenOptions::direct(true)`
and [register the export](src/fs/dma_buf.rs) on the active io_uring runtime.
`RegisteredDmaBuf::read_at` uses native fixed reads without a CPU mapping or
application staging. There is no implicit fallback. See the [file I/O guide](../docs/src/runtime/file-io.md#linux-dma-buf-reads)
for an example and target restrictions.

## Networking and tracing

[Networking](src/net.rs) provides local TCP and UDP sockets. On Linux an active
ring uses single-shot accept/connect and owned send/receive operations when it
supports the opcode. Other backends and borrowed TCP polls use nonblocking
readiness. Native TCP serializes owned transfers per direction across clones;
applications still own the ordering of whole messages. UDP `recv_from` reports
the sender, bytes copied, and whether the datagram was truncated. An empty
datagram is not EOF. Cancelling a task is not a rollback or a buffer-release
barrier for submitted I/O; runtime shutdown drains its target completions.

[Tagged endpoints](src/tagged.rs) are a separate session protocol, not an HTTP
transport. Both peers open a session on their connected Clumsy TCP stream.
`TaggedEndpoint::open` with `Policy::Auto` tries a tagged RDM provider through
an optional, dynamically loaded `libfabric.so.1` (API 1.17 or newer, 64-bit
Linux with versioned symbol lookup) and otherwise agrees on framed TCP.
`RequireOfi` rejects TCP fallback and `TcpOnly` disables OFI. Check `transport()` to distinguish
OFI (which can itself use TCP) from Clumsy's TCP framing. `ofi_info()` reports
the selected provider, local domain and loaded libfabric API version. Transport
fallback happens at setup only. An ambiguous send is never replayed.

`send_tagged` takes an `IoBuf` and `recv_tagged` takes an `IoBufMut`. Both
return the original buffer alongside the result, including on I/O errors.
Use the receive count to restrict a reply: an initialized slot can be longer
than the message.

```rust
use clumsy_runtime::IoBuf;

let (received, slot) = endpoint.recv_tagged(1, slot).await;
let (sent, reply) = endpoint.send_tagged(2, slot.slice(..received?)).await;
let slot = reply.into_inner();
sent?;
```

For [exact transfers](src/tagged/transfer.rs), `send_from(tag, source, &slots)`
stages the whole source in one `ReadBuffers` slot. `recv_into(tag, len, destination)`
consumes one message, even for `len == 0`. A short message is an error, not the
first chunk of the next one. Check the returned `result` before using the
destination. See the [file-to-peer example](../docs/src/runtime/index.md#tagged-host-messages).

A tag is a `u16` and matches exactly. On OFI every message also carries, above
its tag, a random stamp that the receiving end drew for the session and told its
peer in the handshake. A message under another stamp matches nothing: one from a
process of an earlier session that still reaches this endpoint's address waits
there unread. The stamp takes what the agreed tag width leaves above the tag, up
to 32 bits; `ofi_info()` reports it as `stamp_bits`, and a provider whose tags
are narrower than 32 bits is not used. It keeps an accident out, not an attacker.
OFI peers exchange one empty message each way before `open` returns. A failure
the provider reports for either ends `open` with that error, and no policy falls
back to framed TCP at that point. A fabric that drops a message in silence, or a
provider that keeps a send waiting, is a wait, as a silent peer is anywhere in the
handshake: bound `open` with a deadline of your own.

`say` and `hear` carry *words* on the session's stream whatever carries its
messages. Words arrive in the order they were said, and one said before the
session closed is still heard: use them for what steers or ends a session. On
framed TCP, words and messages share one tag space and one order. On OFI they
have no order between them: a word said after a message was sent may be heard
first, so do not close on a word while a message is still to be taken. Either
carrier ending ends the other. A fabric that stops fails every message at once
and closes this end's half of the stream; the words the peer had already said are
still heard, and a `hear` waits until the peer has closed its half in answer.
Both peers must speak the same tagged protocol version.

The OFI path requires an IP-addressed RDM provider with an fd-backed completion
queue, messages of one sender delivered in the order it sent them (`FI_ORDER_SAS`)
and no mandatory application registration for CPU buffers. For
[device messages](../docs/src/runtime/index.md#tagged-device-messages),
`TaggedEndpoint::open_with_device_memory` first requests `FI_HMEM`. It can
still select ordinary host OFI. `device_registration()` reports the local
registration available to try, not a promise about a particular buffer.
`RequireOfi` alone does not forbid host staging. For a device message that
must not stage, use `IoPolicy::DirectRequired` and check the returned result.
The [registration owner](src/tagged/native/memory.rs) retains the allocation
and any export until the provider releases the memory region. Cancellation
alone does not release posted storage.
The session's stream stays open beside the fabric: it carries the words, and its end
is how a session learns that its peer is gone. A send completion permits
local reuse, not a claim that the peer consumed the data. A session belongs to its
runtime invocation. The stream buffers up to 1024 unconsumed frames or 32 MiB of
payload, including frames for posted receives: the messages of a framed TCP session,
and the words of every session. Exceeding either bound fails the session, its
fabric included, and so does dropping a send or a `say` part-way through a frame.
A frame of 128 KiB or more is read into a buffer the session keeps for the frames
to come: up to 32 MiB of them stay with the session between frames, the ones
kept longest ago making room for new ones, and a frame that waits unread holds
at most twice its own length.

Name resolution is synchronous; TLS is outside this crate. Unix signal handling and its process
effects are documented in [the signal owner](src/signal.rs).
See [inference execution](../docs/src/inference/execution.md) for the application
transport and outer-runtime arrangement.

The optional `fastrace` feature adds logical I/O spans, blocking-worker
handoff timestamps and the spans of a [gang](../docs/src/runtime/gangs.md#follow-a-job-across-its-processes).
Applications enable collection and install a reporter: the library installs
none and reads no trace-output environment variable by itself. A program may
ask for a reporter that writes a file to a process:
`gang::report_spans_from_env` takes its directory from `CLUMSY_GANG_SPANS`.
The `fastrace-enable` feature turns collection on for the launcher and the
examples of this package. Caller-wait spans do not measure physical
disk time, and cancellation records do not imply rollback. See
[storage tracing](../docs/src/runtime/file-io.md#storage-tracing) and the
[Tensor trace example](../clumsy-tensor/examples/trace_probe.rs).

## Verification

Run the ordinary runtime checks from the repository root. They cover local
scheduling, worker fallback and embedding. The second command is a separate
Linux check that requires a usable io_uring:

```sh
cargo test --locked -p clumsy-runtime
cargo test --locked -p clumsy-runtime native_ -- --ignored
```

The spans of a gang are read back from the files of its processes only when
the collector is on:

```sh
cargo test --locked -p clumsy-runtime --features fastrace-enable --test gang_launch
```

For the focused [Tokio checks](../docs/src/runtime/index.md#tokio-nesting)
and [tagged loopback checks](../docs/src/runtime/index.md#tagged-host-loopback-checks),
use the integration guide. A staged OFI transfer does not qualify device
registration or a multi-node deployment.

### Measure the scheduler

```sh
cargo run --release --locked -p clumsy-runtime --example scheduler_yield -- 64 32768
```

The arguments are the number of runnable tasks and yields per task. After a
warm-up, [scheduler_yield](examples/scheduler_yield.rs) times spawning, yielding
and joining the whole group. Compare completed yields per second at the same
task count, backend and CPU placement. This measures scheduling, not message
or I/O throughput.

## Licensing

Original Clumsy code is available under [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE). The owned-buffer interfaces in `src/buf.rs` and
`src/io.rs` adapt Monoio and its Tokio-uring antecedent under the MIT notices in
[THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES), including the upstream revision and
original copyright holders. The same file credits Tokio's task storage design
and includes the BSD notice for the generated libfabric declarations. The
[package license](Cargo.toml) covers these separate terms; choosing Apache for
original code does not remove the imported portions' notice requirements.
Linked dependencies retain their own terms.

The owned scheduler, driver, staging pool and inference transport bridge are
independent implementations using their dependencies' public APIs. Consult the
[io_uring submission contract](https://docs.rs/io-uring/0.7.16/io_uring/squeue/struct.SubmissionQueue.html),
[cancellation manual](https://man7.org/linux/man-pages/man7/io_uring_cancelation.7@@liburing.html),
and [DMA-BUF synchronization documentation](https://docs.kernel.org/driver-api/dma-buf.html)
when extending their lifetime rules.
