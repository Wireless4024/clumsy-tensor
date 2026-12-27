# Running Clumsy inside your application

Choose the entry point by who drives the application:

- **Synchronous caller:** [run the future](#start-from-synchronous-code) with
  `clumsy_runtime::run` or `block_on`.
- **Existing executor:** [await `clumsy_runtime::nested`](#embed-in-tokio) in
  a root future or local task. The wrapper is `!Send`. A synchronous `block_on`
  would occupy the thread that the outer executor needs to make progress.

Both paths use the same local scheduler. On native hosts it services timers,
TCP/UDP sockets and owned file I/O, independent of Cargo feature unification.
On `wasm32-unknown-unknown`, use `block_on` only for work that can finish
without waiting on the browser. In a dedicated Web Worker, drive a
[`BrowserTask`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/README.md#choose-the-execution-boundary)
from JavaScript messages. If you already have a local executor, await `nested`
on it instead. A synchronous operation still runs to completion; use `cooperate`
between operations to give the worker's event loop a turn.

## Start from synchronous code

```rust
let result = clumsy_runtime::run(async {
    let task = clumsy_runtime::spawn(async { 42 });
    task.await.unwrap()
});
assert_eq!(result, 42);
```

`block_on` is an alias for the same owned entrypoint. The
`clumsy_compute_macros::{main,test}` macros use `run`. A reusable `Runtime` exposes
the selected backend, fallback diagnostics and scheduler/worker limits.

Use `clumsy_runtime::spawn` when you want to await a result or cancel a task.
For a future returning `()` that needs neither, `clumsy_runtime::spawn_detached`
skips allocating a join handle's shared state. Both run on the owner thread,
but their wakers work from any thread.

For a polling callback that only needs local wakes, use
`clumsy_runtime::spawn_local_detached`. It passes a `&LocalWaker`, not a
`Context`, so a scoped thread cannot borrow the waker either. The callback
and wake state share one allocation. Clumsy uses this for queued GPU cleanup.
Both detached APIs cancel unfinished work when the root future returns.

If polling a detached task panics, Clumsy prints where it was spawned to
stderr. The runtime normally continues. To propagate the original panic and
see the backtrace from the failure site, launch your program with
`CLUMSY_RUNTIME_DETACHED_PANIC=1 RUST_BACKTRACE=1`. This does not change how
`spawn` reports a panic through its join handle.

For one independent initialization future, `clumsy_runtime::block_on_bare(future)`
blocks without creating a scheduler, I/O driver or helper thread. It preserves
any enclosing runtime and teardown context. It does not drive outer tasks,
timers or I/O, so waiting for those from the blocked thread can deadlock.
Use the full runtime for application work, and `nested(...).await` to keep an
existing executor progressing. See the
[bare polling contract](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/bare.rs).

Tensor applications can use `clumsy_tensor::block_on(future)` at the same
synchronous boundary. It delegates to the owned local runtime and adds no
`Send` or `'static` requirement. With Tensor's optional `fastrace` feature,
it creates a poll-scoped child/root span and, after runtime teardown, probes
ready GPU intervals and flushes the application's existing reporter. It does
not install a reporter, read tracing environment variables or actively wait
for pending GPU timings. An explicit `profiling::drain_gpu().await` inside the
future requests that extra wait. Without tracing it delegates directly. See
[the tracing contract](../development/profiling.md#use-the-synchronous-tensor-entrypoint)
for outer-parent, cancellation and unwind behavior.

## Embed in Tokio

Await Clumsy in the Tokio root future or a [local task](#keep-the-session-local),
not `tokio::spawn`. Construct runtime-bound operations inside `nested`:

```rust
let result = clumsy_runtime::nested(async {
    let local = std::rc::Rc::new(42);
    clumsy_runtime::time::sleep(std::time::Duration::from_millis(1)).await;
    clumsy_runtime::spawn(async move { *local }).await.unwrap()
}).await;
```

At a synchronous entrypoint, the corresponding shape is:

```rust
let tokio_runtime = tokio::runtime::Builder::new_current_thread()
    .enable_all()
    .build()?;
let result = tokio_runtime.block_on(clumsy_runtime::nested(async {
    // Load models, access Clumsy files, or await Tensor work here.
    clumsy_runtime::spawn(async { 42 }).await.unwrap()
}));
assert_eq!(result, 42);
# Ok::<_, std::io::Error>(())
```

The outer runtime must enable the Tokio facilities its application uses. Clumsy
does not require a public `tokio` feature: Tokio is only a development dependency
of `clumsy-runtime`, used to check interoperability. The nested wrapper is a
standard Rust future and has no Tokio-specific implementation.

This is an **awaitable local runtime**. Each outer poll runs a bounded batch of
Clumsy tasks, services completions and then returns control. Tokio peers, timers
and I/O can progress while Clumsy waits. Tokio futures can also be awaited inside
the nested root when the surrounding Tokio runtime is actively driven.
Merely entering a Tokio handle does not drive its timers or I/O. This is why
`clumsy_tensor::block_on` also belongs at a synchronous boundary.

### Keep the session local

The wrapper is `!Send`, even when its root future is `Send`. Its application
futures, `Rc` owners, I/O buffers, permits, completion processing and destructors
stay on the polling thread. Await it in Tokio's `Runtime::block_on` root, in an
existing local task, or use `LocalSet` for separately scheduled work:

```rust
let local = tokio::task::LocalSet::new();
local.run_until(async {
    let task = tokio::task::spawn_local(clumsy_runtime::nested(async {
        let value = std::rc::Rc::new(7);
        clumsy_runtime::yield_now().await;
        *value
    }));
    assert_eq!(task.await.unwrap(), 7);
}).await;
```

`tokio::spawn` requires `Send` and therefore cannot accept a nested session. A
session installs Clumsy's contexts only while polling and cleaning up its work;
outer tasks and sibling sessions do not inherit those contexts. Construct and
await runtime-bound Clumsy operations inside the wrapper. Keep socket readiness
owners with the Clumsy runtime that registered them.

### Configure or reuse the inner runtime

```rust
let mut clumsy = clumsy_runtime::Runtime::builder()
    .backend(clumsy_runtime::Backend::Poll)
    .task_budget(64)
    .build()?;
let first = clumsy.nested(async { 1 }).await;
let second = clumsy.nested(async { 2 }).await;
assert_eq!(first + second, 3);
# Ok::<_, std::io::Error>(())
```

The exclusive borrow prevents simultaneous sessions on the same runtime.
`Backend::Poll` selects asynchronous file workers. `Backend::Auto` tries
io_uring on Linux and falls back to workers at construction; `Backend::IoUring`
requires native support. Inspect `backend()` and `fallback_reason()` on the
runtime. A failed submitted write is not replayed on another backend.
See [file I/O](file-io.md).

## How waiting and shutdown work

One lazily started helper per active nested session waits in the OS poller. It
passes event records, timer deadlines and wake notifications across the thread
boundary. It never polls user futures or accesses their buffers. The owner
consumes the one-shot events and retires I/O resources. An idle session sleeps;
it does not repeatedly wake the outer executor to check for work. Regular-file
fallback workers remain separately bounded and carry only `Send` jobs and
staging storage.

When the root finishes, remaining Clumsy tasks are cancelled. Accepted file I/O,
finite blocking jobs and [registered native cleanup](resources.md#runtime-owned-teardown)
then drain **asynchronously**, so outer tasks can keep progressing. Final helper
joins can wait for thread scheduling after accepted I/O has completed.

Dropping a pending wrapper, including through an outer timeout or `select!`,
must still preserve kernel-accessed memory. Its destructor uses a **synchronous
safety drain**, which can wait for uninterruptible file or native device work.
When responsive cleanup matters, signal cancellation to the inner work and continue awaiting the
wrapper. Cancellation does not roll back writes, and an aborted task can finish
before its submitted I/O releases its buffer.

CPU kernels still run synchronously within a poll. Cooperative checkpoints allow
other tasks to run between supported operations; they cannot preempt a running
kernel. Large CPU operations can delay both runtimes on a shared thread. See
[CPU cooperation](../design/async-execution.md#cpu-cooperative-checkpoints).

## Finite blocking preparation

Use `clumsy_runtime::run_blocking(work).await` for finite synchronous readers or
host operations on the runtime's file-worker pool. Submission starts when
polled in a running Clumsy session. Only owned `Send + 'static` closures and
results cross workers. The awaiting future and local
Tensor/device owners stay on the runtime thread. `std::io::Result<T>` reports
runtime/admission/worker errors, including closure panics; application errors
can remain inside `T` as a separate `Result`.

These jobs share `blocking_workers` and `blocking_capacity` with file metadata
and fallback transfers. The capacity counts queued, running and completed but
unconsumed jobs, not arbitrary input/result bytes. Avoid a worker job that waits
for another job in the same bounded pool.

Cancellation before admission prevents execution. After admission, running
synchronous work cannot be preempted; the result may be discarded and shutdown
still waits for the finite job. A closure that never returns can prevent shutdown
from finishing. Keep this contract when wrapping external parsers. The
[dataset pipeline](../training/datasets.md#pipeline-ownership-and-cancellation)
uses it for Parquet decoding and explicit blocking transforms.

## CPU preparation on Rayon

Use `clumsy_runtime::spawn_rayon(work)` for one owned CPU job. It submits
immediately to the pool its thread [inherits](#domains-and-pool-selection):
the current Rayon pool on a worker, the entered runtime's own pool when it has
one, and otherwise Rayon's global pool. `spawn_rayon_on(&selector, work)` names
the pool. Neither needs a Clumsy runtime or a file-worker slot. Bound outstanding jobs yourself: a thread
count is not a limit on queued bytes. The `RayonTask<T>` future wakes
the awaiting executor and returns `Result<T, RayonError>`. Application errors can
remain inside `T`; ordinary unwinding closure panics return `Panicked`.

On `wasm32-unknown-unknown` ambient submissions run inline by default.
The [shared-memory example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/README.md#add-two-rayon-workers)
installs a global pool on Web Workers. Run it on a cross-origin isolated page.
Only the runtime worker polls the local future; compute workers notify it by
message when a result is ready.

Owned `Send + 'static` captures/results cross this boundary. Rayon's workers do
not inherit Clumsy's task-local or driver context. Dropping an awaiter can skip a
queued task but cannot stop running work. Rayon owns that work independently:
Clumsy shutdown does not join ambient Rayon or an adopted pool, and a runtime
that built its own pool waits for it. Await when completion is required. See the
[Rayon task contract](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/rayon_task.rs)
and, for ordered records and bounded prefetch, the
[dataset guide](../training/datasets.md#pipeline-ownership-and-cancellation).

### Split one operation across workers

`fork_rayon(len, grain, body).await` calls `body(share, shares)` once per
share; the body divides the data. `fork_rayon_on(&selector, ..)` names the
pool. The fork offers up to four shares per worker, each representing at least
`grain` units when `len` permits. Workers take shares of their own last-level
cache group first. In a pool a runtime built, every worker is pinned inside
one group, so that is exact. In ambient Rayon on Linux a worker asks where it
is running, which is a preference with no placement guarantee; the groups
cover the CPUs the workers may use, so a process confined to part of the
machine splits a launch among its own CPUs only.
See [fork scheduling and memory ownership](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/rayon_fork.rs)
and [Tensor's CPU arithmetic](../design/async-execution.md#forked-cpu-arithmetic).

Unlike a `RayonTask`, **dropping a `RayonFork` waits for running shares**.
Unstarted shares are skipped on cancellation or panic. A panic returns
`RayonError::Panicked` after running shares finish. Keep any memory owners
the body relies on in the same value, declared after the fork.

Never drop a running fork or block on it from a worker of its own pool: the
worker can end up waiting for itself. A fork created on a worker of its own
pool runs before the call returns.

## Domains and pool selection

A runtime given CPUs is a domain: it builds a Rayon pool on those CPUs, and
work submitted on its thread runs there. Building the pool needs Linux;
`adopt_pool` makes a domain of a pool you built, on any system.

```rust
use clumsy_runtime::{PoolSelector, Runtime, fork_rayon, spawn_rayon_on, topology::CpuSet};

let mut runtime = Runtime::builder()
    .cpus(CpuSet::from_list("0-7,16-23").expect("a CPU list"))
    .build()?;
// Any thread may hold the handle and send work to this pool by name.
let here = PoolSelector::Bound(runtime.domain().expect("a domain").clone());
runtime.block_on(async {
    // Inherited: the entered runtime's pool.
    fork_rayon(1 << 20, 1 << 16, |_share, _shares| { /* divide the data */ }).await?;
    // Named: this pool, from wherever the handle is.
    let answer = spawn_rayon_on(&here, || 41).await?;
    // Named: ordinary Rayon, by explicit opt-out.
    spawn_rayon_on(&PoolSelector::Ambient, move || answer + 1).await
})?;
```

| Builder option | Default | Effect |
| --- | --- | --- |
| `cpus(set)` | none: no pool, submissions end in ambient Rayon | The domain's CPUs. They must be among the CPUs the process may use, and no two open domains may share a core. |
| `pool_workers(n)` | one per core, less what the event loop and file workers need to fit, and at least one | Workers of the built pool. More than the domain can run at once is refused: its CPUs, or the control group's quota when that allows fewer. |
| `adopt_pool(pool)` | none | Use a pool you built. Every worker's mask must lie inside `cpus`; without `cpus` the domain is the CPUs the workers may run on. The runtime does not wait for it. |
| `event_loop_cpu(cpu)` | not pinned | Hold the thread on one CPU while it is inside `block_on`. Rayon's global pool is built first, so it keeps the thread's own mask. A pool the runtime builds gives that CPU's core a worker last. |
| `pool_shutdown_deadline(d)` | 60 seconds | How long a dropped runtime waits for the pool it built, and never less than one second. |
| `memory_policy(policy)` | `PagePolicy::FirstTouch` | Where the domain asks the kernel to put the pages of its blocks: see [where a domain's memory goes](#where-a-domains-memory-goes). |

A built pool has one worker per core, pinned to the domain's CPUs of that core
and checked there; the file workers and the events waiter stay on the domain's
CPUs too. A file worker or the events waiter builds Rayon's global pool
before it is pinned, if nothing has built it. Ambient Rayon then takes the
CPUs of the thread that drives the runtime, which started that helper, and
not the domain's. A program that configures Rayon's global pool itself does
so before it starts a domain's runtime: `build_global` fails once the pool
exists.

`runtime.domain().budget()` lists the threads beside how many can run at
once. The default worker count leaves room for the event loop and the file
workers, so eight single-thread cores get five workers with two file workers
configured; ask with `pool_workers` to use every core. With `event_loop_cpu`
set, those five sit on five other cores, because the event loop's core is the
last to get a worker. A control group's
quota belongs to the whole process: each domain's budget counts it in full,
so domains that fit one by one can exceed it together.

`PoolSelector` chooses the pool of a submission:

| Selector | Pool |
| --- | --- |
| `Inherit`, which `fork_rayon` and `spawn_rayon` use | The first that applies: the current Rayon worker's pool; the selector of an enclosing `scope` or `sync_scope`; the entered runtime's domain; ambient Rayon. |
| `Bound(domain)` | That domain's pool and no other. |
| `Ambient` | Ordinary Rayon: the current pool on a worker, else the global pool. No placement promise. |
| `Inline` | The calling thread, before the call returns; a fork is one share. |

`selector.scope(future)` sets what `Inherit` finds for that future. A task the
future spawns starts again from its runtime's domain. `selector.install(work)`
runs synchronous work in the pool and waits, so Rayon's own `par_iter`, `join`
and `scope` inside it use that pool.

Two errors keep a submission where it was sent, and neither runs anything:

- `RayonError::PoolGone`: the domain's runtime has ended. A bound submission
  never falls back to another pool.
- `RayonError::ForeignWorker`: a worker of one pool forked into, or called
  `install` on, another pool. It would have waited for that pool, and pools
  that wait for each other can deadlock. `spawn_rayon_on` from a worker is
  allowed, because sending does not wait. Issue work that spans pools from
  runtime tasks, which await.

The refusal covers issuing a fork or an `install`. A fork's handle still
waits for its running shares wherever it is dropped, so do not move one into
a job of another pool and drop it there.

Dropping a runtime ends its domain. It waits for the pool it built: for the
work spawned into it and for the workers to return. A pool still working at
the deadline ends the process, because its workers can touch memory the
runtime's owner is about to free. Await or drop outstanding work first.

### Where a domain's memory goes

By default a domain asks nothing: a page lands on the memory node of the
thread that first writes it, unless the process runs under a memory policy of
its own, and blocks come from the global allocator, which hands out pages an
earlier block has already placed. A pinned pool makes that come out well for
forked outputs, and it is a habit, not a promise.

`PagePolicy::Prefer` and `PagePolicy::Bind` name the memory nodes local to the
domain's CPUs that have memory, which `runtime.domain().memory_nodes()` lists:

```rust
use clumsy_runtime::{Runtime, pages::{PagePolicy, residency}, topology::CpuSet};

let mut runtime = Runtime::builder()
    .cpus(CpuSet::from_list("8-15,24-31").expect("a CPU list"))
    .memory_policy(PagePolicy::Bind)
    .build()?;
runtime.block_on(async {
    let sum = lhs.add(&rhs).await?; // a million values: pages of its own
    let values = sum.as_slice::<f32>()?;
    // One entry per page, each among the domain's memory nodes.
    let nodes = residency(values.as_ptr().cast(), size_of_val(&values[..]))?;
    Ok(())
})?;
```

| Policy | A CPU block of 128 KiB or more, allocated for work in the domain | When the domain's nodes are full |
| --- | --- | --- |
| `FirstTouch` | Global allocator; a page lands where its first writer runs | Nothing was asked |
| `Prefer` | Pages of its own, on the domain's nodes whichever thread writes them. Several nodes need Linux 5.15 or later | Another node takes the page |
| `Bind` | Pages of its own, on the domain's nodes whichever thread writes them | The kernel reclaims memory, and failing that ends a process |

- **Which domain.** Memory follows the pool: a block belongs to the domain
  that `PoolSelector::Inherit.domain()` names where it is allocated. Work
  bound to another domain takes that domain's memory. Inline work and ambient
  Rayon belong to no domain and place nothing.
- **Which blocks.** Tensor's CPU storage of 128 KiB or more. A smaller block
  of ordinary alignment stays in the global allocator under every policy,
  because a page is the least the kernel places and a mapping per small block
  costs a system call and a page each. GPU memory is not a CPU domain's to
  place.
- **Page-aligned blocks.** `CpuAllocation::new` with an alignment of the page
  size or more is a mapping of its own on Linux whatever its size, under
  every policy and with no runtime at all. It is placed only as the two rules
  above say.
- **When it is refused.** `Prefer` and `Bind` need `cpus` or `adopt_pool`,
  Linux, a system that says which memory nodes are local to those CPUs, one
  of them at least with memory, and every one that has memory among the nodes
  the process may allocate from. The runtime asks the kernel for one page
  under the policy while it is built, so a sandbox that denies the call fails
  `build` and not a later allocation.
- **What is recorded.** Three answers, kept apart. `CpuAllocation::owns_pages`
  says whether a block is a mapping of its own.
  `clumsy_runtime::pages::placement(address)` reads the policy the kernel
  holds for that range of addresses, which is what was asked of the block; it
  answers `FirstTouch` for a block nothing was asked of, also in a process
  that runs under a policy of its own. `pages::residency(address, bytes)`
  reads the node each page is on, which is what happened. Without a policy
  the kernel may still move a page to follow the threads that use it.

[`TensorPool`](../tensors/pools.md#compatibility-and-retention) keeps an idle
CPU block for the domain it was acquired for. See the
[pages module](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/pages.rs)
for `Pages`, the page-owned block itself.

## Read the machine

`clumsy_runtime::topology::Topology::snapshot()` describes the machine and
what this process may use of it: online and allowed CPUs, the cores and
last-level caches they share, memory nodes with their sizes and distances, the
allowed memory nodes, the control group's CPU quota (from the unified, version
2 hierarchy) and where PCI devices attach. It is read once, on the first call, and changes no thread's affinity.

```rust
use clumsy_runtime::topology::Topology;

let topology = Topology::snapshot();
for cache in topology.cache_groups.iter() {
    let usable = cache.intersection(&topology.allowed);
    println!("cache {cache}: {} of {} CPUs allowed", usable.len(), cache.len());
}
if let Some(cpus) = topology.quota.cpus() {
    println!("the quota allows {cpus} CPUs' worth of time inside the mask");
}
```

The allowed CPUs are the main thread's mask, so take the snapshot before that
thread narrows its own affinity. The mask says where threads may run and the
quota says how much; a container can have a wide mask and a small quota.
A value the system does not report stays unknown: a device without a memory
node has `None`, not node 0, and a system that does not describe its caches has
no cache groups. `topology.usable_memory_nodes()` lists each memory node a
thread of the process can be kept to, with the allowed CPUs local to it: a
node that has memory, that the process may allocate from and that has an
allowed CPU.

Every field is plain data. Build a `Topology` by hand to describe a machine
that is not there, or read a saved tree with `Topology::read_from` on Linux.
Other systems report the CPUs the standard library counts and nothing else.
See the [topology types](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/topology.rs)
for each field.

## Tagged host messages

`clumsy_runtime::tagged::TaggedEndpoint::open(stream, policy)` establishes a
message session over a connected Clumsy TCP stream. Both peers call it before
sending or receiving messages. `Policy::Auto` attempts optional OFI transport
through dynamically loaded libfabric on 64-bit Linux, then agrees on framed TCP
when OFI is unavailable. Two peers that agreed on OFI send one empty message each
way before `open` returns; a failure there is an error under every policy, not a
fallback. `Policy::RequireOfi` refuses the fallback to framed TCP: when either
peer requires OFI and the two end up with no provider between them, `open`
fails at both with `ErrorKind::Unsupported`, which tells that case from a
session that broke. It covers two peers with no provider in common and a peer
that could open none of its own for any reason, which that peer's error says.
`Policy::TcpOnly` selects framed TCP. Inspect `transport()` and `ofi_info()`
to distinguish a libfabric provider such as `tcp;ofi_rxm` from Clumsy's TCP
framing.

Use `send_tagged(tag, bytes)` and `recv_tagged(tag, buffer)` with owned host
buffers and an exact `u16` tag. Both return `(result, buffer)`.
Send uses the initialized prefix. Receive returns the actual byte count; it
doesn't shrink a previously initialized slot. See
[direct producer uploads](transfers.md#direct-producer-uploads) for receiving into
a registered `HostBuffer<u8>`. The endpoint belongs
to its creating runtime; keep its operations in that runtime's session. Transport
selection happens during setup, with no live failover or replay of an ambiguous
send on another transport.

A session takes only what was sent to it. On OFI each end draws a random stamp
for what it receives and tells its peer in the handshake; every message carries
the stamp above its tag, and one under another stamp matches nothing, whoever
reaches the endpoint's address. `ofi_info()` reports the stamp's width as
`stamp_bits`: 32 bits where the tag width the two ends agreed on, the narrower of
their providers', is 48 bits or wider, down to 16 on a width of 32. A narrower
provider is not used. The stamp guards against an
accident, such as a process of an earlier session that is still alive. It is no
secret.

`say(tag, bytes)` and `hear(tag, buffer)` carry words on the session's stream
whatever carries its messages. They arrive in order, and a word said before the
session closed is still heard, so a goodbye or an acknowledgement that ends a
session belongs there. On framed TCP, words and messages share one tag space and
one order. On OFI a word may overtake a message that was sent before it, so close
on a word only once every message has been taken.

To send a file extent and upload it on the peer, agree on the tag and byte
count. Each side needs one free slot large enough for the entire message:

```rust
// Sender: slots is a clumsy_runtime::buf::ReadBuffers.
let sent = endpoint.send_from(7, file.region(offset, len)?, &slots).await;
sent.result?;

// Receiver: pool is a clumsy_gpu_driver::TransferPool on buffer's stream.
let received = endpoint.recv_into(7, len, pool.destination(buffer)).await;
received.result?;
let buffer = received.destination.buffer;
```

Each call transfers one message, including an empty one. A failed source read
sends nothing. A length mismatch consumes the message without uploading it.
`received.report.staged_bytes` counts host staging, not delivery to the device.
On Linux, `export.mapped(&slots)` instead copies from one host slot through a
writable DMA-BUF mapping. Close `received.destination.export` before GPU use.
Neither route registers device memory with the network provider.

## Tagged device messages

To try a local device registration on 64-bit Linux, open the endpoint with
`DeviceRegistration::Hmem` for a CUDA or ROCr device address, or
`DeviceRegistration::DmaBuf` for a HIP export (libfabric API 1.20 or later).
Both need a tagged `FI_HMEM` provider. The peer still sends and receives
ordinary messages. No device pointer, file descriptor or registration key
crosses the connection.

```rust
use clumsy_runtime::tagged::{DeviceRegistration, Policy, TaggedEndpoint};

let ep = TaggedEndpoint::open_with_device_memory(stream, Policy::Auto, DeviceRegistration::Hmem).await?;
let received = ep.recv_into(7, len, pool.destination(buffer)).await;
received.result?;
let reply = received.destination.buffer.slice(0..len)?;
let sent = pool.send_device(&ep, 9, reply, Default::default()).await;
sent.result?;
```

`Policy::RequireOfi` requires OFI transport, not device registration.
`ep.device_registration()` indicates what the provider can try. Each nonempty
device message synchronizes its stream before registration. If setup fails,
`IoPolicy::Auto` can use a whole-message host slot. `IoPolicy::Staged` or
`IoProvider::Portable` skips registration. To forbid staging, pass `IoOptions`
with `IoPolicy::DirectRequired` to `send_device` or to the destination's
`with_io_options`; this also rejects empty messages.

Once posted, a message is never replayed. A short registered receive can
overwrite a device prefix and still fail. Check `result` before using the
buffer. `report.completed_bytes` counts confirmed progress and
`report.fabric_registration` identifies the local registration, not how the
provider moved the bytes. Neither registration nor zero `staged_bytes`
proves hardware RDMA or a copy-free network path.

## Check the integration

These are contributor checks, not application startup steps. For scheduler
timing and the runtime test suite, see [runtime verification](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/README.md#verification).

### Tokio nesting

The [nesting smoke tests](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/tests/tokio_nesting.rs)
exercise a current-thread Tokio peer, local Clumsy tasks, both timer APIs,
socket readiness, local file buffers, cancellation and runtime reuse. The
runtime's unit tests also check that normal shutdown waits for a file job that
a Tokio peer releases, without occupying Tokio's thread.

```sh
cargo test --locked -p clumsy-runtime --test tokio_nesting
# Explicit native qualification on Linux; fails if io_uring is unavailable.
cargo test --locked -p clumsy-runtime --test tokio_nesting \
  tokio_current_thread_drives_nested_native_io_uring -- --ignored --exact
```

### Tagged host loopback checks

To exercise the [two-process tensor smoke](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/remote_tensor.rs)
on 64-bit Linux without a network card, install libfabric with TCP/RxM and run:

```sh
export FI_PROVIDER='tcp;ofi_rxm' FI_TCP_IFACE=lo
cargo test --locked -p clumsy-tensor --test remote_tensor -- --ignored --exact ofi_cpu --nocapture
```

Set `TMPDIR` to a directory on the desired filesystem. The sender reads a
synced file, not necessarily cold storage. To test HIP ordinal 0 with a matching
[DATA image](../backends/hip.md) in `CLUMSY_KERNEL_IMAGES`:

```sh
CLUMSY_DEVICE_LOCK=wait cargo test --locked --release -p clumsy-tensor \
  --no-default-features --features hip --test remote_tensor -- --ignored --exact ofi_amd --nocapture
```

Both processes require OFI on `lo`. The AMD receiver tests a staged upload and
a CPU copy through a local DMA-BUF, then checks the device copy byte for byte.
`HipAllocation::export_dma_buf()` returns an owned `clumsy_runtime::buf::DmaBuf`.
It keeps the selected bytes exclusively leased across `write_from_host` calls.
Close it before publishing the tensor. The descriptor never crosses the
connection. Neither path requires or demonstrates hardware RDMA or GPU-direct
networking.

### Device registration on loopback

The [two-process device checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/tests/tagged_transfer.rs)
`cuda_fabric_hmem`, `hip_fabric_hmem` and `hip_fabric_dmabuf` require the
corresponding provider and GPU on loopback. A staged transfer cannot pass
them. Neither set of loopback checks establishes multi-node operation.

For owned-buffer lifetimes and future extensions, read the
[runtime design](../design/runtime-and-io.md).
