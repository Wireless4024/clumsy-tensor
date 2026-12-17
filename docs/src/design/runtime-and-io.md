# Runtime and owned-buffer I/O

`clumsy-runtime` is designed around first-class owned-buffer I/O, with io_uring
as a primary target. An operation keeps its memory alive until completion and
returns it to the caller afterward. That model fits both file I/O and the GPU
transfer pipeline without requiring Tensor or native resource owners to move
between threads.

## Why buffers are owned through completion

Kernel-submitted I/O needs stable memory while an operation is pending.
`IoBuf` describes that stable allocation; the writable interface also tracks
capacity and which prefix has been initialized. The request retains the buffer
and its admission lease until completion.

The application can then receive a completed read buffer and give it directly
to the next stage. The same principle keeps a registered staging slot leased
until DMA is finished. This makes the ownership and memory budget explicit
across the read/upload boundary.

The buffer traits do not impose `Send + Sync`. Completion can be consumed on
the owning runtime thread, avoiding a mandatory application-level worker
handoff and its synchronization. The design does not prescribe how the OS or
the runtime implements its internal work.

See [buffer contracts](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/buf.rs)
and [bounded loading](async-execution.md#owned-buffers-make-bounded-loading-possible).

## Owned runtime and explicit adapters

`clumsy_runtime::run` and `block_on` create Clumsy's local cooperative runtime at
an application or test boundary. The main/test macros use `run`. Local futures
and their `Rc` owners stay on that thread. Archive, model and Tensor methods do
not create a hidden runtime; callers already inside one await those methods.

The runtime owns task scheduling, timers, socket readiness and the Linux
io_uring driver. `Backend::Auto` chooses io_uring when available and otherwise
uses `Backend::Poll`. Applications can construct `Runtime::builder()` with an
explicit backend: `IoUring` requires native support and reports failure, while
`Poll` makes socket readiness and the worker-backed regular-file fallback explicit.
The synchronous Linux ring driver can submit and sleep in one call; readiness
from the socket/notification poller and the nearest timer can also end that wait.
When embedded, Clumsy leaves the OS wait to a helper and consumes completions on
the outer executor's thread.

| File path | Current behavior |
| --- | --- |
| Default `File` in the owned Linux io_uring runtime | Owned positional reads and writes; completion is reaped by the local driver. |
| Default `File` with `Poll` or on platforms without io_uring | Bounded blocking workers use `Send` staging storage; the local owner copies completed bytes. |
| Explicit `StdFile` | Synchronous positional file work. |

File opening and metadata use `Send`-only worker jobs. Default file operations
require an active owned runtime and return an error outside it; `StdFile` remains
an explicit synchronous option. GPU completion options do not select a file
backend; archive and NPY loading use the owned runtime in either completion mode.
Readiness polling cannot make ordinary disk I/O nonblocking, so the fallback
stages reads and writes through bounded worker
storage. The original `!Send` buffer, its `Rc` owners, permits and destructors stay
on the local thread until completion. This fallback adds a copy; native io_uring
can use the supplied stable region. io_uring itself may use kernel workers
depending on the operation and filesystem; neither path promises kernel bypass
or zero-copy payload transfer.

See the [runtime guide](../runtime/index.md) for application entry points and
executor integration. Existing file keys retain their opened descriptor. With no
work in flight, a key
can be used by successive owned runtimes on the same thread; new operations use
the active driver. A failed submitted operation is not replayed on another backend.

## Cancellation and shutdown

A waiting future and a submitted operation have separate lifetimes. Dropping the
future abandons its result; the driver retains its buffer, descriptor and
admission permit until the target completion establishes that kernel access has
ended. Cancellation is a request, not rollback. The cancel request's CQE does not
replace the target operation's CQE, and a short operation can have partial effects.

Shutdown stops admission and drains outstanding operations before releasing their
owners. Closing the ring alone is not a synchronous drain barrier. The initial
driver uses single-shot completions without success-CQE suppression; multishot
operations and zero-copy notification lifetimes require their own accounting.
Task handles detach on drop. Use `abort` to request cancellation or `cancel().await`
when the caller must observe future destruction; submitted I/O can still retain
its operation resources until its terminal completion.

Read the [file abstraction](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/fs.rs),
[owned driver](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/uring.rs),
[file I/O guide](../runtime/file-io.md), and upstream
[cancellation contract](https://man7.org/linux/man-pages/man3/io_uring_prep_cancel64.3.html).

Native providers can enroll local `Rc` owners in a per-invocation teardown
registry. It services retired resources during execution and finishes accepted
native work after root and child cancellation. Normal nested shutdown polls
cleanup with the outer executor's context; synchronous exit and dropped nested
sessions use a blocking barrier. Application-owned resources may survive the
invocation. The registry is generic and does not depend on a GPU backend; see
[runtime-owned teardown](../runtime/resources.md#runtime-owned-teardown).

## CPU work and file workers

`run_blocking` shares the runtime's bounded file-worker pool with open, metadata
and fallback transfers. Synchronous Parquet readers use finite jobs there.
`spawn_rayon` and `spawn_rayon_on` submit CPU preparation directly to Rayon, with
an owned `Send + 'static` boundary and executor-independent completion wakeups.
They do not consume file-worker capacity or inherit Clumsy driver/task-local state.

Rayon owns its submitted jobs, and Clumsy shutdown drains runtime-owned work.
A runtime that built its domain's pool also waits for that pool when it is
dropped; an adopted pool and ambient Rayon are left running. Dropping a Rayon
awaiter can skip a queued task, while running work keeps its captures until
completion. Callers that need a completion barrier must await it,
or use `fork_rayon`, whose handle waits for running shares when dropped.
Raw spawning is unbounded, so the data loader's ordered `map_rayon` /
`map_rayon_init` stages cap outstanding records independently of Rayon threads.
JSONL parsing and tokenizer preparation use those stages. See the
[runtime guide](../runtime/index.md#cpu-preparation-on-rayon) and
[dataset pipeline](../training/datasets.md#pipeline-ownership-and-cancellation).

## Storage-to-device I/O

[Linux DMA-BUF reads](../runtime/file-io.md#linux-dma-buf-reads) bind an
export to one open target and ring. A fixed read addresses a byte offset in
the object, not a pointer into host memory. The same target-completion rule
that protects host buffers keeps the exported allocation leased through I/O.

The [tagged tensor smoke](../runtime/index.md#tagged-host-messages) instead
copies from a host slot through a CPU mapping. Archive loading also uses
host staging: `DirectRequired` is rejected before submission, not redirected
to the low-level block-device interface.

The [policy guide](../runtime/providers.md) and
[report contracts](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/file_io.rs)
describe the current behavior. Selecting a runtime and choosing a GPU transfer
stream are separate decisions.

[All design chapters](index.md).
