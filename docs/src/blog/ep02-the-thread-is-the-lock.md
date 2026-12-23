# Solving Rust's machine learning and GPU problem, episode 2: the thread is the lock

*Second episode of a series about [Clumsy's Tensor](https://github.com/Wireless4024/clumsy-tensor/blob/main/README.md).
[Episode 1](ep01-the-kernel-is-just-rust.md) was about writing GPU kernels as
ordinary Rust. This one is about what runs them: who owns a tensor, who talks
to the GPU, and who decides which task goes next.*

> **Same warning as last time:** this project is heavily AI-assisted, and so
> is this post. A coding agent wrote most of the code under my direction and
> helped draft these words. The technical claims are checked against the
> repository, and the links are there so you can check them too.

Episode 1 ended its driver section with a dodge: "Why a tensor library owns a
runtime at all is a longer story for another day." This is the other day. The
claim for this post:

> A tensor that never leaves its thread needs no lock. One thread can then
> drive several GPUs, from two vendors, and still answer the door, as long as
> that thread never goes to sleep waiting for a device.

Keeping that thread awake cost me a GPU driver and an async runtime. I did not
plan to own either. I tried five other people's crates first: cudarc, rocmrc,
Tokio, Monoio and Compio. All five are good. Four are gone from the tree, and
Tokio stayed but changed seats. This post is what each one taught me, and the
bill.

One caveat on evidence. The retired code and the durations ("five days", "a
day") come from my local history, which gets squashed before 0.1. For those
you will have to take my word.

## Contents

- [The lock tax](#the-lock-tax)
- [The one-commit fork, opened up](#the-one-commit-fork-opened-up)
- [What skipping the lock costs](#what-skipping-the-lock-costs)
- [How `async` escaped the weight loader](#how-async-escaped-the-weight-loader)
- [Two borrowed drivers](#two-borrowed-drivers)
- [One driver, two vendors](#one-driver-two-vendors)
- [Waiting without sleeping](#waiting-without-sleeping)
  - [The 168-byte wait](#the-168-byte-wait)
- [Three runtimes](#three-runtimes)
  - [Round one: adapters](#round-one-adapters)
  - [Round two: Compio, briefly](#round-two-compio-briefly)
  - [Round three: own it](#round-three-own-it)
- [What owning the scheduler buys](#what-owning-the-scheduler-buys)
- [Escape hatch one: `nested()`](#escape-hatch-one-nested)
- [Escape hatch two: Rayon](#escape-hatch-two-rayon)
- [Why io_uring, honestly](#why-io_uring-honestly)
- [The bill](#the-bill)
- [Where this goes next](#where-this-goes-next)

## The lock tax

Here is the heart of a [Candle](https://github.com/huggingface/candle) tensor:

```rust
pub struct Tensor_ {
    // ...
    storage: Arc<RwLock<Storage>>,
    // ...
}

pub struct Tensor(Arc<Tensor_>);
```

And here is how every operation gets at its data:

```rust
pub(crate) fn storage(&self) -> std::sync::RwLockReadGuard<'_, Storage> {
    self.storage.read().unwrap()
}
```

That is a sound, conventional design: a tensor you can hand to any thread. It
is also a toll booth. Every clone bumps an atomic counter. Every operation
that touches data takes a read lock first. An uncontended lock is cheap. It is
not free, and a forward pass touches storage a great many times, nearly always
from one thread that was never going to share it with anyone.

I have no isolated measurement of that toll, so treat it as a design itch, not
a benchmark.

## The one-commit fork, opened up

Episode 1 mentioned that all of this began as a Candle fork carrying a single
commit called "performance + features tweak". Here is the most load-bearing
thing in that commit, from the top of `candle-core/src/tensor.rs`:

```rust
use std::rc::Rc as Arc;
use crate::tweaks::RefCellWrap;
```

Yes. `Rc`, imported under the name `Arc`, so that every line that says `Arc`
keeps compiling and quietly stops being atomic. `RefCellWrap` is the
same trick played on the lock: a `RefCell` wearing an `RwLock` costume.

```rust
pub fn read(&self) -> Result<SlotRef<'_, T>, ()> {
    Ok(match self {
        Self::Mut(c) => SlotRef::Cell(c.borrow()),
        Self::Shared(a) => SlotRef::Plain(a),
        Self::Static(s) => SlotRef::Plain(s),
    })
}
```

It returns a `Result` that can never be an error. The only reason is that
every call site already says `.unwrap()`, and I did not feel like visiting all
of them. Ordinary tensors live in the `Mut` arm, a plain `RefCell`. The other
two arms are a frozen, read-only form that is allowed to cross threads. So the
accessor from the previous section now reads:

```rust
pub(crate) fn storage(&self) -> crate::tweaks::SlotRef<'_, Storage> {
    self.storage.read().unwrap()
}
```

The body did not change. Only the guard did. As hacks go it is cheap and a
little shameless, and it is the seed of everything below.

## What skipping the lock costs

Clumsy's Tensor takes the same idea as a design instead of a disguise:

```rust
crate::tls_pool!(pub(crate) TensorRc, TensorHeaderAlloc = Rc<TensorInner>);

// ...

#[derive(Clone)]
pub struct Tensor(TensorRc);
```

A [tensor](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/tensor.rs)
is an `Rc` to a header that comes from a thread-local pool. Its storage sits
behind a `RefCell`. A conflicting access is an immediate
`TensorError::StorageBorrow`, not a wait and not a deadlock. And the type is
`!Send + !Sync` on purpose, with two doctests whose whole job is to fail to
compile:

````rust
/// ```compile_fail
/// use clumsy_tensor::Tensor;
/// fn require_send<T: Send>() {}
/// require_send::<Tensor>();
/// ```
````

If a refactor ever makes a tensor thread-safe by accident, `cargo test` goes
red.

Nothing is free, so here is what that buys and what it costs:

- A tensor cannot move to another thread. Neither can the device that owns
  its memory.
- Anything that blocks the owner thread blocks every task on it.
  Wait on the GPU the usual way and the HTTP server
  sharing that thread stops accepting connections. Read a weight file
  synchronously and nothing else moves until the disk is done.

A thread that owns everything has exactly one rule: it must never sleep on
something slow. That one rule is the rest of this post.

## How `async` escaped the weight loader

The lock was only part of the reason I wanted `!Send + !Sync`. I am a
performance head. If a new Linux kernel lets me get more out of hardware
I already paid for, I want to try it. I had [io_uring](#why-io_uring-honestly)
in mind from the day I bootstrapped Clumsy, and keeping tensors on one
thread suited the I/O model I wanted.

My entire plan for `async` was to load weights.

Then I read NVIDIA's
[The Device Operation Model](https://nvidia.github.io/cuda-rust/cuda-oxide/async-programming/the-device-operation-model.html).
If memory serves, I was thinking about weight placement at the time. If I
could do other work while the disk filled a buffer, why stop there? I could
do the same while the GPU copied it. That was how `async` got into the
Tensor API, long after the tensors had lost their locks.

Getting one thread to [drive CUDA and HIP together](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/hip.rs)
was a bonus I hadn't planned for. First I needed a driver that would give
me the thread back.

## Two borrowed drivers

The driver layer did not start out owned. On day one the workspace depended on
[cudarc](https://github.com/chelsea0x3b/cudarc), "minimal and safe api over
the cuda toolkit", the same crate Candle uses. When AMD support arrived, the
coding agent went looking for the equivalent and found
[rocmrc](https://github.com/Reis-McMillan/rocmrc), whose README introduces it
as "the AMD analog of" cudarc and promises this:

> Surface mirrors `cudarc` closely so call sites stay near-identical when
> porting from NVIDIA targets.

That is exactly what I wanted. It went into the tree, and five days later it
came out again.

Nothing was wrong with either crate. They do what they say, and for a normal
project I would reach for them again. But "near-identical" turned out to be
the expensive kind of different. The Tensor layer had a `Device` enum with one
arm per vendor. The arms looked like twins and kept behaving like cousins. Two
comments the HIP side was carrying by the end:

- "rocmrc's ordinary slice upload guard does not host-wait", so every upload
  synchronized the stream by hand.
- The raw module API was used "because rocmrc's higher-level `Hsaco`
  architecture enum does not include `gfx1036`". That is the integrated GPU
  the AMD path was first tested on.

Each one is small and reasonable on its own. Together they meant the HIP arm
of every `match` was the CUDA arm plus a paragraph of apology.

Then came the requirement that settled it. Both crates hand out `Arc` handles.
rocmrc's README lists stream-bound handles that own an `Arc<HipStream>` among
the design choices it mirrors from cudarc. That is the right call for a
general-purpose binding. I wanted `Rc` owners that never leave their thread,
and a wait that is a future. Neither crate had an async completion story I
could build on, so getting one meant forking both and then keeping two forks
in step with each other. That is writing a driver, with extra steps and worse
commit messages.

So rocmrc left, cudarc left with it on the same day, and the project owned a
GPU driver.

## One driver, two vendors

Owning the driver came with a gift I had not priced in. HIP is deliberately
close to CUDA's driver API, close enough that
[one trait](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/backend.rs)
covers both:

```rust
pub trait GpuBackend: sealed::Sealed + fmt::Debug + 'static {
    // ...
    operations! {
        // ...
        malloc(device:&Self::Native,stream:Self::RawStream,bytes:usize,kind:AllocationKind)->Result<u64>;
        event_query(device:&Self::Native,event:Self::RawEvent)->Result<bool>;
        // ... thirty operations in all
    }
}
```

There is an `impl GpuBackend for Cuda` and an `impl GpuBackend for Hip`.
Buffers, streams, events, modules and the completion future in the next
section are written once against the trait. Most of the driver has no idea
whose card it is talking to.

The honest edge: one interface does not make two vendors identical.
Capabilities and errors still differ, and the API exposes them instead of
pretending otherwise. The
[design chapter](../design/native-driver.md)
has the details, and episode 1 covered
[why there is no compiler in it](ep01-the-kernel-is-just-rust.md#a-driver-with-no-compiler-in-it).

## Waiting without sleeping

Back to the rule: never sleep on the device. The usual way to wait for a GPU
is a synchronize call, which parks the calling thread until the stream drains.
On a thread that owns everything, a parked thread is a stopped program. So the
driver's wait is a future, and
[its poll](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/completion.rs)
does the dumbest thing that could possibly work (default path, trimmed):

```rust
match self.fence.as_ref().expect("live fence").query() {
    Ok(true) => Poll::Ready(self.resolve(Ok(()))),
    Err(error) => Poll::Ready(self.resolve(Err(error))),
    Ok(false) => {
        // ...
        CompletionWake.arm(cx);
        Poll::Pending
    }
}
```

Ask the event whether it is done. If it is not, ask to be polled again and
step aside. `arm` is nothing more than `cx.waker().wake_by_ref()`. Between two
polls the executor runs whatever else is ready: a channel message, a finished
file read, a socket that wants accepting.

That is the entire trick. Together with the `Rc` ownership, it lets one thread
run the repository's
[mixed-owner example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/mixed_device_training.rs)
with any pair of owners, given kernel images built for both cards:

```sh
cargo run --locked -p clumsy-tensor --features cuda,hip \
  --example mixed_device_training -- cuda hip
```

Activations on the first owner, weights on the second, the bias on the CPU,
one training loop, one thread, and no lock around any tensor or device. There
is nothing to lock because there is nobody to race with. The thread is the
lock.

The bill is a whole CPU core if nothing else is runnable. It can sit there
asking "done yet?" while the GPU works. I chose that on purpose. A thread
that spins can still answer a socket. A thread asleep inside the vendor
library cannot. You can [space out the queries](../runtime/completion.md#cudahip-event-completion)
so the runtime checks pending events together and runs host tasks between
passes. It still doesn't sleep. If you would rather have the sleep, it is
one setting per device: `CLUMSY_GPU_COMPLETION=blocking` in the environment,
or `DeviceOptions { completion: CompletionMode::Blocking }` in code.

Why poll at all, when the GPU could simply tell you? The other design is a
callback: enqueue a host function behind the work and let it wake the future.
NVIDIA's [cuda-async](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-async/README.md)
has one, as the fallback behind a short inline spin and a reactor thread. Its
README is admirably blunt about the catch:

> The explicit `CUDA_ASYNC_HOST_SYNC` modes rely on the driver running the
> host function, which it does not do for a faulted context; a future awaiting
> through them may not resolve after a fault.

A kernel that traps kills the context, the callback never runs, and the future
waits forever. cuda-async answers that with a reactor thread that probes the
streams that stop making progress. I answered it by never waiting to be told.
A poll asks the driver every time, so a dead context replies with an error
instead of with silence, and no helper thread is involved. To be straight
about the evidence: that is how the mechanism reads, and I have not yet put a
deliberately trapping kernel under a test for it. As a last resort, a wait
still pending after 30 seconds prints where it was submitted.

### The 168-byte wait

Here is the question that sent me digging while writing this. Where does
the executor get a turn in this line?

```rust
let y = x.add(&x).await?;
```

Take a contiguous F32 tensor on a CUDA device with memory pools, with the
kernel already loaded. I went looking for the task that waits for the
output buffer. There isn't one. The [allocator](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/cuda.rs)
queues `cuMemAllocAsync` and gets an address back. The [binary dispatcher](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/execution/cuda.rs)
can put the addition straight behind it on the same stream. The GPU has to
respect that order. The CPU has no reason to sit there watching it happen.
The whole future can return `Ready` on its first poll.

Now take a strided view of the same storage, assuming it is big enough.
Here is a layout from
[a test](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/binary/tests/traversal.rs):

```rust
let layout = DynLayout::strided(&[2; 7], &[1, 3, 9, 27, 81, 243, 729])?;
```

That is 128 numbers. None of the seven axes collapse together, and the
kernel argument has room for six. So the dispatcher uploads a little table:
seven lengths, seven strides for the left input and seven for the right.
Twenty-one `u64`s. **168 bytes.**

When I first followed that copy down to
[`memcpy_htod`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/resource.rs),
I found `synchronize_raw()`. Perfectly reasonable if you are about to free
the host buffer the GPU is reading. Less charming if you just queued a
screenful of work ahead of it. My one thread sat waiting for the lot before
it even submitted the addition.

So I finally found a job for that missing task. **Give the buffer back.**

In the Clumsy runtime, in cooperative mode, I take a free slot from the
device's pinned host pool, copy the table into it and
[freeze it](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/transfer.rs).
I queue the copy and the addition on the same CUDA stream, in that order.
A [local task](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/completion.rs)
holds on to the slot until the copy finishes. The addition doesn't have to
wait for that task to run. Neither do I.

I [checked](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/binary_autotune.rs)
by putting an event *before* the add, behind a pile of work. By the time
another future got a turn, had the GPU reached the event? With the old
copy, yes. Now the add can return and the other future can run while the
answer is still no.

Without a free slot or a local scheduler, I await the upload before
submitting the addition. In cooperative mode the executor still gets its
turn. You can't tell which of these things happened by counting the `.await`s.

## Three runtimes

A future needs an executor, and weights need reading from disk. So right after
the driver came a runtime crate. It took three attempts. I am keeping the
first two in the story because the reasons they failed are the specification
for the third.

### Round one: adapters

`clumsy-runtime` was born with a description that reads like a disclaimer:
"Owned-buffer I/O with std, Tokio, and Monoio adapters; no unified runtime".
The std adapter simply forwarded to blocking calls. The interesting one was
[Monoio](https://github.com/monoio-rs/monoio), "a thread-per-core Rust runtime
with io_uring/epoll/kqueue". No `Send` bounds, io_uring underneath, and better
single-thread scheduling throughput, which is the reason it got the job. (No
number. Same rule as before.)

Then the cooperative GPU wait met it. A yield is a task that wakes itself and
returns `Pending`. Monoio 0.2.4 puts a self-woken task back at the front of the
queue, so the yielding task runs again before its peers and before any I/O is
processed. There is an upstream issue with the perfect title,
["How to implement a Yield"](https://github.com/monoio-rs/monoio/issues/322).
The answer in this tree was to spawn a second task whose only job is to wake
the first:

```rust
// A self-waking Monoio root future is repolled before tasks or I/O.
// Queue the wake locally so the runtime can submit and process I/O.
// Monoio 0.2.4 also requeues self-waking tasks at the front.
// See https://github.com/monoio-rs/monoio/issues/322.
let waker = cx.waker().clone();
drop(monoio::spawn(async move {
    waker.wake();
}));
```

The second quirk was on Windows. A positional read is supposed to ignore the
file cursor. This one did not:

```rust
// Monoio 0.2.4 adds nonzero offsets to FILE_CURRENT on Windows.
// A duplicated handle shares the file position: seek absolutely via
// std, then use Monoio's zero-offset path, which does not seek.
// The exclusive pool lease protects this handle's cursor.
```

So `read_at(offset)` became: duplicate the handle, seek the duplicate with
std, then ask Monoio to read at offset zero. A positional read implemented as
a seek followed by a non-positional read, with a lease so that two reads
cannot fight over the cursor. It worked. I did not enjoy it.

In fairness to Monoio, its own tagline lists io_uring, epoll and kqueue, and
Windows is not in it. And a future that busy-polls a GPU is not a workload
anybody designs a scheduler around.

### Round two: Compio, briefly

[Compio](https://github.com/compio-rs/compio) looked like the fix: "a
thread-per-core Rust runtime with IOCP/io_uring/polling inspired by monoio".
Real Windows support, io_uring on Linux, a polling fallback everywhere else.

The problem showed up in the fallback. Without a native completion path,
regular-file operations run on a pool of blocking worker threads, and the
buffer goes with them. In this project a buffer is not just bytes. It can hold
`Rc` leases and admission permits, it is `!Send` on purpose, and its
destructor has to run on the thread that owns it. The adapter grew this
comment:

```rust
// Only verified native completion paths receive this owner. Poll and io_uring
// configurations without verified file opcodes stay on the caller's thread:
// Compio's blocking workers may access and drop operation buffers.
```

The fix was to do polling-mode file I/O synchronously on the owner thread.
That is correct. It is also no longer asynchronous file I/O, which was the
reason for having a runtime.

Compio lasted about a day. Monoio left in the same change, after about three
weeks.

### Round three: own it

Three runtimes, three sets of workarounds, and every workaround had the same
shape. The runtime wanted to decide something this project has to decide for
itself: who runs next after a yield, which thread touches a buffer, when a
buffer may be freed. So the third round
[owns all three](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/README.md):
the scheduler, the I/O driver and the buffer lifetime.

```rust
pub enum Backend {
    /// Try io_uring on Linux, recording a reason if initialization falls back.
    #[default]
    Auto,
    /// Require native Linux io_uring and fail construction if unavailable.
    IoUring,
    /// Force readiness plus asynchronous file I/O through staging workers.
    Poll,
}
```

- **The scheduler** is local and cooperative. Futures, their `Rc` owners and
  their destructors stay on the thread that created them.
- **io_uring is native**, through the [`io-uring`](https://docs.rs/io-uring)
  crate, probed when the runtime is built.
- **The fallback** uses the [`polling`](https://docs.rs/polling) crate for
  socket readiness and a small bounded worker pool for regular files. Only
  `Send` staging memory crosses to a worker. The caller's buffer and its
  owners stay home, and the bytes are copied back on completion. That is one
  extra copy, stated up front.
- **Tokio is not in the runtime's dependency list.** It is a dev-dependency,
  there to test that the two get along.

Credit where it is due. The owned-buffer traits, `IoBuf` and `IoBufMut`, are
adapted from Monoio and its tokio-uring ancestor, MIT notices included. The
quirks left. The good idea stayed.

## What owning the scheduler buys

**A yield that means it.** The owned scheduler puts a yielding task at the
back of its queue and services I/O and timers between bounded batches of
tasks. That is exactly the fairness the GPU wait needs, with no helper task
and no issue number in a comment.

**Buffers that outlive their futures.** A read takes your buffer and hands it
back with the result:

```rust
let file = File::open(Path::new("weights.bin")).await?;
let (result, bytes) = file.read_at(Vec::with_capacity(4096), 0).await;
```

In between, the runtime owns it. Drop the future halfway and the kernel may
still be writing into that memory, so the driver keeps the buffer, the
descriptor and the admission permit until the completion for that operation
arrives. Cancellation is a request, not a rollback.

**One ownership rule from disk to GPU.** This is the actual answer to "why
does a tensor library own a runtime". When weights load, a staging slot
belongs to the file read while it fills, then to the GPU upload until the copy
completes, and only then to the next read. Resident transformer loads use two
16 MiB slots per GPU owner. Reads and uploads overlap on one thread with no
handoff, because the thing waiting for the disk and the thing waiting for the
GPU are two futures on the same executor. With a borrowed runtime, each half
of that pipeline lived under somebody else's policy. The
[async execution chapter](../design/async-execution.md)
walks through it.

**Checkpoints for CPU work.** A CPU kernel is synchronous, so an `await` in
front of one is decoration unless something actually yields. CPU arithmetic
calls [`cooperate()`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/cooperative.rs)
before it borrows storage. It is free while nobody else is ready. It becomes a
real yield when a peer is waiting, after 32 checkpoints, or after about a
millisecond. It cannot interrupt a matrix multiply that is already running.
Cooperative means cooperative.

## Escape hatch one: `nested()`

Owning a runtime is rude if it means you cannot keep yours. Most Rust services
already live in Tokio, so Clumsy's runtime can run
[inside one](../runtime/index.md):

```rust
let tokio_runtime = tokio::runtime::Builder::new_current_thread()
    .enable_all()
    .build()?;
let result = tokio_runtime.block_on(clumsy_runtime::nested(async {
    // Load models, access Clumsy files, or await Tensor work here.
    clumsy_runtime::spawn(async { 42 }).await.unwrap()
}));
assert_eq!(result, 42);
```

`nested` is an ordinary future with nothing Tokio-specific in it. Each time
the outer executor polls it, it runs a bounded batch of Clumsy tasks, services
completions and hands control back. One helper thread per session sleeps in
the OS poller and passes event records across. It never polls your futures and
never touches your buffers.

The project's own server is the first customer. The `clumsy-inference`
executable creates a current-thread Tokio runtime and drives its entry point
through `clumsy_runtime::nested`, and its Hub downloads run on that Tokio
runtime. That is the seat Tokio moved to.

Two limits. The session is `!Send` even when the future inside is `Send`, so
await it from `block_on`'s root or a `LocalSet`. `tokio::spawn` will refuse
it, correctly. And dropping a pending session, through a timeout or a
`select!`, still has to keep kernel-accessed memory alive, so its destructor
drains synchronously and can block.

## Escape hatch two: Rayon

A single-threaded runtime has an obvious hole: CPU-heavy work. Tokenize a
dataset on the runtime thread and everything freezes, GPU polls included. So
[Rayon](https://github.com/rayon-rs/rayon) support is first class here, not a
bolt-on. It is how compute-heavy work gets out of the runtime's way:

- `spawn_rayon(work).await` sends owned work to the Rayon pool and wakes the
  runtime thread when it is done.
- `fork_rayon(len, grain, body).await` forks work into shares, calls the body
  once per share, and does not let go until every running share has returned.

The rule at the border is the same every time: owned `Send` data crosses,
tensors and devices stay home.

Tensor uses the fork itself. A CPU binary operation above its
[fork threshold](../kernels/build-configuration.md#cpu-fork-threshold)
can be forked across Rayon. Every worker runs the same
kernel entry on its own consecutive block of the output, which is the
`Share { index, count }` from episode 1. The tensor never moves. The raw pointers
do, and the `await` suspends meanwhile so the runtime keeps serving. The data
loader takes the same exit for JSONL parsing and tokenization.

One caveat: runtime shutdown does not join the Rayon pool, and raw spawning
does not bound memory. The
[task API](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/rayon_task.rs)
spells out both.

## Why io_uring, honestly

Because I like systems programming, and because I paid for this hardware and
intend to use all of it.

That is the real reason. There is a respectable argument as well:
completion-based I/O with owned buffers has the same shape as a GPU transfer,
so one ownership rule covers both. But I would be lying if I said the argument
came first.

Where it could go is an io_uring and DMA-BUF path from storage straight to
device memory. Today that is a paragraph in the
[runtime design chapter](../design/runtime-and-io.md)
and nothing more: every file read goes through host staging.

## The bill

Same format as last time, in rough order of how much it hurts:

- **One core at 100% while the GPU works.** That is the default completion
  mode when nothing else is runnable. Blocking mode gives the core back and
  takes the responsiveness.
- **Tensors do not cross threads. Ever.** CPU parallelism goes through Rayon
  forks and owned `Send` data. A design that wants to pass tensors between
  worker threads is a different design.
- **Nearly every numerical operation is `async`.** The hello-world really does say
  `(&x * 2.0f32 + 1.0f32).await?`. It is honest about where the waits are. It
  is also `.await?` on every line.
- **Async is not preemption.** A CPU kernel runs to completion inside one
  poll, and not every CPU path has a checkpoint yet.
- **Some uploads still block.** An ordinary CPU-to-GPU `to_device` waits
  synchronously, as do automatic transfers through that path and copies
  between distinct owners on the same
  native backend. `Tensor::from_slice_on` and owned uploads through `HostBuffers`
  already follow the completion mode.
- **io_uring is Linux.** Everywhere else, and on Linux without it, regular
  files take the worker pool and the extra copy. On Windows the host builds
  and the vendor DLLs load, and the GPU execution path is unfinished.
- **Owning a runtime means owning its bugs.** One from the project's own
  notes, which you cannot check either: an idle socket sitting at end-of-file once burned 198 ms of CPU
  during a 200 ms wait, because nothing disarmed it. A borrowed runtime comes
  with years of other people finding those for you. An owned one comes with
  you.
- **Still no benchmarks.** Not for the lock tax, the scheduler or io_uring.
  Numbers get their own post, with methodology, or they do not get posted.

## Where this goes next

Up the stack from here:

- **Episode 3: the autodiff engine.** Forward, reverse and Taylor mode on these
  same thread-bound tensors.
- **Episode 4: `clumsy-inference`.** The local model server, and the reason the
  thread has to keep answering the door.

If you would rather read code than prose, the
[runtime README](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/README.md)
is the short version of this post, and the
[Tokio nesting tests](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/tests/tokio_nesting.rs)
exercise the escape hatch. And if something here turns out harder than it
should be, [open a discussion](https://github.com/Wireless4024/clumsy-tensor/discussions).

---

*Working conditions, continued. The agent found rocmrc. Five days later the
same agent was told to remove it. Monoio got about three weeks and Compio got
about a day. If one of your dependencies ever feels unappreciated, show it
this post.*
