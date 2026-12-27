# Native resources and ownership

`clumsy-gpu-driver` owns CUDA/HIP resources through shared `Device<B>`, `Stream<B>`,
`Allocation<B>`, `Buffer<B, T>`, `BufferView`, `Event<B>`, and `Module<B>` types.
The sealed backend implementations supply native leaves. Owners are local `Rc`
values, not `Send` or `Sync`; GPU resources do not move to file workers.

Tensor's `Dynamic` owner uses the separate typed
[backend SDK](../backends/dynamic.md). It retains local erased devices, buffers,
modules and dispatches; the provider adapter recovers its concrete types during
preparation. Native CPU/CUDA/HIP dispatch keeps its concrete representation.

An erased handle preserves lifetime, not permission to access Tensor storage.
Tensor keeps readable inputs and exclusively writable outputs borrowed while
preparing and running a command. Preparation can run tuning trials under those
same grants. Retained prepared dispatches keep the resources and module alive;
replay does not rediscover provider names or downcast buffers again.

## Buffers and streams

An allocation retains its original byte extent, stream, and allocation/free policy.
Slices and reinterpretations share that owner; borrowed views avoid another
reference-count increment. Reinterpretation checks alignment and extent but
remains unsafe because the new element type must have valid representations.
Uninitialized allocation is unsafe. Zero-sized elements and overflowing extents
are rejected; empty byte extents are supported.

A buffer belongs to one stream. Another stream or execution owner is rejected,
even on the same physical ordinal. Native event waits order work but do not
silently transfer ownership. Raw kernel and graph calls keep their pointer,
initialization, and lifetime obligations.

## Host copies and completion

Borrowed host copies use owned staging and complete before returning. Explicit
owned transfers can reuse registered host buffers; their completion retains the
source/destination through actual GPU use. See [file I/O](file-io.md) and
[completion](completion.md).

HIP's ordinary allocation policy is synchronous. CUDA can select stream-ordered
allocation when supported. Existing allocations keep their original free policy.
The term `alloc_async` refers to the native allocator, not a Rust Future.

`memory_info` reports raw free/total bytes. `allocation_pool_memory` separately
reports reserved/used backing in the current pool for stream-ordered owners;
synchronous owners return no pool credit. Queries do not synchronize pending
frees or alter retention. Tensor combines these snapshots with requirements for
[persistent allocation preflight](../models/resource-preflight.md).

Dynamic owners can report [free and total bytes](../backends/dynamic.md#capacity-and-allocation-errors)
but receive no native pool credit. `Device::selector()` remains native-only.

Destructors bind the retained owner and establish safe release ordering. Failed
cleanup is reported and uncertain resources are retained rather than reset or
freed optimistically. No destructor resets the process's primary GPU context.

## Runtime-owned teardown

`clumsy_runtime::register_teardown` enrolls an `Rc` implementing `Teardown` in
the current runtime invocation. Registration coalesces repeated use of the same
resource. The registry owns accepted native completion independently of task
cancellation and checks retired resources during ordinary scheduler turns.
When the root exits, it finishes all registered work, including cleanup created
by root, child and resource destructors. Callbacks and final destruction stay on
the execution thread and run outside registry borrows.

Normal `nested(...).await` exit calls nonblocking `poll_finish`; synchronous
`block_on` exit and cancellation of a pending nested wrapper call
`finish_blocking`. Both paths share completion state, so completed cleanup skips
the wait in the final-drop fallback. Cleanup cannot depend on cancelled tasks,
timers or new Clumsy I/O. It must drive its own native completion and arrange
wakes while pending. The registry retains an owner if finishing fails or panics,
instead of releasing resources without a terminal completion proof.
After a successful drain, `Teardown::take_work_error` can report a failure of
the work itself. The runtime reports that error but releases its reference:
the work has finished, even if it failed.

In a browser, normal async exit waits for the [WebGPU queue](../backends/wgpu.md#browser-webgpu).
Cancellation cannot block the event loop. WebGPU owns submitted resources and
does not borrow WASM memory, so those commands may finish after cancellation.

Finishing work does not destroy an application-owned resource returned by the
root. A resource reused in another invocation must enroll again; outside any
invocation registration returns `false`. Resource Drop must provide its own
synchronous safety barrier for that case. The [WGPU backend](../backends/wgpu.md)
uses this registry; CUDA/HIP retain their existing completion ownership.
The detailed contract belongs to
[`Teardown`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/teardown.rs).

## Modules and images

`Module::load` accepts `Cow<'static, [u8]>`-compatible image storage: static slices
can be borrowed and owned vectors moved. The image remains retained until native
unload. `image()` borrows the bytes for inspection.

`Module::load_from` moves a mutable Cow only after successful loading, leaving it
empty. A failure preserves the input so the caller need not make a backup copy.
Neither API validates arbitrary executable code as safe; the caller must satisfy
the module's unsafe execution contract. Vendor-internal copying is not excluded.

Kernel catalogues, ABI validation, compilation, and launch planning remain in
`clumsy-kernels`; byte-resource ownership is not a model or numerical catalogue.
See [launch policies](../kernels/launch.md).

Dynamic kernel preparation loads the selected module and retains it with the
prepared command. `Device::preload` remains a native-cache API and rejects
Dynamic; equal names on direct module descriptions do not make their artifacts
interchangeable.

## Discovery and profiling

`DeviceInfo<S>` and `DeviceListing<S>` use caller-defined selector types. Listing
native ordinals and names does not construct per-layer contexts or load modules.
The Tensor-level selector combines these records with CPU selection.

Host ranges, marks, and independently ending spans are annotations, not GPU timers.
Do not keep a thread-stack range across suspension. See [profiling](../development/profiling.md).
