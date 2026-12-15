# Memory handles and layouts

Use `Memory<T>` to pass typed, nonowning storage views into shared CPU/GPU
algorithms. The handle supplies access and addressing; the caller supplies live
backing, valid values, alignment and synchronization. The
[`Memory` API][memory] is the canonical contract for each unsafe operation.

## Handles and units

| Handle | Use |
| --- | --- |
| `Global<T, A>` | A CPU pointer or a promise of GPU global address space |
| Native `*const T` / `*mut T` | Generic pointer addressing, including GPU pointers whose space is not known |
| `SharedMemory<T, A>` | GPU workgroup storage from static or launch-sized backing |
| `LaunchShared<T>` | A region descriptor for launch-sized shared storage; `view()` is GPU-only |

Handles are copyable views, not owners or borrows. Offset, cast and permission
views do not extend a lifetime or establish exclusivity. `read_only()` drops
write permission; the unsafe `read_write()` upgrade does not make backing
writable or disjoint. That upgrade is available only for ordinary `ReadOnly`
and `ReadWrite` access.

For an input that remains unchanged during its operation, explicitly construct
`Global<T, NoAlias>`. It stays read-only and copyable; offsets, pointee casts and
`read_only()` preserve its stronger contract. It has no typed conversion to an
ordinary permission. Raw extraction remains available and retains the caller's
obligation. The [`NoAlias` contract][memory] defines the invocation boundary,
including device completion for asynchronous work.
The marker carries this promise through generic memory code. With the optional
native LLVM pass, CUDA/HIP loads describe the protected read-access set within the
executing kernel. This creates no Rust reference or allocation-wide borrow.
Ordinary raw accesses, atomics and asynchronous copies remain conservative;
CPU and shader code generation is unchanged. Constructing a handle does not
permanently tag storage. Builds without the plugin use ordinary loads and retain
the same access contract. The build tool enables the compiler capability only
when it also loads the pass; normal Cargo builds need no plugin.

```rust
use clumsy_compute::memory::{Global, Memory, NoAlias};

let values = [1u32, 2, 3, 4];
// The operation only reads this unchanged input.
let input = unsafe { Global::<_, NoAlias>::new_noalias(values.as_ptr()) };
let next = input.offset_elements(1).read_only();
assert_eq!(unsafe { next.get(0) }, 2);
```

`get(index)`, `set(index, value)` and `offset_elements` count stored `T`
elements. `offset_bytes` and `RelativeOffset::Bytes` count bytes. Casting a
view changes the element unit. A generic `load<V>` changes the transferred
representation, not the handle's offset unit. Check the API's address-range
limits before composing offsets.

### Cooperative scratch storage

For fixed-size scratch shared by a CPU, CUDA, HIP and shader algorithm,
declare the regions together and use their handles inside the callback. A
shader declares each region as
[workgroup memory](../backends/spirv.md#workgroup-memory-and-barriers),
with the value widths that section lists:

```rust
use clumsy_compute::{memory::Memory, with_workgroup_scratch};

with_workgroup_scratch!(|words: [u32; 8]| {
    // A single worker writes and then reads its own element.
    unsafe {
        words.set(0, 7);
        assert_eq!(words.get(0), 7);
    }
});
```

For launch-sized storage, call `region.with_scratch::<CAP>(body)` on
the `LaunchShared` descriptor instead. `CAP` is the CPU capacity in elements.
On SPIR-V this requires a [fixed region](../backends/spirv.md#workgroup-memory-and-barriers).
Both forms keep CPU backing alive through the callback; neither initializes
the contents or supplies a peer barrier. Do not retain the handles. CPU
execution does not simulate concurrent GPU threads or prove synchronization.

## Compile-time capabilities and object-safe `MemoryInfo`

Use `Memory::CAPABILITIES` when generic code needs a particular operation.
Unsupported default operations can panic; a raw pointer is not required for
every memory implementation. `MemoryInfo` exposes dynamic capabilities,
alignment, optional dtype and element layout without erasing the concrete
handle used for IO.

`Memory::packet_offset` reports the byte phase within a power-of-two packet.
Native pointer adapters derive it from their current address; logical shader
views use their resource-relative offset. Pointerless adapters may report
`None`. Packet phase does not strengthen physical alignment guarantees.

This is element metadata, not tensor shape, strides or ownership. An absent
dtype does not identify equivalent representations. See [raw tensors](raw-tensors.md)
for logical layouts and [layout adapters][layout] for byte maps, tiles and swizzles.

## IO and representation

All IO remains unsafe. Establish the full readable/writable extent, initialized
representations, backend alignment and absence of conflicting access before
calling it. CPU default access uses unaligned IO where supported; GPU defaults
use aligned IO. Explicit unaligned operations have their own capability and
physical-range requirements.

`MemoryValue` describes supported padding-free transfer representations. It
does not make every bit pattern valid, and it does not enable zero-sized IO.
Loads return values rather than references into backing storage. In particular,
`load_unaligned_spanning` can read every aligned four-byte word overlapping
the value: pad staged buffers where required.

The method rustdoc in [memory.rs][memory] owns transfer widths, alignment and
subword rules. [CUDA IO][device] and [AMD IO][amdgpu-memory] own target-specific
implementations.

## Copies and completion

| Operation | Caller-visible behavior |
| --- | --- |
| `source.copy_to(&destination, elements)` | Synchronous, non-overlapping copy of stored `T` values; no allocation, work distribution or peer barrier |
| Asynchronous copy plus `CpAsync` | Separate issue, commit and completion steps; supported CUDA global-to-shared paths can overlap work |
| `Completion` guard | Waits on drop; owns neither storage nor a peer-thread barrier |

For `copy_to`, the source must be initialized and readable and the destination
writable for the whole extent; the regions must be disjoint. Empty copies
access neither handle. Use `Memory::copy_to` with native pointers to avoid
selecting their inherent pointer method.

CPU, AMD and older CUDA copy backends are synchronous. Native pointers do not
supply the global-space promise needed for CUDA's asynchronous path. Async
backing must remain valid until completion even if a guard is forgotten.
Commit and wait on the issuing thread, then synchronize peers separately.
Zero-fill is a byte operation; it need not produce numeric zero for every
representation.

See [copy completion][completion] for group limits and partial waits, and
[cooperative copies](subgroup.md) for distributing work across lanes.

## Launch-sized shared memory

Lay out dynamic regions with `LaunchShared::first`, then `after`, and request
at least the last region's `end()` as the launch's dynamic shared bytes.
[LaunchShared][launch] owns alignment, overflow and view-safety checks.
The device cannot verify that the host supplied enough storage.

Static [`shared_memory!` declarations][shared] are GPU-only. Dynamic `view()`
backing is CUDA/HIP-only; `LaunchShared` layout descriptors are also usable on CPU. Shared
bytes are uninitialized and workgroup-local; neither form creates a
barrier. Repeated use of one static site and shape aliases the same storage.
AMD static declarations require the HSA pass plugin described in the
[HIP guide](../backends/hip.md#toolchain-details). A shader build takes static
declarations only, packed into U32 words; see
[workgroup memory](../backends/spirv.md#workgroup-memory-and-barriers).

On CPU, use separate live arrays or one suitably aligned backing allocation
with the same region offsets. Distinct scratch regions must remain disjoint,
and views for one region must refer to the same backing.

## Atomics and fences

Choose both an ordering and a `Scope` (`Workgroup`, `Device` or `System`).
Atomic operations use the handle's element type; cast the handle explicitly
to select another width. They still require live, initialized, aligned storage
and no conflicting non-atomic access. A fence orders access; it supplies no
ownership or completion of unrelated work.

Numerical behavior is target-specific near subnormals: PTX global-memory F32
atomic addition flushes subnormal inputs/results, while PTX shared-memory F32
addition retains them. The CPU and AMD add floating-point values through
compare-swap loops with ordinary F32 addition, which retains subnormals on the
CPU and on gfx1201 (the processors checked).
[Atomic API contracts][memory], [scoped NVPTX and AMDGPU atomics][atomic]
(generated [IR leaves][atomic-ir]), [CPU atomics][native-atomic] and
[shader atomics][spirv-atomic] own supported operations and ordering details.
The shader target supplies four-byte load, store and read-modify-write only,
and its WGSL form is always relaxed; see the
[shader guide](../backends/spirv.md#atomics).

With the AMD pass plugin, atomic backing must be device-local. Fine-grained
coherent host memory and peer memory are excluded; see the
[HIP correctness requirement](../backends/hip.md#toolchain-details).

## Cooperative copy composition

[Tile views][tile] and [staged copy composition][staged] combine addressing,
copy issue and shared storage. Keep producer, completion and consumer phases
explicit. Reusing a scratch region requires the previous consumers to finish;
a CPU pass alone cannot establish those cross-thread conditions.

[memory]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory.rs
[layout]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/layout.rs
[device]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory/device.rs
[amdgpu-memory]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory/amdgpu.rs
[completion]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory/completion.rs
[launch]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory/launch.rs
[shared]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory/shared.rs
[atomic]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory/atomic.rs
[atomic-ir]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/build/atomic_ir.rs
[native-atomic]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory/native_atomic.rs
[spirv-atomic]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory/spirv_atomic.rs
[tile]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory/tile.rs
[staged]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory/staged.rs
