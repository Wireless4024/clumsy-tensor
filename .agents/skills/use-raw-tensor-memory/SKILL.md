---
name: use-raw-tensor-memory
description: >-
  Use clumsy-compute Memory, RawTensor and layout surfaces in low-level algorithms
  or public APIs. Use for get/set element access, pointer replacement, strided
  traversal, scratch, alignment, aliasing and compile-target load/store lowering.
---

# Use Memory and RawTensor with explicit access contracts

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Identify whether the task concerns element access, memory
permissions, logical layout or traversal. For access questions, start with the
relevant [Memory](../../../clumsy-compute/src/memory.rs) contract and use the
[memory guide](../../../docs/src/kernels/memory.md) for context. For layout or
traversal, start with [RawTensor](../../../clumsy-compute/src/raw_tensor.rs) and
the relevant [raw Tensor guide](../../../docs/src/kernels/raw-tensors.md) section.
Use [use-clumsy-tensor](../use-clumsy-tensor/SKILL.md) when allocation ownership,
runtime device dispatch or autograd is the consumer's need.

## Choose the smallest sufficient surface

| Need | Surface and owner |
| --- | --- |
| Typed memory access with backend lowering | `Memory<T>`, `MemoryValue`, access bounds and `MemoryCapabilities` in `memory.rs` |
| Native/global storage view | `Global<T>` or supported native pointer implementations; keep the allocation owner elsewhere |
| Cooperative CPU/CUDA/HIP scratch | `with_workgroup_scratch!` for static regions or `LaunchShared::with_scratch` for launch-sized regions |
| GPU shared-memory view | [memory/shared.rs](../../../clumsy-compute/src/memory/shared.rs) |
| Logical indexing and traversal | `RawTensor<T,L,M>`, backed by a `Memory<T>` and element layout |
| Element-stride metadata | [element.rs](../../../clumsy-compute/src/element.rs), [layout.rs](../../../clumsy-compute/src/layout.rs) and [dynamic.rs](../../../clumsy-compute/src/dynamic.rs) |
| Tensor views over a shared domain | [RawTensorCollection](../../../clumsy-compute/src/raw_tensor/collection.rs) |
| Apply a unary operation to a strided input with contiguous output | [`RawTensor::map`](../../../clumsy-compute/src/raw_tensor.rs) |

Prefer a generic `Memory<T>` handle in public low-level APIs where it expresses
the algorithm's requirements. Add `Access: Writable` only for destinations;
preserve needed capability/alignment checks. This lets the compile target and
handle choose IO lowering without imposing a raw-pointer representation.
Use pointers where an ABI or algorithm actually requires them; some experimental
descriptor-backed handles cannot provide a raw pointer.

`Memory<T>` requires `Copy`, without universal `Send` or `Sync` bounds.
Every handle is nonowning; copying a handle aliases storage without extending its lifetime.
Read/write permission is not exclusive ownership. A RawTensor descriptor does
not validate initialized extent, encodings, alignment, nonoverlap or synchronization.
Keep the allocation alive and establish the actual access contract before unsafe IO.

## Prefer get/set for one stored element

The current trait already provides:

```rust
unsafe fn get(&self, offset: impl Into<RelativeOffset>) -> T
where T: MemoryValue;

unsafe fn set(&self, offset: impl Into<RelativeOffset>, value: T)
where T: MemoryValue, Self::Access: Writable;
```

A `usize` offset counts stored `T` elements from the current cursor.
Use `RelativeOffset::Bytes` or `Bytes32` for bytes; `Elements32` makes a
32-bit element offset explicit. Access leaves the cursor unchanged and returns
an owned value.

```rust
use clumsy_compute::memory::{Global, Memory, RelativeOffset};

let mut values = [10u32, 20, 30];
let memory = Global::from(&mut values);
// The local initialized array stays alive; these accesses are in bounds,
// aligned for u32, and have no competing references or concurrent accesses.
unsafe {
    memory.set(1, 7);
    assert_eq!(memory.get(1), 7);
    assert_eq!(memory.get(RelativeOffset::Bytes(4)), 7);
}
```

Use this spelling for single-element accesses.
`get/set` transfer stored `T`; packet or other transfer types still use the
appropriate explicit load/store methods. Do not mechanically replace a
`load::<V>` with `get` when `V` differs from the handle's `T`.

CPU default IO uses unaligned access when the backend supports it; GPU default
IO requires alignment. A byte offset or cast does not restore alignment or
authorize access. `cast<U>` changes interpretation and element-offset units,
without converting values. Loads return values, not references into storage.
`MemoryValue` is an unsafe transport contract, not every `Copy` type.
For aligned IO, check [`memory::alignment::<V>()`](../../../clumsy-compute/src/memory.rs)
for the transfer type. A 16-byte packet requires 16-byte alignment, but a
`Complex<f64>` scalar needs only component alignment.

For shared CPU/CUDA/HIP bodies use the [cooperative scratch declarations](../../../docs/src/kernels/memory.md#cooperative-scratch-storage).
Use one backing handle when phases deliberately reinterpret or reuse the same
region. Keep derived views within the callback. Use `shared_memory!` directly
for shader workgroup storage; shaders do not support launch-sized declarations.
A shader build must prove each workgroup index nonnegative: state the bound of
one it cannot with [`memory::bounded`](../../../docs/src/backends/spirv.md#reusing-arguments-and-byte-offsets).
Raw handles do not check bounds or initialization; preserve valid extents, canaries
and initialize-before-read coverage when adapting CPU reference tests.

## Preserve logical layout and traversal rules

`RawTensor` stores a handle and layout without allocating or selecting a runtime
backend. Its layout offsets are relative to that effective handle position.
Use `read/write` for its unsafe logical linear indexing; `Memory::get/set`
use physical relative offsets and do not decode a Tensor layout.

For elementwise work, follow the existing `map`, `map2`, `map3` or
destination-writing `*_into` paths. Operations own scalar/packet math;
RawTensor owns indexing, IO and worker distribution.
Prepare the required shared shapes and broadcast strides before raw mapping.
CPU runs its reference traversal; GPU targets use their grid-stride workers.
Packet IO needs its whole-run alignment/width proof; scalar IO handles other cases.

Keep output disjoint from inputs where the mapper requires it; overlapping
read-only inputs are a different case. Give each worker exclusive scratch.
Do not infer bounds or race freedom from a successful descriptor construction,
an empty result or a device assertion.
`Memory::copy_to` is a synchronous nonoverlapping copy, with no work distribution,
peer synchronization or stream submission; use the existing higher-level transfer
owner when that is the requested operation.

## Check the contract being changed

```sh
cargo test --locked -p clumsy-compute --features alloc \
  --test memory --test raw_tensor
```

Inspect [memory.rs tests](../../../clumsy-compute/tests/memory.rs) for offset
units and permissions, [raw_tensor.rs tests](../../../clumsy-compute/tests/raw_tensor.rs)
for layout-aware traversal, and
[memory capabilities](../../../clumsy-compute/tests/memory_capabilities.rs)
for supported backend operations. Select further mapping, indexing or scratch
tests only when that surface changes.

For GPU claims, use [build-and-verify](../build-and-verify/SKILL.md).
Report element/byte units, stored and transferred types, layout, access
permissions, lifetime/alias assumptions and the backend actually exercised.
