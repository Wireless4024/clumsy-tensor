# Memory, RawTensor and Tensor

Memory describes how values are accessed. RawTensor adds layout and traversal;
Tensor adds initialized storage, a concrete execution owner and optional
differentiation. Keeping these responsibilities separate lets a shared kernel
use target-specific access without taking on the whole application runtime.

## Memory is the access and lowering boundary

Native `*const T` and `*mut T` already implement `Memory<T>`. The abstraction also
lets a caller carry information that a generic address does not express.
`Global` adds an explicit global-memory promise, so GPU lowering can select
global-qualified accesses. A native pointer remains generic and may, for
example, name shared memory.

`Memory<T>` carries the storage element type, access permission and address
representation. Its methods give the backend a place to select the appropriate
instructions while keeping the algorithm's access interface the same. The trait
requires `Copy`; handles describe storage without owning it.

| Memory implementation | How access is represented |
| --- | --- |
| CPU pointers and `Global` | Native pointer reads and writes. |
| Native GPU pointers | Generic pointer addressing; wrapping in `Global` adds the global-memory contract. |
| CPU scratch arrays | Caller-owned stack storage accessed through a raw pointer or `Global`; no bounds or initialization tracking. |
| CUDA `Global` / `SharedMemory` | Global addresses or compact shared-memory addresses, with the corresponding load/store instructions. |
| HIP global / shared memory | Annotations and address spaces consumed by AMDGPU lowering. |

The public interface favors values over references. A decoded value from
compressed storage need not exist as an addressable scalar in that storage.
Returning a value also keeps the access operation visible to target-specific
lowering.

For new generic memory interfaces, prefer a `Memory` handle where possible.
Use `get` and `set` for ordinary element access:

```rust
use clumsy_compute::memory::{Global, Memory};

let mut values = [1u32, 2, 3, 4];
let memory = Global::from(&mut values);
unsafe {
    let value = memory.get(1);
    memory.set(1, value + 10);
}
```

A plain integer offset counts stored elements. `RelativeOffset::Bytes` makes
byte addressing explicit. These helpers leave the handle's cursor unchanged and
use the backend's default value I/O. Lower-level `load` and `store` remain useful
for transfers with an explicitly chosen value width.

### Keep relative index math narrow

`RelativeOffset::Elements32` and `Bytes32` let relative offset calculations stay
in `u32` when that range is sufficient:

```rust
use clumsy_compute::memory::RelativeOffset;

let index: u32 = 3;
let stride: u32 = 4;
let offset = RelativeOffset::Elements32(index) * stride;
```

Multiplication by `u32` keeps the narrow variant and uses 32-bit wrapping
arithmetic. Multiplication by `usize` promotes it to the corresponding wide
variant. The aim is to avoid unnecessary 64-bit index work on the GPU while
retaining an explicit choice of units and width.

This does not shrink the physical device address to 32 bits. Applying the
offset to a handle can widen it for final addressing. The unsafe caller still
establishes the valid extent; wrapping is not a bounds check.

### Access is separate from ownership

Copying a Memory handle does not own an allocation or prove a region is in bounds.
Unsafe callers establish lifetime, initialization, alignment, access permission
and race freedom. A cooperative algorithm can receive static or launch-sized
scratch in a [scoped callback](../kernels/memory.md#cooperative-scratch-storage);
CPU execution supplies aligned stack storage for the duration of the call.
`SharedMemory`, `shared_memory!` declarations and `LaunchShared::view()` are
GPU-only; the launch or static GPU declaration supplies their backing. A shader
build has the static declaration alone.

`MemoryInfo` supplies object-safe metadata for host-side planning over different
handle types. Actual typed value I/O remains statically dispatched through
`Memory<T>`. A heterogeneous metadata check therefore need not put a trait-object
call in the device load/store path.

The [trait and backends](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory.rs)
and [memory guide](../kernels/memory.md) describe the exact access contracts.
The [intrinsic guide](../kernels/intrinsics.md) explains the lower instruction
bindings. Some accesses use linked LLVM IR helpers, such as the scoped atomics
and the NVPTX L2 hints whose assembly states its memory effects, or a dedicated
lowering bridge; they do not all pass through one intrinsic wrapper. On NVPTX,
only the `shared_memory!` declaration and the launch-bounds marker use direct
`asm!`.

## RawTensor, operations and managed Tensor

`RawTensor` combines a memory handle with an element-strided layout. It lets a
shared traversal turn a logical index into an access through `Memory`. It does
not allocate a Tensor or decide model placement. Byte-layout helpers separately
describe physical regions such as shared-memory tiles; their units should not
be confused with element strides.

The managed `Tensor` adds the information needed by an application: initialized
storage, a concrete execution owner, checked shape/stride/offset metadata and
optional differentiation state. Views can share backing storage while having
different metadata. An explicit copy gives independent values. This lets kernel
code work with a small layout/access abstraction while the Tensor layer enforces
the storage contract around it.

Arithmetic is another separate part. A `BinaryOp` describes an operation on
values; traversal decides which values it sees, and native exports describe the
entry ABI and supported signatures. Derivative rules describe the local
mathematics, while the Tensor differentiation engine handles graph dependencies,
broadcast reduction and accumulation.

For a concrete source path, follow the shared binary kernel:

1. [Exports](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/binary/src/exports.rs)
   select the operation and supported scalar signature.
2. [Argument mapping](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/binary/src/mapping.rs)
   constructs typed memory/layout views.
3. [RawTensor traversal](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/raw_tensor.rs)
   selects logical elements.
4. [Scalar operations](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops.rs)
   load values, apply the arithmetic and store the result through `Memory`.

This separation makes it possible to reuse a numerical rule at scalar, kernel
and Tensor levels. It does not automatically provide every native export,
packet implementation or derivative order for a new operation. Those are
explicit capabilities, checked by the relevant layer.

Continue with [scalar operations](../kernels/scalar-operations.md),
[custom Tensor operations](../tensors/custom-operations.md) and
[derivative transforms](../tensors/derivative-transforms.md).
The [graph design](graphs.md) distinguishes differentiation from model capture
and native launch replay.
For compact and multiword representations, continue with
[datatypes and encoded storage](datatypes.md).

[All design chapters](index.md).
