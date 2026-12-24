# Ownership, views, and mutation

A `Tensor` is a shared handle to initialized storage plus a logical layout and
absolute element offset. Device identity belongs to the storage owner; shape and
strides belong to the view. An offset is measured in elements, not bytes.

`tensor.device()` returns a borrowed `DeviceRef`; call `to_owned()` when you need
to keep the `Device`. Downstream matches on either type need a fallback arm,
even in CPU-only builds.

| Operation | Data ownership |
| --- | --- |
| `clone()` | Shares the tensor and numerical storage. |
| `reshape`, `permute`, `broadcast_as`, `narrow` | Supported logical views; no independent numerical copy. |
| `view(layout, offset)` | Checked absolute storage view, not a semantic reshape. |
| `contiguous()` | Reuses a contiguous view; otherwise materializes logical order. |
| `copy()` | Independent dense values, with a copy adjoint when tracked. |
| `detach()` | Shares values but removes graph connectivity. |
| `TensorMut::copy(&value)` | Independent mutable values without history. |

Equal element counts are required for reshape, and each view must fit the
addressable storage span. Broadcast axes can have zero strides. Empty dimensions
are valid; they do not waive shape, dtype, or owner checks.

To count storage held by multiple views, use `memory::retained_bytes([&x, &view])?`.
It counts each root allocation once, even for a narrow view. To save only the
logical dense values, use [`bytes::to_le_bytes(&view).await?`](../runtime/transfers.md).

## CPU access

`as_slice::<T>()` returns `TensorRead<T>`, a guard dereferencing to `[T]`, for
compatible contiguous CPU values. It checks the dtype. Hold the guard through the
use of its slice. The guard supports `AsRef<[T]>`, indexing, iteration and
`to_vec`; pass `&guard` where a borrowed slice is needed. A Tensor clone does not
block writes, but a live read guard does;
conflicting access returns `StorageBorrow` rather than relying on reference-count
uniqueness.

GPU `Display` and `Debug` show dtype, shape and device metadata without reading
values or waiting for completion. To display values, explicitly await
`tensor.to_device(&Device::Cpu)` first. CPU formatting reads already-local data.

CPU DECIMAL128 and DECIMAL512 tensors print exact decimal values, including in
scalar and short-vector `Debug`. Formatting uses the scalar decimal formatter,
preserving every stored coefficient digit without converting through F64.
For example, a coefficient of `12345` and scale `2` prints as `123.45`.
Each nonzero value uses plain notation when its adjusted base-ten exponent is
between -4 and 8 inclusive, and exact scientific notation otherwise; even the
I32 scale endpoints therefore have bounded output. Zero prints as `0`.
As with scalar BigDecimal formatting, precision flags such as `.2` do not round
or truncate digits. Scalar `Debug` and the exact checkpoint codecs retain their
coefficient/scale representation. Other BigDecimal widths are not yet dispatched
by Tensor formatting.

## Explicit writable handles

`TensorMut` wraps ordinary storage. Cloning it or calling `to_tensor` shares the
values. `as_tensor` borrows that readable handle, `to_tensor` clones it, and
`into_tensor` consumes this writable handle without copying data. `set`,
`add_assign`, and `fill` preserve destination allocation identity.
Exact self-assignment is a no-op; other overlapping source/destination layouts
require an explicit independent source copy. In-place accumulation is supported
for BF16, F32, F64, DECIMAL128 and DECIMAL512; exact self-add doubles the values. Mixed-owner `set`/`add_assign`
require automatic-transfer permission and move only the source, never the destination.
CPU, CUDA and HIP accumulation update the destination directly. WGPU can
do the same for disjoint sources with flat or inline axes. Dynamic devices
use an independent Add and copy it back for exact self-add, external axes
or an unavailable accumulation entry.
DECIMAL128 and DECIMAL512 accumulate on the CPU only. The short-lived storage borrow protects actual slice access,
not the lifetime of every readable handle.

Mutation is not a differentiable optimizer step. Finish backward before changing
values saved by its forward graph. There is no automatic saved-value versioning
or implicit copy-on-write. See [autograd](autograd.md).

## Read-only storage

Shared-region backing stays read-only for every alias, including detached and
permuted views. `TensorMut::copy` explicitly materializes writable values;
disabling gradient tracking alone does not change storage permissions.

## Copies between execution owners

`to_device` preserves the view's strides and absolute offset by copying its backing
range, not necessarily just its visible logical values. An independent `copy()`
first packs logical order when a smaller transfer is required.

See [transfers](../runtime/transfers.md) for strict versus automatic movement.
Implementation: `clumsy-tensor/src/tensor.rs`, `storage.rs`, and `tensor_mut.rs`.
