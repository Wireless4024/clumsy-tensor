# Fixed-layout owner caches

Fixed-layout caches reuse control-block allocations, independently of numerical
TensorPool backing. Their final-release and thread-local lifetime rules must hold
even when a weak owner survives the last strong owner.

## Declare an allocator and its alias

```rust
#![feature(allocator_api)]
use clumsy_tensor::tls_pool;

tls_pool!(SharedBytes, SharedBytesAlloc = Rc<[u8; 13]>);
tls_pool!(OwnedBytes, OwnedBytesAlloc = Box<[u8; 13]>);

let shared = SharedBytes::new_in([1; 13], SharedBytesAlloc);
let clone = shared.clone();
assert_eq!(*clone, [1; 13]);
let owned = OwnedBytes::new_in([2; 13], OwnedBytesAlloc);
assert_eq!(*owned, [2; 13]);
```

The aliases are `Rc<[u8; 13], SharedBytesAlloc>` and
`Box<[u8; 13], OwnedBytesAlloc>`. Explicit names avoid inventing identifiers from
arbitrary qualified or generic type expressions. `pub` and `pub(crate)` visibility
are accepted before the alias name and apply to both generated names. Each
invocation creates its own queue, even if another invocation names the same type.

Use `new_in(value, AllocatorName)`. A type alias does not redirect the standard
`new` constructor, and the generated type remains the standard Rc or Box, not a
wrapper with different lifetime semantics. Downstream crates using these nightly
allocator APIs must enable `allocator_api`; Clumsy already uses the pinned nightly.

## Allocation layout, not handle size

For `Box<T>`, the expected allocation is `Layout::new::<T>()`.
For `Rc<T>`, it is the reference-count header followed by T, using
`Layout::extend` and `pad_to_align` exactly as in the pinned standard library.
The header mirror retains `repr(C, align(2))` and two `Cell<usize>` counters.
It is used for layout arithmetic only: no Rc pointer is reconstructed or its
private fields read through the mirror.

Do not substitute `size_of::<Rc<T>>()`, `size_of::<T>()`, or a fixed added byte
count. An over-aligned T can require padding between the counters and value.
The actual layout received by `Allocator::allocate` is checked before a cached
slot is removed. A compiler change producing a different Rc layout returns
`AllocError`; update the isolated layout helper and its tests on toolchain changes.

The declaration enforces that the contained value is Sized, even when the alias
is never instantiated:

```compile_fail
#![feature(allocator_api)]
clumsy_tensor::tls_pool!(Bad, BadAlloc = Rc<[u8]>);
```

```compile_fail
#![feature(allocator_api)]
clumsy_tensor::tls_pool!(Bad, BadAlloc = Box<dyn core::fmt::Debug>);
```

Only the outer allocation is interpreted. `Box<Rc<T>>` allocates space for an Rc
handle; it does not allocate the separate pointee behind that Rc. Box zero-sized
values require no allocation. An Rc containing a zero-sized value still owns its
reference-count block. Tests use actual Rc/Box constructors for both cases.

An already allocated sized Rc/Box may be unsized normally while retaining its
original allocator, for example coercing `Rc<[u8; 13], A>` to
`Rc<dyn Debug, A>`. This does not turn A into an allocator for arbitrary dynamic
layouts. Fresh requests of a different layout are rejected.

## Lifetime and reuse

A Box runs its value's destructor and destroys the fields before passing its
unused allocation to the cache. For Rc, the last strong owner destroys the value,
but the allocation is not returned until the last Weak has also released it.
Only the allocator callback recycles memory; `T::drop` never does so directly.

```rust
#![feature(allocator_api)]
clumsy_tensor::tls_pool!(Shared, SharedAlloc = Rc<u64>);
SharedAlloc::clear();
let value = Shared::new_in(7, SharedAlloc);
let weak = Shared::downgrade(&value);
drop(value);
assert!(weak.upgrade().is_none());
assert_eq!(SharedAlloc::cached_blocks(), 0);
drop(weak);
assert_eq!(SharedAlloc::cached_blocks(), 1);
```

Caches do not retain TensorIds, graph parents, live Weak values, CUDA devices, or
initialized user objects. Reissued addresses do not imply identical tensor or
graph identity. `make_mut`, `new_cyclic_in`, cloning, weak dissociation, and standard
Rc/Box coercions continue to use the standard library implementations.

## Queue behavior and controls

Each declaration has one `VecDeque<NonNull<u8>>`, holding only unused Global
allocations of its exact layout. This is not a queue per stored dtype or a map of
arbitrary layouts. The pointer queue reserves room on first return; warm pop/push
and constructing a new object in an available slot do not call Global.

| Allocator member | Meaning |
|---|---|
| `LAYOUT` | Exact expected heap allocation layout |
| `LIMIT` | 512 idle slots for this declaration on each thread |
| `set_enabled(bool)` | Toggle this queue; disabling drains idle slots |
| `is_enabled()` | Current-thread state, false if TLS is unavailable |
| `cached_blocks()` | Current idle slot count, excluding live allocations |
| `clear()` | Drain idle slots and queue capacity without disabling future reuse |

The bound is **per declaration**, not 512 aggregated across an application. Each
queue retains at most `512 * LAYOUT.size()` bytes in freed slots plus its bounded
pointer-array storage. Live allocations are not limited. A full queue returns
additional slots to Global rather than evicting live values.

Reentrant access, reservation failure, disabled caching, or unavailable TLS during
thread teardown falls back to Global. Clearing a queue never invalidates live
objects. TLS destruction drains cached memory. A Send Box may move to another
thread; the raw allocation can be deallocated there through the same allocator
contract. Rc itself remains non-Send.

Layout mismatches are not normal cache misses. Allocation returns `AllocError`
before accessing the queue, including when caching is disabled. Invalid unsafe
deallocation aborts rather than unwinding. Allocator callbacks must not panic;
the standard library's no-unwind requirement is distinct from ordinary allocation
failure. Grow/shrink requests outside the fixed layout fail without invalidating
the original allocation. `allocate_zeroed` still zeroes recycled memory.

## Installed Tensor caches

The runtime uses the macro for these four fixed allocations:

| Allocation | Cached memory |
|---|---|
| `Rc<TensorInner>` | Tensor/view header plus Rc counters |
| `Rc<Storage>` | Shared storage owner plus Rc counters |
| `Box<Backprop>` | Fixed graph-node body |
| `Box<PooledAllocation>` | Existing payload-pool return record, named `PoolCache` |

The contained `TensorInner`, Storage, and Backprop layouts and pointer-sized
handles are unchanged. In the supported 64-bit CPU build, Storage remains 40 bytes.
Untracked tensors still have no Backprop allocation or TensorId. Numerical values
are always initialized by the existing constructors and writers.

`clumsy_tensor::cache::{set_enabled, clear, cached_blocks}` controls or counts the
installed queues on the calling thread. These controls do not visit user-declared
queues and do not enable, disable, or trim numerical TensorPool backing. Existing
`PoolCache` controls still affect only the pooled-owner Box queue.

```rust
use clumsy_tensor::{cache, Tensor};
cache::set_enabled(true);
let input = Tensor::from_slice(&[3u32; 9], &[9])?;
drop(input.reshape(&[3, 3])?); // Warm one view-header slot.
let view = input.reshape(&[3, 3])?;
cache::clear(); // Does not invalidate input or view.
assert!(input.shares_storage(&view));
assert_eq!(view.as_slice::<u32>()?, [3u32; 9]);
# Ok::<(), clumsy_tensor::Error>(())
```

Arbitrary `Box<dyn Rule>` operation bodies retain their ordinary allocator:
different concrete operation configurations have different sizes. Their user-owned
Box/Vec members are also not intercepted. HashMap allocations, variable-sized
layout metadata, numerical outputs, CUDA allocations, and device-owner construction
remain separate. Numerical [TensorPool](../tensors/pools.md) behavior is unchanged.

## References

- [Allocator contract and non-unwinding callbacks](https://doc.rust-lang.org/std/alloc/trait.Allocator.html)
- [Rc allocation source](https://doc.rust-lang.org/src/alloc/rc.rs.html)
- [Layout composition](https://doc.rust-lang.org/std/alloc/struct.Layout.html)
- [Box::new_in](https://doc.rust-lang.org/std/boxed/struct.Box.html#method.new_in)
- [Statics in generic code](https://doc.rust-lang.org/reference/items/static-items.html)

The macro emits a separate concrete TLS declaration per invocation rather than
assuming a generic function's static is duplicated for each type.
