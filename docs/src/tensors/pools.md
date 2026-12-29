# Reusing tensor allocations

`TensorPool` retains idle CPU/CUDA/HIP backing allocations for later requests.
A dynamic device's buffers carry a physical format and are not pooled: `acquire`
refuses such a device and format-aware imports upload directly.
Live aliases, saved graph operands and gradients keep their normal ownership.
Only final release makes their backing eligible for reuse.

## Which memory is reused?

| Storage | Reuse boundary | Contract owner |
| --- | --- | --- |
| Minibatch inputs | Refill after the previous batch's consumers finish | [`BatchBuffer<T>`][batch] |
| Leaf gradients | `GradStore::reset()` marks contributions absent while retaining buffers | [`GradStore`][grad-store] |
| Detached intermediate gradients | Final storage release returns eligible backing | [`GradStore::with_pool`][grad-store] and [`TensorPool`][pool] |
| Ordinary unary and binary pointwise, F32/F64 sum, fill and copy outputs | Final storage release, under an explicit future scope or detached backward's selected pool | [`TensorPool::scope`][pool] |
| [Wide-row sorting](sorting.md#layouts-and-execution-costs) scratch | After the last merge on the same execution owner, even while the result is live | [`TensorPool::scope`][pool] |
| Tensor/Storage headers and fixed boxes | Release of the corresponding Rust owner | [`tls_pool!`][owner-caches] |

A training step may use all of these. Pooling intermediate backing does not pool
every forward result, graph table, optimizer buffer or host collection.
It does not make a step allocation-free.

Minibatch views share writable storage. Await `BatchBuffer::upload(rows)` before
consuming its returned view. A later upload changes earlier views, including
values saved for backward. Complete their consumers
before reusing the buffer; a retained tensor handle is not a snapshot.

## Gradient scratch across fresh forward graphs

Keep a pool and a reusable gradient store across updates:

```rust
use clumsy_tensor::{GradStore, TensorPool};

let pool = TensorPool::new(64 * 1024 * 1024);
let mut gradients = GradStore::with_pool(pool.clone());
```

Reset the accumulation window, build a fresh forward graph, finish backward and
perform the optimizer step as in [ordinary training](../training/optimizers.md#start-with-ordinary-training).
New intermediate tensor identities can reuse the same idle backing. Detached
backward also selects this pool for ordinary unary and binary pointwise, F32/F64 sum, fill and copy
operations used by derivative rules, on CPU, CUDA and HIP.

Leaf-gradient slots retain their own buffers. Recorded/higher-order backward
does not automatically select this scratch pool; pooling does not expand derivative or backend
coverage. See [`GradStore::with_pool` and its write path][grad-store] for allocation,
initialization and accumulation rules, and
[precision contracts](precision-contracts.md) for cotangent support.

## Reuse ordinary operation outputs

Keep one pool across requests and wrap the work that should use it:

```rust
use clumsy_tensor::TensorPool;

let pool = TensorPool::new(64 * 1024 * 1024);
let output = pool.scope(async {
    input.mul(&weights).await?.sum(.., false).await
}).await?;
```

The scope selects the existing CPU/CUDA/HIP pool while its future is polled.
It also covers detached functional derivatives such as `vjp` called within the
scope. Nested scopes restore their enclosing selection; separately spawned tasks
need their own scope. An explicit destination pool, including a gradient store's
pool, takes precedence.

Returned outputs, aliases and values saved for later derivatives remain valid
after the scope ends. Their backing becomes reusable only after the last owner
releases it. F32/F64 reductions also reuse native metadata backing; their
borrowed host uploads still complete before returning. Imports, other operation families and host collections can still
allocate. A scope requires no native graph preparation or replay.

## Compatibility and retention

Reuse requires the exact byte count and the same execution owner. Matching GPU
ordinals alone are insufficient. Shapes and dtypes can differ between successive
users because every user initializes its own values before publication.

A CPU block also has a home: the [execution domain](../runtime/index.md#where-a-domains-memory-goes)
its work was selected to run in when it was acquired, or none. An idle block
serves requests of the same home only, so a block the pool allocates for one
domain, with the pages its workers wrote or its memory policy placed, is not
handed to another. A block given to the pool with `adopt_cpu` keeps the pages
it came with. One pool shared by work in two domains therefore counts a miss
where sizes alone would have matched.
Blocks whose domain has ended match nothing afterwards and still count in the
budget: clear a pool that outlives the runtime it served.

The budget covers **idle payload**, not live tensors or total memory.
`TensorPool::new` starts empty and reserves no payload up front. Larger requests
can still allocate; over-budget backing is freed when returned. A hit does not
promise initialized values.

[`TensorPool`, `Key` and `recycle`][pool] own the matching, alignment,
metadata bounds and return rules. [`PoolStats`][pool] defines the counters:
compare snapshots at the same point in successive steps. Rising hits demonstrate
reuse of eligible payload, not the absence of all allocations.

## Raw acquire, initialize, publish

For custom raw writers, use `acquire` to obtain a `PooledAllocation`, initialize
its complete extent, then publish with unsafe `into_storage<T>`.
[`PooledAllocation::into_storage`][pool] is the safety contract and contains
the checks; the `TensorPool` rustdoc includes a complete CPU example.

Keep allocation owners and access guards alive as required by the backend.
CUDA/HIP initialization must be enqueued on the retained execution stream before
publication. Checkout itself does not clear memory, and partial initialization
must never be exposed as a readable tensor.

To donate existing CPU backing, use [`TensorPool::adopt_cpu`][pool].
It takes the allocation owner, preserves its deallocation layout and avoids
a payload copy. Ordinary imports do not donate storage implicitly.

## Lifetime and controls

Clones share the same local inventory. Keep the pool on the tensor owner's
thread; it is not a synchronized pool for Rayon workers. Dropping the final pool
handle frees idle backing while outstanding tensors remain valid.

| Control | Use |
| --- | --- |
| `stats()` | Inspect cumulative hits/misses and current idle payload |
| `trim_to(bytes)` | Release idle backing down to a target |
| `clear()` | Release current idle backing; live blocks may return later |
| `set_limit(0)` | Disable payload retention |
| `set_limit(bytes)` | Change the idle budget and trim excess |

`GradStore::clear()` releases gradient slots; it does not clear the shared
pool's idle inventory. Payload controls also do not clear fixed Rust owner
caches. Their separate controls and safety rationale live with
[`tls_pool!`][owner-caches] and the
[pooled allocation box declaration][pool-cache].

Implicit selection bypasses the pool during native graph resource recording and
capture, preserving the driver's allocation sequence even with a warm pool.
Backing that a captured graph does hold goes back to no pool when its tensor
is released.
Explicit pooled allocations and previously pooled addresses remain outside the
native graph capture/replay contract. See the
[`TensorPool` contract][pool] before integrating a custom allocator or launcher.

[pool]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/pool.rs
[grad-store]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/autograd/store.rs
[batch]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/batch.rs
[owner-caches]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/cache.rs
[pool-cache]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/pool/cache.rs
