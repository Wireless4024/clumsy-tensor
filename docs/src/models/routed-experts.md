# Running routed experts

`ExpertRouting` consumes the caller's routing result. It neither predicts experts
nor changes routing to improve cache hits. The execution callback must be
deterministic, row-separable F32 inference: no dropout, cross-token normalization,
input mutation, or call-order-dependent state.

## Routing data

`ExpertRouting::new(expert_count, token_offsets, choices)` takes compact host IDs
and coefficients. Offsets start at zero, are monotone, and end at the number of
choices. Each `ExpertChoice { expert, weight }` has a valid ID and finite F32 weight.
Duplicates, empty selections, zero coefficients, and negative coefficients are
legal. No softmax, normalization, thresholding, or zero-weight pruning is applied.

`execute(&input, output_width, max_routed_rows, callback)` passes packed rows to
`callback(expert_id, rows)`. The callback selects a typed or erased expert module;
its table must match the declared expert count. Results must have the expected row
count, width, dense F32 representation, and no gradient tracking.

## Batching and exact combination

Tokens are processed in bounded microbatches. A token's complete choice list must
fit the row limit; choices are not dropped to fit a budget. Each selected expert
runs once per microbatch in ascending ID order, and repeated token/expert pairs
share one evaluation.

Combination still follows each token's original choice order, starting at positive
zero and using a separate multiply and add per choice. Duplicate choices retain
their own positions and coefficients. Empty-choice tokens produce zero output.
The result is placed on the input owner independently of expert execution order.

The serial APIs keep only one expert active at a time. The selected union may
exceed the cache, but
each expert plus protected weights must fit. Expert output views that would retain
weight storage or a larger parent are copied before keeping them for combination.

`MoeStats` reports microbatches, calls, routing choices, distinct evaluated rows,
and retained-result rows. The row limit is not a total memory budget: full inputs,
outputs, callback workspace, and transfer temporaries remain separate.

## Awaitable weight loading

`execute(&input, output_width, max_routed_rows, callback).await` accepts an async
callback in every feature mode. Use a caller-supplied
`WeightLoader` inside that callback to prepare each selected expert. The callback can borrow
both its packed input and the local loader across suspension; it does not require
`Send`, a boxed future, or spawning an executor task.

The one serial path owns batching, output validation, alias compaction,
and ordered combination. It awaits one expert before admitting
the next, so the selected union still need not fit the cache. Independent weights
within that expert can read and upload concurrently through the loader's bounded
slots. This is demand-only scheduling, not automatic cross-expert read-ahead or
copy/compute overlap.

The final GPU output is retained through a recorded completion point before the
future returns. Cancelling the route abandons publication; the loader and driver
still retain resources used by queued reads or submitted copies. Forgetting a
pending future may hold capacity indefinitely. An expert error returns no partial
routed output. Allocation, awaited packing/combination and
cross-owner Tensor copies can still block; an arbitrary async callback is not a
promise that every operation inside it yields.

The complete [routed_loading.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/routed_loading.rs) consumer generates a small
checkpoint, uses a one-expert cache, and loads only the selected experts:

```sh
cargo run --locked -p clumsy-nn --example routed_loading
CLUMSY_DEVICE='cuda(0)' cargo run --locked -p clumsy-nn --features cuda --example routed_loading
CLUMSY_DEVICE='hip(0)' cargo run --locked -p clumsy-nn --features hip --example routed_loading
```

Drive file-backed loads on the owned runtime; see the
[runtime guide](../runtime/index.md) for application entry points and executor
integration. Both GPU completion modes retain the concurrent loader and routed
pipeline. The owner selects cooperative polling or native waits; blocking
completion can reduce overlap without changing the loading or prefetch API.
See [concurrent loading](concurrent-loading.md)
for configuration, pending-load sharing, source restrictions, and byte budgets.
Callback reference: [Rust async closure traits](https://doc.rust-lang.org/std/ops/trait.AsyncFnMut.html).

## Read ahead one selected expert

`execute_pipelined(input, output_width, max_routed_rows, loader, experts).await`
accepts a fixed table of typed modules or `DynModule` values and returns
`(RoutedOutput, PipelineStats)`. Its table length must match `expert_count`; each
selected module must declare one placement group and return exactly one Tensor.
The same row-separable inference and output-validation contracts apply.
Execution uses the group's explicit input-preparation boundary, including for
manual `Module` implementations; routing-owner inputs are moved to the resolved
group owner independently of the global automatic-transfer switch.

The [routed_loading.rs example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/routed_loading.rs) selects the policy explicitly:

```sh
cargo run --locked -p clumsy-nn --example routed_loading -- target/routed-example pipeline
cargo run --locked -p clumsy-nn --example routed_loading -- target/routed-example pipeline 24
```

The first command permits two 24-byte groups. The second deliberately provides
only one group's capacity and demonstrates serial fallback with identical output.
The default example mode and `execute` remain serial. No profile or global
switch enables read-ahead automatically.

For each microbatch, the pipeline holds the current group and attempts to admit
only the **next already-selected** group. Ordinary cache admission counts shared
members once and includes other active, pending, escaped and protected weights.
Allocation, eviction and next-input packing happen before current compute is
submitted. One real poll starts the next request; loading and current completion
are then driven together on the same owning thread.

If weight admission refuses the pair, the next group is not read or partly
reserved: current execution finishes before serial acquisition is attempted.
Source, representation, staging and device errors are not swallowed as capacity
fallbacks. A cancelled file worker may still retain a staging slot; its temporary
capacity error is returned under the loader's existing retry contract.

At most two group lifetimes and two packed expert inputs are involved. Their
packed rows remain within the microbatch's selected-row count, and retained result
rows obey the existing limit. Full inputs/output, module workspace, staging and
native overhead remain separate accounts. Neither the selected union nor all
experts need to fit at once. Across microbatches there is no further look-ahead.

`PipelineStats::ahead_admissions` counts admitted next-group preparations,
including already-ready groups; `capacity_fallbacks` counts declined attempts.
These are scheduling decisions, not measured overlap or speedups. Drop, forget,
failed reads and failed completion retain the loader's existing ownership rules.
No partial routed output is returned after a failure.

File work on a runtime worker can overlap current compute. By default uploads
use the owner stream and cannot overlap kernels on that same stream. Selecting
`loader.enable_copy_stream()?` before loading permits independent uploads through
the driver's exclusive handoff contract; the router does not change policy itself.
CPU computation is not made preemptible. NVIDIA's [stream-ordering and overlap guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation)
describes that distinction; [joining futures](https://docs.rs/futures-util/latest/futures_util/future/fn.try_join.html)
alone does not prove a faster execution path.

The [routed_loading.rs example's](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/routed_loading.rs) `pipeline-copy` mode explicitly selects both read-ahead and a
dedicated upload stream, retaining the same two-group weight and staging budgets:

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --locked -p clumsy-nn --features cuda --example routed_loading -- target/routed-example pipeline-copy
```

See [concurrent loading](concurrent-loading.md#optional-upload-stream) for ownership,
cancellation, and setup limits. The same mode on CPU uses ordinary host loading.

### Compare before selecting read-ahead

The manual Linux example [pipeline_compare.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/pipeline_compare.rs) compares serial one-group and
two-group caches, two-group pipelines with owner/dedicated upload streams, and a
fully resident control. It uses
ordinary Linear computation, verifies outputs, and times completed results:

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --locked --release -p clumsy-nn --features cuda --example pipeline_compare -- 1024 16 7
```

Arguments are matrix width, token count and trials. The example writes its report
to `target/pipeline-compare.json` and deletes its own generated checkpoint. It
alternates mode order and records wall time, process CPU time, weight/staging
bytes and observed file-page residency. Cold runs use `posix_fadvise` only on that
example's private file and confirm the result with `mincore`; no global caches are
cleared. This distinguishes Linux page-cache state, not storage-controller caches.
Sources: [file advice](https://man7.org/linux/man-pages/man2/posix_fadvise.2.html)
and [page residency](https://man7.org/linux/man-pages/man2/mincore.2.html).

The serial two-group control distinguishes a scheduling benefit from simply
granting more cache memory. Use representative model shapes and storage conditions;
short/warm reads can leave too little latency to hide. Keep the serial path when
read-ahead does not improve the target workload.

## Example and limits

See [routed_experts.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/routed_experts.rs) for a complete custom expert table.
Declare separate expert groups in their constructors and use the ordinary module
entry points so group preparation runs. Do not group the entire MoE container.

The routed path supports CPU/CUDA/HIP inference, including supported Q8 weights.
Tracked execution, capture and arbitrary stateful experts are rejected. Awaited
`execute` can use ordinary group acquisition or the
[file-backed loader](concurrent-loading.md) through its explicit callback;
enabling a feature alone does not select a runtime or migrate existing calls.
