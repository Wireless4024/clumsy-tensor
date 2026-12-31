# Paged attention

Paged attention addresses K/V history through a physical block table. A sequence's
logical token order does not require contiguous physical pages. BF16 append writes
new K/V rows; FP8 append can also rescale a partial page. Attention reads the mapped history directly, without
concatenating or gathering the entire history into a new dense tensor each step.

The tensor API owns physical addressing and checked batch metadata.
The [model decoder](../models/decoding.md) owns sequence validity, page leases,
prefix lifetime and publication. Applications that use the tensor API directly
must provide those lifecycle guarantees themselves.

## Run a complete example

From the workspace root; no model, network or GPU is required:

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor \
  --no-default-features --example paged_kv
```

Source: [paged_kv.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/paged_kv.rs).

It appends two tokens, then decodes a third across physical pages 2 and 0.
Zero Q/K scores make causal attention an average: values 2 and 6 produce
prefill results 2 and 4; appending 10 produces 6. Two query heads share one
KV head. Assertions check the outputs and reuse of the same storage.

```rust
{{#include ../../../clumsy-tensor/examples/paged_kv.rs}}
```

Native runs additionally require the selected backend and matching DATA/NN
images. Follow [CUDA](../backends/cuda.md) or [HIP](../backends/hip.md);
the CPU command is the self-contained example.

## Types and shapes

| API | Purpose |
| --- | --- |
| `KvSequence { position, count, blocks }` | Committed position, number of new rows, and physical page IDs for one sequence |
| `Bf16PagedKv::new(layers, blocks, block_size, kv_heads, head_dim, device)` | Allocate fixed BF16 K/V storage |
| `Fp8PagedKv` | Allocate scaled E4M3FN pages with independent K/V scales |
| `prepare` / `prepare_capacity` | Validate sequence mappings and create device batch metadata |
| `append_kv` | Append new rows; FP8 can requantize a page's valid prefix when its scale grows |
| `attention` | Read initialized mapped history |
| `append_attention` | Append and evaluate attention in one API operation |
| `paged::sdpa` | Direct causal attention; encoded inputs select the FP8 path |
| `paged::sdpa_noncausal` | Full attention over all dense BF16 keys; rectangular query/key lengths and GQA, without a KV cache or quadratic score buffer |
| `paged::sdpa_fp8` | Direct causal attention with explicit E4M3FN computation, including for all-dense inputs |
| `PagedBatch::update(...).await` | Upload one packed metadata allocation while preserving prepared shapes and launch bounds; completion publishes the host page map |
| `storage()` | Read-only alias of the current backing; not a historical snapshot |

Tables, queries, slots, tiles and groups are aligned views of one stable writable
allocation. An update uploads that allocation once; saved backward metadata
copies the complete allocation and rebuilds its views independently.

An interrupted metadata update can finish native writes without publishing the
matching host page map. Append, attention and saved snapshots reject such a
batch until `update(...).await` succeeds on retry. Sequence and shape validation
errors leave an already-ready batch usable. A retry rewrites every metadata
array while retaining captured addresses.

Q is `[tokens, query_heads, head_dim]`; K/V are
`[tokens, kv_heads, head_dim]`. Query-head count must be a positive multiple of
KV-head count. BF16 paged attention accepts matching BF16 or F32 projections and
returns the query dtype. Its head dimension is limited to 512. Causal attention
can use an optional positive window that includes the current position.
The F32 compatibility cache does not support windowed attention.

The attention `scale` must be a positive normal F32, at least
`f32::MIN_POSITIVE`, and its F32 product with `std::f32::consts::LOG2_E` must
remain finite for the internal base-two softmax. Zero, negative, subnormal and
non-finite scales are rejected. This applies to causal/noncausal SDPA and every
paged format, including the F32 compatibility cache. Invalid values return an
argument error before attention input conversion or execution. Attention scale
is separate from the decode scales stored with quantized data. See the [shared API contract](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/paged.rs).

`sdpa_noncausal(query, key, value, scale)` uses the same tiled BF16 arithmetic
with every query attending to every key. Query and key lengths may differ;
both must be positive. Keys and values are dense BF16, queries are dense BF16
or F32 (F32 queries use BF16 working values and return BF16-rounded F32).
On CPU, CUDA, HIP and Vulkan SPIR-V it supports first-order BF16/F32 cotangents; a tracked
query must be BF16. There is no causal offset, sliding window, append operation
or encoded-input dispatch in this API.

On Vulkan SPIR-V, [dense and paged attention](../features/clumsy-tensor.md#paged-attention)
stream visible BF16 keys without storing a full score matrix. To train, use BF16
queries, keys and values. Forward saves one F32 log-sum-exp per row. Backward
reconstructs probabilities from those statistics and visits all queries for a
head together, so shared pages need no floating-point atomics. The F32 cache is
forward only, allocates scores and needs both the `nn` and `reduce` shader families.

On CPU, CUDA and HIP the BF16 path uses tiled online softmax and F32 accumulation.
Dense attention chooses its split count before creating query-tile metadata and
retains that decision through saved backward state. Ordinary unsplit dense calls
can use 128-row query tiles when they still supply at least one block per GPU
multiprocessor. The head dimension, causal mode and available shared memory
determine the tile width. Prepared paged batches, grouped decode and
explicit padding-mask attention retain their own row geometry. A batch must
match the selected entry's row count so that every output row is written.

## Scaled FP8 attention

`Fp8PagedKv` stores one E4M3FN payload and fixed scale header for each physical
page, layer and K/V operand. K and V have independent positive decode scales;
unrelated pages do not share a scale. It accepts head dimensions 1–512 and local
logical BF16/F32 inputs. Queries and K/V append independently accept dense values
or tensor-scaled E4M3FN/E5M2 storage, including mixtures of those representations.
See [scaled tensor storage](scaled-fp8.md) for the header and decode convention.
On CUDA, FP8 attention needs an image built for SM89 or later. An image for an
older processor does not export it, and the first attention reports that.

`paged::sdpa_fp8(query, key, value, position, scale, window)` explicitly selects
E4M3FN matrix arithmetic for direct causal attention. Each operand may be dense
BF16/F32 or tensor-scaled E4M3FN/E5M2, and all operands must belong to the same
execution owner. Q must have BF16 or F32 logical dtype. Shapes, grouped-query
heads, query position and the optional causal window follow `paged::sdpa`.
Use `sdpa_fp8` to select FP8 computation when all three inputs are dense.
`paged::sdpa` selects the same FP8 path when any input is encoded; its all-dense
calls retain their BF16 matrix arithmetic and dtype requirements.

Direct FP8 SDPA prepares each operand as tensor-scaled E4M3FN. Paged attention
uses this preparation for Q; its K/V operands already reside in E4M3FN pages.

| Input | Preparation for E4M3FN attention |
| --- | --- |
| Dense BF16/F32 | Fit an independent AbsMax scale and encode on the same owner |
| Scaled E4M3FN | Preserve the existing payload, scale, logical origin and strides |
| Scaled E5M2 | Decode each raw byte to F32, multiply by its source scale in F32, then fit an independent AbsMax scale and encode E4M3FN |

E5M2 conversion does not round through the view's F16/BF16 working decode dtype
or allocate a full dense reconstruction. It reads strided and nonzero-origin
views directly; only partial F32 maxima precede the final E4M3FN allocation.
The conversion leaves the source unchanged and keeps scale preparation on its
execution owner. Existing E4M3FN views are reused without requantization.

The forward produces BF16 values before converting to the original query's
logical dtype. A returned F32 Tensor therefore retains the BF16 output rounding.

An append fits each destination page's required range. Its first nonzero
single-row append reserves 3x initial scale headroom if the page remains partial;
multi-row or full-page initialization uses the required scale. Later appends keep
the scale when values fit and grow it only when needed. Growth requantizes valid
prefix bytes with the old/new scale ratio; no-growth appends leave them unchanged.
Repeated growth is not equivalent to quantizing a completed page once.

A CUDA image built for SM89 or later feeds FP8 shared-memory operands to FP8
matrix instructions when its
[PTX level](../features/clumsy-compute.md#instruction-gates) has them.
An older PTX level on such a processor runs the same entries on software
atoms. Images for older processors omit these entries. The shared algorithm
prefers two staging buffers and uses one when shared-memory limits require it.
The HIP F32 matrix adapter selects
native E4M3FN WMMA for gfx1200/gfx1201 wave32 code objects with WMMA enabled.
CPU and other HIP targets/wave configurations use the software matrix adapter.
The shared attention algorithm and its memory interface are the same on these
routes; see the [HIP matrix adapter](../backends/hip.md#fp8-matrix-adapter).
Q/K scales are applied before softmax, each page's V scale
applies to its weighted contribution, and normalization spans all visible keys.

For `B` token slots, `H` KV heads and width `D`, each operand/page occupies
`round_up_16(16 + B * H * D)` bytes. The base slab is twice that amount times
the allocated page count and layer count. Include decoder metadata, provisional
page capacity and retained training versions when estimating total memory.

Tracked FP8 attention retains the payload, scales and batch metadata used
by its forward. Backward uses these prepared E4M3FN operands and returns dense
first-order BF16/F32 logical gradients to the original Q/K/V inputs, including
the original K/V append producers for cached history. Input conversion uses an
identity straight-through estimator; scale selection, scale growth and header
bytes have no gradient. Graph-producing backward is unsupported. This rule does
not establish broad model-training qualification, speed or model-quality acceptance.

Native graph replay covers device-side scale preparation, append and attention.
Each launch resets and checks encoder status before returning success. This is
separate from forward-recipe capture and from activation
checkpointing around cache mutations; see [graph boundaries](../design/graphs.md).

## Pages, sharing and mutation

Earlier mapped slots must contain history for the exact sequence and model.
New writes must use private writable tails, not committed prefixes still used by
another request. Metadata validation can reject duplicate writers and invalid
bounds, but it cannot prove that stored values belong to the claimed history.

Changing a block table does not copy, initialize or establish ownership of its
pages. Use the decoder's page allocator/prefix operations when running models.
Full-block prefix reuse, lane reset, host snapshots and compaction have distinct
semantics; see [decoder lifecycle](../models/decoding.md#releasing-and-moving-state).

FP8 scale growth can rewrite committed values in a partial tail. The decoder
copies that tail into a private provisional page across all pools sharing its
page table, and publishes the new table only after the entire step succeeds.
Its budget reserves one extra physical page per lane. Completed shared prefix
pages retain their bytes and scales. Raw `Fp8PagedKv` users must supply the same
discipline: `copy_page` copies header and payload, but a raw append or graph
launch is not a transaction by itself.

## Inference and differentiation

Untracked inference reuses its fixed backing. Supported tracked
BF16 attention preserves graph-connected page versions and immutable metadata
through backward; retained history can therefore require additional storage.
The FP8 path likewise retains its forward versions for its first-order rule.
The fixed-slab inference footprint is not a bound on a retained training graph.

On CPU, CUDA and HIP the build-time [numerical policy](../kernels/build-configuration.md#numerical-algorithm-policy)
selects a tiled BF16 matrix backward under `Fast` for head dimensions 1–128.
It keeps F32 gradient accumulators, separate BF16 probability and score-gradient
rounding, and the caller's per-head BF16 rounding before GQA reduction. Logical
key panels retain dK/dV across saved query-tile groups and atomically add unscaled
dQ partials into a permuted F32 scratch buffer. Both matrix reductions and partial accumulation can change F32
rounding order. A separate FA2-derived preparation computes each row's O·dO
once and clears the complete padded scratch extent; backward consumes that saved
delta. A final conversion restores logical dQ rows and applies the attention
scale once. Saved 64- or 128-row query tiles are processed in 64-row backward
pieces. The caller still clears dK/dV before their atomic accumulation. Raw tiled
callers must run preparation, main and conversion before consuming dQ, including
on every replay. Saved group metadata is immutable through
backward, and shared physical pages still combine their gradients before BF16
rounding. Performance depends on the backend and workload. Other policies,
wider dimensions and raw calls without tile/group metadata use the scalar
backward, which overwrites dQ.
Both algorithms consume the saved forward output and LSE; differences in those
saved values can also change gradients.

`paged::sdpa` provides the dense training interface and its supported VJP;
`paged::sdpa_fp8` selects the FP8 forward and first-order logical rule described
above, including for all-dense inputs.
Encoded Q8_0 and TurboQuant caches supply inference attention without a training
VJP. Their storage, arithmetic and limitations are described in
[KV formats](turboquant.md).

Focused tests are in `clumsy-tensor/tests/paged.rs` and `tests/fp8_attention.rs`.
The `paged_fa2` example is
a separate qualification harness: it requires saved Q/K/V, expected results and
metadata files, plus a new output directory. It is not a zero-setup chat example.
