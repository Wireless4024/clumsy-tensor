# Clumsy's Indexing Kernels

Five reference operations share checked `PreparedIndex` metadata and the same
CPU/CUDA/HIP body. For every index type the CPU/CUDA/HIP images export each operation
over every value type, atomic scatter-add for F32 and F64 and a bounds validator
(`src/exports.rs`), plus value-adjoint entries for F32, F64, BF16 and the mixed
BF16/F32 pairings (`src/backward.rs`). The original adjoint entries support selection,
additive-source, last-writer-source and preserved-base modes with one checked argument
record. Dedicated flat selection entries live in `src/backward/flat.rs`.

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

| Operation | Mapping |
| --- | --- |
| `index_select` | A vector selects slices along one source axis. |
| `gather` | Each index selects an element along its source axis. |
| `scatter` | Preserve untouched base values; the last source occurrence wins at selected destinations. |
| `scatter_add` | Copy the base, then accumulate every selected value; floating-point atomic addition order is unspecified. |
| `index_add` | Copy the base, then add slices selected by an index vector. |

Indices are U8/U16/U24/U32/I64. Values are U8/U16/U32/I64/F16/BF16/F32/F64. An index
equal to its integer type's maximum is a sentinel: reads produce positive zero,
updates skip it. Every other index must be nonnegative and below the relevant
axis extent. This preserves the local Candle fork's masked-index convention;
negative wrapping and implicit clamping are not provided.

Read preparation drops singleton non-axis dimensions and coalesces adjacent
dimensions when both source and index strides permit it. The shared read body
decodes each remaining coordinate once. A contiguous trailing source slice with
constant indices uses aligned 16-byte transfers; this covers both vector selection
and broadcast-index gather. On CUDA/HIP the workgroup's X index selects a row
and its Y index a tile of the slice. Grid-stride loops also cover CPU launches.
Index decoding and effective source/output alignment checks sit outside the copy
loop. Normalized two-dimensional slice reads use direct row coordinates and narrow
output-offset multiplication when the output byte extent fits I32; source/index
offsets remain pointer-sized. Tails, unaligned rows and masked indices use scalar
transfers. Descriptor backends without proven 16-byte alignment also use scalar
transfers. Other layouts retain scalar output jobs.

Scalar reads with normalized rank two and an output byte extent fitting I32 cache
their dimensions and source/index strides outside the element loop. Logical
coordinates use U32 division, or shifts for power-of-two trailing dimensions;
source/index strides and offsets remain pointer-sized. Other ranks and larger
outputs use the general decoder. For these two-dimensional scalar reads, the
native grid cap uses the device's work-item and workgroup limits per
multiprocessor, budgeting 256 work-items per workgroup and at least four
workgroups per multiprocessor. This is not an occupancy estimate.
Small jobs still shrink to their actual extent. Slice and update launches retain
their separate policies.

CPU/CUDA/HIP scatter cooperatively selects the greatest source position for each
output destination using U32 maxima in workgroup memory, then writes the winning source
value or the untouched base value. Integer winner selection preserves duplicate
last-source-position-wins semantics without floating-point atomics. The launch
planner bounds scratch by loaded-function/device limits and 64 KiB, and carries
its lane count in `workgroup_size[1] / 2`. Grid Y partitions destination axes into
tiles so more adjacent lanes share each workgroup; indices are scanned for each tile.
CUDA Tensor and benchmark callers opt in to the available preferred capacity
before planning. Raw callers can use the configured limit or explicitly opt in.
Rank-two lanes use their direct non-axis coordinate. Independent index and value
loads overlap within each loop; logical coordinates are U32, but strides and
address offsets remain pointer-sized.
Barriers separate initialization, selection, output and scratch reuse, including
partial lane groups. Axis extents exceeding I32_MAX
and insufficient resources retain the serial lane schedule. CPU executes the same stages through `workgroup::Workgroup`,
with in-place per-worker state and 64 KiB stack scratch; it does not require
`alloc`. The adapter visits the logical work-items of each phase in order.

Large row-major rank-two, axis-zero F32/F64 scatter-add uses the same two-phase
algorithm on CPU/CUDA/HIP: copy every base value, then atomically add each valid
source contribution. `PreparedIndex::kernel` selects the dedicated atomic entry;
`passes` orders its packets for Tensor and benchmark callers. Both phases belong to each complete invocation.
Aligned contiguous bases use 16-byte copies. Atomic additions use the backend's
native primitive semantics, not a fixed duplicate order. The phased kernel uses
U32 logical extents and pointer-sized physical offsets, without shared scratch.

Other CPU/CUDA/HIP additive paths build source-ordered lists in scratch memory, with one
head per destination and one successor per source position. Integer atomic maxima
insert reversed source keys: the larger key stays in a slot and the smaller
key is inserted in its successor. Links strictly decrease, so independent
destination workers traverse source positions in their original order. Producers
visit source positions from the end toward the beginning. When a workgroup shares
one list, barriers complete bounded batches before the next, so insertion
traverses only current-batch nodes before linking the completed suffix. Rows
with independent lists need no barriers between their source reads. The same
resource-checked tile/lane planner includes both heads and successors in its
64 KiB bound. Index-add shares one list across all lanes for its common index
vector; scatter-add has one list per lane. Non-last-axis destination tiles are
256 elements for index-add and 2048 for scatter-add. Small last-axis additive
jobs use one destination lane per workgroup to reach more compute units.
When a single last-axis index-add lane exceeds the ordinary shared-state budget,
the planner can subdivide its destination tile within twice the original tile
count. This subdivided path uses one native subgroup per workgroup to bound list
contention. Its complete heads and successors must still fit the queried
function/device budget; the CPU follows the same admission and ordered traversal.
Unsupported sizes or insufficient resources retain independent serial
`(left,right)` lanes. Addition begins with the base and
follows source order, with wrapping integers and F16/BF16 rounding after every
F32 addition.

Selection adjoints reuse these ordered index groups across destination tiles,
sharing a vector's groups across feature lanes. Each output starts with a zero
accumulator, consumes source positions in order, then converts once to its output
type; BF16 and mixed BF16/F32 adjoints accumulate in F32. Cropped gather lanes
write zero without reading absent input rows. Groups are rebuilt on every
invocation. When a vector's full source list exceeds the loaded original entry's
shared capacity, Tensor can use bounded membership bitmaps for at least 32
off-axis feature rows and source/output extents at most I32_MAX. Smaller feature
groups, larger extents and nonvector resource-limited selections retain the scalar
map. Additive scatter source gradients still use a direct lookup.

Overwrite scatter adjoints can reuse the same groups without successor links.
One workgroup owns a row and keeps the highest one-based source position for
each destination. A source reads a cotangent only if it won; a base reads one
only where the head is zero. The source needs the entire destination row in
shared memory, while the base can process it in tiles. Short scans (fewer than
256 IDs), oversized work and insufficient shared memory retain the scalar map.

The flat selection worker assigns 256 work-items to eight destinations by 32 feature
rows. Each ascending 256-source chunk builds eight bitmaps in exactly 256 shared
bytes. Complete subgroup ballots write one U32 word for 32 lanes or both halves of
a wave64 ballot on HIP. Barriers publish the masks and protect their reuse.
Each output visits ascending words and set bits, loading two valid cotangents
before adding them sequentially; an odd tail performs one load/add. The accumulator
continues across chunks, with a single final conversion. This exposes independent
loads for repeated destinations without changing floating-point fold order,
adding atomics or allocating global scratch. CPU follows the same stages through
the workgroup adapter. `FlatArgs` carries the original packet plus the target
selected-axis extent; its plan requires mode zero and vector indices.

`IndexArgs` holds source, index, base and output pointers plus four external
metadata arrays: output dimensions, source strides, index strides and base strides.
All strides count elements; callers apply start offsets. Vector indices have zero
non-axis strides. Sources, indices and bases can be strided/broadcast; output is
contiguous and disjoint. Raw callers must satisfy checked extents and lifetimes.
`PreparedIndex` validates shape/axis arithmetic and the read-slice layout contract
but cannot validate pointer storage. Read packets carry the normalized rank/axis
and `read_slice` (zero for scalar addressing); output is contiguous.

`ValidateArgs` partitions the logical index stream into bounded chunks and
writes `validation_status_count(len)` U64 words. Each word is zero for a valid
chunk or its first invalid global logical position plus one. One subgroup votes
within each chunk; one lane publishes its complete result without an atomic or
reset. Tensor reads back the statuses and selects the minimum nonzero position
before numerical dispatch. It does not download index or value payloads.
Raw numerical kernels also avoid invalid index dereferences, but this defensive
skip is not the safe Tensor API's error policy.

Build the AMD image with `cargo xtask amdgpu --family indexing --gfx gfx1201`,
substituting the actual processor. CUDA uses the ordinary built-in artifact path.
The adjoint's trailing ABI word records whether normalized indices are a shared
vector; every packet word is explicitly initialized.

Tensor usage and empty-input rules: [Indexing tensors](../../docs/src/tensors/indexing.md).
The reference API is based on [Candle indexing](https://docs.rs/candle-core/latest/candle_core/struct.Tensor.html#method.index_select),
with the sentinel contract above and explicit bounds errors rather than device assertions.
