# Clumsy's Data Kernels

This family contains bit-preserving **fill** and **copy**, indexed **uniform**
and **normal** random fills, dropout, numeric casts, scaled FP8 block codecs, row sorting,
radix sorting and prefix scans.

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

Entries call `clumsy_compute::RawTensor::{fill,copy_to}`. Scalar traversal
is shared with pointwise mapping; copies transfer each assigned element through
`Memory::copy_to`, without materializing a full-sized value. `clumsy_compute::data`
forwards to the same traversal. A CPU call covers the calling thread's share, which is the whole
domain outside a launch; GPU targets partition logical elements with the same grid-stride scheduler. See [Raw tensors](../../docs/src/kernels/raw-tensors.md).

`fill` writes one supplied scalar value to contiguous output. `copy` reads a
contiguous or runtime-strided source and writes contiguous logical order. Neither
operation converts dtype, allocates tensor storage, records autograd, or promises
memmove semantics for arbitrary overlap.

Host preparation keeps contiguous copy arguments metadata-free. Up to four
non-contiguous U32-sized dimensions/strides travel inline in the argument; wider
or higher-rank sources store dimensions followed by source strides as U64 metadata.
CUDA uploads only that external metadata and retains its access guard through launch.

Tensor uses this family for `TensorMut::fill`, `TensorMut::set`, and
`Tensor::copy`. Cross-device transfer uses the storage transport path, and
`TensorMut::add_assign` is separate in-place arithmetic.

Each entry's kernel attribute emits a shared typed descriptor and attaches a
metadata-only fill/copy launch policy. It receives a `LaunchContext` with the
loaded function's device facts and actual resources. Small scalar jobs can
shrink to a single subgroup or a lower function limit.
Submission and parameter-size validation is shared with the pointwise families. See
[Launch policies](../../docs/src/kernels/launch.md) for the policy and macro contracts.

Build this family's explicit optimized artifact from the workspace root:

```sh
cargo xtask cuda --family data --sm 89 --ptx 8.7 --release --line-info
cargo xtask amdgpu --gfx gfx1036 --family data
```

Outputs are in `target/kernels/data/sm_89-ptx87/release-line-info/`. `--release`
alone strips the line information; without `--release` the CUDA builder keeps it
and writes to `dev/`. `--panic-messages` is supported; both builders turn device
assertions off unless `--debug-assertions` is given. Fill/copy
preserve bits, and RNG has its own fixed arithmetic contract. These separate
images do not replace embedded PTX automatically; see the [artifact guide](../README.md).

The fill, copy and RNG entries, the scaled FP8 block codecs and the sort and scan
entries are available to the production CUDA and HIP module owners. `src/exports.rs`
declares fill, copy and RNG, `src/block_codec.rs` the codecs, `src/sort.rs` the radix
sort and prefix scan, and `src/row_sort.rs` the row sorts.
`KernelArg` generates views over the native arguments; the fill/copy/RNG
bodies are shared. Tensor's CUDA/HIP fill/copy/RNG operations use these same owners.
See the [family guide](../README.md#adding-families) for registration and image selection.

## Random fills

Six exports cover uniform/normal output in F32, F64, and BF16. `RandomKernel`
keeps output storage separate from `Compute`: BF16 uses F32 arithmetic and
converts at the final store. No intermediate tensor, host sample upload, or
cuRAND state is involved. `UniformArgs<T, C>` and `NormalArgs<T, C>` contain an
output pointer, length, seed, stream, absolute logical sample offset, and typed
distribution parameters. Pointers address the start of the destination range;
the logical offset changes the RNG address, not the destination pointer.

The compute core implements Philox4x32-10. One independent job generates a
complete block: four F32/BF16 values or two F64 values. Odd beginnings/endings
discard only lanes outside the requested range. Partitioning a range therefore
preserves its samples, including normal pair numbering. The launch policy counts
blocks, rejects U64 range overflow, and uses the shared grid-stride scheduler.
Device fills use `try_fill_blocks`, which rejects an invalid block width or
overflowing range before transforming samples or writing memory. This avoids a surviving device panic
path without weakening the compiler's panic-path rejection.

See [Initialization](../../docs/src/models/initialization.md) for addressing, precision, reproducibility, and
parameter initialization contracts.

## Dropout apply and replay

`DropoutArgs<T, Compute>` supplies immutable dense source, disjoint output, length,
seed, stream, logical offset, integer drop threshold and scale. Four entries cover
F32/F64/F16/BF16. Apply and backward/recomputation use the same kernel; there is no
mask buffer. Every dtype uses four raw Philox words per block, and the logical
offset can partition a request without changing its mask. Narrow multiplication
uses F32 then one final rounding. A discarded value becomes positive zero without
reading its source. The native argument record is 64 bytes.

This mask threshold uses all 32 random bits rather than the uniform fill's 24-bit
F32 grid. It is not a cuRAND compatibility promise. Tensor's `Rng::dropout` and
`DropoutReplay::apply` handle reservation and replay; see
[normalization, class loss, and dropout](../../docs/src/training/normalization-and-loss.md)
for endpoints, gradients, capture limits and a runnable consumer.

## Casts

`clumsy_cast_<source>_<destination>` converts a strided source into a dense output
of another dtype with `clumsy_compute::Cast`: round to nearest even into narrower
floats, saturating FP8 and FP4 encodings, and Rust `as` semantics between
primitives (float to integer truncates and saturates). `cast_pairs!` in
`src/cast_pairs.rs` forms the nonidentity product of fifteen primitive types,
then adds four conversions into E8M0 and two out of it: 216 entries. This is the
one table behind the entries and Tensor's `to_dtype` dispatch;
pairs compute does not define, such as anything into E8M0 except from F16, BF16,
F32 and F64, have no entry and `to_dtype` reports them unsupported. `CastArgs`
carries the source, the dense output, the length and an `element::packet::Axes<2, 0>` layout,
rank zero for a contiguous source. CPU, HIP and CUDA expose the complete table.
E8M0-to-F16/BF16 is absent from the shared table.

The shared argument record takes its layout as a type parameter: native
`CastArgs<T, U, Axes<2, 0>>` occupies forty bytes on 64-bit targets. Host
consumers and native images must come from the same build.

Nonidentity NaNs preserve class, not a particular payload. Integer-to-F16/BF16
rounds directly from integer bits, and F64-to-narrow rounds directly without an
F32 intermediary.

Tensor enables these narrow destinations for untracked or no-grad forward work.
Tracked nonidentity casts to F16/BF16 still require a separately defined derivative
policy; identity casts retain the original value and graph handle. Existing
F32/F64 destination VJPs keep the input's declared cotangent dtype.

## Sort and scan

### Last-axis rows

Sixteen `clumsy_argsort_last_*` and `clumsy_sort_keys_last_*` entries cover
U8/U16/U32/I64/F16/BF16/F32/F64 in `row_sort`. `RowSortArgs<T,U>` describes dense,
disjoint `[rows, cols]` source/output matrices; U is U32 for argsort, T for keys.
Flags encode descending in bit zero and stable in bit one; other bits reject.
`plan` checks column/index width, multiplication and both byte extents before
dispatch. Zero rows or columns do no work. Raw callers retain the full pointer,
extent, flags, initialization and launch-lifetime obligations in the API docs.

U8/U16/U32/I64/F16/BF16 rows are serially heap-sorted using the output as
workspace, with no shared memory, recursion or scratch allocation. F32/F64 rows
of 2 to 4096 columns take the tile path in [`compute::sort::row`](../../clumsy-compute/src/sort/row.rs), a comparison
network for short rows and register-blocked radix passes for longer ones, which
plans dynamic shared memory on a GPU. These ordinary entries retain the heap
fallback for wider rows; use the separate large-row plan below for parallel
F32/F64 sorting beyond 4096 columns. Float order uses a
sign-bit transform (complement negative encodings, flip the sign bit of positive
encodings); signed integers flip their sign bit. Descending complements the key.
Stable argsort appends the original column as a tie-break, without reversing it
for descending. Unstable heap sorting compares keys alone; the tile path keeps
equal keys in column order whenever it carries indices. Equal transformed keys have equal
bits, so keys-only sorting requires no tie-index storage even when stable.

Eight additional entries, `clumsy_argsort_runs_*`, `clumsy_argsort_merge_*`,
`clumsy_sort_keys_runs_*` and `clumsy_sort_keys_merge_*` for F32/F64, form the
large-row pipeline. `row_sort::large::Plan` checks the nonempty shape, U32 column
limit and byte extents, and binds a bounded sequence of typed dispatches. Its
56-byte `large::Args<T,U>` packet carries source, previous and output pointers,
row/column counts, input run width and flags. The seed sorts independent
4096-element runs; each merge finds every output's position in two sorted runs.
Argsort compares the ordered source key and original column, retaining stable
ties in both directions. Keys-only merges require no index tensor.

Callers provide disjoint source, output and output-sized scratch allocations
and submit the plan's dispatches in order on one owner stream. Each pass reads
the preceding pass's initialized buffer. The plan alternates output and scratch
so the final pass needs no copy, with at most 21 dispatches. Use `Plan` to retain
these width and buffer-parity invariants instead of assembling passes manually.

CPU, CUDA and HIP export all twenty-four entries. Tensor selects the large-row
plan for F32/F64 rows wider than 4096 columns and supplies checked layout
materialization through the APIs in
[sorting tensor rows](../../docs/src/tensors/sorting.md).

### Radix pairs and prefix scan

Six entries on CPU (with `alloc`), CUDA and HIP: `clumsy_sort_count`, `clumsy_sort_scan` and
`clumsy_sort_scatter` are the three phases of one pass of a stable
least-significant-digit radix sort of `u32` keys carrying `u32` values, four key
bits per pass; `clumsy_scan_sums`, `clumsy_scan_tiles` and `clumsy_scan_apply`
are the three phases of an in-place exclusive prefix sum of `u32` words. The
bodies, argument records and launch plans are `clumsy_compute::sort` and
`clumsy_compute::scan`; this family and `clumsy-misc-kernels` export the same
entries over them (misc's on device targets only). The misc zstd frame kernel
fuses the sort phases and its BPE kernels use `scan::for_each_item`.

A tile has 256 work-items, each owning 16 consecutive elements, with the
tile's keys, digit counts, their scans and the sorted order in `LaunchShared`
regions separated by barriers (24 KiB for the count, 40 KiB for the scatter);
the CPU owner visits the work-items in order with caller-owned stack arrays.
This family's CPU sort/scan exports are gated by `alloc`; the underlying compute
workers are available without it. A pass
reads `keys`/`values`, writes `out_keys`/`out_values` and `DIGITS * tiles`
count words, digit-major; the host alternates the two pairs between passes.
`shift` stays below 32, at most `u32::MAX` pairs because the counts are 32-bit,
equal keys keep their input order, and key bits above the sorted width are
ignored. The scan's `sums` holds `tiles + 1` words with the grand total last;
no words still write the zero total. Tensor row sorting uses the separate entries above,
not these multi-pass radix-pair entries.
