# Clumsy's reduction kernels

`clumsy-kernels-reduce` implements sums, extrema, scans, row normalization and
class loss. CPU, CUDA and HIP share the numerical workers. With `alloc`, the
host can prepare a layout once, then bind a plan to the buffers used for each
execution. See the [Tensor reduction methods](../../clumsy-tensor/src/reduce.rs)
for public shape, empty-input and tie semantics.

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

## From layout to passes

For example, summing a strided `[batch, rows, cols]` source to `[1, cols]`
keeps each column and contracts the batch and row axes. `PreparedReduce::new`
checks right-aligned broadcast compatibility and prepares a dense output. A
zero source stride repeats a logical value; an empty sum writes positive zero
if there is an output to fill.

The [sum planners](src/prepare.rs) select full or column schedules where the
layout and device permit them. A full sum has two packets for one
[fold](src/full_sum.rs): the table form reads 64-bit axes, and the `_inline`
entry carries up to six 32-bit axes in its packet. Both are available as
[standalone shaders](../../docs/src/features/clumsy-kernels.md#reduction-shader-builds).
`PreparedReduce::full_sum_inline_plan` returns no plan for a layout that
packet cannot hold. The [IEEE extrema planner](src/prepare/extreme.rs)
keeps logical argmin/argmax indices even when physical traversal changes.
Strict index reductions choose the first NaN, otherwise the first tied winner;
relaxed ties need not choose that index. Values propagate NaNs. An empty value
minimum is positive infinity and an empty maximum is negative infinity.

For [host Decimal reductions](../../docs/src/features/clumsy-kernels.md#host-decimal-reductions),
bind the logical origins directly with `PreparedReduce::bind`. A minimum or
maximum needs at least one input per output because decimals have no infinities.
Index reductions write the first winning U32 index, or zero for an empty axis.

Bind the actual logical-origin addresses: alignment can change the selected
entry. `FullSumPlan`, `ColumnSumPlan`, `ExtremePlan`, `LayerNormPlan` and `ScanPlan` return
one pass and an optional second. Run them in order on **every** execution,
including replay, and keep their scratch live through the last pass. Floating
reduction order can depend on wave width; shared code does not imply bitwise
agreement across widths.

## Row operations

- [Cumulative sum](src/scan.rs) uses row-batched Sklansky phases. With the Fast
  numerical policy, a single row longer than one 1024-value Sklansky tile uses
  four values per worker and wave-prefix exchanges, carrying totals between
  2048-value tiles. For more than five register tiles, [ScanPlan](src/scan/partition.rs)
  first reduces contiguous partitions, then scans them in parallel using totals
  from earlier partitions. The partition budget allows at most three workgroups
  per driver occupancy unit, bounded by work-item and workgroup limits, the legal grid
  and a 512-partition limit; larger inputs grow the partitions. CPU planning
  without device facts uses that portable limit. These algorithms
  and device-dependent partitions can round F32 prefixes differently; the
  Pytorch and Accuracy policies retain the Sklansky path.
- [Softmax](src/rows/softmax.rs) subtracts the row maximum before exponentiation.
  [Decimal row maxima](src/decimal.rs) are host-only.
- [LayerNorm](src/rows/layer.rs) binds either a fused F32 vector pass or a
  moments pass followed by affine output. Both write the forward mean and
  reciprocal standard deviation, which Tensor retains for differentiation.
- [RMSNorm](src/rows/rms.rs) uses the mean square instead of centered variance.
  The BF16 and F32 `_workgroup` entries take the bias-free packet used by
  [shaders](../../docs/src/backends/spirv.md#work-items-and-workgroup-values).
  For one BF16 row feeding GGML projections, [RMS vector packing](src/rms_vector.rs)
  computes the F32 reduction and affine product, rounds to BF16 and packs
  those same values into Q8_1 blocks. Dense projections read the BF16 row.
  The [gradient workers](src/backward.rs) consume row statistics.
  For BF16 RMSNorm, the native [weight-gradient sum](src/backward/bf16/weight_sum.rs)
  produces terms inside the existing F32 column schedule when that schedule is
  available. It preserves BF16 normalization/product rounding and both reduction
  passes; other reduction schedules and CPU execution keep materialized terms.
- [BF16 softmax backward](src/backward/bf16/rows.rs) fuses BF16-seed gradients.
  It retains the materialized F32 terms' alignment repairs, four accumulators
  and logical 32-lane reduction order, using four rows per workgroup to distribute the
  producer scans. Tensor selects this CUDA/HIP path only for shapes admitted
  by the existing column reducer. For F32 seeds, CUDA/HIP retain the term
  producer and reduction and fuse only the final multiply/subtract in an
  [output pass](src/backward/bf16/softmax_output.rs). CPU Tensor execution and
  BF16 seeds outside the fused row schedule retain their composition. Product
  rounding and stored probabilities are unchanged.
- [Extrema gradient masks](src/backward/extrema.rs) directly produce the numeric
  F32 equality mask for native first-order rank-two row min/max reductions.
  Original source strides and origins are retained; ties include both zero signs
  and NaNs never select. The existing count reduction, full division and final
  multiplication are unchanged. CPU, F64 and recorded derivative paths retain
  the equality/cast composition.
- [F64 sums of squares](src/sum_squares.rs) produce widened F32/BF16 squares
  inside the existing full-sum schedule. The virtual squared plane has fresh
  dense F64 alignment; narrow source origins do not change its vector grouping.
  Four accumulators, scalar/vector tails, partition geometry and the final
  scalar fold match materialized F64 squares. Tensor uses this path for native
  contiguous untracked values outside capture; other cases retain composition.
- [Cross-entropy](src/cross_entropy.rs) validates class indices and computes a
  loss per row or a gradient per logit. The [training guide](../../docs/src/training/normalization-and-loss.md)
  covers supported types, masked labels, empty inputs and derivative limits.

The [family guide](../README.md#adding-families) describes packaging. For
upstream algorithms, pinned revisions (including PyTorch `cf30153c`) and
licenses, see the [third-party notices](THIRD_PARTY_NOTICES.md).
