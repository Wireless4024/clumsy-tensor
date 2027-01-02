# Dense GEMM

Choose a product in `clumsy_kernels_nn::gemm`. F64 stays F64. F32, F16 and BF16
inputs accumulate in F32 by default. Store F32 or the input type.
[Raw FP8](#raw-fp8) also supports F16 accumulation and always stores FP8.
[Scaled FP8](#scaled-fp8) takes two encoded inputs and returns F32, F16 or BF16.
[Weight-only FP8 and MXFP8](#weight-only-fp8-and-mxfp8) keep activations dense.
[Decimal](#decimal-on-cpu) uses a wider decimal accumulator on CPU only.
Either input may be transposed, padded, stepped or broadcast across batches.
Scale grids and weight-only products have additional stride requirements.
The output is dense and row-major. Empty outputs need no launch.

Pass `None` for the image on CPU. On CUDA and HIP, use the loaded `NN` image's
facts. For `op`, start with `clumsy_compute::nn::Gemm::default()`.

- `select_f64(&args, Some(modules.gpu()))` takes `GemmArgs<f64>`. Use `None`
  on CPU. It uses F64 fused multiply-adds in ascending K order except for
  [Fast GEMV](#short-rows-and-vectors).
- `select_f32(&args, op, Some(modules.image_fact::<F32Image>(&NN)?))` takes
  `GemmArgs<f32>`. By default it uses F32 fused multiply-adds in ascending K
  order except for [Fast GEMV](#short-rows-and-vectors). Set `op.reduced_precision`
  to permit [TF32 input rounding](../features/clumsy-compute.md#matrix-tiles)
  with F32 sums. CPU emulates it. CUDA uses it when the image exports
  `clumsy_gemm_tf32_32x32` (`sm_80+`). Other images, including HIP, keep full F32.
  For [SPIR-V](../backends/spirv.md#current-profile-and-numerical-policy)
  use `select_f32_tiled(&args)`: K stays ordered and the device decides
  whether each multiply-add rounds once or twice.
- `select_f16_f32(&args, Some(image))` takes `GemmArgs<F16, F16, f32>` by reference.
- For BF16 inputs and F32 output use `Product::Bf16F32(args)` on CUDA or HIP
  with `GemmArgs<BF16, BF16, f32>`. On CPU dispatch `select_bf16_f32(&args, None).direct`.
  For [SPIR-V cooperative matrices](../backends/spirv.md#bf16-cooperative-matrices),
  use `clumsy_gemm_bf16_f32_16x16::TYPED` directly.
- `select_f16(&args, op, Some(image))` takes `GemmArgs<F16>` and stores F16.
  Set `op.reduced_accumulator_precision` for F16 sums. This can lose small
  terms or overflow before cancellation, unlike rounding one final F32 sum.
- For BF16 output use `Product::Bf16(args)` on CUDA or HIP
  with `Bf16Args`. On CPU dispatch `select_bf16(&args, None).direct`.
  Set `gemm` to `GemmArgs<BF16>`. For a plain product set `bias` to
  `Global::new(core::ptr::null())` and `bias_stride` to zero. Otherwise
  point `bias` at column zero of a BF16 `[n]` view and set `bias_stride`
  in elements (zero broadcasts a scalar). Each row in every batch adds the
  same bias in F32 before conversion. For shader products without bias,
  use the [matching input and output entries](../features/clumsy-kernels.md#additional-nn-matrix-shader-builds).

For [optional local measurement](autotune.md#dense-matrix-products) or
[split K](#split-k-for-bf16), keep one `DenseGemm` per native stream. Pass
the host batch metadata corresponding to the uploaded axes (`&[]` when
unbatched) and the current guarded packet:

```rust,ignore
use clumsy_kernels::{gemm::{DenseGemm, Product}, TuningLevel, TuningPolicy};

let mut gemm = DenseGemm::new(stream.clone());
let policy = TuningPolicy::Enabled(TuningLevel::Heuristic);
unsafe { gemm.launch(&mut modules, Product::Bf16(args), host_axes, policy)? };
```

With K = 0, a biased product copies each bias value bit for bit; a plain
product writes positive zero. Neither reads the matrix inputs or batch planes.

Get `image` with `modules.image_fact::<HalfImage>(&NN)?`. This checks the
optional wide, packet and split-K exports once per image, including when the driver
loads code built for an older GPU. CUDA `sm_80+` and HIP `gfx1200`/`gfx1201`
wave32 images use matrix instructions for tiled F16 and BF16 products. Other
native images omit those variants. They use the general direct entries,
keeping both inputs in their original format and
widening in registers only for F32 sums. No conversion buffer is needed.
The CPU also uses fused multiply-adds at the requested precision. Matrix
instructions can round differently from scalar K order.

Select after applying input offsets, not from dimensions alone. For a direct
launch, use the returned `TypedKernel` with that same packet. Each entry has
a fixed tile, so the compiler allocates registers for that tile alone.

## Decimal on CPU

Use `unsafe { clumsy_gemm_decimal128::dispatch_checked(args)? }` with
`GemmArgs<BigDecimal<3>>` or `clumsy_gemm_decimal512::dispatch_checked` with
`GemmArgs<BigDecimal<15>>`. Both use the [same strided packet](#launch-packet)
without an image or binary precision flags. The check rejects a partial
output matrix; the caller still owns pointer, extent and aliasing safety.

Products and running sums use [wider half-even arithmetic](../development/bigdecimal-scientific.md#portable-gemm-contract)
in ascending K order. Each completed sum rounds to the input format. A final
result outside that format's range aborts at the CPU kernel boundary.

## Raw FP8

Use `select_f8e4m3fn(&args, op, image)` with `GemmArgs<F8E4M3FN>` or
`select_f8e5m2(&args, op, image)` with `GemmArgs<F8E5M2>`. Neither takes scales.
Pass `None` on CPU and `Some(modules.image_fact::<Fp8Image>(&NN)?)` on
CUDA or HIP. Select after applying input offsets. A missing tile can fall
back to a smaller one, but never to another accumulator precision. If no
suitable entry is present, the selector returns `None`.

`op` is `clumsy_compute::nn::Gemm`. The default accumulates in F32.
Set `reduced_accumulator_precision` for F16 accumulation, which can overflow
before later terms cancel. `reduced_precision` has no effect. Both modes
round the final sum to nearest, ties to even, saturating overflow and
infinities to the signed finite limit. NaNs remain NaNs.
Under `Fast` the same selectors can use [cooperative GEMV](#short-rows-and-vectors),
including on images without FP8 matrix instructions.

Every format and accumulator has a masked 32×32 entry for short grids,
batches, tails and general strides. It stages K32 with native FP8 matrix
instructions. With K-contiguous B it can copy complete, aligned K packets
even at a short right edge, zero-filling the missing columns. Without native
FP8 instructions it widens inputs exactly to F16 while loading K16,
using half matrix instructions when available or scalar fused multiply-adds.
The plan checks offsets for K32 in either case. Widening needs no conversion
buffer and exports no larger tile.

With [native FP8 matrix instructions](../features/clumsy-compute.md#instruction-gates)
for the requested accumulator, the selector can use [specialized tiles](../features/clumsy-kernels.md).
These require one unbatched product, positive K and 16-byte aligned input
addresses and pitches. A is row-major; B may be row-major or
transposed. The output can start at an odd byte offset. Matrix instructions
can round differently from scalar FMAs.

For row-major B with at most 32 rows of A, CPU and native HIP (F32 sums
on HIP) can prefetch a 32×32 tile with masked rows. This needs K in
multiples of 64 and N in multiples of 32. The ordinary selector waits
for K ≥ 256 and limits the grid to two groups per compute unit (64 units
on CPU or when unknown). If the selector prefers `Fast` GEMV for a single
row, it keeps that choice when the 16-column strips give more than one
workgroup per compute unit.

For transposed B with at most 32 rows, CUDA and CPU use 32×64 when N and K
are both multiples of 64. CPU waits for K ≥ 256. At K ≥ 256, native HIP
with F32 sums, and CPU when the 32×64 tile doesn't fit, use 16×16 for N
divisible by 16 and K divisible by 32. This tile loads both inputs directly
into registers and limits the GPU grid to eight groups per compute unit.
Both tiles mask unused rows and defer to preferred `Fast` GEMV jobs.

Larger tiles require complete panels. With transposed B, CUDA prefers the
three-slot K64 pipeline and HIP has a dedicated K32 copy. Both can use
64×64 even on small grids, as can CUDA when only K32 fits. With row-major
B, CUDA can switch to 64×64 as soon as the 32×32 grid exceeds one group
per SM. HIP normally waits for 64 full tiles.

When a 64×64 tile competes with 128×64, the CUDA K64 pipeline and both HIP
layouts wait for at least three tall groups per two compute units before
doubling the tile height. This halves the reads of B but also halves the grid.

The general 64×64 and 128×64 tiles use K32. With F32 sums, 128×128 uses
K64 on CUDA and K32 on HIP. CPU can run 128×128 with either accumulator
and K64. The selector considers this square for transposed B when the
CUDA pipeline above isn't selected. [Parameter tuning](autotune.md#dense-matrix-products)
can also try it for row-major B.

For 256×128, HIP uses K32 for either layout and the selector waits for
K ≥ 64. CUDA uses K64 with F32 sums or K32 with F16 sums. Its selector
waits for K ≥ 768 and at least five-sixths of the SM slots filled across
all passes. It considers row-major B only with F16 sums and at least 128
tiles. CPU emulates the CUDA tiles without the GPU grid or occupancy checks.

## Scaled FP8

Use `ScaledFp8Args<T, D>` with matching E4M3FN or E5M2 codes and a dense
output. Set `gemm` to the [launch packet](#launch-packet) with both input pointers
at their logical origins. For each `Fp8Scales`, point `values` at the first
F32 decode multiplier of the **original** payload, not the view.

After binding the pointers, call `args.select(None)` on CPU. On GPU, use
`args.select(Some(modules.image_fact::<ScaledFp8Image<ScaledFp8Args<T, D>>>(&NN)?))`.
`None` as a result means no compatible entry is exported. Use the selected
entry's CPU admission or native plan with launch options `()`. Aligned,
unbatched products can use [packed tiles](../features/clumsy-kernels.md#gemm-routes)
instead of the general masked worker.

- For tensorwide scales, set both `columns` fields to zero. The inputs keep
  the usual strided and broadcast layouts.
- For E4M3FN with a scale per activation row, set only `lhs.columns` to the
  physical row width. The weights still use one scale.
- For E4M3FN with Row128 activations and Cell128 weights, set both widths.
  Each K origin must be a multiple of 128 within its physical row.

For each nonzero width, set `offset` to the view origin in codes from the
payload base. K must be contiguous and stay in one physical row. Step by
the physical width between rows (columns of B) and by whole rows between
batches. A zero batch stride still broadcasts.

The [order of scaling and summing K32 partials](../tensors/scaled-fp8.md#fp8-weight-computation)
is fixed, though rounding within a partial can vary. CPU emulates the packed
matrix step. GPU images
with [FP8 instructions](../features/clumsy-compute.md#instruction-gates) load
packed bytes. For short products with transposed B, CPU and native HIP can
load directly into registers when N is divisible by 16 and K by 32. The
selector prefers this up to 32 rows for K ≥ 512. With tensorwide or row
scales it also covers 33–63 rows for K ≥ 1024 and 64 rows for K ≥ 4096.
Other images widen to F16 exactly during staging, using CUDA half
matrix instructions where available or scalar FMAs. Even on widening images,
one partial covers 32 K terms, not 16. K = 0 reads no scales.

## Weight-only FP8 and MXFP8

Use `Fp8WeightArgs<T>` for F32, F16 or BF16 activations and output.
Set `gemm` to `GemmArgs<T, u8>` with `rhs` pointing at the **16-byte-aligned
header** of the original [encoded allocation](../tensors/scaled-fp8.md), not
at the first code. `Fp8Weight::new(format, dtype, offset)` returns `Some(weight)`
for tensor-scaled E4M3FN and E5M2 or grid-scaled E4M3FN with F32, F16 or BF16
reconstruction. Choose `dtype` independently of `T`. Count `offset` in codes
from the start of the payload to the view origin.

Import `Fp8WeightProduct` and call `args.select()` on CPU, CUDA or HIP.
For K < 64 or a nonunit K stride on either input, it returns `None`: decode
the weights once at their working precision and use dense GEMM on the same
device. Otherwise use the entry's CPU admission or native plan with `()`.

At load time the kernel selects the scale by original physical position,
multiplies in F32 and rounds to `dtype` before the dot product. Sums are F32,
with one final conversion to `T`.

- M < 16: MMVQ reduces each output across 32 lanes, independent of the dense
  GEMV policy.
- M ≥ 16: MMQ shares decoded weights across a 32×32 output tile. For BF16
  activations and [Row32 MXFP8 weights](../tensors/scaled-fp8.md#imported-1x32-weights)
  reconstructed to BF16, the tile uses the BF16 matrix step where available
  and scalar FMAs otherwise. This is weight-only, not FP8 activation quantization.

## Short rows and vectors

Build with `CLUMSY_CONFIG_SET=clumsy.numerical.policy=Fast` to let the CPU,
CUDA and HIP selectors use cooperative GEMV. F64 keeps F64 lane sums and
reduction. F32, F16 and BF16 use F32. Raw FP8 uses the requested F32 or F16 precision
for both the lane sums and the reduction tree. Bias and output conversion
come after the reduction. Splitting K can lose a small cancellation residual;
use `Pytorch` (default) or `Accuracy` to keep tiled GEMM. TF32 and
F16 inputs with F16 accumulation use tiled GEMM even under `Fast`.

On Vulkan, a `Fast` BF16 product eligible for cooperative matrices can use
[paired GEMV](../features/clumsy-kernels.md#additional-nn-matrix-shader-builds)
instead of computing a 16-row tile for one input row. Each lane reuses its
input pair for two neighboring outputs. The subgroup reduces both F32 sums
before one lane rounds and writes the whole output word.

GEMV needs at least 128 terms in K. For an N=1 result the same worker
computes the transposed product. In the general case, a single vector with
the matrix's shorter stride along K can stream the whole matrix once. For
other layouts or several rows, the general preference limits GEMV to eight
rows and 64 output elements per compute unit across batches (64 units on CPU
or when unknown). On HIP, multiple rows also need at least 32 terms per lane:
K ≥ 256 for adjacent columns (K ≥ 512 for F64) or K ≥ 1024 when lanes
follow K. Larger jobs benefit from sharing the weights in a tile. For BF16
on GPU, [split K](#split-k-for-bf16) can change this choice in either direction.

For F16 inputs with F32 sums and for raw FP8, GPU selectors instead compare
**vector groups** with the available tile for one unbatched product with
K-contiguous A and row-major or transposed B. Each group covers up to 16
adjacent columns or four outputs when lanes follow K. Even a tall, narrow
result can favor GEMV over a small grid of tiles that gather B. With F16
output, an eligible [packet tile](#tiled-products) can win much sooner.

For raw FP8, the choice depends on the image for the requested accumulator.
GEMV can beat a masked tile that widens the inputs, yet lose to a direct or
pipelined tile at the same shape. With transposed B, aligned inputs can feed
each lane four values at a time. A pitch or offset that prevents 16-byte tile
copies can still allow these four-byte loads. Even when both workers fit,
the HIP 64×64 tile gains ground when both input pitches are multiples of
64 bytes. Bind the actual views before selecting.

## Tiled products

F64 uses masked 32×32 tiles when the output has at least 65,536 elements
across batches and offsets within both panels fit `u32`. Otherwise it uses
16×16 tiles. Both use K16 panels.

TF32 and F16 with F16 sums use masked 32×32 tiles for general views. CPU
and CUDA `sm_80+` also have packet variants for one unbatched product with
aligned 16-byte origins and pitches, row-major A, row-major or transposed B
and complete K panels. The 128×128 (transposed B only), 128×64, 64×64 and
32×32 variants require complete output tiles. Narrower strips can also
handle partial outputs: 32×16 for F16; 32×16 for whole TF32 tiles and
16×16 for TF32 edges. No input packing step or change to the accumulation
order is required.

CUDA normally wants 64 or more complete tiles before choosing a larger
worker over a strip. With transposed B it avoids a sparsely filled last
pass of 128×128 tiles. F16 also needs K ≥ 512 and at least one such tile
per SM; TF32 prefers 64×64 over 128×64 below three tall tiles per two SMs.
If the smaller workers need deeper K panels than the product supplies,
CUDA keeps the smallest eligible packet tile rather than gathering.

For F32, F16 and BF16 the usual threshold for a 64×64 tile is 64 tiles'
worth of output. Offsets within both staged panels must fit `u32`. Otherwise
the host selects 32×32. For F16 and BF16 on HIP, the usual threshold here
and for larger tiles is one tile per physical compute unit (CU), not per
workgroup processor (WGP). An unknown CU count defaults to 64.

For `Fast` F16 with F32 sums on GPU, the host also weighs the cost of the
copies for a single unbatched product. Below two 64×64 tiles' worth of output
per SM or CU, the general 32×32 worker can win by exposing more parallelism
or avoiding a masked column load. For example, a multiple of 32 columns can
fill every small tile but leave the last large tile half empty. An eligible
packet worker can still favor 64×64 on the same shape.

For `Fast` BF16 with K ≥ 512 on a split-capable image, the host can keep
32×32 to expose more parallelism when 64×64 would give less than two
tiles' worth of output per unit. This applies to unbatched views with
partial K16 panels (row-major B on HIP, less than one tile per SM on
CUDA) or two input origins lacking 16-byte alignment on CUDA.

F16 and BF16 with F32 sums can share inputs across larger, unmasked tiles
for a single unbatched product with both inputs row-major and 16-byte aligned
origins and pitches. These require whole tiles. The host tries them in order:

- **128×256**, when exported, reuses each activation across four times as many columns as
  128×64. CUDA needs complete K32 panels, K ≥ 768 and normally at least five
  sixths of the SM slots filled across all passes (one block per SM). HIP
  needs complete K16 panels and K ≥ 64. CPU exercises the K32 pipeline at
  K ≥ 64. At K ≥ 768, `Fast` F16 can use a smaller grid: three quarters of
  a pass on CUDA or five sixths on HIP. CUDA still avoids a nearly empty
  second pass.
- **128×64** provides four times as many blocks for the same output and
  needs only a nonzero multiple of 16 terms in K. Half the usual tile count
  suffices on GPU for `Fast` F16 if K ≤ 256 or no packet worker is selected,
  and for `Fast` BF16 to F32 at K ≥ 512 on a split-capable image.

For **F16 or BF16 output with F32 sums**, CPU and matrix-instruction images
can also stage packets directly from either orientation of B. This needs one
unbatched product, 16-byte aligned input origins and K-contiguous A with a
16-byte aligned pitch. Transposed B needs the same K layout. Row-major B
needs only an even column count and even pitch in elements: the worker copies
pairs when it cannot copy eight values at a time.

- With transposed B, **128×128** needs complete output tiles, whole K32
  panels and normally two tiles per SM or physical CU on GPU. One per two
  SMs suffices on CUDA under `Fast` for both output types. On HIP, `Fast`
  F16 can use the **128×256** grid threshold above at K ≥ 768. For `Fast`
  BF16 on a split-capable HIP image, one tile per CU suffices at K ≥ 512.
- **64×64** and **32×32** can mask both output edges. CUDA needs whole K32
  and K64 panels respectively. HIP and CPU use K16, except for 32×32 with
  row-major B, which uses K32. On CUDA under `Fast`, a small grid can
  still use **64×64** when K ends halfway through a K64 panel. This avoids
  gathering transposed B without padding K. A single K32 panel is too short
  to pay for that switch. Short row-major products with complete 32-column
  strips can also favor the smaller tile. For BF16, a pitch that needs
  four-byte copies favors **64×64** even on complete strips.
  [GEMV](#short-rows-and-vectors) can still win on narrow products.
  When both packet depths fit, `Fast` BF16 on CUDA favors **64×64**
  above two 32×32 tiles' worth of output per SM at K ≥ 512. If either
  input's rows (columns for transposed B) can start partway through a
  32-byte sector, K ≥ 256 suffices. This choice does not require split K.
  With four-byte copies of row-major B, keep **32×32** through three rounds
  of jobs if N ≤ 64, or if the final 64-column tile is short and A rows
  start on 32-byte boundaries. This keeps more jobs in flight without
  giving up the deeper K64 panels.

For **BF16 inputs and F32 output**, `Fast` on CUDA and HIP matrix images
also offers direct packet tiles for transposed B. Both inputs need unit K
stride and 16-byte aligned origins, with a 16-byte A pitch and at least
4-byte alignment for B's column pitch. Use one unbatched product with K > 0.

- **128×128** needs complete output tiles, K32 panels and a 16-byte B pitch.
- **64×64** and **32×32** mask output edges. They use the same panel depths
  as for BF16 output. When K ends mid-panel or B has only word alignment,
  they copy B in pairs and gather any short K tail.
- For the two larger tiles, the output must cover at least `ceil(SMs / 2)`
  tiles on CUDA or one per physical CU on HIP.

These copies keep the K16 steps in order and need no packing buffer. An
ineligible view still works through the general strided tiles.

## Split K for BF16

When there are too few output tiles to keep the GPU busy, `Fast` can give
several workgroups different parts of the same dot product. This is only for
BF16 inputs, BF16 or F32 output and a native matrix-instruction image with
the matching finish. `Pytorch` and `Accuracy` never split K in these kernels.

`select_bf16` and `select_bf16_f32` return a direct entry and an optional
split plan. From K ≥ 512, a preference for GEMV or a direct
tile does not rule out a split. The ordinary selector ranks the actual
views and loaded workers without timing. [Local measurement](autotune.md#dense-matrix-products)
can compare the direct and split schedules within the same workspace bounds.

Count 32×32 output tiles across all batches **before** partitioning.
Above four tiles per CUDA SM or HIP CU, or if even two planes exceed
the workspace budget, use the direct entry.

For a single unbatched row or column, both backends compare GEMV against
complete split plans. This requires K-contiguous A and either row-major or
transposed B. For a single column, B must also have unit K stride.
Each plan pays for its longest K chain, the work per SM or CU, the extra
launch and the actual F32 planes. A single column keeps GEMV as the
direct fallback. A single row can also use a direct 32×32 packet tile.
The fastest copy per tile need not win: pairing columns can leave too few
groups, while splitting again can turn whole panels into masked copies.
For example, K = 3136 divides into four whole K16 partitions but not
four whole K64 partitions.

With row-major B, a pitch that forces narrow copies can favor splitting
even when a direct tile covers the same columns. The final column tile
matters too. The general K16 worker can read aligned rows in 16-byte
packets, but a partial tile must gather at every K step. More partitions
shorten that wait without increasing the total number of K16 steps.
Synchronous word copies need separate half loads for an odd final column.

On wider rows, GEMV's lanes read short fragments from many different rows
of B. The cost of sustaining those reads can tip the balance back toward
splitting, especially for long reductions. But splitting still reads B
once. When B outgrows the reported L2 on a pipelined image, interleaving
more planes of four-byte copies can lose to fewer planes or to GEMV.
Here the general K16 worker can win by visiting adjacent column tiles
within a plane. With synchronous copies, the advantage of aligned K16
reads diminishes as the bytes of B per compute unit grow. Masked K32
copies can then win even at the same partition count.

With transposed B, the host counts how many 32-column tiles each unit
would get **without** a split. A pipelined copy can already overlap work
from several tiles, so splitting just to fill the last round may not pay.
With synchronous copies, staggered row starts can favor shorter K chains.
Pairing columns to reuse A also becomes less attractive on wide grids when
B rows repeatedly start at the same offset within 1 KiB, especially 4 KiB.
When a short final K panel or B pitch forces narrower word copies, a wide
grid of short dots can still favor tiles: GEMV must set up and reduce many
independent groups. On larger inputs the cost of streaming B in words can
favor GEMV again. Splitting K doesn't reduce the amount of B to read.
For a single output column, the relevant K16 pitch is A's row stride instead.

For other products:

- On HIP, prefer GEMV for fewer than 1024 terms and at most 64 outputs
  per CU. For longer dots this preference narrows to 16 outputs per CU
  with both K strides equal to one and B's column stride greater than one.
- Short dots need a smaller grid to pay for the extra launch. When a
  direct packet worker is preferred, only split if the partitions can
  also copy packets, including masked copies. At 1024 ≤ K < 2048 the
  usual limit is half a 32×32 tile per unit. HIP allows one tile per CU
  for a single row of tiles or when whole wave halves replace masked
  quarters. On a small CUDA grid, the **64×64** fallback for BF16 output
  when K64 doesn't fit improves the direct option without displacing a
  preferred split.
- For transposed B with F32 output, CUDA prefers direct packets below
  K = 1024, or below K = 4096 when the 32×32 tile can copy whole panels
  with a 16-byte B pitch. Above two 32×32 tiles' worth of output per unit,
  CUDA normally keeps direct packets even for longer dots. HIP prefers direct
  packets on these larger grids below K = 2048, except from K = 1024
  when halves can pair columns and copy B in words. For longer dots with
  no whole-panel halves, direct packets can still win on a grid with an
  odd number of complete 32-column tiles per row.
- Use two or four F32 planes, or up to eight for BF16 output. Smaller
  grids can use more partitions to shorten the serial K loop. For example,
  5×608×5568 with row-major inputs on 76 SMs or 64 CUs has 19 output tiles.
  Eight partitions give 152 jobs that share B across the five rows, using
  95 KiB of scratch. F32 output uses four partitions.
- On CUDA, normally allow up to three SM rounds of 32×32 jobs for
  staged quarters. A fourth round would cost as many serial K steps as
  two rounds of halves and twice the scratch traffic. At K ≥ 2048 with
  B rows or columns crossing sectors and N > 64, the masked word worker
  can also use **five** rounds of quarters instead of three of halves.
  Don't break whole K64 halves to do this. Above four rounds of split
  jobs, staggered B copies favor the masked word worker even when whole
  packets would fit.
- For BF16 output on CUDA with M ≥ 32 and K ≥ 2048, compare halves to
  the direct 32×32 packet grid the same way. With row-major B, stop
  splitting above one direct round for wide copies, but allow three
  rounds of halves when both choices use four-byte copies.
  With either B order and either output, a B pitch that rules out 16-byte
  copies can favor masked halves again at K ≥ 4096. If the 32×32 grid
  just entered its third round, halves shorten the K loop. To pay for
  the extra launch, require at most half a fifth round of split jobs.
- On HIP, irregular gathers can use four planes even above one tile per
  CU. For one matrix with transposed B, M ≥ 32 and N a multiple of 32,
  the general gather keeps every column lane busy. Use at most two planes
  once halves supply three rounds of jobs; stay direct once the third
  unsplit round is at least half full. Count jobs including padding for
  these comparisons, but only real cells against the storage limit.

The split plan selects its first pass in `split.partial`. Packet copies
require one unbatched matrix, 16-byte aligned input origins and K-contiguous
A with 16-byte aligned rows. The staged workers allow partial M and N tiles.
Their preferred copies require equal numbers of whole K panels per partition:

| B layout | Required alignment | CUDA panel | HIP panel |
| --- | --- | --- | --- |
| Transposed (unit K stride) | Even column pitch in elements | K64 | K16, or K32 for paired tiles |
| Row-major (unit N stride) | Even N and even row pitch in elements | K64 | K32 |

For transposed B with an even column pitch, the BT entry reads pairs along
K when the pitch prevents 16-byte copies. Even when both widths work, CUDA prefers
pairs for a single row if B columns can start between 32-byte sector
boundaries. For matrices, require at least one full 32×32 tile. If B
columns can cross sectors and the unsplit grid exceeds ¾ tile per SM,
B alone can justify the extra copy instructions. At K ≥ 2048 this can
favor splitting even two direct rounds of wide copies. On smaller grids,
A rows must also cross sectors. Count one slot per SM per round of
workgroups: the split grid must fill at least 5/6 of the slots or cover
more than one and a half rounds.

An odd column pitch puts adjacent BT columns on different halves of a word.
By default these products keep the general split worker. With the
[odd-pitch option](build-configuration.md#odd-column-pitches-in-bf16-split-k),
the BT worker selects element-aligned loads before the K loop and keeps
the general worker's K16 partition boundaries. With an even pitch in either
layout, the edge worker can copy a lone final column without reading past it.
Both use 32×32 tiles for short panels and gather only the incomplete panel
at the end of each partition, if any.
For example, K = 5145 split four ways gives 81, 81, 80 and 80 K16 steps;
the final step uses nine real terms.

The selector can use fewer planes to keep whole packets when no masked
worker is available. For matrices with at least two rows and columns,
CUDA prefers whole K64 panels when extra masked groups would take more
than one round of SM slots and either the rows are sector-aligned or B
is row-major with fewer than 32 rows of A.
Non-packet direct products can also split with a general gather.

On HIP a workgroup can share A across two adjacent 32-column tiles in
either B order. The 32×64 worker requires whole K32 panels per partition.
For matrices with at least two rows and columns, the selector normally
pairs an even number of column tiles with at least three 32×32 jobs per
CU, counting all partitions. It can also pair on smaller grids or leave
one column tile unpaired:

- With row-major B, at least four column tiles save two or more reads of
  each A panel. Require enough real output cells across the planes to
  fill one 32×64 tile per CU. Padding doesn't count. For BF16 output above
  two 32×32 tiles' worth of cells per CU, an unpaired column can favor
  direct packets instead: the split must save at least two A reads, and
  with wide copies it needs K > 2048.
- With transposed B and N > 32, prefer pairs whenever the single-wave
  worker cannot run. This also halves the number of K panels to stage.
  Even against a wave, use pairs above two 32×32 tiles' worth of cells
  per CU if they save at least two A reads per row of tiles.

Above one 32×32 tile per CU and K > 2048, count the **paired** jobs
before choosing the number of planes. For example, 192×480×3200 with a
transposed B pitch of 3206 on 64 CUs has 90 square tiles but only 48
pairs per partition. Four planes give three rounds of work, shortening
the K loop compared with two rounds of halves. A pitch that forces
transposed word copies can justify a fourth round to overlap more loads.
With no whole halves, masked K16 copies of transposed B can benefit
from four planes up to two square tiles per CU.

On gfx12 wave32 images, a single wave can compute a 16×16 tile instead.
Both M and N must be multiples of 16 and each partition must contain the
same number of whole K16 steps. The wave reads A and B directly into
registers. Transposed B needs a 16-byte aligned column pitch. Row-major B
needs an even row pitch in elements; neighboring lanes exchange BF16 values
to form columns.

A single-wave tile exposes more parallel work, so its availability can
reduce the number of partitions. When K16 panels divide evenly into halves
but not quarters, prefer halves over masked quarters if each plane fills
at least one wave tile per CU. For row-major B, require padding in the
32×32 grid to offset the cost of the lane exchanges.
Above one square tile per CU, don't add
planes to pair columns when N < 64 and a wave can compute halves without
padding. At a given partition count, prefer a wave even on a grid that
favors pairing if N < 64, B is tightly packed in row-major order and each
partition has at least 1024 terms.

Each partition writes one F32 plane of `M × N × batches` elements in GPU global
memory, separate from the workgroup's shared panels. A second kernel
adds pairs of planes in a fixed order, without atomics. On HIP it strides
over the output with at most four groups per CU. For BF16 output it adds
the optional bias once and rounds only the final result. Regrouping can
change rounding or lose a small cancellation residual.

For 512×48 output, two, four and eight planes take 192, 384 and 768 KiB.
Workspace is limited to **24 KiB per SM or physical CU** for an unbatched
matrix and 16 KiB per unit for batches and vectors. Count real output cells, not tile
padding. This is a ceiling, not a reservation. `DenseGemm` reuses
the allocation for both output types and grows it only as needed. Warm
up before recording a `CaptureFrame` to retain the workspace for replay.
Allocation failure due to insufficient memory, a frame without enough warm
storage or bare graph capture selects the direct entry before either pass.

## Launch packet

Point each input at its logical origin except for the
[weight-only FP8 header](#weight-only-fp8-and-mxfp8). Strides count elements, not bytes.
`m`, `n`, `k`, the batch rank and matrix strides are `u32`. On devices and
for packet-only CPU entries, offsets inside each staged panel must also fit
`u32`. Masked CPU entries gather wider views using pointer-width offsets.
`len` counts output elements across all
batches. `axes` holds three planes of `u64`: batch dimensions, then left and
right batch strides in elements. A zero stride broadcasts that axis. Rank
zero reads no metadata. See [shader limits](../features/clumsy-kernels.md#additional-nn-matrix-shader-builds).

- [Packed GGML products](packed-ggml.md) (MMQ and MMVQ) are unaffected. They own
  the separate `MatmulArgs` launch packet.
- The cuBLASLt and hipBLASLt adapters in `clumsy-gpu-driver` and the
  `clumsy_compute::nn::Gemm` numerical policy are unchanged.

The [tile interface](../features/clumsy-compute.md#matrix-tiles) takes its
separation of loads, arithmetic and final stores from the designs of CUTLASS
(BSD-3-Clause) and Tensile (MIT). Device launches have no CPU fallback.

## AMD RDNA4: peak FP32 needs dual issue

The RX 9070 XT has 4096 stream processors and an advertised boost up to
2.970 GHz. Its published FP32 vector peak is 48.7 TFLOP/s, close to the RTX
4080's approximately 49 shader TFLOP/s. Counting one FMA as two operations:

- One FP32 FMA per lane per clock: `4096 * 2 * 2.970 GHz = 24.33 TFLOP/s`.
- Two independent FP32 FMAs per lane per clock: `4096 * 4 * 2.970 GHz = 48.66 TFLOP/s`.

These are arithmetic ceilings at the stated frequency. Real clock, loads,
barriers, occupancy, address work and dependencies reduce sustained GEMM rate.
The published FP16 vector peak is also 48.7 TFLOP/s; do not double the dual-issue
FP32 peak again merely because half arithmetic is packed.

**Qualify the FP32 inner loop for VOPD.** RDNA4 VOPD is wave32-only and requires
independent operations. FMAC destinations must have opposite VGPR parity;
corresponding source operands must satisfy the VGPR bank restrictions. GFX12
also allows the same VGPR with the same operand size in the corresponding source
positions, so sharing an A operand between two output columns can work. Scalar
source/literal limits also apply. Inspect actual physical registers after LLVM
allocation, not just source-level pairs or a count of all `v_dual_*` opcodes.

The decisive pattern is:

```text
v_dual_fmac_f32 ... :: v_dual_fmac_f32 ...
```

Inspect the main K loop, odd-K tail and scalar fallback separately. A paired
instruction in the fallback does not establish pairing in the tiled loop.
Compare workers with the same loads, geometry and synchronization when measuring
the effect of pairing. Packed `v_pk_fma_f16` is a separate half-ALU mechanism;
matrix `v_wmma` is outside this ALU baseline.

For a loop with D paired-FMA instructions and S single-FMA instructions, report
`2D / (2D + S)` as the fraction of FMA updates paired, weighting repeated paths
by their execution counts. Schedule independent output accumulators to expose
pairing while preserving each output's K order. Missing VOPD can halve the
arithmetic ceiling; it cannot explain an arbitrary multi-millisecond slowdown.

Sources: [RX 9070 XT specifications](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070XT.html),
[RDNA4 ISA section 7.8](https://docs.amd.com/api/khub/documents/uQpkEvk3pv~kfAb2x~j4uw/content),
[NVIDIA RTX 4080 announcement](https://www.nvidia.com/en-us/geforce/news/rtx-40-series-graphics-cards-announcements/).
Use `llvm-objdump-23 --disassemble IMAGE.hsaco` for these LLVM 23 GFX1201 artifacts.
