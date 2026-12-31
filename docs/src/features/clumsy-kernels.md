# Clumsy's Kernels

This page covers selected shader entries, gradient destinations, accumulation,
selection adjoints and the built-in dense and packed GEMM routes. Native
selection requires a compatible loaded image and a launch that fits the
device's reported resources.

On `wasm32-unknown-unknown` the catalogue uses the built-in family list. The
`backend` SDK supports initialized devices through `Adapter::new`, but linker
registration of modules and providers is native-only. This is separate from
using `wasm32` to build shader bitcode.

The `backend` SDK supports optional [memory domains, capacity snapshots
and recoverable allocation errors](../backends/dynamic.md#capacity-and-allocation-errors).
WGPU reports a domain when PCI information is available, but not free bytes.

## Author build commands

The installable `clumsy-kernels-artifact` command compiles CUDA cubins and AMDGPU
code objects with feature `cli`, and SPIR-V/WGSL with feature `spirv`. It shares
argument and build owners with `cargo xtask`; only xtask selects repository
families and their defaults. Named downstream CUDA/shader modules and native
targets build concurrently. The installed package contains the native compiler
helpers, including the CUDA scheduler source. See
[installation](../getting-started/installation.md#gpu-kernel-build-cli) for setup.

## Native complex kernels

For CUDA and HIP, [select](../kernels/build-configuration.md#selecting-device-kernels-for-iteration)
`dtype-c64` or `dtype-c128` in the `unary` and `binary` families. Selection
follows the complex operand, even when the result is real or a U8 mask.
For example, `kernel-abs-squared,dtype-c64` writes F32, and
`kernel-mul,dtype-c64` includes C64 × C64, C64 × F32 and F32 × C64.
Complex sums use the `reduce` family on F32 or F64 component views. On CPU,
CDECIMAL128 and CDECIMAL512 use the corresponding real Decimal sum entries.
See [Tensor operations by backend](clumsy-tensor.md#operations-by-backend)
for the supported signatures. There are no complex backward entries.

## Shader storage

For WGPU, [select SPIR-V, WGSL or both](../backends/wgpu.md#enable-and-select)
independently of generation. WGSL-only catalogues expose only the entries
that translated. [Browser WebGPU](../backends/wgpu.md#browser-webgpu) uses
WGSL and the same eight-byte packet slots for view offsets as a 64-bit host.

The standalone SPIR-V compiler preserves exact byte offsets and element stride
for ordinary initialized storage. Every touched physical U32 word, including
tail padding, must be allocated and initialized.

| Form | Support and limits |
| --- | --- |
| Integer scalars of 1–16 bytes and scalarized byte spans | Loads, copies and stores at aligned or explicit unaligned addresses; includes ordinary `u64`, `u128`, byte arrays and three-byte `U24` storage. Portable transport uses U32 words without Int64. |
| Matrix fragment copies | Fixed, nonvolatile copies and moves up to 256 bytes. Above 16 bytes both operands must be word-aligned and the length a multiple of four. Private spans must fit a known pointer-free allocation. |
| Fixed byte fills | Nonvolatile fills with a constant 32-bit byte count preserve the exact span and neighboring bytes. A counted loop avoids expanding a large fill into many instructions. Runtime lengths and volatile fills remain unsupported. |
| Read-only bindings and selected reads | Writes through read-only bindings are rejected. Copied handles, byte displacements and branch-defined resource PHIs preserve binding identity; selected reads touch only the chosen binding. Arbitrary integer addresses remain unsupported. |
| Logical packet views | Packet phase includes the complete resource-relative byte origin. F32 RMSNorm packet IO and vectorized dense inline F32 full sum preserve four-element accumulation and scalar tails without requiring physical 16-byte buffer alignment. |
| Private arrays and structs | Pointer-free fixed local objects support dynamic scalar indexing, including native F64 through pairs of U32 words, byte/half-word constructors and original field offsets. Local pointers can select among a finite set of static entry-block allocations. Escaping pointers, pointer cycles, volatile/atomic accesses and unresolved copy/helper forms remain unsupported. |
| Copy transport | Shader `cp_async` copies complete synchronously through logical views. Exact byte prefixes are copied and the suffix is zero-filled with complete U32 destination stores; uninitialized destinations and empty copies are supported under the ordinary alignment, physical-word extent and disjointness contracts. Peer publication still requires a workgroup barrier. |
| Packed vector and array values | Fixed integer/vector bit transport exposes byte, half-word and F32 lanes to scalar legalization. Ordinary two-F32 loop accumulators use the existing U64 word-graph lowering in portable records. Equality of fixed arrays packed into integers up to 128 bits compares their words without requiring wide arithmetic, including shared word-aligned stride packing used by several layout tests. |
| Wide values beyond storage transport | Supported U64/I64 arithmetic includes division/remainder, leading-zero counts, absolute value and signed min/max, using word-pair lowering or native Int64. Software integers also support signed/unsigned three-way comparisons with 64-bit operands and results. General I128 arithmetic, surviving aggregate/helper boundaries, and other unsupported intrinsic forms remain outside the profile. |
| Wide integer to BF16 casts | Ordinary U64/I64 inputs round directly to BF16 in software and native integer records, preserving low integer bits at rounding boundaries. |
| Wide integer and float casts | Scalar U64/I64 conversions to/from F32/F64 work with software or native integers. Integer-to-float rounds once, ties to even; Rust float-to-integer casts saturate and map NaN to zero. Raw LLVM conversions retain their defined input domain. F64 endpoints require Float64 admission independently of Int64; constrained and vector conversion forms are not covered. |
| F64 to narrow integer casts | Direct F64→I8/U8/I16/U16 saturation preserves F64 boundaries without rounding through F32. NaNs become zero and out-of-range values clamp to the destination range. Float64 is required; Int64 is not. |
| [WGSL F32 literals](../backends/spirv.md#float-comparisons) | Selections and control-flow joins carry the bits of negative zero (Accurate SiLU), infinities and NaNs, including domain errors in Log, Log1p and PowF gradients. Ordered `==`, `<`, `>`, `<=` and `>=` support either infinity. Direct arithmetic or stores of non-finite literals are not translated. |
| [WGSL workgroup barriers](../backends/spirv.md#workgroup-memory-and-barriers) | The generated kernel takes `workgroup_id` and `num_workgroups` by value so the dispatch guard stays uniform. A branch on a lane ID still cannot enclose a workgroup barrier. |
| [WGSL arithmetic shifts](../backends/spirv.md#signed-integer-operations) | A scalar `OpShiftRightArithmetic` on a U32 word preserves its sign bit, including private array indexing in packed GGML products. Vector and other-width arithmetic shifts are not translated. |
| [WGSL extended multiplication](../backends/spirv.md#multiply-high-and-number-extrema) | Scalar `OpUMulExtended` on U32 words returns both halves of the product. This covers GGML Stream-K scheduling and F32 nearest-resize backward bounds, not vector or wider products. |

Partial writes preserve neighboring bytes owned by other invocations; the
complete logical value is not atomic. A Float64 record also supports ordinary
eight-byte F64 storage and bitcasts through U32 words independently of Int64.
Wider atomics remain unsupported. This compiler support does not change Tensor
admission or which entries the runtime archives publish.
The [shader profile](../backends/spirv.md#current-profile-and-numerical-policy)
lists the independent arithmetic and execution restrictions.

## Additional pointwise shader builds

The standalone [SPIR-V builder](../backends/spirv.md#build-the-existing-kernel-example)
discovers source-eligible generated wrappers by default, including the following
qualified configurations. `cargo xtask spirv` uses the same discovery for every
family. Each selected entry must compile or produce an explicit failure;
the builder never publishes a silently successful subset. Compilation support
does not qualify Tensor admission.

| Entry group | Values and operations | Exports | Workgroup X |
| --- | --- | --- | --- |
| Flat unary backward | 34 F32 and 33 F64 rules with same-type gradients; 30 BF16 rules each with BF16 and F32 gradients | 127 | 64 |
| [Flat unary backward](../kernels/unary-backward.md) with F32 gradients | 30 F16 operations; `sqr`, `cube`, `powf` and `powi` on raw E4M3FN and E5M2 | 38 | 64 |
| Grouped unary | Selected F32 operations, including grouped contiguous `abs` | 35 | 64 |
| Full affine | F16, contiguous and strided; native Float64 intermediates required | 2 | 64 |
| Binary `packet128` | F32/F16/BF16 arithmetic and extrema; U8/U16/U32 extrema; U8 comparisons and bitwise AND/OR | 32 | 64 |
| Binary `Tiles2` | Prepared arithmetic, comparisons, extrema, bitwise operations, accumulation and gradients | 96 | 64 |
| Ternary `Tiles2` | Combined flat/prepared `where` and FMA; prepared clamp gradients | 41 | 64 |
| Transpose | Accumulation, multiplication backward and clamp backward | 13 | 256 |

The [unary declarations](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/unary/src/unary_exports.rs),
[backward declarations](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/unary/src/backward_exports.rs),
[binary declarations](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/binary/src/exports.rs)
and [ternary crate](https://github.com/Wireless4024/clumsy-tensor/tree/main/clumsy-kernels/ternary/src)
own the exact export names. Select their existing `kernel-*` and `dtype-*`
features when building. For example:

```sh
cargo run --locked -p clumsy-kernels-artifact --features spirv -- \
  spirv --locked --manifest-path clumsy-kernels/ternary/Cargo.toml \
  --features dtype-f32,dtype-u32,kernel-fma,kernel-where-u32 \
  --entry clumsy_fma_f32_contiguous,clumsy_where_u32_f32_inline_grid_stride1 \
  --target-dir "$PWD/target/spirv-pointwise/build" \
  --out-dir "$PWD/target/spirv-pointwise/artifacts"
```

Omitting `--name` keeps the output as standalone entries and receipts.
Dispatch along X. Prepared `Tiles2` shaders stride over pairs of workgroup
widths, so a capped grid can cover the full input. Transpose shaders reuse
a padded 32-by-33 workgroup tile and require 256 workers. Grouped and
packet128 entries retain their packet alignment and planner requirements.
Flat unary backward packets reject external metadata. [Tensor](clumsy-tensor.md#backends)
packs non-contiguous inputs and seeds on WGPU. The grouped entries are alternatives
for the native grouped planner, not extra Tensor operations.

WGPU uses the flat and `GridStride1` entries for binary maps, `where_cond`
and FMA. Tensor-bound clamp accepts flat and prepared axes in the same
entry. [Accumulation](#initialized-accumulation), multiplication and right-hand
division gradients, and clamp gradients use flat and prepared `Tiles2`
entries. For these gradients, wide axes require packing the non-contiguous
sources on the device instead of binding native metadata. Packet, transpose
and other traversal choices remain alternatives for the native planners.

Check the receipt for a record without optional capabilities: F64 arithmetic
requires native Float64. Full F16 affine preserves its rounding contract with
internal F64 arithmetic; it has no portable record or WGSL translation. Other
entries may also lack WGSL, as each build receipt reports. FloatExpansion and
BigDecimal remain excluded. F64 SiLU and affine standalone entries retain F64
arithmetic and scalar packet values; they require Float64, SZN64 and RTE64,
without Int64 or F64 denormal preservation. Tensor checks the backward entry's
requirements before recording a nonempty tracked launch.

F64 ELU and Tanh also compile as standalone contiguous and strided entries.
Their F64 `copysign` legalization uses U32 words and changes only the sign bit,
preserving signed zeros and the magnitude's NaN payload. The entries still require
native Float64 and its declared float controls; they do not require Int64.

F64 PowF's contiguous, strided and backward entries also compile with software
Int64. The compiler decomposes its nested unsigned high products into word
arithmetic, including the shared high halves and shift by 73. This bounded
normalization does not admit arbitrary I128 arithmetic; Float64 remains required.

F64 minimum and maximum packet128 entries compile and preserve their scalar
tails under the bounded, nonzero dispatch profile. Their packets still require
the existing alignment and planner proof. These entries require native Float64,
SZN64 and RTE64; they have no portable record or WGSL translation.

## Indexing shader builds

The standalone builder accepts U8, U16, U24, U32 and I64 indices. Supply
external U64 metadata through `BoundAxes`, not a native pointer. The caller
must validate shapes, indices and addressed spans, initialize physical words
including padding, and keep output storage disjoint from all inputs.

| Entry | Values and execution contract |
| --- | --- |
| Validate indices | One 32-lane workgroup per active row, grid-striding over 1,024-index chunks. Even empty input writes one U64 status. |
| Gather, index-select | U8, U16, U32, I64, F16, BF16, F32, F64. Scalar and contiguous slice reads; one Y group covers slice tiles by striding. |
| Scatter, scatter-add, index-add | Same values. One writer per axis lane, in source order, with `update_phase = 0`. No dynamic scratch. The two-phase floating-point atomic exports are excluded. |
| Index backward | Seed → destination: F32 → F32, F64 → F64, BF16 → BF16 and F32 → BF16. Each destination gathers its contributions without launch-owned scratch. BF16 → F32 also compiles for all five index widths, but [Tensor](../tensors/indexing.md#value-gradients) requires an F32 seed for an F32 destination. |

These are low-level SPIR-V exports, not Tensor dispatch guarantees. Check the
record's device requirements, including Float64 where needed.

## Convolution and spatial shader builds

Build the `conv` family for standalone SPIR-V and dispatch along X with
`[64, 1, 1]` workgroups. Use the prepared shapes and element strides, with
byte origins in the buffer fields. Keep each dense output disjoint from
its inputs. These entries use the direct workers, not the CUDA/HIP
pointwise matrix schedule. The [Tensor convolution routes](clumsy-tensor.md#convolution-family)
use all 32 ordinary and transposed forward entries and all 12 input and weight
adjoints. Each padded input axis (expanded axis before cropping for transpose)
must fit U32, not just the individual packet fields.

Tensor also uses all 32 [pooling entries](../tensors/pooling.md): 16 plain
forwards, four with saved winners, ten adjoints and two max tangents. Bind
the winner slot even for a plain forward. Only the paired max entries write
it, one byte per output for tracked windows of 2–256 elements.

The remaining 37 entries serve [columns](../tensors/image-columns.md) and
[resize](../tensors/resizing.md). The 16 im2col and col2im entries cover
both spatial ranks and are each other's floating adjoints. Nearest and
bilinear use 14 forward and four backward entries. The three bicubic entries
run one axis at a time; floating backward reuses them with transposed rows.

| Entry | Stored values and constraints |
| --- | --- |
| 1D and 2D convolution, transposed convolution, im2col, col2im, average and max pool, nearest resize | U8, U16, U32, I64, F16, BF16, F32, F64. Use OI weights for convolution and IO for transpose. Fold sums overlapping contributions. |
| Convolution input and weight gradients | F32, F64, BF16. F16 requires F32 seeds and output. BF16 also accepts F32 seeds with BF16 or F32 output. Represent 1D as a singleton height. |
| Max pool gradients | F32, F64; F16 with F32 gradients; BF16 with F32 or BF16 gradients. Keep the first equal maximum and the last NaN. Paired entries can save and reuse U8 offsets for windows of at most 256 elements. |
| Average pool and resize gradients, max pool tangent | F32, F64. |
| Bilinear resize | F16, BF16, F32, F64, U8, U32. Supply both scale precisions. Integer interpolation requires Float64. A full spatial identity copies the source. |
| Bicubic axis | F32 or F64 coefficients matching the values, or U8 with signed I16 coefficients. Bind U64 row offsets and indices for the selected spatial axis. |

Check each record's capabilities before dispatch. F64 arithmetic needs
Float64 even when 64-bit integer operations use software.

## Host Decimal reductions

With `bigdecimal`, the `reduce` family exports sum, min, max, argmin and
argmax for DECIMAL128 and DECIMAL512 on the host only. Use `PreparedReduce`
and its ordinary dimensions and strides, not a tiled extrema plan. Min and
max need a value in each output bucket. Index entries write U32, choosing
the first logical tie or zero for an empty axis. See the
[Decimal reduction contract](../development/bigdecimal-scientific.md#reduction-contract).

## Reduction shader builds

Use the workgroup `[X, 1, 1]` declared by each entry and dispatch along X.
Check device limits first: even a record without optional capabilities can
require 1,024 invocations. F64 arithmetic requires native Float64 and the
record's float controls, not native Int64. Sum-to-shape, inline full sum, tiled extrema,
the row extrema mask, both unpartitioned row scans, softmax, normalization,
class validation and cross-entropy report shader invocation counts through
`TypedKernel::admission`. Regular row
adjoints use 32 invocations per row (per column for weight gradients). BF16
RMSNorm terms and input gradients and the BF16 softmax F32 finalizer use one
logical invocation per element. For extrema this admits a single pass over fewer
than 2^31 nonempty input values. Use `PreparedReduce::shader_extreme_plan`
for scalar-width tiles and keep the unused partials binding distinct.
For the subset exposed through Tensor, see
[reductions and normalization](clumsy-tensor.md#reductions-and-normalization)
and [class loss](clumsy-tensor.md#sorting-indexing-and-loss).

F32 softmax has WGSL translations for all row widths. The subgroup entry for
1,025–2,048 columns exceeds the [guaranteed WGSL storage for function variables](../backends/spirv.md#entry-records).
F32 cross-entropy and its backward pass translate for all five label types.
WGSL is also available for F32 LayerNorm moments and affine, and for both
passes of forward and reverse partitioned cumulative sums. Bind the statistics
and partition totals as `read_write` even in the pass that only reads them.

| Entry | Values and packet contract | X |
| --- | --- | --- |
| Sum to shape | F32, F64. U64 dimensions then strides, retained axes before reduced axes. Empty reductions write positive zero. | 32 |
| Column sum | F32, F64. Batched workgroup-Y tiles or logical 32-lane inputs. Height is `16 / output_vec`. | 512 |
| Minimum, maximum, argmin, argmax | BF16, F32, F64. Use the prepared dimensions, physical strides and logical strides. Match `V` to the output vector width (1, 2 or 4). Index outputs are U32; strict entries select the first logical tie or NaN. | 512 / V; 1,024 for simple indices |
| Full sum; sum of squares | F32/F64 full sum with inline or external axes; contiguous BF16/F32 squares widened to F64. Keep the logical worker count across passes. | 512 |
| Class validation; cross-entropy and backward | U8/U16/U24/U32/I64 labels. One invocation writes the U64 status even for zero labels. For fewer than 2^31 logits, one workgroup per row writes an F32/F64 loss or a gradient per logit. | 1; 32 |
| Softmax | Dense F32, F64. Select a subgroup or register entry covering the entire row, or the streaming entry. | 128; 1,024; 1,024 |
| Inclusive cumulative sum | F32 rows, forward and reverse. Partitioned scans use at most 512 totals, one per contiguous partition in scan order. | 512 |
| RMSNorm and RMS statistics | BF16 with F32 accumulation, F32, F64. The wide-row entries cover BF16, F32 and BF16 with unit-offset scaling in F32. | 32; 256 |
| LayerNorm moments and affine | F32, F64. Moments writes separate mean and reciprocal standard deviation arrays; affine reads both. WGPU needs a distinct buffer for each array and the output. | 512; 256 |
| Softmax, RMSNorm and LayerNorm gradients | F32, F64. Normalization input and weight gradients read interleaved `[rows, 2]` statistics, not the two affine inputs above. | 32 |
| BF16 backward reductions | Softmax uses stored BF16 probabilities and seeds with at least 128 columns. RMSNorm weight sum accepts BF16 or F32 seeds and produces F32 columns. | 128; 512 |
| Dense backward maps | BF16 RMSNorm weight and projection terms and input finalization; F32 softmax output from saved terms and row dots; F32 extrema mask from strided inputs. | 64 |

Validate spans and layouts before dispatch. Keep output and writable scratch
disjoint from inputs and each other. Retain unused binding slots, including
the forward loss's gradient slot. Finish each producing dispatch before
reading its results: for example, bind the square sums as `partial_source`
for the final pass, or keep scan totals and the original source unchanged
for the matching partition scan. Cross entropy uses the shared 32-lane tree
at every width; rounding can differ from wider CPU and CUDA/HIP trees.

For column and extrema tiles, put the logical geometry in the packet, **not**
in the dispatch Y and Z counts. A capped X grid strides over groups and
partitions. For a split reduction, keep the planned partial layout through
the final dispatch: extrema use the same scratch binding twice; column
sums read the first output as their next input, including padded columns.

## Attention and recurrent shader builds

Build `nn` or `transformer` for standalone SPIR-V and dispatch along X.
Bind every packet view, even an unused input such as the weights in QK.

| Family | Entry and packet contract | Workgroup X |
| --- | --- | --- |
| `nn` | KV append: F32 to F32 or BF16, or BF16 to BF16. Use distinct physical slots and element offsets into the cache. | 64 |
| `nn` | Paged F32 QK and AV. Map query heads to KV groups; the block table need only cover visible keys. | 32 |
| `nn` | Streaming BF16 forward, dense or paged. One workgroup per token and query head; dimensions 1–512, key tiles of 16, 32, 64 or 128. Requires 2,576 bytes of workgroup memory. The training entry also writes one F32 natural-log LSE per row. | 64 |
| `nn` | Streaming BF16 backward. One workgroup per query head traverses all tokens and accumulates F32 gradients without atomics. Bind ten storage views plus the packet. Initialize dK/dV to zero in physical-slot, query-head, channel order. | 32 |
| `nn` | Flash split combine: 2–128 splits, head widths 1–512. F32 partials, BF16-rounded F32 or BF16 output, or unrounded F32 basis output. | 128 |
| `nn` | Attention backward preparation: BF16 output and BF16 or F32 upstream gradient. Bind separate F32 row deltas and dQ scratch. Only the BF16 gradient permits a padded scratch count. | 32 |
| `nn` | Attention backward finalization: optionally scale each physical K or V gradient and round to BF16 before summing groups of 1–127 query heads. | 32 |
| `nn` | TurboQuant query and output transforms: row-major F32 rotation, strided BF16 queries to F32, or F32 values through the transpose to BF16. | 64 |
| `nn` | Rotary on the first 64 of 256 channels: BF16 forward, F32 backward with saved BF16 factors. | 64 |
| `nn` | Strided complex F32 [magnitude or power](../tensors/spectral.md), forward only. Requires Float64 and its float controls. | 64 |
| `transformer` | Four-tap causal delta convolution: token-major BF16 input and output, F32 weights and separate BF16 history buffers in channel-major order. Bind the past buffer even when `has_past` is zero. | 128 |
| `transformer` | Delta SiLU and QKV split: packed BF16 rows, three distinct BF16 outputs, Q/K group width and repetition count, SiLU evaluator. | 128 |
| `transformer` | Delta gates: token-major BF16 projections, per-head F32 bias and signed rate, sigmoid evaluator and separate F32 decay and BF16 update outputs. | 128 |
| `transformer` | Delta normalization and backward: token-major BF16 input, head-major F32 normalized rows or seeds, token-major F32 input gradient. Width 128. | 32 |
| `transformer` | Gated output RMS normalization: matching 128-wide BF16 input, gate and output rows, one F32 weight vector, epsilon and SiLU evaluator. | 32 |
| `transformer` | Single-token F32 gated delta: key-major 128×128 state per head. Bind separate outputs for the new state and readout. Requires nine storage bindings including metadata. | 32 |

For [Fast WGPU inference](../backends/wgpu.md#qwen35-text-inference), count
one invocation per token and channel for convolution, per packed input element
for QKV (before repetition), and per token and head for gates. Count one
32-lane workgroup per 128-wide query/key or gated output row and sixteen per
head for the recurrent step. The normalization backward entry remains standalone:
tracked fusion requires the eager column-sum reduction order, while WGPU uses
indexed axis sums. The two paired-slot replay packets have no shader form.

For split combine, select the smallest covering dimension bucket (32, 64,
256 or 512) and round the split count **up** to a power of two for the
entry name, not the packet. Supply initialized partials and natural-log LSE
in split-major order. Bind a writable F32 final LSE for every row, including
inference: byte offset zero is not a null pointer. Empty splits carry
negative infinity; a completely empty row publishes positive infinity.
The split and backward entries are separate stages. Matrix-engine tiled attention,
its atomic adjoint, matrix-layout dQ conversion, FP8 and TurboQuant cache
encoding and TF32 tiled rotations are not shader exports.

## Additional NN matrix shader builds

For weight-only and biased products in `nn`, bind the batch dimensions and
both stride planes in a separate U64 buffer. Weight-only products take the **whole**
encoded allocation, including its scale header. `rhs_offset` and both RHS
strides count decoded elements, not compressed bytes.

| Entry | Values and launch contract | Workgroup X |
| --- | --- | --- |
| Weight-only MMVQ / MMQ | F32, BF16 or F16 activations and output. Scalar-scaled E4M3FN or E5M2, or grid-scaled E4M3FN weights. Decode to F32, BF16 or F16 before F32 accumulation. | 32 / 128 |
| Biased product | BF16 inputs, column bias and output. Add bias before conversion; empty K copies the bias. | 64 |
| MMA three-stage: Compact (64×64), Wide and Deep (64×128), Large (128×128) | TF32 and BF16 with F32 accumulation; F16, E4M3FN and E5M2 with F32 or F16 accumulation. | 128 |
| MMA Wide single-stage (64×128) | BF16 or F16 with F32 accumulation. | 128 |
| Split-K: partials, then reduction | Aligned row-major F32. Full 64×128 tiles, 1–32 equal partitions of whole K16 panels. Make all partial planes visible before the second dispatch. | 256; 64 |
| Unit-lower solve | Dense F32, implicit diagonal. Reserve 16 KiB per workgroup. Shader admission counts one group per eight RHS columns per batch through 256 rows, then one invocation per column per batch. [Tensor's adjoint](clumsy-tensor.md#matmul-routes) reuses this entry. | 256 |

The MMA entries use software matrix arithmetic, not a hardware matrix
instruction. Supply one nonempty, dense product with 16-byte-aligned inputs,
either B orientation, complete N tiles and whole K panels (128 bytes for
Deep, 64 otherwise). For an incomplete M tile use `_m_tail`. The dense FP8
inputs differ from encoded weight-only products. BF16 Wide also has a
`_wide_u32` entry for packets with 32-bit dimensions.

For standalone WGSL, check `SPIRV_BUILD_WGSL_LIMIT` as well as the device's
workgroup storage. Full-tile TF32 Compact fits both
[reported limits](../backends/spirv.md#entry-records). Single-stage BF16 Wide
with `_m_tail` exceeds the guaranteed 8192 bytes of function variables.
Naga accepts it; other compilers may not.

Compare each record's [`workgroup_bytes`](../backends/spirv.md#workgroup-memory-and-barriers)
with the device grant. For example, BF16 Wide needs 36 KiB with hardware
subgroups and 37 KiB with software subgroups. Single-stage Wide needs only
12 or 13 KiB, while Deep needs 72 or 73 KiB. The fused last-workgroup split-K
route remains excluded because it needs device-wide completion ordering.

## Optimizer shader builds

Build `optim` for [AdamW on Vulkan SPIR-V](../backends/wgpu.md#first-order-training).
For standalone launches, pass coefficients from
`AdamWConfig::prepare` for the current step, including the Nesterov flag.
Use disjoint initialized buffers and dispatch one invocation per value along X,
rounding up to complete workgroups.

| Entry | State | Workgroup X |
| --- | --- | --- |
| AdamW | F32 parameters, gradients and two F32 moment arrays | 64 |
| BNB8 AdamW | F32 or BF16 parameters, optional F32 master, BF16 or F32 gradients, two byte-code arrays and F32 scales | 256 |

Both BNB8 entries also have WGSL translations. Dense AdamW needs five
storage bindings and BNB8 needs nine, including metadata.
Bind a separate master view even when unused. For every 256 elements or partial block, supply one scale
per moment and one writable status byte. Reject the update if any status
is nonzero: a failed block may already have changed some parameters.

## Shared execution shader builds

The standalone builder also supports these entries with static workgroup
scratch. Their source declarations supply the required `[X, 1, 1]` workgroup
automatically. They retain their unsafe packet contracts;
decoding a shader packet does not replace the host algorithm's validation.

| Entry | Values | Workgroup X |
| --- | --- | --- |
| LayerNorm vector | F32, groups of four columns with 16-byte aligned input, weight, bias and output origins. Writes the output and both statistics; otherwise use [moments and affine](#reduction-shader-builds). | 128 |
| Ordinary ALU matrix product | F32, including declared external batch metadata | 256 |
| Inline ALU matrix product | F32, BF16, F16, E4M3FN or E5M2 storage and F32 accumulation, up to four simplified batch axes | 256 |
| Inline [cooperative GEMM](../backends/spirv.md#bf16-cooperative-matrices) | `Fast`, aligned dense BF16 input and transposed weights, whole 16×16×16 tiles, subgroup BF16/F32 KHR matrix support; no WGSL | 64 |
| Inline cooperative GEMV | BF16 storage, F32 reduction, one input row and dense transposed weights under the [GEMV conditions](../kernels/alu-gemm.md#cooperative-bf16-gemv) | 256 |
| F64 ALU matrix product | F64 with native Float64; shader K8 panels, edges and both B orientations | 256 |
| Direct-A ALU matrix product | F32; row-major or physically transposed B; full 64×128×16 tiles | 256 |
| Two-stage overlap matrix product | F32; full 64×128×16 tiles, staged in shader K8 panels | 256 |
| Two-stage fragment matrix product | F32; full 64×64×8 tiles | 256 |
| Shared FMA matrix product | F32; matrix edges, K tails and declared external batch metadata | 256 |
| Wide-stride ALU matrix products | BF16/F32 BT, F16/F32, F16/F16 BT, and E4M3FN/E5M2 with F32 or F16 accumulation BT | 256 |
| Small transposed ALU matrix product | BF16 storage, F32 accumulation | 32 |
| [Real FFT/STFT](../tensors/spectral.md) | F32 forward; supported radix lengths through 1024. One workgroup per frame with 16 KiB of scratch. | 128 |
| Heap argsort | U8, U16, F16, BF16, U32 and I64 keys, U32 indices | 64 |
| Heap keys-only sort | U32, I64 | 64 |

These workers stride across groups or rows, so a capped grid can reuse their
scratch while preserving ownership. LayerNorm's moments entry still requires
a device admitting 512 invocations. FFT uses 16 KiB of shared storage and
requires validated framing and radix factors. Narrow keys-only sorting and
the tiled/radix sorting routes remain excluded from shader exports because
their write ownership or launch-sized scratch contracts differ. Tensor uses
[heap argsort and checked gather](../tensors/sorting.md#layouts-and-execution-costs)
for narrow sorted values on WGPU. CPU, CUDA and HIP use packed comparison
networks for 2–128 columns, radix tiles for 129–4096 and sorted
runs with ordered merges for wider rows across all eight supported key types.

The F64 ALU and F32 overlap shaders each use 12,544 bytes of workgroup storage.
Their K8 panels keep the ordered contraction and fit the 16 KiB default;
CPU/CUDA/HIP retain K16 panels. The overlap entry still requires complete K16
input tiles. F64 retains its Float64 and float-control requirements and has no
portable record or WGSL translation.

Here BT denotes the entry supporting a transposed right operand. The wide-stride
BF16/F32, F16/F32 and FP8/F32 builds include a portable record
using software wide integers. Their F16-accumulating counterparts currently
require native Float16 and Float64 and have no WGSL translation. The four
F32-accumulating builds publish WGSL accepted by Naga, but exceed WGSL's
guaranteed function-variable budget; another implementation may refuse them.
These requirements are independent of native Int64.

The direct-A and fragment workers have native checks in both records for
single and multiple panels, multiple output tiles, and idle workgroups in an
oversized dispatch. Their raw entries require the nonempty full-tile domains
accepted by their host plans; these checks do not extend that admission to
zero-sized matrices.

The shared F32 worker separately has native checks in both records for
matrix edges, empty contractions, panel boundaries, transposed B and gapped
or broadcast batch operands. Its empty-output return remains supported.

## Data shader entries

The Data family's low-level SPIR-V catalogue includes these operations. Each
has a record that requires no optional shader capabilities. Workgroups below
are `[X, 1, 1]`.

| Operation | Values | Workgroup X |
| --- | --- | --- |
| External strided copy | U8, U16, U32 or U64 storage words; dense output | 64 |
| Uniform and normal fill | F32, BF16 | 64 |
| Dropout | F32, F16, BF16 | 64 |
| Tensor-scaled E4M3FN and E5M2 encoding | F32, F16 or BF16 source; one supplied F32 scale | 64 |
| Tensor-scaled E4M3FN and E5M2 decoding | FP8 payload and one F32 scale; F32, F16 or BF16 output | 64 |
| Grid E4M3FN encoding | F32, F16 or BF16 source; FP8 payload and F32 scales | 32 |
| Grid E4M3FN decoding | Block-scaled FP8 payload and F32 scales; F32, F16 or BF16 output; flat or inline views | 64 |
| Scaled E5M2 peak reduction | E5M2 source; F32 peaks | 32 |
| Scaled E5M2 to E4M3FN transcoding | E5M2 source; E4M3FN payload | 64 |
| FP8 scale header | F32 peak; 16-byte header | 64 |

For `clumsy_copy_<word>_strided64`, bind the source, output and a read-only
`BoundAxes<2>` view in that order. The view contains the dimensions followed
by source strides in words. The U64 metadata still has to fit the shader's
addressing limits. [Tensor WGPU copy](../backends/wgpu.md#supported-execution)
uses this entry for sources that need more than four axes.

Random seeds, streams and logical sample offsets keep all 64 bits, including
in the portable record. Dropout retains the `2^32` drop-all cutoff. The
[shader packet](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/shader_arg.rs)
still bounds lengths and buffer views; a wide logical sample index does not
allow a wider memory access.

Uniform, normal and dropout also have F64 entries, with no portable record.
They require native Float64 and the entry's float controls. See
[Tensor random numbers](clumsy-tensor.md#random-numbers) for WGPU support.

The block-scaled E4M3FN decoders preserve the physical scale grid across logical
origins and inline strided views. Cell128, Row128, imported Row32 and full-row
scale sharing are supported, including partial cells and empty work. See
[Tensor quantized storage](clumsy-tensor.md#quantized-storage) for the
corresponding WGPU operations.

The three grid encoders have both portable SPIR-V and WGSL translations.
Shader row collectives require the listed workgroup of 32 invocations. Check the
[Data source declarations](https://github.com/Wireless4024/clumsy-tensor/tree/main/clumsy-kernels/data/src)
for entry names and the built receipts for the selected workgroup sizes.

These low-level artifacts do not by themselves enable operations through
Tensor's WGPU provider or inference. The [provider guide](../backends/wgpu.md)
describes its separate execution coverage.

Decimal casts are **host entries only**, not shaders. The Data family's
`bigdecimal` feature supplies the [Decimal cast pairs](clumsy-tensor.md#casts),
with a status byte per element for float imports, narrowing and integer exports.
For complex pairs, a single status byte covers both components.

## GGML shader entries

Build `ggml` with `--features ggml`. All thirteen weight formats have F32,
F16 and BF16 decode entries. Tensor [Q8_0 encoding](clumsy-tensor.md#quantized-storage)
and standalone launches use one job per block. Supply
complete blocks of 32 F32, F16 or BF16 values. Each 64-worker group strides
over blocks. The payload contains a binary16 scale and 32 signed bytes per
block. Bind the read-only source again for the unused header view; the
payload and status retain bindings 2 and 3.
IQ4_XS, Q4_K, Q5_K and Q6_K encoding still require private byte arrays
outside the shader profile. Their decoders are separate entries.

For both Q8_0 and tensor-scaled FP8, initialize the status word to zero.
The encoder writes only the payload. Reject the result on nonzero status,
even when other workers have already written valid blocks.

For a standalone packed vector product, pack the F32 or BF16 activations
first, then dispatch the matching MMVQ entry with the completed pack. Its
36-byte activation blocks include a sum and are **not** Q8_0 weight blocks.
Use the [packed product declarations](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/ggml/src/packed.rs)
for the recipe and scratch sizes. Bind LHS, RHS, output, batch axes and
packed storage in that order, then the packet. Reserve unused bindings.
Use a one-dimensional grid and the shader's workgroup, not a CUDA/HIP plan.

| Stage | Standalone SPIR-V | Workgroup X |
| --- | --- | --- |
| Vector pack | Strided rows and broadcast batches; separate contiguous, unbatched F32 row entry | 32 |
| MMVQ | All 13 registered weight formats; one to four activation rows per tile / five to eight | 128 / 64 |
| Matrix pack | D4, Ds4 and D2s6 layouts | 32 |
| MMQ, Split-K and Stream-K | All 13 formats at 64×16 and 64×32 (weight rows × activation rows); Q8_0, Q4_K, Q5_K and IQ4_XS also at 128×32. Q5_K, Q6_K, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS and IQ4_XS also support whole-K 64×64. | 256 |
| Split-K sum / Stream-K finish | Completed F32 planes / matching boundary slots, with F32 or BF16 output | 64 / 256 |

For MMQ, complete the matching matrix pack before multiplication. Split-K
requires an F32 output plane per part; Stream-K requires two writable F32 tile
slots per worker after the pack. Finish only after the product writes are
visible. Check the device's [workgroup storage grant](../backends/wgpu.md#device-limits)
against the record, even for 64-row tiles. For example, Q8_0 needs 23.5 KiB
at 64×32 and 42.5 KiB at 128×32. These packed products quantize the
activation as well. Tensor WGPU instead multiplies the original activation
by the [reconstructed weight](clumsy-tensor.md#matmul-routes).

WGSL translations of whole-K, Split-K and Stream-K products can exceed the
[WGSL limits](../backends/spirv.md#entry-records)
on function variables (including Q4_K and Q5_K tiles) or both function
variables and array constructors (including IQ1_S). Check
`SPIRV_BUILD_WGSL_LIMIT` before relying on them outside Naga.

## Initialized accumulation

The binary family's dedicated BF16/F32/F64 accumulation entries add into an
initialized dense destination on CPU/CUDA/HIP. Sources may be contiguous,
strided or broadcast with matching logical dimensions. The source must be
disjoint or have the exact identity mapping of the destination; arbitrary
overlap is unsupported. Each element uses the configured Add operation and
stores its result before another invocation. These entries are separate from
ordinary binary mapping, whose output must be disjoint from both inputs.
On WGPU the source must be disjoint; exact self-add uses Add and a copy
because one buffer cannot be both a read-only and writable binding.
On CUDA and HIP, rank-two transposed sources with two tile-sized axes use a shared-memory
exchange to keep source reads and destination updates coalesced; partial
edge tiles and padded source columns are supported.

## Dropout gradient destinations

On CPU, CUDA and HIP, dropout and replay read F32, F64, F16 and BF16 views
directly with up to six normalized axes when the element count and maximum
relative element offset fit `i32`. Strides select the source, never the Philox
word. A contiguous overwrite uses the dense entry without that `i32` limit.

Detached backward uses the same overwrite entries for dense F32 or F64
gradient destinations. Overwrite never reads the destination. Accumulation
adds the rounded product (positive zero for discarded lanes) to the
initialized destination in the same precision.

WGPU reuses the forward F32 or F64 entry on the cotangent. Tensor packs
strided seeds when needed and accumulates the replayed contribution separately.

## Multiplication gradient destinations

The binary family's first-order multiplication entries publish a contribution
directly into a dense destination, either overwriting or adding to initialized
storage. CPU/CUDA/HIP share contiguous, prepared strided and external-metadata
traversals. Sources can share read storage but must be disjoint from the output.
F32/F64 preserve their own precision; BF16 saved values support BF16 or F32
cotangents, including an F32 seed with a BF16 destination. The product rounds in
the seed dtype, then in the destination dtype, before the destination Add.
Overwrite does not read the previous destination.
When both sources are rank-two transposes with tile-sized axes, a shared tile
coalesces their independent source pitches and the dense destination access.
Native dispatch requires enough complete tiles to fill the planner's four
workgroups per compute unit; smaller work keeps the scalar traversal. The tile
stores the destination-rounded contribution before publication.

## Division gradient destinations

The binary family's right-hand division contribution shares CPU/CUDA/HIP
contiguous, prepared strided and external-metadata traversals. It evaluates
`(lhs / rhs) / rhs` with two ordered Full divisions, rounds the seed product,
applies its sign, and converts to the destination dtype before a separate
rounded Add. Overwrite does not read the old destination. F32/F64 retain their
working precision; BF16 saved operands and BF16 or F32 seeds use F32 work, with
BF16 or F32 destinations according to the declared signature.

This worker requires `algebraic_on_accurate` to be disabled so the Full
quotients keep their order. Tensor retains its composed rule for relaxed Full,
broadcast reductions and recorded derivatives. Saved inputs and seed can share
read storage, but all must be disjoint from the dense writable destination.

## Clamp gradient destinations

With `bigdecimal`, the host unary family exports `sign`, `floor`, `ceil`,
`round`, `relu`, `affine`, scalar `clamp`, `powi`, same-width `powf`, `sigmoid`,
`silu`, `gelu`, `elu`, `erf` and `normcdf` in both directions for DECIMAL128
and DECIMAL512. It exports `asin` for forward only.
The ternary family exports forward `Fma` and
tensor-bound clamp for both widths. Tensor composes the [clamp gradient](clumsy-tensor.md#differentiation)
from comparisons, selection and broadcast reduction in the same precision.

The ternary family's tensor-clamp backward entries read the seed and three
saved operands, then publish one requested parent's contribution directly on
CPU, CUDA, HIP and WGPU. F32/F64 keep their working precision. BF16 operands compare in
F32 and accept BF16 or F32 cotangents; the selected contribution converts to
its declared destination dtype before Add. Rejected predicates publish positive
zero, including when the seed is NaN. Add still performs the zero contribution;
Overwrite never reads the old destination.

The input receives the seed on `lo <= x <= hi`, the lower bound on
`x < lo && lo < hi`, and the upper bound on `x > hi || hi < lo`. Each requested
parent publishes separately in input/lower/upper order, including repeated
operands. The shared worker supports contiguous, prepared four-source and wide
external metadata. Prepared indexing proves the count and every source span;
source origins and strides are independent. Rank-two column-major views with
independent source pitches can use a 32x32 tile and padded 32x33 exchange of
destination-typed contributions. Source reads and destination read/modify/write
are contiguous within their respective worker groups. Native dispatch requires
enough complete tiles to fill four workgroups per reported compute unit and at least
three quarters of padded tile cells to contain logical values. Underfilled or
sparse-edge work retains the scalar path. The planner validates source spans, destination
extent, the 256-item workgroup and shared capacity. Partial tiles participate in
both exchange barriers. Readable sources may overlap each other but must be
disjoint from the dense destination. The
[ternary family](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/ternary/README.md)
describes its selectors and typed packet.

## Ordered selection adjoints

CPU/CUDA/HIP indexing backward retains ordered F32/F64 accumulation and BF16
accumulation in F32 with one final output conversion. A vector selection whose
full source list exceeds the original entry's loaded shared capacity can use
256-byte membership bitmaps when at least 32 off-axis feature rows share each
index and source/output extents fit I32. The flat entry stages up to four
cotangents before their sequential additions, preserving source order without
global scratch or floating atomics. Smaller selections keep shared lists;
nonvector resource-limited cases and other excluded shapes keep the scalar map.

For overwrite scatter, CPU/CUDA/HIP can group long index rows in workgroup
memory. Only the last source write receives the corresponding gradient, and
overwritten base cells receive zero. Scalar searches cover excluded shapes.
The low-level entry and packet contract are described in the
[indexing family](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/indexing/README.md).

## GEMM routes

For [single-row GGML projections](clumsy-tensor.md#matrix-products), the
`reduce` entry `clumsy_rmsnorm_bf16_q8_1` can produce the dense activation
and the padded MMVQ vector together. The product still runs in `ggml`.
The [paired state kernels](../models/decoding.md#native-decode-replay) for
the same decode step belong to `transformer`. These CPU/CUDA/HIP paths
are separate from the standalone shader tables.

An ALU selection is not necessarily a scalar dot: GEMV, staged ALU, Shared64,
MMVQ and MMQ cooperate across lanes. The reference worker assigns one output to a
logical lane and iterates K serially. The following are the remaining common
boundaries after a vendor route declines or is disabled. `BT` means logical
B[K,N] backed by dense B[N,K], with strides [1,K].

| Product or condition | Current built-in route | Coverage opportunity |
| --- | --- | --- |
| Native BF16/F16/FP8, or permitted TF32, with an M edge and complete N/K panels | Native `_m_tail` when the image and mode support it | Covered by guarded matrix entries |
| BF16 BT after MMA rejection | [Cooperative GEMV](../kernels/alu-gemm.md#cooperative-bf16-gemv) for 1–7 rows under `Fast` with long, aligned inputs; staged ALU `_bt` at M>=64 and N>=128; `_bt_small` when the [packed small-tile policy](#packed-small-bt-policy) fits | Other small outputs retain reference; native N/K edges remain open |
| F16/F32 BT below M64 or N128 after MMA rejection | Separate `_bt_small` under the [packed small-tile policy](#packed-small-bt-policy), retaining F32 accumulation; larger BT tails use the ordinary staged ALU entry | Tiny outputs, short K and scalar-copy small tiles retain reference |
| F16/F16 BT after MMA rejection | Separate `_bt` under the [packed wide policy](#packed-wide-f16f16-policy), or `_bt_small` under the [packed small-tile policy](#packed-small-bt-policy), retaining F16 accumulation | Underfilled wide outputs, tiny outputs, short K and scalar-copy panels retain reference |
| Dense FP8 BT after MMA rejection | Dedicated staged ALU `_bt`, or `_bt_small` under the [packed small-tile policy](#packed-small-bt-policy), retaining the selected F32/F16 accumulation | Tiny outputs, short K and scalar-copy small tiles retain reference |
| Explicit TF32 BT when MMA is unavailable or N/K does not fit | Full-F32 reference through the NN-only export | Route through an existing full-F32 BT worker |
| Ordinary nonbatched F32 BT below M64 under the heuristic | Reference; broader tuning can consider Shared64 | Qualify small-output choices before widening the heuristic |
| Ordinary F32 N<32 or K<32 | Reference under the shared shortlist | Qualify existing workers excluded by that performance gate |
| Prepared native product whose batch axes are all singleton | Existing single-matrix routes after execution-axis normalization; logical output shape is retained | Covered under the same layout, numerical-mode, image and resource gates |
| Ordinary native F32 product with real batches, dense row-major A and dense row-major or transposed B | Shared64 under the [batched F32 policy](#batched-f32-policy) | Small work and other matrix layouts retain reference |
| Other native dense packets with batch axes remaining | Reference | Qualify cooperative traversal for each remaining product/layout; manually bound packets retain their supplied metadata |
| Padded or transposed A, or B outside supported dense orientations | Reference | Add stride-aware staging or explicit packing |
| Q2_K with F32 activation and M5–7 under a cold heuristic | Can decode to dense even though packed recipes exist | Select an eligible existing packed recipe |
| Dynamic/WGPU inline BT after batch simplification | Under `Fast`, prefer [cooperative GEMV](../kernels/alu-gemm.md#cooperative-bf16-gemv) for one eligible BF16 row or [cooperative GEMM](../backends/spirv.md#bf16-cooperative-matrices) for eligible BF16 tiles if offered | Otherwise use ordinary inline dispatch: reference below M64 or N128 or with distinct batches remaining |

FP64 BT has the same M64/N128 staged-ALU threshold; capture retains its
reference route. Empty output skips, while K0 requires only zero publication.
Those empty cases do not need a matrix kernel.

The BF16, F16/F16 and raw-FP8 `_bt` entries use the existing 64x128x16 ALU worker.
Their low-level plans accept N/K tails and element-aligned views that cannot
use packed loads. Selection
checks exports in the actual selected executable and validates its launch
resources. An older image without these entries uses the original ALU export;
the original names retain their NN and reference behavior in newer images.

### Batched F32 policy

Tensor's ordinary CUDA/HIP F32 matmul can offer Shared64 for genuine batches
when each A matrix has strides `[K,1]` and each B matrix has strides `[N,1]`
or `[1,K]` (transposed). Neither orientation needs a packing pass.
Automatic selection requires M, N and K at least 32 and total useful output
`batches * M * N >= 2048 * physical compute units`. This keeps at least half
of the 64-row tile useful and provides a minimum amount of parallel output
work. The budget is not a live-residency estimate or a fastest-kernel guarantee.

The shared worker traverses batch/tile pairs using the existing independent
operand origins. It supports broadcast batch axes, batch gaps, nonzero input
offsets and matrix tails, with contiguous output. Its 64x64 tile, K32 panels,
256 participants and full-F32 fused accumulation are shared with the
single-matrix worker. The loaded entry and launch resources must accept the
packet; missing optional entries and resource rejection retain the reference
route. See the [planner and entry](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/nn/src/matmul/fallback.rs)
and [Tensor admission](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/nn.rs).

The F32 autotuner still handles only nonbatched packets. Both B layouts have
CPU shared-worker and native SM89 coverage for batched products. On gfx1201
wave32, only row-major B has been checked. Tensor capture/replay and other
native architectures have not been qualified for this route.

### Packed wide F16/F16 policy

After native MMA declines, automatic F16/F16 wide staging requires dense
unbatched BT with M>=64 and N>=128, K>=64 divisible by four, and both input
views aligned to eight bytes. It also requires M×N >= 8192×physical compute
units: one useful 64x128 output-tile equivalent per distribution unit. The
budget counts useful output area, not rounded-up tiles containing masked rows
or columns. It is a conservative parallel-work budget, not an occupancy guarantee
or an optimal crossover for every shape.

`matmul::alu::wide_parallel_work` owns this admission rule. It avoids reducing
an underfilled output to a few long-running workgroups. Low-level explicit
launches retain the worker's wider legality, including odd K and element-aligned
views. This wide policy leaves the ordinary F16/F16 entry and F16/F32 wide path unchanged.

### Packed small BT policy

After native MMA declines, BF16/F32, F16/F32, F16/F16 and raw E4M3FN/E5M2 with F32 or F16
accumulation can use separate `_bt_small` entries. These stage 8x16x16 tiles
with 32 work-items. Automatic selection requires all of the following:

- Dense unbatched A with strides `[K,1]` and B with strides `[1,K]`, below the
  existing M64/N128 wide-tile boundary.
- M>=8, N>=16 and K>=64, with K divisible by four and both input views aligned
  for four storage elements (eight bytes for BF16/F16, four for FP8).
- At least four useful 8x16 tile equivalents per physical compute unit (M×N >= 512×units).
  BF16 with N>=32 and K divisible by 16 needs only two (M×N >= 256×units).
  Count actual output elements, not rounded-up tiles.
- The entry exists in the selected executable and its exact workgroup and scratch plan
  fits the loaded function's resources.

The policy is owned by `matmul::alu::small_parallel_work`; low-level explicit
small-entry launches also support odd K and element-aligned inputs, but those
cases are outside automatic selection. The full logical tile grid is used by
default, bounded by the device grid limit. An explicit smaller grid retains
grid-stride traversal. Scratch is 1,024 bytes for BF16/F16 or 640 bytes for FP8.
The same worker executes on CPU. It uses workgroup barriers without a native subgroup
width requirement; execution has been qualified on SM89 and gfx1201 wave32.
The lower BF16 work threshold has been measured on SM89 only.

Missing optional entries retain the ordinary ALU route. Empty K, distinct
batches, other storage modes and dynamic/WGPU dispatch keep their existing
coverage. F32 accumulation preserves ascending K order; the half-accumulator
modes still round each fused operation to F16 before final storage conversion.

### Other packed and dynamic routes

Explicit scaled-FP8 GEMM already masks M/N/K and supports batches. Weight-only
FP8 has cooperative MMVQ or SIMT MMQ coverage when K is contiguous and at least
64. BF16 activation with BF16 reconstruction of Row32 block-scaled E4M3FN also
has a matrix-worker specialization for M>=16 under the same K/stride predicate.
Short or strided exclusions can decode to dense. Packed GGML
matrix/vector workers cover all registered formats for their admitted physical
F32 reconstruction contracts, including output tails and batches. Decoding
each weight to BF16/F16 is a different numerical contract and cannot be
replaced by physical-F32 scaling solely by relaxing the selector.

Native preparation omits the batch table only when every output batch dimension
is one. It retains the full logical output shape and leaves real or zero batches
intact. Existing packed-GGML row packing can also use these single-matrix packets.
The inline shader packet additionally drops individual singleton axes and can
fold activation batches into M when they share one weight matrix. Native wide
packets do not fold real batches into rows. A configured frozen GGUF `Linear` can
use its physical-scale packed view even when an ordinary logical-BF16 matmul
would decode. Diagnose the actual caller before classifying that fallback.

See [GEMM workers and selection](../kernels/alu-gemm.md#native-mma-policy-and-launch-tuning)
for the worker geometry, numerical policies and image contracts.
