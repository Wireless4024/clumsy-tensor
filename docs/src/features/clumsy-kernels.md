# Clumsy's Kernels

This page covers selected shader entries, gradient destinations, accumulation,
selection adjoints and the built-in GEMM routes. Native
selection requires a compatible loaded image and a launch that fits the
device's reported resources.
The `download-kernels` feature [embeds prebuilt release archives](../getting-started/installation.md#gpu-kernels-for-a-registry-package)
for enabled CUDA and HIP backends. It does not select a backend or change target selection.

On `wasm32-unknown-unknown` the catalogue uses the built-in family list. The
`backend` SDK supports initialized devices through `Adapter::new`, but linker
registration of modules and providers is native-only. This is separate from
using `wasm32` to build shader bitcode.

The `backend` SDK supports optional [memory domains, capacity snapshots
and recoverable allocation errors](../backends/dynamic.md#capacity-and-allocation-errors).
WGPU reports a domain when PCI information is available, but not free bytes.

With `fastrace`, `profiling::perfetto` writes a finished trace to memory or
a file. The [clumsy-perfetto command](../development/profiling.md#open-a-trace-in-perfetto)
converts saved JSON Lines on a CPU-only host, including recorded device activity.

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
| `nn` | `clumsy_slab_q8`: append finite BF16 K/V to disjoint byte regions of one Q8_0 slab. Each head ends on a 34-byte block boundary. | 32 |
| `nn` | Paged F32 QK and AV. Map query heads to KV groups; the block table need only cover visible keys. | 32 |
| `nn` | Streaming BF16 forward, dense or paged. One workgroup per token and query head; dimensions 1–512, key tiles of 16, 32, 64 or 128. Requires 3,088 bytes of workgroup memory. The training entry also writes one F32 natural-log LSE per row. | 64 |
| `nn` | `clumsy_attention_stream_q8`: paged inference with the same streaming geometry, BF16 queries and output. K/V byte strides address the packed rows; only visible channels are decoded. | 64 |
| `nn` | Streaming BF16 backward. One workgroup per query head traverses all tokens and accumulates F32 gradients without atomics. Bind ten storage views plus the packet. Initialize dK/dV to zero in physical-slot, query-head, channel order. | 32 |
| `nn` | Attention backward finalization: optionally scale each physical K or V gradient and round to BF16 before summing groups of 1–127 query heads. | 32 |
| `nn` | Rotary on the first 64 of 256 channels: BF16 forward, F32 backward with saved BF16 factors. | 64 |
| `nn` | Strided complex F32 [magnitude or power](../tensors/spectral.md), forward only. Requires Float64 and its float controls. | 64 |
| `transformer` | Four-tap causal delta convolution: token-major BF16 input and output, F32 weights and separate BF16 history buffers in channel-major order. Bind the past buffer even when `has_past` is zero. | 128 |
| `transformer` | Delta SiLU and QKV split: packed BF16 rows, three distinct BF16 outputs, Q/K group width and repetition count, SiLU evaluator. | 128 |
| `transformer` | Delta gates: token-major BF16 projections, BF16 or F32 per-head bias, F32 signed rate or log-decay parameter, sigmoid evaluator and separate F32 decay and BF16 update outputs. | 128 |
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

The native FlashAttention kernels, split combine and encoded caches are not shader exports.

## Additional NN matrix shader builds

The `nn` [dense products](../kernels/alu-gemm.md#launch-packet) require
the output length and each input matrix span to be below 2³¹ elements.
Biased, scaled FP8, weight-only and split-K products have no shader entry.
Tensor decodes supported FP8 weights on WGPU before dense multiplication.

| Entry | Values and launch contract | Workgroup X |
| --- | --- | --- |
| `clumsy_gemm_f32_32x32` | F32 inputs and output. One group per 32×32 tile, 4 KiB per group. | 128 |
| `clumsy_gemm_f32_64x64` | F32 inputs and output. One group per 64×64 tile, 8 KiB per group. | 128 |
| `clumsy_gemm_bf16_f32_16x16` | BF16 inputs, F32 accumulation and output. One group per 16×16 tile, 2 KiB per group. Requires [16×16×16 subgroup cooperative matrices](../backends/spirv.md#bf16-cooperative-matrices). No portable record. | 64 |
| `clumsy_gemm_shader_{bf16,f16,e4m3fn,e5m2}` | Matching inputs and output, F32 sums. One group per 32×32 tile. | 128 |
| `clumsy_gemm_shader_bf16_coop` | BF16 inputs and output, F32 sums. One group per 16×16 tile, same cooperative requirement as the F32-output entry. Writes pairs of BF16 values; the output must be word aligned with an even column count. | 64 |
| `clumsy_gemv_shader_bf16` | One unbatched BF16 row times dense transposed weights `[N,K]`. Word-aligned inputs and output, even N and K, K ≥ 128. One logical subgroup per output pair, F32 lane sums and tree, one BF16 pair store. | 32 |
| Unit-lower solve | Dense F32, implicit diagonal. Reserve 16 KiB per workgroup. Shader admission counts one group per eight RHS columns per batch through 256 rows, then one invocation per column per batch. | 256 |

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

For known FP8 headers, CPU, CUDA and HIP use `clumsy_fp8_init` to write
the 16-byte tensor scale or 32-byte grid header and any grid padding.
This entry has no shader export. Shader encoders read the header through
a separate read-only binding.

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

For [Tensor WGPU inference](clumsy-tensor.md#matmul-routes), `PackedProduct::prepare_shader`
selects the vector pack and MMVQ for one to seven activation rows. From eight
rows it selects the matching matrix pack and whole-K 64×32 MMQ. Both routes
accept all thirteen formats. Only MMQ uses packed signed integer dots on
[supporting Vulkan devices](../backends/wgpu.md#shader-ownership-and-extension).
MMVQ, portable SPIR-V and WGSL use word arithmetic.

The temporary Q8 activation blocks are **not**
Q8_0 weight blocks. The vector layout includes a sum and takes 36 bytes per
32 values; the matrix layout takes 144 bytes per 128. Both pad K to 512.

For standalone launches, pack the F32 or BF16 activations first.
Use the [packed product declarations](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/ggml/src/packed.rs)
for the recipe and scratch sizes. Bind LHS, RHS, output, batch axes and
packed storage in that order, then the packet. The pack's unused output slot
is read-only: bind an initialized input again, not a fresh destination.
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
at 64×32 and 42.5 KiB at 128×32. Split-K, Stream-K, alternative MMQ tiles
and the separate contiguous F32 row pack are standalone shader options.

WGSL translations of MMVQ, whole-K MMQ, Split-K and Stream-K products can exceed the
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

## BF16 FlashAttention

Tensor uses the NN `flash` entries on CPU, CUDA and HIP. See
[paged attention](../tensors/paged-attention.md) for the Tensor and shader routes.

| Operation | Support |
| --- | --- |
| Forward | BF16 K/V, BF16 or F32 Q, independent strides, head widths 1–512. F32 Q narrows to BF16; the output uses the Q type with BF16 rounding. |
| Addressing and masking | Direct or block-table K/V, packed sequences, GQA, grouped single-token decode, causal and windowed attention, noncausal rectangular attention and prefix bounds. |
| Split-KV | F32 partials and natural-log LSE. Combine to BF16 or BF16-rounded F32; the basis entry keeps F32 precision. |
| First-order backward | BF16 Q/K/V and cotangent. Prepare with saved output, use the final forward LSE, then finalize requested gradients. Physical aliases accumulate in F32 before per-head BF16 rounding and GQA reduction. |
| Backward schedules | `Backward::entry()` selects a 40 KiB kernel on CPU, CUDA and HIP: `clumsy_flash_backward` through width 128 and `clumsy_flash_backward_256` above it. At widths 64 and 128, CPU and CUDA BF16 MMA images also offer `clumsy_flash_backward_resident` for direct and paged K/V. On CUDA, opt in to `RESIDENT_BYTES` (80 KiB) with `Modules<Cuda>::set_max_dynamic_shared_bytes` on that entry before planning. |
| Dense causal backward | For all three gradients of one direct self-attention sequence without a window or padding mask, use `DenseBackward::entry()`. Width 128 uses `clumsy_flash_backward_dense` on CPU or CUDA BF16 MMA (configure `RESIDENT_BYTES` on this entry on CUDA). Widths 256 and 512 use `clumsy_flash_backward_dense_256` on CPU, CUDA or HIP (40 KiB). |
| Dense gradient buffers | Run `Prepare`, dense backward, then `Finalize` for dQ. dK and dV each need BF16 `[tokens, query_heads, dim]` without a prior clear. For MHA these are final; for shared K/V reduce each with `clumsy_flash_finalize_bf16`, `group = query_heads / kv_heads` and `scale = 1`. |

## KV cache and encoded attention

Use the NN `cache` writers on CPU, CUDA or HIP. Supply a physical slot per
token and independent K and V strides. Write only private slots; scaled FP8
may also rewrite the live prefix of the page. The [Tensor caches](../tensors/paged-attention.md)
use these entries on native backends. [Shader writers](#attention-and-recurrent-shader-builds)
cover F32, BF16 and Q8_0 slabs.

| Storage | Append and attention |
| --- | --- |
| Dense | Append F32 to F32 or BF16, or BF16 to BF16. For F32 Q/K/V, `Forward<f32, Global<f32>>` selects `clumsy_flash_full_f32` for widths 1–128. It keeps F32 products, probabilities and output. Use `clumsy_flash_combine_basis` for split-KV, **not** the BF16-rounded `clumsy_flash_combine_f32`. |
| Separate F32 products | For causal paged GQA with any head width, run `clumsy_cache_qk`, softmax over the last axis, then `clumsy_cache_av`. These use per-token positions instead of FlashAttention tiles. |
| Q8_0 (`ggml`) | Append BF16 projections, padding the last block of each head with zeros. Use BF16 queries and output. `Forward::entry()` selects `clumsy_flash_q8_256` above width 128, except in grouped decode with a window shorter than `max_len`. Enable `ggml` in both the host and NN image. |
| TurboQuant-MSE | Append BF16 projections with independent 1–8 bit key and value codes. Rotate Q, attend in the encoded bases, then inverse-rotate the F32 result to BF16. For split-KV use `clumsy_flash_combine_basis` before the inverse. Rotations use F32; `Fast` callers on CPU and CUDA `sm_80+` can opt into TF32. |
| Scaled E4M3FN | Append BF16, F32, tensor-scaled E4M3FN or E5M2. Supply one contiguous run per touched page. Submit `AppendArgs::entries()` in order with the same packet and scratch (four F32 values per token for multi-token appends). K and V have separate page scales. Use E4M3FN Q and direct or paged K/V for BF16 output. |

The encoded FlashAttention entries support head widths 1–512. Q8_0 and
TurboQuant decode the current panel to BF16, not the whole history. Both are
forward only. Scaled FP8 attention runs on CPU, CUDA `sm_89+` and HIP. CUDA
uses native FP8 matrix instructions from PTX 8.4 and widens to F16 below
that level. HIP uses native FP8 matrix instructions on
`gfx1200`/`gfx1201` wave32 and widens in registers otherwise. For first-order
straight-through gradients, save the **unsplit** output and natural-log LSE.
Prepare delta with F32 dO and supply its E4M3FN encoding to backward. dQ, dK
and dV are F32; zero the physical dK and dV buffers before launch. Scales
are not differentiated.

## Pointwise convolution

On CPU, CUDA and HIP the `conv` family's ordinary BF16 Conv1D and Conv2D
entries can use [matrix tiles](clumsy-compute.md#matrix-tiles) for wide
pointwise projections under `clumsy.numerical.policy=Fast`. The
[pointwise layout requirements](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/conv/README.md#pointwise-convolution)
determine which schedule the entry plans. All schedules accumulate BF16
products in F32 and round once at output.

## GEMM routes

For [single-row GGML projections](clumsy-tensor.md#matrix-products), the
`reduce` entry `clumsy_rmsnorm_bf16_q8_1` can produce the dense activation
and the padded MMVQ vector together. The product still runs in `ggml`.
The [paired state kernels](../models/decoding.md#native-decode-replay) for
the same decode step belong to `transformer`. These CPU/CUDA/HIP paths
are separate from the standalone shader tables.

The `nn` family exports [dense GEMM](../kernels/alu-gemm.md) on CPU, CUDA
and HIP. F64 uses 16×16 or 32×32. F16 with F16 sums and opt-in TF32 with
F32 sums use 32×32, with [packet tiles](../kernels/alu-gemm.md#tiled-products)
up to 128×128 on CPU and CUDA `sm_80+`. TF32 is available on those targets;
otherwise F32 stays full precision. F32, F16 and BF16 default to F32 sums.
F16 and BF16 inputs can store
F32 or the input type. BF16 output supports an optional strided column bias
added before rounding. See [NN matrix shaders](#additional-nn-matrix-shader-builds)
for the SPIR-V cooperative and portable SPIR-V/WGSL products.
CUDA and HIP support [optional measurement](../kernels/autotune.md#dense-matrix-products)
for F16, BF16, raw FP8 and available TF32 modes, separate from full F32.
The default CPU/CUDA/HIP selectors use 32×32 or 64×64, with 128×64 for
complete aligned 16-bit products. CPU and native images with
[matrix instructions](clumsy-compute.md#matrix-tiles) also offer 128×256.
With F16 or BF16 output and F32 sums they can copy packets in either B
orientation, including a 128×128 tile for transposed B.
For BF16 inputs and F32 output, `Fast` on CUDA and HIP matrix images can
also copy transposed B directly. The 32×32 and 64×64 tiles accept even
column pitches in elements and partial K panels. The 128×128 tile requires
complete tiles, K32 panels and a 16-byte aligned pitch.
Other CUDA and HIP images, including HIP wave64, widen 16-bit operands in
registers for F32 sums and keep them in F16 for F16 sums. Under `Fast`,
CPU, CUDA and HIP can instead use `clumsy_gemv_f32`,
`clumsy_gemv_f16_f32`, `clumsy_gemv_bf16_f32`, `clumsy_gemv_f16` or `clumsy_gemv_bf16` for
[short rows and vectors](../kernels/alu-gemm.md#short-rows-and-vectors).
All five use 128 workers, no shared scratch and F32 lane sums. `clumsy_gemv_f64`
uses the same worker count and scratch contract, with F64 lane sums and reduction.

CPU also exports [`clumsy_gemm_decimal128` and `clumsy_gemm_decimal512`](../kernels/alu-gemm.md#decimal-on-cpu).
Both take and store the same decimal width, with wider products and sums.

With BF16 matrix instructions, CUDA and HIP also offer
[`Fast` split K](../kernels/alu-gemm.md#split-k-for-bf16) for BF16 inputs and
F32 or BF16 output. The first pass writes two or four F32 planes, or up to
eight for BF16 output on either backend. `clumsy_gemm_bf16_f32_parts` uses
masked 32×32 tiles. `clumsy_gemm_bf16_f32_packed_parts` supports aligned
inputs in either B order.
`clumsy_gemm_bf16_f32_bt_word_parts` accepts K-contiguous B with an even
column pitch in elements and whole K panels per partition. The
[odd-pitch option](../kernels/build-configuration.md#odd-column-pitches-in-bf16-split-k)
replaces it with `clumsy_gemm_bf16_f32_bt_parts`, which also accepts odd
pitches on 32×32 tiles, including a short final panel.
`clumsy_gemm_bf16_f32_edge_parts` handles incomplete K panels and odd N
with a 4-byte aligned pitch in either B order.
All three packet workers use 24 KiB per group on CUDA.
On HIP, 32×32 tiles use 2 KiB for K-contiguous B and 4 KiB for row-major B.
Pairing column tiles (32×64) uses 6 KiB in either B order.
HIP gfx12 wave32 also offers `clumsy_gemm_bf16_f32_wave_parts` for complete
16×16 tiles with whole K16 steps. One wave loads the operands directly into
registers, without shared storage. Transposed B needs a 16-byte column pitch
alignment; row-major B needs a 4-byte row pitch alignment.
The [split planner](../kernels/alu-gemm.md#split-k-for-bf16) can prefer
this entry to a partially filled 32×64 tile for tightly packed row-major B.
`clumsy_gemm_sum_f32` and `clumsy_gemm_sum_bf16` sum the planes in F32.
The latter adds any column bias before conversion. Widening images omit
all split-K entries.

The `nn` [raw FP8 entries](../kernels/alu-gemm.md#raw-fp8) take and return
E4M3FN or E5M2 on CPU, CUDA and HIP. Each format has separate F32 and F16
accumulator exports for [cooperative GEMV](../kernels/alu-gemm.md#short-rows-and-vectors)
and tiled products. Widening images provide GEMV and the masked 32×32
tile for that accumulator. On gfx12 wave32 the F16-sum tile widens the
inputs and uses F16 WMMA. CPU and images with native FP8 instructions
for the requested accumulator also provide specialized tiles.
Sizes are shared storage per workgroup.

| Output tile | CUDA and CPU: workers / KiB | HIP: workers / KiB |
| --- | --- | --- |
| GEMV | 128 / 0 | 128 / 0 |
| 32×32 | 128 / 2 | 128 / 2 |
| 32×32, row-major B, masked rows, K64 | 128 / 8 (CPU only) | 128 / 8 (F32 sums) |
| 16×16, transposed B, masked rows | 32 / 0 (CPU only) | 32 / 0 (F32 sums) |
| 32×64, transposed B, masked rows | 128 / 18 | — |
| 64×64 | 128 / 8 | 128 / 4 |
| 64×64, transposed B | 128 / 24 | 128 / 4 |
| 128×64 | 128 / 12 | 128 / 6 |
| 128×64, transposed B, K64 | 128 / 36 | — |
| 128×128 | 128 / 32 (CUDA: F32 sums only; CPU: either) | 256 / 8 (F32 sums) |
| 256×128 | 256 / 48 (F32 sums) or 24 (F16 sums) | 256 / 12 |

The [scaled FP8 entries](../kernels/alu-gemm.md#scaled-fp8) take two encoded
inputs on CPU, CUDA and HIP. `clumsy_gemm_scaled_f8e4m3fn_` and
`clumsy_gemm_scaled_f8e5m2_` each have `f32`, `f16` and `bf16` output suffixes.
All use F32 sums. Both formats support tensorwide scales; E4M3FN also
supports row and block scales. The base entries mask all edges and can
widen to F16. The additional suffixes require native FP8 matrix steps on
GPU. CPU can exercise every tile. Figures are workers / shared KiB.

| Additional suffix | Output tile | CUDA | HIP |
| --- | --- | --- | --- |
| None | 32×32, general | 128 / 4 | 128 / 4 |
| `_bt_16x16` | 16×16, transposed B, up to 64 rows, direct register loads | — | 32 / 0 |
| `_bt_32x32` | 32×32, transposed B, masked M | 128 / 12 | 128 / 2 |
| `_64x64` | 64×64, full | 128 / 8 | 128 / 4 |
| `_bt_64x64` | 64×64, transposed B, full | 128 / 16 | 128 / 4 |
| `_bt_128x128` | 128×128, transposed B, full | — | 256 / 8 |

The [weight-only entries](../kernels/alu-gemm.md#weight-only-fp8-and-mxfp8)
on CPU, CUDA and HIP take dense activations and return the same type, with F32
sums. The MMVQ and MMQ entries accept tensor-scaled E4M3FN and E5M2 or
grid-scaled E4M3FN. Substitute `f32`, `f16` or `bf16` for `T`. The dedicated
MXFP8 entry takes BF16 activations and reconstructs Row32 weights to BF16.

| Entry | Output tile | Workers / shared KiB |
| --- | --- | --- |
| `clumsy_gemm_T_fp8_mmvq` | Up to four elements | 128 / 0 |
| `clumsy_gemm_T_fp8_mmq` | 32×32 | 128 / 4 |
| `clumsy_gemm_bf16_mxfp8` | 32×32 | 128 / 2 |

None of these FP8 GEMM variants has a shader entry.

Packed GGML matrix and vector
workers still cover every registered format for their admitted physical-F32
reconstruction contracts, including output tails and batches; see
[GGML shader entries](#ggml-shader-entries) and [packed GGML](../kernels/packed-ggml.md).
