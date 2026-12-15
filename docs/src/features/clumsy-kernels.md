# Clumsy's Kernels

This page covers selected shader entries, gradient destinations, accumulation,
selection adjoints and the built-in dense and packed GEMM routes. Native
selection requires a compatible loaded image and a launch that fits the
device's reported resources.

## Author build commands

The installable `clumsy-kernels-artifact` command compiles CUDA cubins and AMDGPU
code objects with feature `cli`, and SPIR-V/WGSL with feature `spirv`. It shares
argument and build owners with `cargo xtask`; only xtask selects repository
families and their defaults. Named downstream CUDA/shader modules and native
targets build concurrently. The installed package contains the native compiler
helpers, including the CUDA scheduler source. See
[installation](../getting-started/installation.md#gpu-kernel-build-cli) for setup.

## Shader storage

The standalone SPIR-V compiler preserves exact byte offsets and element stride
for ordinary initialized storage. Every touched physical U32 word, including
tail padding, must be allocated and initialized.

| Form | Support and limits |
| --- | --- |
| Integer scalars of 1–16 bytes and scalarized byte spans | Loads, copies and stores at aligned or explicit unaligned addresses; includes ordinary `u64`, `u128`, byte arrays and three-byte `U24` storage. Portable transport uses U32 words without Int64. |
| Fixed byte fills | Nonvolatile fills with a constant 32-bit byte count preserve the exact span and neighboring bytes. A counted loop avoids expanding a large fill into many instructions. Runtime lengths and volatile fills remain unsupported. |
| Read-only bindings and selected reads | Writes through read-only bindings are rejected. Copied handles, byte displacements and branch-defined resource PHIs preserve binding identity; selected reads touch only the chosen binding. Arbitrary integer addresses remain unsupported. |
| Logical packet views | Packet phase includes the complete resource-relative byte origin. F32 RMSNorm packet IO and vectorized dense inline F32 full sum preserve four-element accumulation and scalar tails without requiring physical 16-byte buffer alignment. |
| Private arrays and structs | Pointer-free fixed local objects support dynamic scalar indexing, byte/half-word constructors and original field offsets. Escaping pointers, local pointer selections, volatile/atomic accesses and unresolved copy/helper forms remain unsupported. |
| Packed vector and array values | Fixed integer/vector bit transport exposes byte, half-word and F32 lanes to scalar legalization. Ordinary two-F32 loop accumulators use the existing U64 word-graph lowering in portable records. Equality of fixed arrays packed into integers up to 128 bits compares their words without requiring wide arithmetic. |
| Wide values beyond storage transport | Supported U64/I64 arithmetic includes division/remainder, leading-zero counts, absolute value and signed min/max, using word-pair lowering or native Int64. General I128 arithmetic, surviving aggregate/helper boundaries, and other unsupported intrinsic forms remain outside the profile. |
| Wide integer to BF16 casts | Ordinary U64/I64 inputs round directly to BF16 in software and native integer records, preserving low integer bits at rounding boundaries. |
| Wide integer and float casts | Scalar U64/I64 conversions to/from F32/F64 work with software or native integers. Integer-to-float rounds once, ties to even; Rust float-to-integer casts saturate and map NaN to zero. Raw LLVM conversions retain their defined input domain. F64 endpoints require Float64 admission independently of Int64; constrained and vector conversion forms are not covered. |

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
| Flat unary backward | Selected rules with F32 values/gradients, or BF16 values with BF16/F32 gradients | 94 | 64 |
| Grouped unary | Selected F32 operations, including grouped contiguous `abs` | 35 | 64 |
| Full affine | F16, contiguous and strided; native Float64 intermediates required | 2 | 64 |
| Binary `packet128` | F32/F16/BF16 arithmetic and extrema; U8/U16/U32 extrema; U8 comparisons and bitwise AND/OR | 32 | 64 |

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

Omitting `--name` keeps the output as standalone entries and receipts. The
unsplit prepared-inline ternary and binary Tiles2 entries require an exact,
uncapped grid and are explicitly excluded at their source declarations.
The separate `_contiguous` and `_inline_grid_stride1` entries fit the provider's
capped schedule. Grouped and packet128 entries retain their packet alignment and
planner requirements. Backward shader packets accept flat axes only and reject
external metadata.

All groups except Full F16 affine have a portable record without optional
shader capabilities. Full F16 affine preserves its rounding contract with
internal F64 arithmetic; it has no portable record or WGSL translation. Other
entries may also lack WGSL, as each build receipt reports. FloatExpansion and
BigDecimal remain excluded. F64 SiLU and affine standalone entries retain F64
arithmetic and scalar packet values; they require Float64, SZN64 and RTE64,
without Int64 or F64 denormal preservation. This does not establish Tensor
WGPU admission for F64.

## Shared execution shader builds

The standalone builder also supports these entries with static workgroup
scratch. Their source declarations supply the required `[X, 1, 1]` workgroup
automatically. They retain their unsafe packet contracts;
decoding a shader packet does not replace the host algorithm's validation.

| Entry | Values | Workgroup X |
| --- | --- | --- |
| LayerNorm vector, moments, affine | F32 | 128, 512, 256 respectively |
| Ordinary ALU matrix product | F32, including declared external batch metadata | 256 |
| Small transposed ALU matrix product | BF16 storage, F32 accumulation | 32 |
| Real FFT/STFT | F32; supported radix lengths through 1024 | 128 |
| Heap argsort | U8 and I64 keys, U32 indices | 64 |
| Heap keys-only sort | U32 | 64 |

These workers stride across groups or rows, so a capped grid can reuse their
scratch while preserving ownership. LayerNorm's moments entry still requires
a device admitting 512 invocations. FFT uses 16 KiB of shared storage and
requires validated framing and radix factors. Narrow keys-only sorting and
the tiled/radix sorting routes remain excluded from shader exports because
their write ownership or launch-sized scratch contracts differ. These
standalone builds do not by themselves enable Tensor's WGPU routes.

## Data shader entries

The Data family's low-level SPIR-V catalogue includes these operations. Each
has a native record and a portable record that requires no optional shader
capabilities. Workgroups below are `[X, 1, 1]`.

| Operation | Values | Workgroup X |
| --- | --- | --- |
| Uniform and normal fill | F32, BF16 | 64 |
| Dropout | F32, F16, BF16 | 64 |
| Grid E4M3FN encoding | F32, F16 or BF16 source; FP8 payload and F32 scales | 32 |
| Scaled E5M2 peak reduction | E5M2 source; F32 peaks | 32 |
| Scaled E5M2 to E4M3FN transcoding | E5M2 source; E4M3FN payload | 64 |
| FP8 scale header | F32 peak; 16-byte header | 64 |

Random seeds, streams and logical sample offsets keep all 64 bits, including
in the portable record. Dropout retains the `2^32` drop-all cutoff. The
[shader packet](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/shader_arg.rs)
still bounds lengths and buffer views; a wide logical sample index does not
allow a wider memory access.

The three grid encoders and E5M2 transcode have portable SPIR-V but no WGSL
translation: Naga rejects an infinite floating-point literal. Shader row
collectives require the listed workgroup of 32 invocations. The
[Data declarations](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/data/Cargo.toml)
own the entry names and workgroup sizes.

These are low-level artifacts. Their packets have no Dynamic admission
predicates, so they do not enable these operations through Tensor's WGPU
provider or inference. The [provider guide](../backends/wgpu.md) describes its
separate execution coverage.

## Initialized accumulation

The binary family's dedicated BF16/F32/F64 accumulation entries add into an
initialized dense destination on CPU/CUDA/HIP. Sources may be contiguous,
strided or broadcast with matching logical dimensions. The source must be
disjoint or have the exact identity mapping of the destination; arbitrary
overlap is unsupported. Each element uses the configured Add operation and
stores its result before another invocation. These entries are separate from
ordinary binary mapping, whose output must be disjoint from both inputs.
Rank-two transposed sources with two tile-sized axes use a shared-memory
exchange to keep source reads and destination updates coalesced; partial
edge tiles and padded source columns are supported.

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

The ternary family's tensor-clamp backward entries read the seed and three
saved operands, then publish one requested parent's contribution directly on
CPU/CUDA/HIP. F32/F64 keep their working precision. BF16 operands compare in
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
index and source/output extents fit I32. The flat entry loads two valid
cotangents before their sequential additions, preserving source order without
global scratch or floating atomics. Smaller selections keep shared lists;
nonvector resource-limited cases and other excluded shapes keep the scalar map.
The low-level entry and packet contract are described in the
[indexing family](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/indexing/README.md).

## GEMM routes

An ALU selection is not necessarily a scalar dot: staged ALU, Shared64, MMVQ
and MMQ cooperate across lanes. The reference worker assigns one output to a
logical lane and iterates K serially. The following are the remaining common
boundaries after a vendor route declines or is disabled. `BT` means logical
B[K,N] backed by dense B[N,K], with strides [1,K].

| Product or condition | Current built-in route | Coverage opportunity |
| --- | --- | --- |
| Native BF16/F16/FP8, or permitted TF32, with an M edge and complete N/K panels | Native `_m_tail` when the image and mode support it | Covered by guarded matrix entries |
| BF16 BT with an N/K tail, misaligned input, or no native atom | Dedicated staged ALU `_bt` at M>=64 and N>=128; `_bt_small` below that boundary when the [packed small-tile policy](#packed-small-bt-policy) fits | Tiny outputs, short K and scalar-copy small tiles retain reference; native N/K edges remain open |
| F16/F32 BT below M64 or N128 after MMA rejection | Separate `_bt_small` under the [packed small-tile policy](#packed-small-bt-policy), retaining F32 accumulation; larger BT tails use the ordinary staged ALU entry | Tiny outputs, short K and scalar-copy small tiles retain reference |
| F16/F16 BT after MMA rejection | Separate `_bt` under the [packed wide policy](#packed-wide-f16f16-policy), or `_bt_small` under the [packed small-tile policy](#packed-small-bt-policy), retaining F16 accumulation | Underfilled wide outputs, tiny outputs, short K and scalar-copy panels retain reference |
| Dense FP8 BT after MMA rejection | Dedicated staged ALU `_bt`, or `_bt_small` under the [packed small-tile policy](#packed-small-bt-policy), retaining the selected F32/F16 accumulation | Tiny outputs, short K and scalar-copy small tiles retain reference |
| Explicit TF32 BT when MMA is unavailable or N/K does not fit | Full-F32 reference through the NN-only export | Route through an existing full-F32 BT worker |
| Ordinary F32 BT below M64 under the heuristic | Reference; broader tuning can consider Shared64 | Qualify small-output choices before widening the heuristic |
| Ordinary F32 N<32 or K<32 | Reference under the shared shortlist | Qualify existing workers excluded by that performance gate |
| Prepared native product whose batch axes are all singleton | Existing single-matrix routes after execution-axis normalization; logical output shape is retained | Covered under the same layout, numerical-mode, image and resource gates |
| Ordinary native F32 product with real batches and dense row-major matrices | Shared64 under the [batched F32 policy](#batched-f32-policy) | Small work and other matrix layouts retain reference |
| Other native dense packets with batch axes remaining | Reference | Qualify cooperative traversal for each remaining product/layout; manually bound packets retain their supplied metadata |
| Padded or transposed A, or B outside supported dense orientations | Reference | Add stride-aware staging or explicit packing |
| Q2_K with F32 activation and M5–7 under a cold heuristic | Can decode to dense even though packed recipes exist | Select an eligible existing packed recipe |
| Dynamic/WGPU BF16 BT below M64 or N128 after inline simplification, or with distinct batches remaining | Reference | Extend shader staged coverage |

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
when each A matrix has strides `[K,1]` and each B matrix has strides `[N,1]`.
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

The existing F32 autotuner still handles only nonbatched packets. The batched
route has CPU shared-worker coverage and native eager execution coverage on
SM89 and gfx1201 wave32; capture/replay and other native architectures have
not been qualified for this route.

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
- M×N >= 512×physical compute units: at least four useful 8x16 tile equivalents
  per distribution unit. The unit count comes from the device, not a model list.
- The entry exists in the selected executable and its exact workgroup and scratch plan
  fits the loaded function's resources.

The policy is owned by `matmul::alu::small_parallel_work`; low-level explicit
small-entry launches also support odd K and element-aligned inputs, but those
cases are outside automatic selection. The full logical tile grid is used by
default, bounded by the device grid limit. An explicit smaller grid retains
grid-stride traversal. Scratch is 1,024 bytes for BF16/F16 or 640 bytes for FP8.
The same worker executes on CPU. It uses workgroup barriers without a native subgroup
width requirement; execution has been qualified on SM89 and gfx1201 wave32.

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
