# Clumsy's Neural Network Kernels

The NN family exports typed dense and scaled-FP8 matmul, quantized products,
paged attention, rotary embedding, spectral and triangular-solve kernels. GEMM computation
lives in `clumsy-compute/src/nn/gemm/`, while
`clumsy-kernels/nn/src/matmul/` owns concrete kernel entrypoints, launch
plans, typed arguments and shared-memory declarations. See the
[Dense GEMM architecture](../../docs/src/kernels/alu-gemm.md).

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

`PreparedMatmul` handles broadcast batch metadata, input strides, starting
offsets and a new dense output. Empty outputs touch no pointers and K=0
writes positive zero. Unsupported fast-path geometry falls back to shared
or reference computation. F32 and F64 use fused multiply-add accumulation;
parallel schedules may differ in reduction rounding.

`PreparedMatmul::bind_inline` binds
[`InlineMatmulArgs`](src/arguments.rs) instead: a packet that names
everything its entry reads, with 32-bit dimensions and strides and up to four
batch axes inline in place of the batch table. It drops axes of one matrix,
merges neighbouring axes that are contiguous in both operands, and turns a
stack of rows against one shared matrix into a single product with more rows.
The [F32, BF16, F16, E4M3FN and E5M2 shader entries](../../docs/src/backends/spirv.md#work-items-and-workgroup-values)
accumulate in F32. Each uses the shared tile for dense row-major operands and
for a dense transposed right operand under an output of at least one tile.
Other layouts and batches use the reference worker.
`matmul::alu::admit_inline` counts the invocations and refuses an empty
output, batch axes kept in a table or that do not hold the batch count, and
extents of 2^31 bytes or more. The CUDA and HIP images use the wide packet.

`AluGemm<T>` derives the logical workgroup shape. Each worker owns its actual
padded scratch footprint, reused by the entrypoint.
The host `clumsy_kernels::gemm` operation selects among the eligible F32 CUDA and HIP
workers of a nonbatched product and caches the choice per execution device. At the
`Heuristic` tuning level, Tensor's default, it reuses a recorded winner or takes the
first worker of its heuristic order that fits, without timing; from `Plans` up it
measures the eligible workers, including bounded split-K. The fused reducer runs in the last arriving workgroup and requires stream-zeroed counters
on every invocation. Direct-A replaces the separate staged FMA and
transposed-A specializations; small/skinny fragment tiles remain distinct.

The direct, fragment, overlap, split-K and fused split-K entries have
[`matmul::TileWorker`](src/matmul.rs) descriptions. Tile extents and logical
work-item counts come from the compute worker's `Shape`; backing-array byte counts
include explicit staging padding and the fused arrival flag. Compiled function
resources remain the source for GPU resource checks. Each worker owns metadata
admission shared by its launch plan and unsafe `dispatch_checked` CPU entry.
Host selection reuses admission or its packet-domain predicate; Direct retains
its packet-only shortlist before the selected plan checks work arithmetic. Split-K preflight checks known inputs before
workspace allocation; full admission checks the allocated partial pointer.
Device limits stay in GPU planning, and the tuner retains its own narrower
shape/workspace policy. Checked CPU dispatch still requires valid host
allocations, lifetimes, initialization and aliasing; admission checks no
pointees.

Flash attention's entry-specific plans share pure metadata admission with
the generated `entry::dispatch_checked` CPU functions. Runtime head dimensions
may be smaller than the compiled dimension; grouped work must use the same
row schedule. Combine entries check their dimension and split buckets, and
the FP8 adjoint requires unsplit saved work. Invalid metadata is rejected even
for empty packets, while valid zero work skips raw dispatch and its scale
loads. These unsafe checked functions do not inspect tile tables, scales or
memory regions. Raw `TypedKernel::dispatch`, including existing Tensor CPU
bindings, retains its caller-validated contract.

`MmaGemm<Atom>` derives native MMA geometry from an explicit `MmaAtom`.
Custom TF32 exports share the [dense GEMM input-rounding policy](../../docs/src/kernels/alu-gemm.md#native-mma-policy-and-launch-tuning).
Direct HIP TF32 requests remain unsupported.

For scaled FP8 weights, [`QuantizedMatmulKernel::kernels`](src/quantized.rs)
looks up the activation and weight reconstruction types. `optimized(&args)`
picks the MMVQ or MMQ entry for a contraction that is contiguous in both
operands and at least 64 values long. BF16 activations and BF16
reconstruction of 1×32 E4M3FN weights can also select the dedicated MXFP8
matrix entry. These weight-only products do not allocate a dense weight copy.
Every other layout returns `None`: its caller decodes the weight through the
format's dequantize entry and multiplies the dense values.

GGML weights have no entry here. The [GGML family](../ggml/README.md) owns
their decoders, activation packing and packed MMVQ/MMQ; with `ggml`, NN
exports the `paged::q8` entries. The logical backward does not quantize the
cotangent.
