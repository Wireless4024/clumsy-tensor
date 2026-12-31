# Clumsy's Neural Network Kernels

The NN family exports typed dense and scaled-FP8 matmul, quantized products,
paged attention, rotary embedding, spectral and triangular-solve kernels. [Dense GEMM](../../docs/src/kernels/alu-gemm.md)
uses the [shared tile interface](../../docs/src/features/clumsy-compute.md#matrix-tiles).
The [`gemm` module](src/gemm.rs) owns concrete kernel entries, launch plans,
typed arguments and shared-memory declarations.

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

`PreparedMatmul` handles broadcast batch metadata, input strides, starting
offsets and a new dense output. Use `gemm` to build the [dense packet](../../docs/src/kernels/alu-gemm.md#launch-packet)
or `bind` for a packed product. Empty outputs touch no pointers and K=0
writes positive zero for an unbiased dense product. Parallel reductions
may differ in rounding. See [selection and tuning](../../docs/src/kernels/autotune.md#dense-matrix-products)
and [shader entries](../../docs/src/features/clumsy-kernels.md#additional-nn-matrix-shader-builds).

Flash attention's entry-specific plans share pure metadata admission with
the generated `entry::dispatch_checked` CPU functions. Runtime head dimensions
may be smaller than the compiled dimension; grouped work must use the same
row schedule. Combine entries check their dimension and split buckets, and
the FP8 adjoint requires unsplit saved work. Invalid metadata is rejected even
for empty packets, while valid zero work skips raw dispatch and its scale
loads. These unsafe checked functions do not inspect tile tables, scales or
memory regions. Raw `TypedKernel::dispatch`, including existing Tensor CPU
bindings, retains its caller-validated contract.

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
