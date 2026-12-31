# Clumsy's Neural Network Kernels

The NN family exports [matrix products](../../docs/src/kernels/alu-gemm.md),
[BF16 FlashAttention](../../docs/src/features/clumsy-kernels.md#bf16-flashattention),
[KV caches and encoded attention](../../docs/src/features/clumsy-kernels.md#kv-cache-and-encoded-attention),
rotary embedding, spectral transforms and the unit-lower triangular solve.

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

| Module | Entries |
| --- | --- |
| [`cache`](src/cache.rs) | Append K/V into physical slots. Includes F32 paged QK and AV, Q8_0 (`ggml`), TurboQuant-MSE rotations and scaled FP8 page growth. |
| [`flash`](src/flash.rs) | BF16 and scaled FP8 forward and first-order backward on CPU/CUDA/HIP, plus full F32 (head widths 1–128), Q8_0 and TurboQuant-MSE forward. Use `block_size = 0` for direct K/V or supply a page table. Backward reuses the saved addressing and accumulates gradients into physical slots. |
| [`gemm`](src/gemm.rs) | Strided inputs, broadcast batch axes and dense row-major results on CPU/CUDA/HIP. F32, F16 and BF16 inputs accumulate in F32; BF16 output can add column bias. [Raw FP8](../../docs/src/kernels/alu-gemm.md#raw-fp8) stores the input type after F32 or F16 accumulation. See [tile selection](../../docs/src/kernels/alu-gemm.md#tiled-products) and [shader entries](../../docs/src/features/clumsy-kernels.md#additional-nn-matrix-shader-builds). |
| [`rotary`](src/rotary.rs) | Partial split-half rotary embedding for one row of 256-channel heads: BF16 forward, F32 backward with saved BF16 factors |
| [`spectral`](src/spectral.rs) | Real FFT/STFT launch and memory adapters over the shared compute body, and strided complex power |
| [`triangular`](src/triangular.rs) | Unit-lower F32 triangular systems with workgroup-local right-hand-side state |

[`MatmulArgs`](src/arguments.rs) and `PreparedMatmul` remain as the launch
packet and host preparation of the [GGML family](../ggml/README.md)'s packed
MMVQ and MMQ products, which have no entry here. `PreparedMatmul` handles
broadcast batch metadata, input strides, starting offsets and a new dense
output.
