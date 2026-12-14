# Diagnosing packed quantized matmul

Start by tracing which product ran: a few-row vector dot (MMVQ), a tiled matrix multiply (MMQ), or the dequantized dense fallback. They can use the same weights but do different work. See [quantized product selection](../tensors/quantization.md#shared-cpucudahip-quantized-products) for eligibility. In the MMQ examples below, `M` counts activation rows, `N` output features, and `K` the reduction length. A `64×32` output tile covers 64 features and 32 activation rows. At `M=32`, changing `N` changes projection width, not token count.

For the implementation, `clumsy-kernels/ggml/src/packed.rs` selects the pack, multiply and reduction; `clumsy-compute/src/nn/quantized/ggml/tiled.rs` owns the tiled K loop. Distinguish whole tiles, K128 Stream-K (a contiguous range of panels per worker), and static split-K (the same partition count for each tile). Use `matrix_entries` and the launch trace to identify the actual baseline for each format. The weight format determines whether an integer dot covers 16 or 32 values before scaling, and which activation metadata it consumes; compare each multiply with its matching packer.

## Establish what is slower

Compare stock GGML and the fastest eligible committed entry on the same device, input bits, layout and output dtype. Start at the first device operation each path needs for the agreed input representation and stop when the final output has the agreed dtype. For example, if stock GGML casts BF16 input to F32 before packing, start at that cast, not at the packer. Include any split reduction, stock fixup and output cast. Use separately labeled component timings (such as pack-to-output or a prepacked dot) and trace each kernel's duration, entry name and grid to locate the gap. Use [GPU events and kernel selection](profiling.md) to keep host submission time out of device comparisons.

## Few blocks, or too much work per block?

Hold the output tile fixed and vary only the number of K partitions. Count output tiles, launched blocks and K chunks per block; then compare the multiply savings with the cost of combining the partials. On an RTX 4080 at `M=32, K=5120, N=1024`, the Q8_0 `64×32` two-part multiply launched 32 blocks to stock's 76. At `N=4096` it launched **128** to stock's **76** and was still slower. Underfill is a plausible explanation for the first shape, not a sufficient explanation for both. At the second shape, compare the work each block does before trying more partitions. A fused reduction is not free either: for Q4_K, a last-arrival reduction removed a launch but lost to a separate sum on both the RTX 4080 and RX 9070 XT.

Check the cost of creating more output tiles, too. At `N=17408` on the RTX 4080, a Q8_0 `64×16` tile read about 179 MB from DRAM versus 95 MB for `64×32`: splitting 32 tokens across two tiles means both tiles need the same weights. Test a reused weight buffer and rotating layer weights separately. A cache-hot winner need not win when the next layer supplies different weights.

## Same math, different instruction count?

Compare **executed** matrix instructions before changing the dot product. In a Q4_K RTX 4080 comparison the two multiplies executed the same integer matrix and F32 multiply-add counts, yet Clumsy issued about 50 million warp instructions to stock's 22 million. Inspect the path from packed load to matrix operand:

- **Repeated loads or scale conversions:** check which lanes fetch the same metadata and who reuses it. For IQ4_XS, decoding scales cooperatively cut conversions fourfold without changing the matrix instructions. Widening the code loads in a separate trial reduced load instructions but increased total instructions and runtime.
- **Address arithmetic or alignment branches:** trace hot instructions to the load or store they address. Compare issued instructions with predicated-on lanes. If a tile's alignment is invariant, test choosing the aligned path once; keep a two-byte-offset fixture for the other path. For unrolled shared stores, try one lane base plus constant offsets instead of keeping every destination address live.
- **Unexpected local traffic:** inspect executed local loads/stores and resident blocks, not just compiler-reported spills. An indexed temporary can live on the stack with *zero* reported spills. Conversely, removing a rarely executed predicate spill need not improve time. Match production launch bounds: changing the minimum blocks per SM changes the register budget and can reverse the result.

Keep memory levels distinct. In a prepacked Q8_0 MMVQ comparison, one implementation used about 30 L1 load sectors per request to GGML's 9. That is evidence about how lanes access memory, **not** 3× the DRAM bytes. Compare actual DRAM reads with useful weight bytes under the same cache conditions before calling the kernel bandwidth-limited.

## Does the next load overlap useful compute?

An async-copy instruction proves a transfer was issued, not that its latency was hidden. Hold the tile, buffer count and transfer width fixed; move the issue from ahead of computation to immediately before its wait. In a Q4_K RTX 4080 comparison, that made the multiply slower despite identical shared-memory size. Register allocation also changed, so the timing difference is not a pure latency measurement. On gfx1201 the analogous Q8_0 test was to issue the next panel's weight-code reads before WMMA and inspect where their waits landed. It helped with both reused and rotating weights; moving the scales along with the codes did not. Check the emitted schedule on the backend being tuned.

## Is dtype specialization changing the hot kernel?

Follow the dtype across the pack, multiply and final store. At `64×32` on the RTX 4080, the two-part Q8_0 multiply consumed packed activations and wrote F32 partials for either output dtype. Its runtime-dtype, F32-only and BF16-only entrypoints had **identical machine-code bytes**. Compare the function bodies in the loaded images, not the whole-image hashes. Keep the multiply combined when specialization changes nothing; measure pack and final cast independently if their times warrant it.

For a dtype-only change, check packed bytes, partial planes and output against the combined entry at the **same part count**. For a scheduling change that regroups the sum, use a scalar reference with the same accumulation order and report drift from whole-K separately. Exercise an odd chunk count, a partial final chunk and offset weights: a correct evenly divisible benchmark cannot show that lookahead stops at the end of its own partition.
