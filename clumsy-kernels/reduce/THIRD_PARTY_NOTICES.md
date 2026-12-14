# Licensing and third-party attribution

The source-package license expression is
`(MIT OR Apache-2.0) AND BSD-3-Clause`. Original Clumsy code is available under
either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). The PyTorch and CUB portions
retain their BSD-3-Clause terms; the expression does not relicense those portions.

## PyTorch / ATen — BSD-3-Clause

The numerical adaptations use
[PyTorch revision cf30153c4c131c8164ee7798e5022d810682e2cb](https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb),
the `2.13.0+cu130` reference used by this project:

- `src/full_sum.rs`, `src/column_sum.rs` and the corresponding `src/prepare.rs`
  routines adapt traversal/coalescing, vectorized accumulation, reduction trees
  and partition heuristics from `aten/src/ATen/native/cuda/Reduce.cuh` and
  `aten/src/ATen/TensorIterator.cpp`. The [full](src/full_sum.rs) and
  [column](src/column_sum.rs) sums use a second pass instead of last-CTA synchronization.
- `src/extremes/aten.rs` and `src/prepare/extreme.rs` adapt the scalar amin/amax
  and pair argmin/argmax operations, traversal, vectors, block trees and partial
  combination from `aten/src/ATen/native/cuda/Reduce.cuh`,
  `aten/src/ATen/native/SharedReduceOps.h`, `aten/src/ATen/TensorIterator.cpp` and
  `aten/src/ATen/native/cuda/{ReduceMinValuesKernel.cu,ReduceMaxValuesKernel.cu,ReduceArgMinKernel.cu,ReduceArgMaxKernel.cu}`
  at the revision above. The Rust adaptation uses shared CPU/CUDA/HIP thread
  phases, logical index mapping and public U32 index output. A second dispatch
  combines multi-CTA partials instead of the last arriving CTA.
- `src/rows.rs`, `src/rows/moments.rs`, `src/rows/layer.rs` and
  `src/backward.rs` adapt normalization affine arithmetic, Welford updates, vector IO and derivative rules from
  `aten/src/ATen/native/cuda/{ReduceMomentKernel.cu,layer_norm_kernel.cu,block_reduce.cuh}`,
  `aten/src/ATen/native/SharedReduceOps.h` and
  `torch/csrc/autograd/FunctionsManual.cpp`.
- `src/rows/softmax.rs` and its entry selection adapt the unmasked persistent
  and register-block/streamed forward paths from
  `aten/src/ATen/native/cuda/{SoftMax.cu,PersistentSoftmax.cuh,block_reduce.cuh}`:
  register-resident values, short-row batching, descending XOR reductions,
  ordinary exponential and final division. Register blocks use descending
  shuffle-down block reductions; this adaptation retains exponentials in the
  input register slots instead of recomputing them for output.
  The streamed path adapts `ilpReduce` and `WriteFpropResultsVectorized`, including
  scalar alignment heads/tails and 16-byte vectors. The same algorithms execute
  through the CPU/CUDA/HIP thread-state adapter.
- `src/rows/rms.rs` adapts vectorized four-stream mean folds and row-dependent
  block width from
  `aten/src/ATen/native/cuda/Reduce.cuh`, with `MeanOps`' final scaling from
  `aten/src/ATen/native/SharedReduceOps.h` at the same revision. Squaring and the
  RMSNorm affine operations are fused into shared CPU/CUDA/HIP bodies. Small
  rows use physical-wave reductions; larger rows use block reductions over
  physical-wave partials. No virtual reference-worker partition is retained.
- `src/scan.rs` adapts the dense innermost scan from
  `aten/src/ATen/native/cuda/ScanUtils.cuh` at the same revision: row-dependent
  thread width, two values per lane, Sklansky updates and inter-tile carry.
  Rust thread phases run that same algorithm on CPU/CUDA/HIP, with flattened
  block coordinates and initialized scratch for inactive rows. Fast's long
  single-row case uses the CUB-derived hierarchy described below.
  The row-width balance uses a saturating subtraction to avoid the unsigned
  underflow described in [PyTorch #199553](https://github.com/pytorch/pytorch/issues/199553).

These are selected adaptations, not a claim that every reduction is a PyTorch
port. The complete upstream copyright notices, redistribution conditions and
disclaimer are in [LICENSE-PYTORCH](LICENSE-PYTORCH).

## NVIDIA CUB — BSD-3-Clause

The Fast single-row path in `src/scan.rs` adapts the register-fragment scan
hierarchy from CUB in [CCCL v3.0.0](https://github.com/NVIDIA/cccl/tree/e944297b0b51a8e9c0f1b30425370c31c1c0e0a0),
revision `e944297b0b51a8e9c0f1b30425370c31c1c0e0a0`:
`cub/cub/agent/agent_scan.cuh` and `cub/cub/block/block_scan.cuh`.
Each worker reduces a consecutive fragment; physical-wave scans and shared
wave totals supply its exclusive prefix; a sequential local scan is seeded
with that prefix. The adaptation uses four-value aligned vector transfers
with scalar tails instead of CUB's warp-transpose loads and stores. Each
512-thread block carries totals between its local tiles. The bounded two-pass
orchestration in `src/scan/partition.rs` publishes partition totals through an
ordered launch boundary, then reduces earlier totals to seed each local scan;
it does not import CUB's global descriptor or look-back protocol.
The existing thread/warp adapters execute the algorithm on CPU, CUDA and HIP.
It does not reproduce CUB's tile partition or promise identical F32 rounding.

Design background for bounded reduce-then-scan and its data-movement tradeoff:
Merrill and Garland, [Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf),
NVIDIA Technical Report NVR-2016-002 (2016). The bounded repeated-prefix fold
used here replaces that report's separate root-scan pass.

The complete applicable copyright notices, conditions and disclaimer are
retained in [LICENSE-CUB](LICENSE-CUB). The package license expression already
includes BSD-3-Clause; that term covers the identified CUB and PyTorch portions.

## Candle — MIT OR Apache-2.0

The one-block-per-output scan and shared-memory tree in
`src/extremes/aten.rs::simple_indices` adapt `fast_argmin` and `fast_argmax` from
[Candle's reduce.cu](https://github.com/huggingface/candle/blob/cfcbd7186d13271843ce7eb41d25659bd0835850/candle-kernels/src/reduce.cu),
revision `cfcbd7186d13271843ce7eb41d25659bd0835850`. The same revision's
`candle-core/src/cuda_backend/mod.rs::FastReduce` was consulted as a dispatch
reference for `src/prepare/extreme.rs`; its source is not incorporated.

The adaptation uses the shared CPU/CUDA/HIP execution adapter, computes an
output base once and scans an affine axis, adds explicit strict tie/NaN semantics,
and retains general reductions where the simple geometry is unsuitable.
The upstream kernel's reduction comments cite the
[OLCF CUDA reduction presentation](https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf)
and [this reduction discussion](https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce).
Complete upstream alternative license texts are shipped as
[LICENSE-CANDLE-MIT](LICENSE-CANDLE-MIT) and [LICENSE-CANDLE-APACHE](LICENSE-CANDLE-APACHE).

## Redistribution

Retain the applicable copyright notices, license conditions and disclaimers in
source redistributions. Binary redistributions must reproduce the CUB and PyTorch
notices, conditions and disclaimer in accompanying documentation or materials.
This document and the linked license files form a package-local notice
bundle. Dependencies, including `clumsy-compute`, have their own notices; include
those applicable to the code linked into a distributed kernel or application.
