# Third-party source inventory

Original Clumsy code is available under MIT OR Apache-2.0; see `LICENSE-MIT`
and `LICENSE-APACHE`. The separately licensed portions below retain their terms.
This inventory covers source, not the licenses of linked GPU SDK libraries.

## FlashAttention-2 forward attention

- Source: https://github.com/Dao-AILab/flash-attention
- Revisions: `c055bdc6444a1a1984082a64b7fd62d6cb42a93d`, with shared atoms,
  dense launch geometry and softmax arithmetic adapted from PyTorch's pinned
  `6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15` and its compiled CUDA implementation.
- Donors: `csrc/flash_attn/src/flash_fwd_kernel.h`,
  `csrc/flash_attn/src/softmax.h`,
  `csrc/flash_attn/src/mask.h`,
  `csrc/flash_attn/src/utils.h`,
  `csrc/flash_attn/src/kernel_traits.h`,
  `csrc/flash_attn/src/flash_fwd_launch_template.h`,
  `csrc/flash_attn/flash_api.cpp`.
- Destinations: `src/flash.rs`, `src/flash/forward.rs`, `src/flash/combine.rs`,
  `src/flash/fp8.rs` and shared staging used by `src/flash/backward.rs`
  and `src/flash/fp8/adjoint.rs`.
- Copyright (c) 2024, Tri Dao (source headers).
- Copyright (c) 2022, the respective contributors, as shown by the upstream
  AUTHORS file, which identifies Tri Dao. All rights reserved.
- License: BSD-3-Clause; complete terms are in `LICENSE-FLASH-ATTENTION`.

The forward tile traversal, staged Q/K/V movement, online softmax with output
rescaling, probability fragment conversion, split-KV selection and combination
are adapted to Rust and the shared Clumsy CPU/CUDA/HIP execution primitives.
Block-table loads use Clumsy's physical-page layout. Dense/paged addressing,
independent K/V strides, clipped local windows and the 512-wide tile partition
extend the same algorithm. No CUTLASS or composable kernel source is included
by this adaptation. The FP8 specialization shares the online softmax;
per-page decode factors and independent scaling of the probability operand
are Clumsy extensions.

## FlashAttention probability reconstruction in backward

- Source: https://github.com/Dao-AILab/flash-attention
- Revision: `6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15`.
- Donors: `csrc/flash_attn/src/softmax.h` (`scale_apply_exp2`) and
  `csrc/flash_attn/flash_api.cpp` (log-base conversion of the attention scale).
- Destinations: `src/flash/backward.rs` and `src/flash/fp8/adjoint.rs`.
- Copyright (c) 2024, Tri Dao (source headers).
- Copyright (c) 2022, the respective contributors, as shown by the upstream
  AUTHORS file. All rights reserved.
- License: BSD-3-Clause; complete terms are in `LICENSE-FLASH-ATTENTION`.

Probability reconstruction adapts the separately rounded score/LSE scaling
selected by PyTorch's `UNFUSE_FMA` build. BF16 operand rounding and F32
accumulation follow the CUDA FlashAttention reference. The FP8 adjoint uses
Clumsy's own scaled matrix products and physical gradient accumulation.

## FlashAttention-2 BF16 backward main and conversion

- Source: https://github.com/Dao-AILab/flash-attention
- Revision: `6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15`.
- Donors: `csrc/flash_attn/src/flash_bwd_kernel.h` and
  `csrc/flash_attn/src/kernel_traits.h`.
- Destinations: `src/flash/backward.rs` and `src/flash.rs`.
- Copyright (c) 2024, Tri Dao (source headers).
- Copyright (c) 2022, the respective contributors, as shown by the upstream
  AUTHORS file. All rights reserved.
- License: BSD-3-Clause; complete terms are in `LICENSE-FLASH-ATTENTION`.

The shared Rust implementation adapts key-panel ownership, resident dK/dV
fragments and transposed BF16 P/dS panels. Clumsy's block tables and saved
query groups extend the schedule to arbitrary page sizes, clipped ranges,
channel tails and aliased physical pages. dQ and physical dK/dV use atomic
publication to logical and physical F32 buffers respectively. CPU/CUDA/HIP
matrix and memory adapters share the schedule. No CUTLASS source is included.

## FlashAttention-2 backward preparation

- Source: https://github.com/Dao-AILab/flash-attention
- Revision: `6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15`.
- Donors: `csrc/flash_attn/src/flash_bwd_preprocess_kernel.h`
  (`dot_do_o`, `compute_dot_do_o`), `csrc/flash_attn/src/kernel_traits.h`
  (BF16 input and F32 accumulator copy layouts), and
  `csrc/flash_attn/src/utils.h` (`Allreduce`).
- Destination: `src/flash/backward/convert.rs`.
- Copyright (c) 2024, Tri Dao (source headers).
- Copyright (c) 2022, the respective contributors, as shown by the upstream
  AUTHORS file. All rights reserved.
- License: BSD-3-Clause; complete terms are in `LICENSE-FLASH-ATTENTION`.

The BF16 preparation translates the contiguous eight-element thread fragments,
ordered dot product, descending four/eight-lane reduction and vector dQ clearing
to shared Rust CPU/CUDA/HIP execution and memory adapters. Dense token/head rows
replace the batch/head launch axes, and guarded scalar transfers cover Clumsy's
unpadded dimensions and misaligned origins. No dropout scale is applied.
The F32 cotangent entry computes the FP8 row delta before dO quantization.
No CUTLASS source is included.

## TurboQuant-MSE method reference

`src/cache/turboquant.rs` implements Algorithm 1 of Zandieh et al.,
*TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*
([arXiv:2504.19874v1](https://arxiv.org/abs/2504.19874v1)), using Clumsy's
own codebooks and rotations. The paper is a method reference, not included
source. The independent implementation and tests retain MIT OR Apache-2.0.
