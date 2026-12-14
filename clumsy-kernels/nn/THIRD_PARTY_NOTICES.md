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
- Destinations: `src/paged/flash.rs`, `src/paged/flash/layout.rs`, `src/paged/flash/fp8.rs`,
  `src/paged/flash/fp8_backward.rs`, `src/paged/flash/bf16_backward.rs`
  (tile traversal and staged movement).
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
by this adaptation.
The scaled FP8 specialization retains the online-softmax traversal with raw-byte
resource-selected one/two-stage copies, per-page score scales and separately decoded FP8 PV
contributions. Its FP8 conversion/scaling and page layout are Clumsy extensions.

## FlashAttention probability reconstruction in backward

- Source: https://github.com/Dao-AILab/flash-attention
- Revision: `6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15`.
- Donors: `csrc/flash_attn/src/softmax.h` (`scale_apply_exp2`) and
  `csrc/flash_attn/flash_api.cpp` (log-base conversion of the attention scale).
- Destinations: `src/paged/backward.rs`, `src/paged/flash/fp8_backward.rs`,
  `src/paged/flash/bf16_backward.rs`
  (probability reconstruction).
- Copyright (c) 2024, Tri Dao (source headers).
- Copyright (c) 2022, the respective contributors, as shown by the upstream
  AUTHORS file. All rights reserved.
- License: BSD-3-Clause; complete terms are in `LICENSE-FLASH-ATTENTION`.

Probability reconstruction adapts the separately rounded score/LSE scaling
selected by PyTorch's `UNFUSE_FMA` build. The scalar and FP8 first-order adjoints
are independently written from the attention derivative equations: physical
page slots gather query-head contributions through shared row/atomic or tiled
matrix/atomic algorithms across CPU/CUDA/HIP. The FP8 path explicitly scales and converts its five matrix
products and returns dense logical gradients without differentiating metadata.
BF16 matrix-operand rounding and F32 accumulation in the dense path follow the
CUDA FlashAttention reference. The Fast BF16 main and preparation adaptations
are described separately below.

## FlashAttention-2 BF16 backward main and conversion

- Source: https://github.com/Dao-AILab/flash-attention
- Revision: `6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15`.
- Donors: `csrc/flash_attn/src/flash_bwd_kernel.h` and
  `csrc/flash_attn/src/kernel_traits.h`.
- Destinations: `src/paged/flash/bf16_backward.rs` and
  `src/paged/flash/layout.rs`.
- Copyright (c) 2024, Tri Dao (source headers).
- Copyright (c) 2022, the respective contributors, as shown by the upstream
  AUTHORS file. All rights reserved.
- License: BSD-3-Clause; complete terms are in `LICENSE-FLASH-ATTENTION`.

The shared Rust implementation adapts key-panel ownership, resident V and dK/dV
fragments, BF16 P/dS transpose views, resource-selected Q buffering, register-order
dQ accumulation and its final logical conversion. Clumsy's block tables and
saved query groups extend the schedule to arbitrary page sizes, clipped ranges,
channel tails and aliased physical pages. Its physical-slot dK/dV publication
remains atomic. CPU/CUDA/HIP matrix and memory adapters implement the same
schedule; no CUTLASS source is included.

## FlashAttention-2 backward preparation

- Source: https://github.com/Dao-AILab/flash-attention
- Revision: `6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15`.
- Donors: `csrc/flash_attn/src/flash_bwd_preprocess_kernel.h`
  (`dot_do_o`, `compute_dot_do_o`), `csrc/flash_attn/src/kernel_traits.h`
  (BF16 input and F32 accumulator copy layouts), and
  `csrc/flash_attn/src/utils.h` (`Allreduce`).
- Destination: `src/paged/flash/prepare.rs`.
- Copyright (c) 2024, Tri Dao (source headers).
- Copyright (c) 2022, the respective contributors, as shown by the upstream
  AUTHORS file. All rights reserved.
- License: BSD-3-Clause; complete terms are in `LICENSE-FLASH-ATTENTION`.

The BF16 preparation translates the contiguous eight-element thread fragments,
ordered dot product, descending four/eight-lane reduction and vector dQ clearing
to shared Rust CPU/CUDA/HIP execution and memory adapters. Dense token/head rows
replace the batch/head launch axes, and guarded scalar transfers cover Clumsy's
unpadded dimensions and misaligned origins. No dropout scale is applied. The
common entry retains the existing FP8 caller's independent F32 gradient reduction
order and initializes its dQ in the same pass. No CUTLASS source is included.
