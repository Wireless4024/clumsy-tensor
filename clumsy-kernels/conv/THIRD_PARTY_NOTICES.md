# Licensing and third-party attribution

The source-package license expression is
`(MIT OR Apache-2.0) AND BSD-3-Clause AND MIT-CMU`. Original Clumsy code is available under
either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). The PyTorch portions
retain their BSD-3-Clause terms, and the Pillow-derived filter retains its
MIT-CMU terms; the expression does not relicense those portions.

## PyTorch / ATen — BSD-3-Clause

The numerical adaptations use
[PyTorch revision cf30153c4c131c8164ee7798e5022d810682e2cb](https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb),
the `2.13.0+cu130` reference used by this project:

- `src/pool.rs`, including the selection helper used by backward and JVP
  callers, follows the first-equal/last-NaN rules in
  `aten/src/ATen/native/cpu/MaxPoolKernel.cpp` and
  `aten/src/ATen/native/cuda/DilatedMaxPool2d.cu`.
- `src/resize.rs` and `src/resize_backward.rs` adapt working-type coordinates,
  interpolation, weighted-product and identity rules from
  `aten/src/ATen/native/UpSample.h`,
  `aten/src/ATen/native/cpu/UpSampleKernel.cpp` and
  `aten/src/ATen/native/cuda/UpSampleBilinear2d.cu`.
- `src/prepare_bicubic.rs` and `src/bicubic.rs` adapt antialiased cubic support,
  normalized coefficients, per-axis integer precision and accumulation from
  `aten/src/ATen/native/cpu/UpSampleKernel.cpp`,
  `aten/src/ATen/native/UpSample.h`, `aten/src/ATen/native/cuda/UpSample.cuh`
  and `aten/src/ATen/native/cuda/UpSampleBilinear2d.cu`. The portable execution
  uses prepared sparse axis rows and a separate width/height pass. Floating
  gradients transpose those rows; GPU integer execution keeps CPU-style
  fixed-point rounding. It does not copy the AVX instruction implementation.

This attribution does not describe every convolution or pooling implementation
as a PyTorch port. The complete upstream copyright notices, redistribution
conditions and disclaimer are in [LICENSE-PYTORCH](LICENSE-PYTORCH).

## Pillow-derived antialiased cubic filter — MIT-CMU

The ATen antialiased filter explicitly credits Pillow's
[`src/libImaging/Resample.c` at 6812205f18ca4ef54372e87e1a13ce4a859434df](https://github.com/python-pillow/Pillow/blob/6812205f18ca4ef54372e87e1a13ce4a859434df/src/libImaging/Resample.c).
That filter is translated into `src/prepare_bicubic.rs`, with checked sparse
metadata and typed Rust coefficient preparation. Its historical complete
[LICENSE](https://github.com/python-pillow/Pillow/blob/6812205f18ca4ef54372e87e1a13ce4a859434df/LICENSE)
is retained in [LICENSE-PILLOW](LICENSE-PILLOW), including:

- Copyright © 1997–2011 by Secret Labs AB.
- Copyright © 1995–2011 by Fredrik Lundh.
- Copyright © 2010–2021 by Alex Clark and contributors.

ATen's consulted `UpSampleKernelAVXAntialias.h` also retains Copyright ©
2010–2022 by Alex Clark and contributors and credits Pillow-SIMD. No AVX
implementation is included here. The historical files call the license HPND;
Pillow's [SPDX classification correction](https://github.com/python-pillow/Pillow/pull/8460)
identifies this permission/disclaimer text as MIT-CMU. The historical text is
preserved without rewriting it.

## Redistribution

Retain the applicable copyright notices, license conditions and disclaimers in
source redistributions. Binary redistributions must reproduce the PyTorch
notices, conditions and disclaimer in accompanying documentation or materials.
Retain the Pillow copyright and permission notice in copies and supporting
documentation, and observe its name-use condition. This document and the four linked license files form a package-local notice
bundle. Dependencies, including `clumsy-compute`, have their own notices; include
those applicable to the code linked into a distributed kernel or application.
