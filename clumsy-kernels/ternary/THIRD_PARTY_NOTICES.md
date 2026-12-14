# Licensing and third-party attribution

The source-package license expression is
`(MIT OR Apache-2.0) AND BSD-3-Clause`. Original Clumsy code is available under
either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). The PyTorch portions
retain their BSD-3-Clause terms; the expression does not relicense those portions.

## PyTorch / ATen — BSD-3-Clause

[src/ternary.rs](src/ternary.rs) retains the typed conditional-selection adapter
for the strided two-values-per-thread schedule adapted from
`aten/src/ATen/native/cuda/CUDALoops.cuh` in
[PyTorch](https://github.com/pytorch/pytorch).
The shared traversal, prepared operand-offset projection and divider preparation are owned by
the separate `clumsy-compute` package, which retains their attribution.

The implementation reference is
[PyTorch revision cf30153c4c131c8164ee7798e5022d810682e2cb](https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb),
the `2.13.0+cu130` reference used by this project.
The upstream copyright notices, conditions and disclaimer retained by this
project are reproduced in [LICENSE-PYTORCH](LICENSE-PYTORCH).

## Redistribution

Retain the applicable copyright notices, license conditions and disclaimers in
source redistributions. Binary redistributions must reproduce the PyTorch
notices, conditions and disclaimer in accompanying documentation or materials.
This document and the three linked license files form a package-local notice
bundle. Dependencies, including `clumsy-compute`, have their own notices; include
those applicable to the code linked into a distributed kernel or application.
