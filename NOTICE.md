# Third-party attribution

Original Clumsy code uses the repository's MIT OR Apache-2.0 terms. Included
third-party portions retain their own terms; the repository default is not a
replacement for those licenses. The following package-local inventories identify
included source, obligations for linked components and applicable license texts.
Affected Cargo manifests declare the aggregate licenses of their shipped source,
including optional source and test material, rather than describing every file
as dual-licensed.

The [current-tree review record](docs/src/development/provenance.md) describes
the scope checked and the remaining source-origin questions. An inventory is
not proof of every file's authorship or of a particular binary distribution's
complete dependency closure.

| Package | Attribution and license texts |
| --- | --- |
| `clumsy-compute` | [Math adaptations, CK layouts, API inspiration, expansion/decimal methods and generated constants](clumsy-compute/THIRD_PARTY_NOTICES.md) |
| `clumsy-compute-macros` | [reassoc expression rewriter](clumsy-compute-macros/THIRD_PARTY_NOTICES.md) |
| `clumsy-kernels-artifact` | [LLVM interface use, LDS-barrier pattern credit and packaged-image boundary](clumsy-kernels/artifact/THIRD_PARTY_NOTICES.md) |
| `clumsy-kernels-unary` | [Original wrapper source and notices for linked compute code](clumsy-kernels/unary/THIRD_PARTY_NOTICES.md) |
| `clumsy-kernels-binary` | [Original wrapper source and notices for linked compute code](clumsy-kernels/binary/THIRD_PARTY_NOTICES.md) |
| `clumsy-kernels-ternary` | [ATen scheduling adaptations](clumsy-kernels/ternary/THIRD_PARTY_NOTICES.md) |
| `clumsy-kernels-reduce` | [ATen reduction and normalization, and Candle argmin/argmax adaptations](clumsy-kernels/reduce/THIRD_PARTY_NOTICES.md) |
| `clumsy-kernels-conv` | [ATen pooling/interpolation and Pillow-derived cubic filtering](clumsy-kernels/conv/THIRD_PARTY_NOTICES.md) |
| `clumsy-kernels-ggml` | [llama.cpp launch tables and vector-product scheduling](clumsy-kernels/ggml/THIRD_PARTY_NOTICES.md) |
| `clumsy-kernels-nn` | [FlashAttention-2 forward and backward numerical adaptations](clumsy-kernels/nn/THIRD_PARTY_NOTICES.md) |
| `clumsy-kernels-optim` | [PyTorch AdamW and bitsandbytes codebooks](clumsy-kernels/optim/THIRD_PARTY_NOTICES.md) |
| `clumsy-tensor` | [PyTorch derivatives, Candle inspiration, decimal methods and higher-order reference tools](clumsy-tensor/THIRD_PARTY_NOTICES.md) |
| `clumsy-nn` | [Muon adaptation, optimizer and LoRA references](clumsy-nn/THIRD_PARTY_NOTICES.md) |
| `clumsy-data-loader` | [Optional Parquet dependency notices and runtime datasets](clumsy-data-loader/THIRD_PARTY_NOTICES.md) |
| `clumsy-gymnasium` | [Gymnasium CartPole and Pendulum adaptations](clumsy-gymnasium/THIRD_PARTY_NOTICES.md) |
| `clumsy-transformer` | [Hugging Face model adaptations and reference fixtures](clumsy-transformer/THIRD_PARTY_NOTICES.md) |
| `clumsy-inference` | [Runtime/dashboard dependencies, Pillow/Diffusers image preparation and TorchAudio resampling](clumsy-inference/THIRD_PARTY_NOTICES.md) |
| `clumsy-simd` | [UTF-8 validation, byte search dependencies, and scalar fallbacks](clumsy-simd/THIRD_PARTY_NOTICES.md) |
| `clumsy-runtime` | [Monoio and Tokio-uring buffer adaptations, Tokio task storage inspiration and libfabric declarations](clumsy-runtime/THIRD-PARTY-LICENSES) |
| `clumsy-misc-kernels` | [Zstandard adaptations, local changes and validation](clumsy-misc/kernels/THIRD_PARTY_NOTICES.md) |
| `clumsy-misc` | [Embedded Zstandard notice](clumsy-misc/LICENSE-ZSTD) |
| `clumsy-gpu-intrinsics` | [LLVM intrinsic definitions, including the LLVM exception](clumsy-gpu-intrinsics/README.md#license-and-attribution) |
| `clumsy-gpu-driver` | [AMD-derived declarations, vendor API provenance and the optional NVTX implementation](clumsy-gpu-driver/THIRD_PARTY_NOTICES.md) |
| `vendor/cudaforge` | [CudaForge authorship, declared license and release reference](vendor/cudaforge/THIRD_PARTY_NOTICES.md) |
| `vendor/dirs-sys` | [Upstream source, local XDG parser changes and retained licenses](vendor/dirs-sys/THIRD_PARTY_NOTICES.md) |
| `vendor/hf-hub` | [Hugging Face Hub release source, progress-task backport and Apache-2.0 license](vendor/hf-hub/THIRD_PARTY_NOTICES.md) |
| `vendor/tblgen` | [Vendored TableGen bindings and retained notices](vendor/tblgen/UPSTREAM.json) |
| `vendor/llvm-bitcode-linker` | [Rust tool source, local changes and retained notices](vendor/llvm-bitcode-linker/UPSTREAM.md) |

## Reading the license declarations

The workspace default remains `MIT OR Apache-2.0` for original Clumsy code.
Some package manifests add terms for separately licensed source, tables or
test vectors included in that package. For example,
`(MIT OR Apache-2.0) AND BSD-3-Clause` preserves the original-code choice while
recording the BSD obligations on the included portions. Cargo and license-audit
tools can read this distinction from the
[SPDX expression](https://doc.rust-lang.org/cargo/reference/manifest.html#the-license-and-license-file-fields).

Acknowledging a paper, mathematical identity, API design or external validation
tool does not by itself add a source-license term. Separately compiled
dependencies and linked device images are accounted for when distributing the
actual application. Notices identify the applicable material and preserve its
required attribution; they do not replace the license texts or grant a new
license over upstream source.

## PyTorch

Selected numerical algorithms, floating-point operation sequences, and
derivative/edge-case rules in Clumsy are adapted from
[PyTorch](https://github.com/pytorch/pytorch). The CPU/CUDA parity adaptations
reference PyTorch `2.13.0+cu130`, source revision
[`cf30153c4c131c8164ee7798e5022d810682e2cb`](https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb).

The upstream copyright notices, redistribution conditions, and disclaimer are
reproduced in [LICENSE-PYTORCH](LICENSE-PYTORCH). Retain that file with source
redistributions and reproduce its notices, conditions, and disclaimer in the
documentation or other materials accompanying binary redistributions.

The adapted portions include:

- **AdamW:** [scalar coefficient preparation and updates](clumsy-kernels/optim/src/scalar.rs)
  follow `torch/optim/adam.py`, `torch/optim/adamw.py`,
  `aten/src/ATen/native/Lerp.h`, and the CPU/CUDA pointwise and scalar-division
  primitives in `aten/src/ATen/native/`. This includes the backend-specific
  `lerp`, `addcmul`, normalization, and `addcdiv` operation sequences.
- **Activations and scalar derivatives:** [activation math](clumsy-compute/src/math/activation_fast.rs),
  [activation operations](clumsy-compute/src/ops/activation.rs),
  [activation backward rules](clumsy-compute/src/ops/activation/backward.rs),
  [scalar derivative rules](clumsy-compute/src/ops/backward/recipe.rs),
  [shared derivative recipes](clumsy-compute/src/ops/backward/recipe/activation.rs),
  and [constant-operand derivatives](clumsy-compute/src/ops/bound/backward.rs)
  use formulas and evaluation rules from `aten/src/ATen/native/cpu/Activation.cpp`,
  `aten/src/ATen/native/cuda/ActivationGeluKernel.cu`,
  `torch/csrc/autograd/FunctionsManual.cpp`, and
  `tools/autograd/derivatives.yaml`.
- **Elementwise extrema:** [maximum/minimum operations](clumsy-compute/src/ops/compare.rs)
  and their [tensor autograd rules](clumsy-tensor/src/autograd/builtin.rs)
  adapt PyTorch's NaN propagation and gradient/tie rules from its native
  elementwise operations and `tools/autograd/derivatives.yaml`.
- **Reciprocal square root and normalization:** [reciprocal square root](clumsy-compute/src/ops/rsqrt.rs),
  [normalization kernels](clumsy-kernels/reduce/src/rows.rs),
  [LayerNorm Welford partitions and reductions](clumsy-kernels/reduce/src/rows/moments.rs),
  [LayerNorm forward schedules](clumsy-kernels/reduce/src/rows/layer.rs),
  [normalization adjoints](clumsy-kernels/reduce/src/backward.rs),
  [shared row derivatives](clumsy-compute/src/ops/backward/row.rs), and
  [tensor normalization graphs](clumsy-tensor/src/reduce/graph.rs)
  adapt PyTorch's reciprocal-standard-deviation operation sequence and derivative
  formulas. References include `aten/src/ATen/native/cpu/UnaryOpsKernel.cpp`,
  `aten/src/ATen/native/cuda/UnaryOpsKernel.cu`,
  `aten/src/ATen/native/cuda/ReduceMomentKernel.cu`,
  `aten/src/ATen/native/cuda/layer_norm_kernel.cu`,
  `aten/src/ATen/native/SharedReduceOps.h`,
  `aten/src/ATen/native/cuda/block_reduce.cuh`, and
  `torch/csrc/autograd/FunctionsManual.cpp`.
- **Index division and packet scheduling:** [prepared unsigned dividers](clumsy-compute/src/element/offset.rs)
  adapt `aten/src/ATen/cuda/detail/IntegerDivider.cuh`;
  [packet mapping](clumsy-compute/src/raw_tensor/mapping.rs) adapts the vectorized
  and scalar-tail schedule in `aten/src/ATen/native/cuda/CUDALoops.cuh` and
  `aten/src/ATen/native/cuda/MemoryAccess.cuh`.
  [Strided conditional selection](clumsy-kernels/ternary/src/ternary.rs) and
  [prepared offset calculation](clumsy-compute/src/element/mapping.rs) also adapt
  the CUDALoops schedule from the same PyTorch revision
  `cf30153c4c131c8164ee7798e5022d810682e2cb`.
- **Full and column sums:** [full sums](clumsy-kernels/reduce/src/full_sum.rs),
  [column sums](clumsy-kernels/reduce/src/column_sum.rs), and
  [metadata preparation](clumsy-kernels/reduce/src/prepare.rs) adapt traversal,
  vectorized accumulators, reduction trees and partition heuristics from
  `aten/src/ATen/native/cuda/Reduce.cuh` and `aten/src/ATen/TensorIterator.cpp`.
- **Max pooling:** [shared maximum selection](clumsy-kernels/conv/src/pool.rs),
  also used by its backward and JVP callers, follows the first-equal/last-NaN
  selection rules in `aten/src/ATen/native/cpu/MaxPoolKernel.cpp` and
  `aten/src/ATen/native/cuda/DilatedMaxPool2d.cu`.
- **Bilinear and antialiased bicubic resizing:** [working-type coordinates and interpolation](clumsy-kernels/conv/src/resize.rs)
  and [input adjoints](clumsy-kernels/conv/src/resize_backward.rs) adapt the
  coordinate, weighted-product, and identity rules in
  `aten/src/ATen/native/UpSample.h`,
  `aten/src/ATen/native/cpu/UpSampleKernel.cpp`, and
  `aten/src/ATen/native/cuda/UpSampleBilinear2d.cu`.
  [Cubic coefficient preparation](clumsy-kernels/conv/src/prepare_bicubic.rs)
  and [separable axis execution](clumsy-kernels/conv/src/bicubic.rs) also adapt
  those ATen owners and `aten/src/ATen/native/cuda/UpSample.cuh`. The cubic
  filter's separate [Pillow attribution and MIT-CMU notice](clumsy-kernels/conv/THIRD_PARTY_NOTICES.md#pillow-derived-antialiased-cubic-filter--mit-cmu)
  applies alongside the PyTorch terms.

These attributions concern the adapted numerical portions, not a wholesale port
of PyTorch's kernels, dispatch, storage, or runtime. PyTorch is also used as a
test/benchmark reference; reference use alone does not make an implementation a
PyTorch derivative. Attribution does not imply PyTorch endorsement or a claim
that every Clumsy dtype, backend, or optional numerical policy is bit-identical
to PyTorch.

Clumsy's original code remains under the repository's MIT OR Apache-2.0 terms.
The PyTorch-derived portions retain the upstream terms above; other existing
third-party notices remain applicable.

## Candle inspiration

Clumsy's tensor design is inspired by Candle. The upstream base identified by
the project author is
[huggingface/candle at 2a13b0f3ff62f7e67013597f2996f764c5735e21](https://github.com/huggingface/candle/tree/2a13b0f3ff62f7e67013597f2996f764c5735e21).
Its workspace declares MIT OR Apache-2.0, and the license texts at that revision
match this repository's copies.

The project author also credits Candle's CustomOp design as the starting idea
for Clumsy's operation interfaces. Clumsy extends operation authoring to scalar
values and explicit packets in [compute operations](clumsy-compute/src/ops.rs),
with Tensor execution using those operations. This credits API design; the
source adaptations below have their own provenance.

The inner tensor inventory credits `candle-core/src/display.rs` as a formatting
reference and identifies expected strings adapted from
`candle-core/tests/display_tests.rs` in the display test fixtures.
The revision identifies the upstream fork base, not a claim that every Clumsy
module was copied from it. Original Clumsy compute and kernel code uses the
project's MIT OR Apache-2.0 terms; separately identified upstream portions retain
their own notices.

## Layout and packet design references

The project author identifies [NVIDIA CUTLASS / CuTe](https://github.com/NVIDIA/cutlass)
as an influence on composable coordinate layouts, instruction-level MMA atoms
and tiled matrix operations, and
[Rust portable SIMD](https://github.com/rust-lang/portable-simd) as an influence
on the packet API. The [compute inventory](clumsy-compute/THIRD_PARTY_NOTICES.md#api-and-layout-design-references)
maps these design references to the local implementations.

AMD Composable Kernel has both design influence on row-oriented matrix
reductions and actual WMMA/MFMA layout and accumulator-handoff adaptations.
The [pinned donor inventory and retained MIT notice](clumsy-compute/THIRD_PARTY_NOTICES.md#native-matrix-engine-layouts-and-chaining)
identify the adapted portions. Ordinary Tensor reductions have their separate
[ATen and Candle attribution](clumsy-kernels/reduce/THIRD_PARTY_NOTICES.md).

## Numerical research and validation

Published methods, generated mathematical values and external validation tools
have distinct roles in the numerical implementation:

| Area | Research or reference | Local attribution |
| --- | --- | --- |
| Packed integer arithmetic | Hank Dietz's SWAR technical summary | [Guard-bit lane arithmetic](clumsy-compute/THIRD_PARTY_NOTICES.md#packed-integer-arithmetic-methods) |
| Scalar Gamma derivatives | NIST DLMF; MPFR verification | [Positive-real recurrence and Hurwitz tail](clumsy-compute/THIRD_PARTY_NOTICES.md#scalar-gamma-derivative-methods) |
| Floating expansions | Jonathan Shewchuk; Yozo Hida, Xiaoye S. Li and David H. Bailey; Mary H. Payne and Robert N. Hanek | [Expansion arithmetic and range-reduction methods](clumsy-compute/THIRD_PARTY_NOTICES.md#floating-expansion-methods) |
| Decimal arithmetic and special functions | Richard P. Brent and Paul Zimmermann; Brent and David Harvey; Fredrik Johansson; Gergő Nemes; NIST DLMF | [BigDecimal bibliography, implementation and fixture provenance](clumsy-compute/THIRD_PARTY_NOTICES.md) |
| Mathematical constants | Machin's pi identity, exponential/logarithmic power series and integer interval arithmetic | [Generated constants and formulas](clumsy-compute/THIRD_PARTY_NOTICES.md#generated-mathematical-constants) |
| Decimal Taylor and xi/Li work | Johansson's zeta-series methods, NIST DLMF and Xian-Jin Li's coefficient criterion | [Tensor numerical references](clumsy-tensor/THIRD_PARTY_NOTICES.md#decimal-special-function-methods-and-references) |

The workspace [constant generator](xtask/src/math_constants.rs) and its
[integer-formula evaluator](xtask/src/math_constants/calculate.rs) record how the
checked-in values are derived. Paper citations credit the methods; they do not
identify a copied software implementation or replace the notices for adapted
source. The package inventories retain those distinctions.

[JAX](https://docs.jax.dev/), [NumPy](https://numpy.org/) and
[SciPy](https://scipy.org/) supply independent references in the workspace's
[differentiation pilot](tools/differentiation-pilot.py) and
[higher-order verifier](tools/verify-higher-order.py). MPFR, Python decimal and
FLINT/Arb supply high-precision calculations and fixture generation for the
expansion and decimal owners. These are external verification tools; their use
as oracles does not describe the production implementation as a port. Versions
are recorded by the individual reference scripts or fixture records, rather
than inferred from a current upstream release.

## Source packages and linked distributions

Keep applicable copyright notices, conditions and disclaimers with source and
binary redistributions as required by their respective licenses. A practical
notice bundle includes the applicable inventories above and all license texts
they link, as well as notices for the exact external dependencies shipped.
An SPDX expression identifies licenses; it does not replace the license texts.

The inventory distinguishes code included in a source package from dependencies
and generated device images. A carrier such as `clumsy-kernels-builtin` or
`clumsy-misc` can embed separately licensed kernels without its loader source
being a port of those kernels. Binary distributors must account for those
kernels, linked compute code and any CUDA/ROCm device libraries or other vendor
payloads actually included. The original-source license and Cargo metadata do
not relicense SDK binaries or describe the complete license closure of a
particular application. Tests and paper/API references alone are not evidence
that the referenced project's source was copied.

### Source package check

Workspace crates carry `LICENSE-MIT` and `LICENSE-APACHE` as copies of, or
relative symlinks to, the canonical texts. Package from a checkout that preserves real
symlinks. [Cargo packaging](https://doc.rust-lang.org/cargo/commands/cargo-package.html)
flattens symlinks into ordinary archive files; separately licensed portions keep
their own notice files.

Before distributing an individual crate, run `cargo package -p <package>
--locked --no-verify` and inspect the resulting `target/package/*.crate`.
Confirm that both license files contain the complete canonical texts and that
the package's third-party inventories and their linked license files are present.
`cargo package --list` is an early inclusion check, not a substitute for inspecting
the archive. `--no-verify` skips compilation, not this notice-content check.
Package creation failures remain open; do not treat a file list as a successful
release archive.

### Binary release check

Kernel embedding does not automatically assemble a distribution notice bundle.
Before shipping a binary distribution:

1. Identify the exact host binaries, enabled features, target backends, embedded
   kernel images, resolved linked dependencies and included vendor payloads.
2. Assemble a notice directory from those components' inventories and license
   texts, including native code shipped by sys crates and device libraries.
   Use the notices belonging to the actual acquired vendor packages, not only
   the wrapper crates' SPDX declarations.
3. Inspect the final staged distribution, not just the source checkout. Confirm
   that the notice directory and all referenced texts accompany the binaries,
   and record the included components with that directory.

This is a release check, not an automatic bundler or a claim that a particular
binary distribution has been qualified.
