# Licensing and third-party attribution

The source-package license expression is
`(MIT OR Apache-2.0) AND BSD-3-Clause AND Apache-2.0`. Original Clumsy code is available under
either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). The PyTorch portions
retain their BSD-3-Clause terms; the Candle axis-selector and Transformers
adaptations use Apache-2.0.
The expression does not relicense those portions.

## PyTorch / ATen — BSD-3-Clause

The numerical adaptations use
[PyTorch revision cf30153c4c131c8164ee7798e5022d810682e2cb](https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb),
the `2.13.0+cu130` reference used by this project:

- `src/autograd/builtin.rs` adapts extrema gradient/tie/NaN rules from ATen native
  elementwise operations and `tools/autograd/derivatives.yaml`.
- `src/reduce/graph.rs` adapts normalization derivatives and statistic-tangent
  operation ordering from `torch/csrc/autograd/FunctionsManual.cpp` and
  `tools/autograd/derivatives.yaml`.

The complete upstream copyright notices, redistribution conditions and
disclaimer are in [LICENSE-PYTORCH](LICENSE-PYTORCH).

`tests/bf16_training.rs` contains original numerical test outputs from this
version's CPU and CUDA execution on the identical BF16 inputs described in the
test. It calls embedding selection, elementary arithmetic, SiLU, matrix
multiplication and cross-entropy; no upstream test or implementation source is
copied. The BF16 RMSNorm adjoint in `src/reduce/backward.rs` follows the observed
F32-statistics/BF16-affine autograd operation sequence, not a derivative of
storage rounding.

`tests/paged_reference.py` generates the original BF16 Q/K/V/seed values and
`tests/fixtures/paged_backward.json` by executing this version's CUDA
`SDPBackend.FLASH_ATTENTION`, both in one sequence and in two cached chunks.
No upstream implementation or test vectors are copied. The independently
written page-graph binding in `src/paged/training.rs` follows the per-query-head
BF16 dK/dV rounding and grouped-head summation policy documented by
`aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp` at that revision;
it is not a port of the C++ kernel or cache implementation. Autograd's
newest-producer traversal follows the ready-node priority in this revision's
`torch/csrc/autograd/engine.h`; the local topological identity sort is independently
implemented, not a copy of PyTorch's engine or task queue.

`tests/vision_primitives_reference.py` similarly generates original rectangular
noncausal CUDA FlashAttention and F32-working-value affine LayerNorm answers in
`tests/fixtures/vision_primitives.json`. The fixture records the installed Torch
version and revision. The generator uses public ATen APIs, with no copied test
vectors or upstream implementation source.

## Candle inspiration — MIT OR Apache-2.0

Clumsy's tensor design is inspired by Candle. The upstream base identified by
the project author is
[huggingface/candle at 2a13b0f3ff62f7e67013597f2996f764c5735e21](https://github.com/huggingface/candle/tree/2a13b0f3ff62f7e67013597f2996f764c5735e21).
Its workspace declares MIT OR Apache-2.0, and the license texts at that revision
match the copies included here.

The project author also identifies Candle's CustomOp design as an API influence.
Clumsy extends the idea to scalar and packet operations in the separately
shipped `clumsy-compute` package, with [Tensor execution](src/tensor.rs) applying
those operations. This is design attribution; the source adaptations below
are recorded separately.

[src/display.rs](src/display.rs) explicitly uses `candle-core/src/display.rs`
as a formatting reference; the traversal and storage implementation is local.
[tests/display_oracle.rs](tests/display_oracle.rs) adapts expected strings from
`candle-core/tests/display_tests.rs`, using Clumsy's native constructors.
The revision records the upstream fork base, not a claim that the entire tensor
implementation is a Candle source port.

`src/dims.rs` adapts `Dim`, `D` and `Dims` from
[`candle-core/src/shape.rs` at cfcbd7186d13271843ce7eb41d25659bd0835850](https://github.com/huggingface/candle/blob/cfcbd7186d13271843ce7eb41d25659bd0835850/candle-core/src/shape.rs).
The adaptation uses Clumsy's `DynLayout` instead of Candle's `Shape`, preserves
fixed-size/borrowed selections, adds signed integer axes, and omits insertion-axis resolution.
That revision's workspace declares MIT OR Apache-2.0; its nested
`candle-core/LICENSE` is Apache-2.0. This adaptation is distributed under
Apache-2.0, whose complete text is shipped as [LICENSE-APACHE](LICENSE-APACHE).
No additional copyright notice appears in the donor file and no nested NOTICE
file is present in that package. The separate Apache-2.0 portion is reflected in
this package's SPDX expression.

## Qwen3.5 split-half rotation — Apache-2.0

The ordinary tensor expressions in `src/nn/rotary.rs` adapt
Hugging Face Transformers **5.20.1**:

- [`models/qwen3_5/modeling_qwen3_5.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py):
  Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
- Rotary application also derives from
  [`models/glm/modular_glm.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/glm/modular_glm.py):
  Copyright 2024 The GLM & ZhipuAI team and HuggingFace Inc. team. All rights reserved.

The distribution carries Copyright 2018- The Hugging Face team. All rights reserved.
The Rust translation takes explicit tensor operands and selects a Clumsy
kernel for eligible cached tokens. The source retains the donor notices;
the complete [Apache-2.0 license](LICENSE-APACHE)
is included. No pretrained weights are redistributed.

## Block-scaled FP8 compatibility

The Tensor bindings in `src/quantized/fp8/block.rs` and `src/nn/fp8.rs` are
original integration code over the shared codecs and matrix implementation.
Their upstream numerical reference and local policies are recorded in
[clumsy-compute's FP8 entry](../clumsy-compute/THIRD_PARTY_NOTICES.md#hf-fine-grained-fp8-numerical-reference).
Saved-operand backward reuses the existing logical-value rule; it is not a
translation of an upstream FP8 backward kernel.

## Higher-order reference tools

[JAX](https://docs.jax.dev/), including its
[`jet` transform](https://docs.jax.dev/en/latest/jax.experimental.jet.html),
provides independent references for gradients, JVP/VJP, Taylor coefficients and
derivatives through the tested scientific algorithms. The workspace tools
`tools/differentiation-pilot.py` and `tools/verify-higher-order.py` call these
interfaces and record their installed versions.

The higher-order verifier also uses [NumPy](https://numpy.org/) and
[SciPy](https://scipy.org/), including matrix exponentials, Fréchet derivatives
and ODE solutions. These are optional external verification tools in the
workspace, not Rust production dependencies or copied implementations in this
package. A version recorded for one reference run is not a source-donor revision
or a package-wide dependency requirement.

## Decimal special-function methods and references

The decimal special-function Taylor composition in
[src/autograd/unary/special.rs](src/autograd/unary/special.rs) independently
implements ordinary formal power-series composition, including the normalized
zeta coefficient convention in Fredrik Johansson's
[*Rigorous high-precision computation of the Hurwitz zeta function and its derivatives*](https://fredrikj.net/math/hurwitz_zeta.pdf),
equations 10–11. This credits a mathematical method; no external implementation
source was imported. The scalar routines are documented in the separately
shipped clumsy-compute package.

The package-local `tests/fixtures/big_decimal_special_128.json` and
`tests/fixtures/big_decimal_special_512.json` are original generated numerical
references from python-flint 0.8.0 (FLINT/Arb intervals), with independent MPFR
cross-checks. Each fixture records its certification precisions. No FLINT, Arb
or MPFR implementation is incorporated into these original Rust tests.
From a workspace checkout, generate both packages' identical fixtures with
`python3 clumsy-compute/tests/big_decimal_special_arb.py --tensor-fixtures clumsy-tensor/tests/fixtures`;
add `--check` to verify both copies without writing.

The package-local `tests/fixtures/big_decimal_whole_taylor_128.json` and
`tests/fixtures/big_decimal_whole_taylor_512.json` are original FLINT/Arb
whole-series references, including exact rational later-gradient identities and
MPFR exponential cross-checks. They record two certification precisions per
function. In a workspace checkout, regenerate them with
`python3 clumsy-compute/tests/big_decimal_taylor_arb.py --output-dir clumsy-tensor/tests/fixtures`;
add `--check` to verify them. The generator is shipped in clumsy-compute;
the Tensor tests consume their own package-local numerical fixtures.

The package-local `tests/fixtures/big_decimal_prefix_128.json` and
`tests/fixtures/big_decimal_prefix_512.json` are independently generated
FLINT/Arb log-Gamma and zeta series at 1024 and 2048 bits. Regenerate both
packages' copies from a workspace with
`python3 clumsy-compute/tests/big_decimal_prefix_arb.py --tensor-fixtures clumsy-tensor/tests/fixtures`; add `--check` to
verify them. The shared evaluation and Tensor transport are original project
code; no FLINT/Arb implementation source is included.

The original [xi/Li example workload](examples/common/decimal_li.rs) composes
the xi definition and symmetry in [NIST DLMF 25.4](https://dlmf.nist.gov/25.4)
with the derivative convention of X.-J. Li,
[*The Positivity of a Sequence of Numbers and the Riemann Hypothesis*](https://doi.org/10.1006/jnth.1997.2137)
(1997). Its Pascal transform is ordinary Tensor arithmetic, not a port of an
external implementation. The package-local `tests/fixtures/big_decimal_li_128.json`
and `tests/fixtures/big_decimal_li_512.json` are original generated FLINT/Arb
interval references. They record two successful certification precisions and
cross-check the center-one series with the center-zero and generating-series
formulas in Johansson's manuscript, section 4.2. Generate them from a workspace
with `python3 clumsy-compute/tests/big_decimal_li_arb.py --output-dir clumsy-tensor/tests/fixtures`;
add `--check` for a read-only comparison. The Li coefficients use Li's derivative
normalization, explicitly distinguishing them from generating-series coefficients divided by n.
The same generator supports `--order 8` and `--order 20`, producing the
package-local `big_decimal_li8_{128,512}.json` and
`big_decimal_li20_{128,512}.json` fixtures with the same independent checks.

The original [saved-output verifier](examples/verify_decimal_li.py) reads
Johansson's externally hosted Keiper-Li interval table, documented on the
[paper's supplementary-data page](https://fredrikj.net/math/hurwitz_zeta.html),
and converts it to Li normalization for exact-rational error comparisons.
It fetches the needed prefix of `math/huge/keiperli100k110kb.txt.tar.bz2` from
`https://fredrikj.net/` at verification time. No archive, reference table or
third-party implementation source is redistributed with this verifier.

## Redistribution

Retain the applicable copyright notices, license conditions and disclaimers in
source redistributions. Binary redistributions must reproduce the PyTorch
notices, conditions and disclaimer in accompanying documentation or materials.
This document and the three linked license files form a package-local notice
bundle. A linked application can also contain separately licensed dependencies
and embedded device code. Include the applicable notices from the actual compute,
kernel, runtime and external-library components; this package's SPDX expression
does not describe or relicense the complete linked application.
