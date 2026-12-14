# Third-party notices

## Muon

The EMA and quintic Newton-Schulz update in `src/optim/muon.rs` adapts
`muon_update` and `zeropower_via_newtonschulz5` from KellerJordan/Muon,
revision `f98f1cacc0263b04290753e32be8d498c1efc806`, file `muon.py`:
https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py

Copyright (c) 2024 Keller Jordan. The complete MIT license is shipped in
[licenses/Muon-MIT.txt](licenses/Muon-MIT.txt). The pinned repository has no
additional NOTICE or nested license files. The polynomial computation strategy
credits Jeremy Bernstein (`@jxbz`), Franz Cesista (`@leloykun`) and You Jiacheng
(`@YouJiacheng`). The upstream batched implementation credits Scott Maddox and
You Jiacheng; this implementation currently accepts explicitly declared rank-two
matrices.

Changes: Rust Tensor operations in the selected working precision, read-only
gradients, missing-gradient skips, explicit parameter geometry, typed schedules,
and named resumable state. Normalization and the quintic recurrence retain the
source expression order, but arithmetic is not implicitly converted to BF16.
This is a working-precision variant, not a claim of bit parity with upstream.

Method reference: Keller Jordan, Yuchen Jin, Vlado Boza, You Jiacheng,
Franz Cesista, Laker Newhouse and Jeremy Bernstein (2024),
[Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/).

## LoRA method reference

[src/lora.rs](src/lora.rs) follows the low-rank weight update and alpha/rank
scaling described by Edward J. Hu et al.,
[*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685),
2021. This credits the mathematical method; it does not identify an imported
Microsoft LoRA source file. Clumsy's adapter state, Tensor execution and dense
export have their own implementation and documented support limits.

An adapter's update is added to a half-precision output in the order the LoRA
layers of Hugging Face PEFT 0.22.0 (Apache-2.0) use, widened to the factor
type and rounded once. This follows the observable behavior of
[`src/peft/tuners/lora/layer.py`](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/layer.py);
no PEFT source is copied.

## HF fine-grained FP8 checkpoint contract

[src/model/archive/fp8.rs](src/model/archive/fp8.rs) independently implements
the supported HF checkpoint schema described by Transformers 5.3.0 and 5.20.1:

- [integrations/finegrained_fp8.py](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/integrations/finegrained_fp8.py)
- [quantizers/quantizer_finegrained_fp8.py](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/quantizers/quantizer_finegrained_fp8.py)
- [5.20.1 integration and export schema](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/integrations/finegrained_fp8.py)

The adapter pairs E4M3FN weights with F32 or UE8M0 `weight_scale_inv` decode
grids for 128x128 blocks, or an F32 scalar for explicit null block size.
Tensorwide HF sources select per-row dynamic activation scaling. Archive loading,
placement, state ownership and serialization use Clumsy's existing owners.
No upstream quantizer or loader source is copied or translated. The shared
arithmetic reference and local policies are recorded in the
[compute numerical-reference entry](../clumsy-compute/THIRD_PARTY_NOTICES.md#hf-fine-grained-fp8-numerical-reference).

## compressed-tensors MXFP8 checkpoint contract

[src/model/archive/fp8.rs](src/model/archive/fp8.rs) and its
[configuration parser](src/model/archive/fp8/config.rs) independently implement
the supported compressed-tensors MXFP8 weight-only schema. The reference is
compressed-tensors 0.20.0, revision
`fa640332e577c3e127d6e3c0fe92b416c48f6754`:

- [MXFP8 compressor/decompressor API](https://github.com/vllm-project/compressed-tensors/blob/fa640332e577c3e127d6e3c0fe92b416c48f6754/src/compressed_tensors/compressors/mxfp8/base.py)
- [Quantization scheme definitions](https://github.com/vllm-project/compressed-tensors/blob/fa640332e577c3e127d6e3c0fe92b416c48f6754/src/compressed_tensors/quantization/quant_scheme.py)
- [Upstream MXFP8 tests](https://github.com/vllm-project/compressed-tensors/blob/fa640332e577c3e127d6e3c0fe92b416c48f6754/tests/test_compressors/test_mxfp8_quant.py)
- [Apache-2.0 license](https://github.com/vllm-project/compressed-tensors/blob/fa640332e577c3e127d6e3c0fe92b416c48f6754/LICENSE)

The adapter pairs E4M3FN weight codes with U8 E8M0 `.weight_scale` bytes in
groups of 32, expands scales exactly to F32, and retains dense activations.
Archive materialization, placement, ordinary encoded matmul and state/export
reuse Clumsy's existing implementations. No upstream compressor, quantizer,
decompressor or loader implementation is copied or translated into Clumsy.

The repository's `clumsy-nn/tests/fixture_generators/mxfp8.py` uses the installed upstream
compressor/decompressor APIs as a reference-only fixture producer. Its fixture
construction and independent exponent-decoding check are original code. The
upstream source files carry `SPDX-License-Identifier: Apache-2.0` and credit
the contributors to the vLLM project; they are not embedded in this package.

## GGUF wire layouts

GGUF extent validation uses the numeric type identifiers and serialized block
sizes from the llama.cpp b12556 format, including layouts without a Clumsy
decoder. The format references are [`ggml.h`](https://github.com/ggml-org/llama.cpp/blob/50518b64c6f2191a116d2760042f106c4b3387d7/ggml/include/ggml.h)
and [`ggml-common.h`](https://github.com/ggml-org/llama.cpp/blob/50518b64c6f2191a116d2760042f106c4b3387d7/ggml/src/ggml-common.h).
The Rust range checks are independent; no upstream decoder or block implementation
is included in the parser.

The Qwen3.5 and Gemma4 text weight names were checked against llama.cpp
[`tensor_mapping.py`](https://github.com/ggml-org/llama.cpp/blob/ab76459b0/gguf-py/gguf/tensor_mapping.py)
and the text converters under `conversion/` at that revision. The Rust lookup
is independently written; the optional name-parity fixtures run the upstream
converter on original synthetic F32 arrays, not upstream model weights.

## NAdamW and scheduling

The typed scheduler and state coordinator are original code. NAdamW's
constant-momentum correction is an independently written implementation of
Timothy Dozat's *Incorporating Nesterov Momentum into Adam* (ICLR 2016 workshop),
combined with decoupled weight decay (Loshchilov and Hutter, 2019).
No code from the user's previous experiment or from Optax is copied here.
The numerical contract is documented in the maintained
[optimizer guide](../docs/src/training/optimizers.md#adamw-nadamw-and-sgd).
