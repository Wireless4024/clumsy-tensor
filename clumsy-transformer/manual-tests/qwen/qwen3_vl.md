# Qwen3-VL manual tests

Recipes for one architecture. What architectures share, including the numerical policy and the
cross-architecture qualification lists, is in the [crate guide](../../MANUAL_TESTS.md).

The visual-tower fixture and the `qwen3_vl_visual` test are part of the
[Qwen-Image 2.1 reference editing](image2_1.md#qwen-image-21-reference-editing) recipe.

## Qwen3-VL text conditioning

To check dense still-image backward without downloading pretrained weights or
processor assets, generate the stock Transformers CUDA reference in a new directory:

```sh
export CLUMSY_VL_FIXTURE="$PWD/.agents/scratchpad/qwen3-vl-training-fixture"
.venv-test-references/bin/python clumsy-transformer/tests/fixture_generators/qwen3_vl_training.py "$CLUMSY_VL_FIXTURE"
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --no-default-features \
  --test qwen3_vl_training -- --ignored --nocapture --test-threads=1
```

Use `CLUMSY_DEVICE=cuda`, matching kernel images and `--features cuda` for the
native comparison. The objective is the mean square of the final prompt row
before final RMSNorm; the check covers text weights and both the main and
DeepStack visual projections. Vocabulary logits serve only the perplexity
check. The adapter test steps the vision merger and text attention adapters
separately and verifies that zeroing each residual restores the independent
base conditioning exactly. It also reopens the trained text adapter on a fresh
conditioner. With `--features ggml`, `still_image_conditioner_qat` trains one
BF16 text query projection using Q8_0, compares frozen payloads, and reopens
the text checkpoint on the same visual features. Both reloads must match the
trained hidden rows byte-for-byte. This is a seeded one-image test, not a
pretrained 2B qualification.

The `qwen3-vl` recipe uses the
[reference environment and image dependencies](../../MANUAL_TESTS.md#native-image-processor-checks).
It creates local random BF16 weights, acquires the official
Image 2.1 processor assets and pinned Diffusers reference source, and downloads
no pretrained weights. The generated assets retain their upstream license files.
A CUDA reference is also produced when a reference GPU is available.

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen3-vl
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features ggml --test qwen3_vl -- \
  text_geometry component_ cpu_ --include-ignored --nocapture --test-threads=1

source tools/cuda-env.sh
export CLUMSY_CUBLASLT_LIBRARY=/path/to/reference/libcublasLt.so
CLUMSY_DEVICE=cuda cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt,ggml --test qwen3_vl -- \
  cuda_ --ignored --nocapture --test-threads=1
```

The fixture has two layers, 128-wide heads, 4:1 GQA and the released
`theta=5,000,000` / `[24,20,20]` rotary geometry. Hidden width is smaller than
the concatenated query heads, exercising the explicit head-dimension contract.
It captures ordinary projections, Q/K normalization, rotary outputs, attention,
MLP and layer residuals for 1, 9 and 70 tokens. The final norm's input must equal
the last layer's output and differ materially from normalized output.

The native reference uses actual HF SDPA with PyTorch CUDA FlashAttention.
Independent BF16/F32 boundaries use the
[shared policy](../../../docs/src/development/testing.md#non-text-bf16-and-f32-references).
The separate short-case check covers every intermediate for 1 and 9 tokens
and all four final prompt-conditioning outputs. Complete diagnostics include the
70-token case, shapes, finiteness and prompt contracts. A diagnostic run does
not qualify hidden states through causal-LM perplexity.

Complete seeded conditioning and visual reference tests now pass on CUDA/HIP
under the shared policy. Historical captures matched the short cases exactly
and first exceeded the former BF16 gate at attention for 70 tokens.
Q8 tests separately check component-only export/reload,
resident `ggml.q8_0` encoding, block payload sizes and finite execution, and
report quantization differences against the dense component.

Prompt cases run the pinned Diffusers text-conditioning methods with the real
HF processor and seeded model. They check exact IDs, whitespace, empty input,
Unicode, dynamic system-token count and retained rows. Ordinary component
checks cover input limits, media-marker rejection, early host-cap rejection,
weight inventory, causal isolation, fresh calls and output ownership after the
encoder is dropped.

The methods under test are forward-only and single-prompt. These checks do not
qualify a trained Image 2.1 checkpoint, padded batches, image-conditioned
DeepStack, DiT, VAE or image generation. Native HIP execution has separate
[coverage and limits](../../MANUAL_TESTS.md#native-hip-non-text-checks). See the
[component guide](../../../docs/src/models/conditioning.md) for the API and memory limits.
