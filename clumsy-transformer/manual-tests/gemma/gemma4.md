# Gemma 4 manual tests

Recipes for one architecture. What architectures share, including the numerical policy and the
cross-architecture qualification lists, is in the [crate guide](../../MANUAL_TESTS.md).

## Gemma 4 text backward

Use the generated tiny BF16 Gemma 4 fixture. Its tied head, PLE, shared KV,
sliding/full attention and logit softcap all participate in the causal loss.
Generate the independent Hugging Face reference with the reference Python:

```sh
"$CLUMSY_TEST_PYTHON" clumsy-transformer/tests/fixture_generators/gemma4.py \
  clumsy-transformer/tests/fixtures/generated/gemma4 --training --device cuda
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --no-default-features \
  --lib gemma4_backward -- --ignored --nocapture
```

For native CUDA, select the matching kernel images and `--features cuda` with
`CLUMSY_DEVICE=cuda`. The reference test checks the complete trainable parameter
set against HF and compares logits, masked loss/perplexity, and gradient tensors.
CPU BF16 uses the perplexity gate and prints gradient drift at the native budget.

## Gemma 4 image training

The default tiny fixture supports `image_backward_smoke` in `gemma_image_training`;
it uses `CLUMSY_DEVICE`, synthetic RGB and no numerical oracle. For the CPU reference control,
follow the [pinned MNIST row recipe](../../../docs/src/training/datasets.md#pull-a-labeled-image-from-the-hub).
To reproduce the [manual CUDA failure](../../MANUAL_TESTS.md#manual-only-failing-qualifications), use
that same fixture, restore the registration on `cuda_image_answer_reference`,
select CUDA with the matching kernel images and `--features cuda`, and run
`--test gemma_image_training cuda_image_answer_reference -- --ignored --exact --nocapture`.

For a Gemma projector QAT round trip, generate the smoke fixture with a
32-column projector (the default 16 columns do not fit a Q8_0 row). From the
checkout root, with the reference Python environment active:

```sh
export CLUMSY_GEMMA_PROJECTOR_FIXTURE="$PWD/target/gemma-projector-qat"
python clumsy-transformer/tests/fixture_generators/gemma_image_checkpoint.py "$CLUMSY_GEMMA_PROJECTOR_FIXTURE" --smoke 32
CLUMSY_DEVICE=cpu cargo test --release -p clumsy-transformer --features ggml --test gemma_image_training projector_qat_reloads_answer_logits -- --ignored --exact
```

This trains only `model.embed_vision.embedding_projection` on an answer token,
compares the other exported weights with the source, and checks the reopened
model's answer logits after it re-encodes the RGB image.
