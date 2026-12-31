# Qwen3.5 manual tests

Recipes for one architecture. What architectures share, including the numerical policy and the
cross-architecture qualification lists, is in the [crate guide](../../MANUAL_TESTS.md).

## Qwen3.5 on two slices

The [text training fixture](../../../docs/src/training/mesh-training.md#qwen35-text-on-slices)
needs no checkpoint or Python setup. The operation test compares each local
declaration and its input gradients with one owner. The training window compares
one CUDA owner with CUDA slot 0 and HIP slot 1, including the shared norm,
nonzero attention bias and both decoder block types. A BNB8 run trains the
gated-delta weights with a 16+16 compute split of `A_log` and `dt_bias`, one
updater per vector and sharded projections. It compares decoded moments and
updated weights with CUDA alone. The reference retains gradients on CUDA;
restricted budgets on the pair exercise both resident and host-staged updates
on each card. With `ggml` a separate run also checks frozen Q8_0 rows. Omit
`ggml` to skip only that run.

`cuda_and_hip_decoder_replicas` uses a tied table. It compares one CUDA
process with one gang of two tensor slices (CUDA, HIP) and separately with
two one-slot gangs (CUDA gang 0, HIP gang 1) at ZeRO stages 1, 2 and 3.
It prints stored weights, prepared gradients by location and dense moments
in bytes, not peak allocations. The synchronized window includes input
creation, logit and loss readback, backward, decision and update. Sum the
launcher records' **sent** bytes across both processes for payload volume;
the received bytes count the same transfers again.

Point `CLUMSY_KERNEL_IMAGES` at the runtime images for both cards. For the
Q8_0 case build **both** `nn` and `ggml` with `--ggml` on each backend.
These tests load [CUDA](../../../docs/src/backends/cuda.md#toolchain-and-images)
and [HIP](../../../docs/src/backends/hip.md#build-images-for-your-gpu) images
at runtime; the command need not embed them.

```sh
CLUMSY_DEVICE_LOCK=wait RUST_TEST_THREADS=1 \
  cargo test --locked --no-default-features -p clumsy-transformer \
  --features cuda,hip,ggml --lib --test qwen3_5_mesh -- --ignored --exact \
  qwen::qwen3_5::mesh::tests::native_declared_operations cuda_and_hip_decoder_training \
  cuda_and_hip_decoder_replicas --nocapture
```

## Qwen3.5 on two stages

Use the [same runtime images](#qwen35-on-two-slices) for the
[pipeline comparison](../../../docs/src/training/mesh-training.md#qwen35-text-on-stages).
The six-layer fixture trains the same eleven sequences with a CUDA owner,
then 1F1B and DualPipeV on CUDA and HIP (five pairs and a final singleton).
The log includes the partition trace, retained tapes, host hand-off time and
device allocation peaks. Each rank counts both sends and receives: halve
the sum for total payload.

```sh
CLUMSY_DEVICE_LOCK=wait CLUMSY_AUTO_TRANSFER=0 RUST_TEST_THREADS=1 \
  cargo test --locked --no-default-features -p clumsy-transformer \
  --features cuda,hip,ggml --test qwen3_5_mesh -- --ignored --exact pipeline::cuda_and_hip --nocapture
```

## Qwen3.5 on three axes

Use the [same images](#qwen35-on-two-slices) to compare one CUDA owner
with [1F1B and ZeRO-3](../../../docs/src/training/mesh-training.md#replicas-stages-and-slices)
on two replicas × two stages × two slices. Eight processes share two cards,
four per card. The launcher takes both device locks for the job. Sum **sent**
bytes from the eight member records for total payload. The per-process
`gang payload` counts both ends but omits transfers between replicas.

```sh
CLUMSY_DEVICE_LOCK=wait CLUMSY_AUTO_TRANSFER=0 RUST_TEST_THREADS=1 \
  cargo test --locked --no-default-features -p clumsy-transformer \
  --features cuda,hip,ggml --test qwen3_5_mesh -- --ignored --exact pipeline::cuda_and_hip_combined --nocapture
```

## Qwen3.5 image training

The [MNIST recipe](../../../docs/src/training/datasets.md#pull-a-labeled-image-from-the-hub)
can generate a Qwen3.5 checkpoint and a stock Transformers CUDA reference.
`qwen35_image_answer` in `qwen_image_training` checks the expanded token IDs,
all prompt logits, the answer-only sample loss, and every named gradient. It
also checks that AdamW changes weights in the vision QKV, merger, and decoder. On
the seeded BF16 checkpoint, CPU and CUDA reproduced all 1,504 reference logits
and met the gradient budget for all 61 parameters. CPU element-wise comparisons
are diagnostic; its numerical gate is answer-token perplexity. This check
covers one still image, not trained-checkpoint accuracy, video, or HIP.

With the same checkpoint and `CLUMSY_QWEN_IMAGE_FIXTURE`, select
`--test qwen_image_training qwen35_visual_merger_adapter_reaches_image_logits -- --ignored --exact`
to check adapter-only training. The target is the visual merger’s final biased
projection; the test checks its B gradient and the image-conditioned logits after an optimizer step.
`qwen35_frozen_adapter_matches_trained_image_logits` in the same target trains a merger
adapter and two decoder adapters, then loads their factors on an inference model. The image
logits must equal the trained model's bytes, and the cached image prefill those of a training
load given the same factors. The same factors written as a PEFT directory, with one decoder
module under the text model's path and the merger under the bare multimodal model's, must
reproduce those logits too.

With `ggml`, run `qwen35_visual_qat_reloads_answer_logits` in the same target.
It updates the merger's final projection using answer-token loss, exports a full
checkpoint, and compares its frozen weights and image-conditioned answer logits
after reopening the checkpoint without processor sidecars.

## Qwen3.5 PEFT adapter

For the Qwen3.5 adapter that PEFT itself saves and applies, prepare its recipe
with a reference environment that has `peft==0.22.0`, then run the consumer on
each backend under test:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen3-5-peft
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test qwen3_5 -- --ignored --exact cpu_qwen35_adapter_saved_by_peft --nocapture
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer \
  --features cuda --test qwen3_5 -- --ignored --exact cuda_qwen35_adapter_saved_by_peft --nocapture
CLUMSY_DEVICE='hip(0)' CLUMSY_KERNEL_IMAGES="$PWD/target/kernels/vendor-math/images" \
  cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features ggml,hip --test qwen3_5 -- --ignored --exact hip_qwen35_adapter_saved_by_peft --nocapture
```

The recipe rebuilds `tests/fixtures/generated/qwen3_5_peft/` on every run: the
adapter directory as PEFT writes it and, per reference backend, PEFT's logits
with the adapter and Transformers' without it. The CUDA test needs the CUDA
answers and matches them element for element. The HIP test compares HIP with
those same CUDA answers at its `1e-2`, using the image bundle and device lock of
the [native HIP checks](../../MANUAL_TESTS.md#native-hip-non-text-checks). Without an NVIDIA GPU the
recipe saves the CPU answers only and says so. No pretrained weights are involved.

## Qwen3.5 YaRN

For Qwen3.5 YaRN, prepare its checkpoint and run the consumer on each backend under test:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen3-5-yarn
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test qwen3_5 -- --ignored --exact cpu_qwen35_yarn_logits_match_transformers --nocapture
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer \
  --features cuda --test qwen3_5 -- --ignored --exact cuda_qwen35_yarn_logits_match_transformers --nocapture
CLUMSY_DEVICE='hip(0)' CLUMSY_KERNEL_IMAGES="$PWD/target/kernels/vendor-math/images" \
  cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features ggml,hip --test qwen3_5 -- --ignored --exact hip_qwen35_yarn_logits_match_transformers --nocapture
```

The recipe rebuilds `tests/fixtures/generated/qwen3_5_yarn/`: the tiny
checkpoint's weights under a `config.json` that stretches 16 trained positions by
eight, and Transformers' BF16 logits for a 70-token prompt in one forward and in
a prefill followed by single-token steps, on CPU and on CUDA when available. The
tiny model's perplexity hardly moves with the scaling, so beside the perplexity
gate each check requires its logits at least four times nearer to those answers
than to the unscaled checkpoint's. The CUDA and HIP checks compare with the CUDA
answers at `3e-5` and `1e-2`.

A GGUF selects YaRN with `qwen35.rope.scaling.type` `yarn` and a factor. To hold
one to the same answers, convert the YaRN checkpoint with the llama.cpp checkout
that [GGUF text geometry and chat](../../MANUAL_TESTS.md#gguf-text-geometry-and-chat) names as
`LLAMA_CPP`:

```sh
export CLUMSY_QWEN_YARN_GGUF="$PWD/clumsy-transformer/tests/fixtures/generated/qwen3_5_yarn_gguf/yarn.gguf"
PYTHONPATH="$LLAMA_CPP:$LLAMA_CPP/gguf-py" .venv-test-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_5_yarn_gguf.py \
  clumsy-transformer/tests/fixtures/generated/qwen3_5_yarn "$CLUMSY_QWEN_YARN_GGUF"
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features ggml --test qwen3_5 -- --ignored --exact cpu_qwen35_yarn_gguf_logits_match_transformers --nocapture
```

The converter writes the scaling type, the factor and the trained context
length; the driver stores the weights as the BF16 values they are. The reader
also takes rotation bounds in their usual order. It refuses a file that turns
truncation off or sets any other `qwen35.rope.scaling.*` field, where llama.cpp
and Transformers would rotate differently; `rope_scaling_fields_select_yarn` in
`tests/qwen_gguf.rs` covers both. llama.cpp is not run on the file.

YaRN changes the rotations, not the longest sequence: that stays the
checkpoint's `max_position_embeddings` (a GGUF's context length), which a
checkpoint stretched for longer prompts raises itself.

Image rows under YaRN belong to the
[projected-image decoder checks](../../MANUAL_TESTS.md#projected-image-decoder-checks).

## Qwen3.5 multi-token prediction

For the Qwen3.5 multi-token prediction head, prepare its recipe and run the
consumer on each backend under test:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen3-5-mtp
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test qwen3_5 -- --ignored --exact cpu_qwen35_mtp_drafts_match_pytorch --nocapture
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer \
  --features cuda --test qwen3_5 -- --ignored --exact cuda_qwen35_mtp_drafts_match_pytorch --nocapture
CLUMSY_DEVICE='hip(0)' CLUMSY_KERNEL_IMAGES="$PWD/target/kernels/vendor-math/images" \
  cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features ggml,hip --test qwen3_5 -- --ignored --exact hip_qwen35_mtp_drafts_match_pytorch --nocapture
```

The recipe rebuilds `tests/fixtures/generated/qwen3_5_mtp/` on every run: the
tiny checkpoint with seeded `mtp.*` weights added and, per reference backend,
the head's normalized outputs and logits for every draft of three calls,
together with the hidden states those calls read. The consumer feeds the saved
hidden states to the head, so it checks the head alone: the CUDA test matches
the CUDA answers element for element, the CPU test gates on the drafted tokens
and the perplexity of the reference's drafts, and the HIP test compares with the
CUDA answers at its `1e-2`. Transformers has no implementation of the head; the
recipe composes its decoder layer and norms as vLLM does. No pretrained weights
are involved.

The same checkpoint serves the generator checks, which need no reference file:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test qwen3_5 -- --ignored --exact cpu_qwen35_mtp_generation_matches_single_steps --nocapture
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer \
  --features cuda --test qwen3_5 -- --ignored --exact cuda_qwen35_mtp_generation_matches_single_steps --nocapture
CLUMSY_DEVICE='hip(0)' CLUMSY_KERNEL_IMAGES="$PWD/target/kernels/vendor-math/images" \
  cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features ggml,hip --test qwen3_5 -- --ignored --exact hip_qwen35_mtp_generation_matches_single_steps --nocapture
```

Each loads the checkpoint with and without the head and requires the same
greedy tokens and finish reasons from both generators: a first request and a
continuation of its retained context, with and without stop tokens, up to the
output limit and up to the context limit, under BF16 and the default KV format.
The seeded head's proposals are almost never the model's choice, so these rounds
keep one row; the fake drafter in `decoder::generation::tests` covers kept
proposals, and a trained checkpoint shows them:

```sh
CLUMSY_QWEN_MODEL=/path/to/Qwen3.5-2B CLUMSY_QWEN_PROMPTS=/path/to/prompts.json CLUMSY_QWEN_DRAFTS=1,2,3,4 \
  CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer --features cuda --test qwen3_5 -- \
  --ignored --exact external_qwen35_drafted_generation_keeps_the_greedy_tokens --nocapture
```

`CLUMSY_QWEN_PROMPTS` names a JSON object of token ID lists; without it the test
uses one short built-in prompt. It requires fewer rounds than tokens and the
single-step tokens up to a token where the model scores both candidates within
four BF16 steps, and prints the decode rate after each prompt's first token and
the native recordings each run captured and replayed.
`CLUMSY_QWEN_KV` selects a KV format. `CLUMSY_QWEN_MODEL` may be a GGUF file
(build with `ggml`), which has no head: `CLUMSY_QWEN_DRAFT_MODEL` then names the
dense checkpoint whose `mtp.*` tensors it drafts with. A DSpark draft model
directory there drafts for any Qwen3.5 target instead, at up to its block size
in `CLUMSY_QWEN_DRAFTS`; unset, the run uses the drafter's default count.

## Qwen3.5 DSpark drafting

For a DSpark draft model, prepare the seeded one for the tiny checkpoint and run
the generator check on each backend under test:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen3-5-dspark
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test qwen3_5 -- --ignored --exact cpu_qwen35_dspark_generation_matches_single_steps --nocapture
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer \
  --features cuda --test qwen3_5 -- --ignored --exact cuda_qwen35_dspark_generation_matches_single_steps --nocapture
CLUMSY_DEVICE='hip(0)' CLUMSY_KERNEL_IMAGES="$PWD/target/kernels/vendor-math/images" \
  cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features ggml,hip --test qwen3_5 -- --ignored --exact hip_qwen35_dspark_generation_matches_single_steps --nocapture
```

The recipe rebuilds `tests/fixtures/generated/qwen3_5_dspark/` on every run: a
`config.json` and random BF16 weights in the layout the `speculators` library
writes, with an attention window shorter than the long test prompt and a draft
vocabulary half the model's. Each check attaches it to the tiny checkpoint and
requires the greedy tokens of single steps from a short and a long prompt, and
that a load asking for the drafter fails without a draft model. Its random
proposals are rarely kept. On a native device the check also requires every
step after the first to have run from a recording, both the model's and the
draft pass's, and most of them from a recording made earlier; it needs
`CLUMSY_GRAPH_CAPTURE` unset. No reference file and no pretrained weights are
involved.

The same fixtures serve the draft model's training check on CPU:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test qwen3_5 -- --ignored --exact cpu_qwen35_dspark_training_lowers_the_loss --nocapture
```

It fine-tunes the seeded draft model on the tiny model's own choices for a dozen
steps, requires the loss to fall, saves the draft model and attaches the saved
one to the tiny checkpoint. Native training of a draft model is exercised only by
the `dspark_train` example of the [decoding guide](../../../docs/src/models/decoding.md#dspark-draft-scoring).

The recipe also rebuilds `tests/fixtures/generated/qwen3_5_dspark_training/`:
seeded layer outputs, embeddings, tokens and choices in place of a target, and
the loss and the gradient of every draft model weight that PyTorch computes for
five query blocks over them, in F32 on CPU and in BF16 on the device its
`reference.json` names. The reference check needs no target and runs on the
device `CLUMSY_DEVICE` selects:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test dspark -- --ignored --exact training_loss_and_gradients_match_pytorch --nocapture
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer \
  --features cuda --test dspark -- --ignored --exact training_loss_and_gradients_match_pytorch --nocapture
CLUMSY_DEVICE='hip(0)' CLUMSY_KERNEL_IMAGES="$PWD/target/kernels/vendor-math/images" \
  cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features ggml,hip --test dspark -- --ignored --exact training_loss_and_gradients_match_pytorch --nocapture
```

It requires the trainer's loss within 1% of the F32 loss, and every gradient on
the selected device within a cosine of 0.999 and a relative distance of 5% of its
F32 counterpart. It prints each distance beside the one PyTorch's BF16 answers
have from the same reference. The blocks lie inside, across and past the draft
model's attention window, and some rows have a choice outside the draft
vocabulary.
