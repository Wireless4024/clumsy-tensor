# Qwen3-TTS manual tests

Recipes for one architecture. What architectures share, including the numerical policy and the
cross-architecture qualification lists, is in the [crate guide](../../MANUAL_TESTS.md).

## Qwen3-TTS CustomVoice and synthesis

The selected source is the unchanged Qwen3-TTS commit
`022e286b98fbec7e1e916cb940cdf532cd9f488e`; stock qualification uses
`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` revision
`85e237c12c027371202489a0ec509ded67b5e4b5`. Keep the separate Transformers 4.57.3
environment described in the [codec section](#qwen3-tts-codec-f32).
CustomVoice's unchanged import closure also requires TorchAudio, librosa,
soundfile, sox, onnxruntime and einops. The recorded environment uses Torch
2.13.0+cu130, TorchAudio 2.11.0+cu130, librosa 0.11.0, soundfile 0.13.1,
sox 1.5.0, onnxruntime 1.23.2 and einops 0.8.1. Keep audio binary compatibility
with the chosen Torch build; do not replace imported modules with fake stubs.
No SoX executable or Python flash-attn package is used by these selected paths.

The optional dispatcher prepares tiny CustomVoice and synthesis fixtures, first
on CPU and then on CUDA when available. It downloads pinned Python source and
tokenizer metadata, never trained weights. Hold the shared lock once around
the external reference process:

```sh
flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
  clumsy-transformer/tests/fixture.py qwen3-tts-synthesis
```

Use `qwen3-tts-custom-voice` for just the BF16 component. Explicit producer
commands give control over backend and existing donor directories:

```sh
.venv-tts-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_tts_custom_voice.py \
  clumsy-transformer/tests/fixtures/generated/qwen3_tts_custom_voice --device cpu

flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_tts_custom_voice.py \
  clumsy-transformer/tests/fixtures/generated/qwen3_tts_custom_voice --device cuda

flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_tts_synthesis.py \
  clumsy-transformer/tests/fixtures/generated/qwen3_tts_synthesis --device cuda \
  --source clumsy-transformer/tests/fixtures/generated/qwen3_tts_custom_voice/upstream \
  --codec-source clumsy-transformer/tests/fixtures/generated/qwen3_tts_codec/upstream \
  --seeded-generator clumsy-transformer/tests/fixtures/generated/qwen3_tts_custom_voice/model
```

The native CPU and CUDA numerical tests both consume the saved **CUDA** answers.
The BF16 component uses PyTorch Flash SDPA; CPU gates on perplexity within 1%,
while native BF16 intermediate comparisons use the
[shared policy](../../../docs/src/development/testing.md#non-text-bf16-and-f32-references).
The F32 waveform comparison keeps `3e-5 + 3e-5*abs(reference)` on both native
backends. CPU reference generation
alone does not prepare the CUDA reference files those tests require.

CustomVoice, VoiceDesign and Base share capture of the actual parent-owned
`model.talker.code_predictor.small_to_mtp_projection`, including its Identity
case. Pre/post hooks observe `input` and `projected_input` from that call; neither
stage is inferred by copying a neighboring trace. Regenerate references that
omit this stage so their saved tensor and observation inventories match the
native comparison. The capture does not change model parameters or thresholds.

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --test qwen3_tts_custom_voice cpu_ -- --ignored --skip cpu_stock --nocapture
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --test qwen3_tts_synthesis cpu_ -- --ignored --nocapture

source tools/cuda-env.sh --gpu 0
CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer --features cuda,cublaslt \
  --test qwen3_tts_custom_voice cuda_ -- --ignored --skip cuda_stock --nocapture
CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer --features cuda,cublaslt \
  --test qwen3_tts_synthesis cuda_seeded_synthesis -- --ignored --exact --nocapture
```

For fixed-frame backward, the seeded CUDA generator writes a named gradient
archive beside the forward reference. To generate just the gradients for an
existing fixture without modifying it, set `CLUMSY_TTS_TRAINING_FIXTURE` to
that directory and `CLUMSY_TTS_GRADIENT_FIXTURE` to the desired output file:

```sh
flock -x "${CLUMSY_DEVICE_LOCK_PATH:-/tmp/clumsy-cuda-0.lock}" \
  .venv-tts-references/bin/python clumsy-transformer/tests/fixture_generators/qwen3_tts_custom_voice.py \
  "$CLUMSY_TTS_TRAINING_FIXTURE" --device cuda --gradient-output "$CLUMSY_TTS_GRADIENT_FIXTURE"

CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --no-default-features \
  --test qwen3_tts_custom_voice fixed_frame_backward -- --ignored --exact --nocapture
CLUMSY_DEVICE=cuda cargo test --locked -p clumsy-transformer --no-default-features --features cuda \
  --test qwen3_tts_custom_voice fixed_frame_backward -- --ignored --exact --nocapture
```

The test uses one wrapped prompt and a known sixteen-code frame. It checks
the two losses against saved reference logits, and the sixteen output-head
gradients against the cross-entropy derivative computed from the saved logits
and hidden rows. It also compares all 98 participating gradients with the
pinned CUDA donor's backward pass. The donor preserves the graph through prompt
assembly and the talker-to-predictor handoff; it requires exact reproduction of
the saved prompt embeddings, talker hidden rows and both sets of logits before
writing gradients. CUDA gates on each gradient; CPU prints the same comparisons
as diagnostics and gates on loss perplexity and gradient flow. A residual-only
loss must reach the talker through the hidden row; the final residual embedding
is unused because `c15` is a target, not an input. An AdamW step must change
stored weights in the talker query projection and first predictor output head,
while leaving that target-only embedding unchanged. On the seeded RTX 4080
case, 93 of 98 gradients pass the native comparison; the two talker embeddings
and layer 1's query weight, query bias and key weight miss it. All 60 predictor
gradients match exactly. The fixed-frame CUDA backward test is not yet passing.

`fixed_frame_adapters` uses the checkpoint and prompt/frame metadata to qualify
the semantic output head and first residual output head separately: only the
selected factors train and zeroing B restores the corresponding base logits.
With `ggml` enabled, run `fixed_frame_semantic_head_round_trips` on that same
fixture. It takes one first-code cross-entropy step per mode on `talker.codec_head`,
then reopens the saved PEFT factors or the full Q8_0 generator. Both fresh loads
must reproduce the trained logits exactly and retain the original preset prompt
embeddings. The Q8_0 check also compares each frozen generator weight with its
source bytes. `codec_head_qat_checks_aliased_predictor_storage` uses a shared
predictor weight stored outside `talker.*`: dense BF16 sharing must load, but
an alias must not hide a packed predictor from the head-only QAT check.
Neither case samples speech or measures voice quality.

To check learning independently of numerical parity, run the same Cargo command
with `fixed_frame_overfit` instead of `fixed_frame_backward`. This needs only
the seeded checkpoint and prompt/frame metadata, not the gradient archive. It
performs 64 in-memory AdamW updates (learning rate 0.001, no weight decay) and reports separate
semantic and mean residual losses and top-1 counts. The final pass requires
both losses to fall and all 16 teacher-forced predictions to be correct. This
checks memorization of one frame, not waveform quality or generalization.

The component fixture covers three actual wrapped/tokenized prompts, full and
cached talker/predictor execution, changed codebooks, placement, cancellation
and retry. Generation checks all sixteen codes in each of the first two frames.
The synthesis fixture covers one/two-frame caps, suppressed early EOS, EOS stop,
EOS at the cap, waveform length/rate and every output sample. A native sampled
CPU replay also checks that a fixed seed produces identical output.

The same saved fixtures also exercise native streaming synthesis. These tests
compare one-frame and four-frame chunks to independent full-waveform answers,
cover short final chunks and EOS/length, and verify seeded complete-frame order,
exact native F32 transport, sink failure/cancellation, retry and admission before
publication:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --test qwen3_tts_synthesis cpu_ -- --ignored --nocapture

CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer --features cuda,cublaslt \
  --test qwen3_tts_synthesis cuda_ -- --ignored --skip cuda_stock --nocapture
```

`streaming_chunk_bound_is_explicit` is an ordinary test. The library unit
`qwen::qwen3_tts::synthesis::tests::streaming_admission_counts_both_models_and_retained_output`
checks both resident models, retained output and host/pinned admission boundaries
without allocating a native model.

For stock comparisons, use an existing local bundle. First re-enable the selected
manual qualification from the [inventory](../../MANUAL_TESTS.md#manual-only-failing-qualifications).
Environment-variable paths must be absolute because Cargo runs tests from the
package directory:

```sh
export CLUMSY_TTS_CUSTOM_VOICE_CHECKPOINT=/models/Qwen3-TTS-12Hz-0.6B-CustomVoice
export CLUMSY_TTS_CUSTOM_VOICE_REFERENCE="$PWD/target/tts-customvoice-reference"
export CLUMSY_TTS_SYNTHESIS_REFERENCE="$PWD/target/tts-synthesis-reference"

flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_tts_custom_voice.py \
  "$CLUMSY_TTS_CUSTOM_VOICE_REFERENCE" --device cuda \
  --checkpoint "$CLUMSY_TTS_CUSTOM_VOICE_CHECKPOINT"

flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_tts_synthesis.py \
  "$CLUMSY_TTS_SYNTHESIS_REFERENCE" --device cuda \
  --source "$CLUMSY_TTS_CUSTOM_VOICE_REFERENCE/upstream" \
  --codec-source clumsy-transformer/tests/fixtures/generated/qwen3_tts_codec/upstream \
  --checkpoint "$CLUMSY_TTS_CUSTOM_VOICE_CHECKPOINT"

CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --test qwen3_tts_custom_voice cpu_stock_custom_voice_reference_perplexity \
  -- --ignored --exact --nocapture
CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer --features cuda,cublaslt \
  --test qwen3_tts_custom_voice cuda_stock_custom_voice_reference_strict \
  -- --ignored --exact --nocapture
CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer --features cuda,cublaslt \
  --test qwen3_tts_synthesis cuda_stock_synthesis -- --ignored --exact --nocapture
```

Seeded CustomVoice passes both GPU references and the CPU perplexity gate.
Stock CPU perplexity fails. The stock CUDA/HIP predictor trace lacks
`projected_input`; HIP also fails numerical comparisons. Keep the inventory
assertion and the separate exact-code comparison for the full utterance.
See [measurements and trace limits](../../MANUAL_TESTS.md#current-bounded-qualification).

The same-input `cuda_stock_final_norm_same_input_diagnostic` and teacher-forced
`cuda_stock_utterance_first_divergence_diagnostic` use the same variables.
They localize differences without padding production tensors or changing kernels
and do not replace the numerical, perplexity or code-sequence checks. Functional
real speech is separate evidence.

Sampling is checked against actual Transformers 4.57.3 CUDA processors, using
saved stock utterance logits and explicit tied/cumulative-boundary cases. First
re-enable the test from the [inventory](../../MANUAL_TESTS.md#manual-only-failing-qualifications):

```sh
flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_tts_sampling.py \
  clumsy-transformer/tests/fixtures/generated/qwen3_tts_sampling \
  --synthesis-reference "$CLUMSY_TTS_SYNTHESIS_REFERENCE"
cargo test --locked --release -p clumsy-transformer --lib \
  actual_hf_probability_processors -- --ignored --nocapture
```

This strict test also currently **fails** one distinct-score top-p boundary:
native and CUDA F32 softmax/cumulative rounding selects different support. The
exact/above-boundary, default, combined and top-k cases pass. Tied top-p IDs use
the documented native deterministic rule; their count is compared separately.
Native Philox seed replay is not PyTorch multinomial RNG parity. These F32
probability and discrete support checks do not use the BF16 reference allowance.

## Qwen3-TTS VoiceDesign and saved speaker prompts

These references cover native **1.7B VoiceDesign** prompting and the first
**0.6B Base x-vector-only** saved-voice path. The generator fixture uses a
small seeded talker with a different predictor width, so the learned resize
projection executes. The speaker fixture separately checks its 24 kHz
frontend, ECAPA-TDNN encoder and host embedding boundary. Full ICL reference
codes and the speech-tokenizer encoder are outside this workflow.

Use the dedicated Transformers **4.57.3** environment and its real audio
dependencies described in the [CustomVoice section](#qwen3-tts-customvoice-and-synthesis).
Python is used to acquire independent test inputs and produce reference
answers; Clumsy's model, UI and speech API inference remain native Rust.

### Stage the pinned inputs

Run from the workspace root. Paths supplied through environment variables
must be absolute because Cargo runs integration tests from the package
directory. Set `CLUMSY_DEVICE_LOCK_PATH` to the same absolute lock path used
by other numerical workloads.

```sh
export TTS_REFERENCE_ROOT="$PWD/clumsy-transformer/tests/fixtures/generated/qwen3_tts_voice_design"

python3 clumsy-transformer/tests/fixture_generators/qwen3_tts_sources.py \
  --output "$TTS_REFERENCE_ROOT/inputs"

export CLUMSY_TTS_SPEAKER_F32_REFERENCE="$TTS_REFERENCE_ROOT/speaker-f32"
export CLUMSY_TTS_SPEAKER_BF16_REFERENCE="$TTS_REFERENCE_ROOT/speaker-bf16"
export CLUMSY_TTS_VOICES_REFERENCE="$TTS_REFERENCE_ROOT/voices"
```

The standard-library stager downloads source, its license and four bounded
config/tokenizer files for each model. It does not download trained weights.
The destination must be new; reuse an existing staged directory directly for
later fixture runs. Its complete output is published after acquisition succeeds.

| Input directory | Pinned provenance |
| --- | --- |
| `inputs/talker-source` | Complete Qwen import tree at `022e286b98fbec7e1e916cb940cdf532cd9f488e`; includes LICENSE and the `revision` source record |
| `inputs/reference-source` | Flat configuration, model and inference-wrapper files from the same commit; includes LICENSE and the `github_commit` record |
| `inputs/voice-design-assets` | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` at `5ecdb67327fd37bb2e042aab12ff7391903235d3` |
| `inputs/base-assets` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` at `5d83992436eae1d760afd27aff78a71d676296fc` |

The two producers consume these explicit local paths and their acquisition
records. No task-specific scratch directory or manually invented source record
is required.

### Speaker frontend and encoder

Generate separate F32 and BF16 seeded fixtures. Each backend's numerical
answers identify both the speaker and frontend backend:

```sh
for speaker_dtype in f32 bf16; do
  flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
    clumsy-transformer/tests/fixture_generators/qwen3_tts_speaker.py \
    --source "$TTS_REFERENCE_ROOT/inputs/reference-source" \
    --output "$TTS_REFERENCE_ROOT/speaker-$speaker_dtype" \
    --dtype "$speaker_dtype" --device cpu --frontend-device cpu
done

source tools/cuda-env.sh --gpu 0
for speaker_dtype in f32 bf16; do
  flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
    clumsy-transformer/tests/fixture_generators/qwen3_tts_speaker.py \
    --source "$TTS_REFERENCE_ROOT/inputs/reference-source" \
    --output "$TTS_REFERENCE_ROOT/speaker-$speaker_dtype" \
    --dtype "$speaker_dtype" --device cuda --frontend-device cuda
done
```

The producer saves and reloads seeded parameters before executing unchanged
donor definitions. The default speaker width is 32; `--embedding-dim 1024`
keeps the small internal graph while exercising the Base0.6 output width.
Keep that width identical across captures sharing an output directory; use a
new fixture root when changing it because each run replaces `model/`.
The native CUDA consumer requires `--frontend-device cuda`. The producer's
default CPU frontend reproduces the donor wrapper's preprocessing boundary,
but a mixed CUDA-speaker/CPU-frontend file is not selected by these tests.

Ordinary contract tests require no generated fixtures or numerical model:

```sh
cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features built-in --test qwen3_tts_speaker
```

The four explicit seeded numerical checks are:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features built-in --test qwen3_tts_speaker \
  cpu_speaker_f32_reference_strict -- --ignored --exact --nocapture --test-threads=1

CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features built-in --test qwen3_tts_speaker \
  cpu_speaker_bf16_reference_strict -- --ignored --exact --nocapture --test-threads=1

CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features cuda,built-in,cublaslt --test qwen3_tts_speaker \
  cuda_speaker_f32_reference_strict -- --ignored --exact --nocapture --test-threads=1

CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features cuda,built-in,cublaslt --test qwen3_tts_speaker \
  cuda_speaker_bf16_reference_strict -- --ignored --exact --nocapture --test-threads=1
```

Every captured frontend stage and encoder callback uses the
[shared dtype-specific policy](../../../docs/src/development/testing.md#non-text-bf16-and-f32-references),
with exact shape/dtype and finite-value checks. F32 frontend and speaker tensors
retain the original F32 element gate; BF16 speaker tensors use the BF16 element
and relative-L2 budgets. CPU adds convolution bias before BF16 narrowing;
CUDA and HIP materialize the BF16 convolution output before adding bias.
The exact boundary controls remain independent of the model budget.

Cases include reflection/hop boundaries, silence, five-frame minimums, constant
input and a 257-frame BF16 pooling case. Contract checks cover the 24-second cap,
physical speaker-only loading, transient convolution workspace, portable prompt
binding, weight lease release and request isolation.

`TTS_SPEAKER_FIRST_MISMATCH` reports the earliest observed numerical failure
immediately. Output embeddings additionally report cosine, relative L2 and
both vector norms. `cpu_speaker_bf16_embedding_diagnostic` prints those same
comparisons without qualifying elementwise parity; its summary is explicitly
`diagnostic_not_qualification`. Speaker embeddings have no perplexity gate.

To check **speaker weight gradients** rather than inference stages, run the
following from the workspace root after the CUDA setup above. Set
`CLUMSY_KERNEL_IMAGES` to the absolute path of the matching CUDA kernel bundle.
Use separate output directories so the producer does not replace the inference
fixtures.

```sh
(
  export CLUMSY_TTS_SPEAKER_F32_REFERENCE="$TTS_REFERENCE_ROOT/speaker-backward-f32"
  export CLUMSY_TTS_SPEAKER_BF16_REFERENCE="$TTS_REFERENCE_ROOT/speaker-backward-bf16"
  for dtype in f32 bf16; do
    flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
      clumsy-transformer/tests/fixture_generators/qwen3_tts_speaker.py \
      --source "$TTS_REFERENCE_ROOT/inputs/reference-source" \
      --output "$TTS_REFERENCE_ROOT/speaker-backward-$dtype" \
      --backward --dtype "$dtype" --device cuda --frontend-device cuda || exit 1
  done
  for dev in cpu cuda; do
    CLUMSY_DEVICE="$dev" CLUMSY_DEVICE_LOCK=wait \
      cargo test --locked -p clumsy-transformer --no-default-features \
        --features cuda,clumsy-tensor/vendor-math,ggml,image-io --test qwen3_tts_speaker \
        fixed_clip_backward -- --ignored --nocapture --test-threads=1 || exit 1
  done
)
```

The donor computes F32 MSE from the embedding of one fixed 2,304-sample clip.
The Rust checks compare the embedding and every named gradient, then require
an AdamW step to change the output projection. F32 is strict on both devices;
BF16 CPU differences are diagnostic, and a CUDA BF16 gradient miss fails the
test even if the forward embedding matches and the update succeeds.

With the same BF16 fixture, `fixed_clip_output_q8_0_reload` exercises the
standalone speaker encoder's output projection. Replace `fixed_clip_backward`
in the command above with `fixed_clip_output_q8_0_reload`. It checks one
optimizer update, the exported Q8_0 bytes and the reloaded fixed-clip embedding.

With the same fixtures, replace `fixed_clip_backward` in the Cargo command
with `fixed_clip_pointwise_adapters`. On each dtype this single test trains,
one scope per load, a residual block's `tdnn1`, `tdnn2` and both
squeeze-excitation projections, `mfa`, both attentive-pooling projections and
`fc`. For each it checks that the embedding changes and requires zeroing B to
restore the independently loaded frozen output exactly. It then requires a
load that targets the five-frame `blocks.0.conv` to fail. It does not compare
full-weight gradients.

Use `fixed_clip_output_adapter_reload` with the same fixtures and devices to
train just `speaker_encoder.fc` against the reference embedding target. It saves
the factors, verifies that zeroing B restores the base output, and checks that
a fresh, frozen encoder on the original checkpoint reproduces the trained
embedding byte-for-byte at each dtype.

For stock speaker capture, supply an existing local Base bundle and omit
`--dtype` so its original speaker storage is retained:

```sh
export CLUMSY_TTS_SPEAKER_REFERENCE="$TTS_REFERENCE_ROOT/speaker-stock"

flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_tts_speaker.py \
  --source "$TTS_REFERENCE_ROOT/inputs/reference-source" \
  --checkpoint /absolute/path/to/Qwen3-TTS-12Hz-0.6B-Base \
  --checkpoint-revision 5d83992436eae1d760afd27aff78a71d676296fc \
  --output "$CLUMSY_TTS_SPEAKER_REFERENCE" \
  --device cpu --frontend-device cpu
```

Repeat that capture with `--device cuda --frontend-device cuda` for CUDA.
Use `cpu_stock_speaker_bf16_reference_strict` or
`cuda_stock_speaker_bf16_reference_strict` with the matching native command
above; the CUDA/HIP stock checks require the
[manual re-enable step](../../MANUAL_TESTS.md#manual-only-failing-qualifications).
`cpu_stock_speaker_bf16_embedding_diagnostic` remains a separate
diagnostic. The consumer defaults to the captured `model/` subdirectory;
`CLUMSY_TTS_SPEAKER_CHECKPOINT` optionally selects an absolute path to the same
stock model generation. Only `speaker_encoder.*` weights are captured.

### VoiceDesign and Base conditioning

The shared input staging above also prepares the generator's real tokenizer
assets and import closure. Generate CUDA answers even when the next native
check will run on CPU: both native tests consume the saved CUDA BF16 Flash
reference.

```sh
flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_tts_voices.py \
  --source "$TTS_REFERENCE_ROOT/inputs/talker-source" \
  --inference-source "$TTS_REFERENCE_ROOT/inputs/reference-source" \
  --design-assets "$TTS_REFERENCE_ROOT/inputs/voice-design-assets" \
  --base-assets "$TTS_REFERENCE_ROOT/inputs/base-assets" \
  --helpers clumsy-transformer/tests/fixture_generators \
  --output "$CLUMSY_TTS_VOICES_REFERENCE" --device cuda

CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features built-in --test qwen3_tts_voices \
  cpu_voice_design_base_reference_perplexity \
  -- --ignored --exact --nocapture --test-threads=1

CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features cuda,built-in,cublaslt --test qwen3_tts_voices \
  cuda_voice_design_base_reference_strict \
  -- --ignored --exact --nocapture --test-threads=1
```

The driver observes the actual upstream `generate` conditioning path and
original prompt wrappers. Fixtures exercise changed descriptions, changed
speaker vectors, tokenizer roundtrips, the learned 64-to-32 predictor
projection, full/cached talker execution and all fifteen predictor heads.
Native tests deserialize the saved F32 host speaker prompt before conditioning.
Changed-voice and codebook-causality controls require observable output signal.

Native BF16 intermediate/logit boundaries use the
[shared reference policy](../../../docs/src/development/testing.md#non-text-bf16-and-f32-references).
CPU reports intermediate differences and retains the existing one-percent
perplexity gate against those independent CUDA logits. These generator gates
do not replace the separate speaker or F32 codec checks.

### Qualification status

Seeded BF16/F32 speaker checks pass on CPU, CUDA and HIP. Seeded VoiceDesign
and Base reference checks pass on CUDA/HIP, and CPU passes its retained
perplexity gate. The corrected GPU convolution boundary is in use.

Trained speaker checks fail the nominal-tail limit on both GPUs; see the
[first failing layer and counts](../../MANUAL_TESTS.md#current-bounded-qualification).
Tiny fixtures do not establish trained voice similarity or broad saved-voice
quality. Functional
design/save/read-aloud, CustomVoice perplexity/discrete-code and F32 codec checks
remain separate evidence.

## Qwen3-TTS codec F32

The seeded CPU and CUDA suites pass every captured intermediate and waveform
sample. For the two stock cases on those backends, final PCM passes but
intermediates fail the [strict F32 check](../../MANUAL_TESTS.md#current-bounded-qualification).
The same-input Snake and selected convolution diagnostics separate local
operation differences from accumulated graph error. The shared convolution's
documented serial product/add order is retained. No F32 tolerance or whole-graph
gate is relaxed; the stock tests collect all comparisons and return failure if
any intermediate or waveform element misses the gate. Neither these short code
sequences nor the small seeded model qualifies long speech or text-to-speech.

The codec recipe calls the unchanged Qwen3-TTS decoder at commit
`022e286b98fbec7e1e916cb940cdf532cd9f488e`. Use a separate reference environment
with **Transformers 4.57.3**, tokenizers 0.22.2, huggingface-hub 0.36.0, requests,
PyTorch, NumPy and safetensors. The recorded producer is PyTorch 2.13.0+cu130.
Do not replace the shared Whisper reference environment, which needs 5.20.1.
The driver downloads only the pinned configuration/model source and license;
it does not download trained weights or import the application's audio/UI stack.

```sh
.venv-tts-references/bin/python clumsy-transformer/tests/fixture_generators/qwen3_tts_codec.py \
  --device cpu --output clumsy-transformer/tests/fixtures/generated/qwen3_tts_codec

CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --test qwen3_tts_codec cpu_codec_reference_strict -- --ignored --exact --nocapture
```

The seeded fixture preserves sixteen books, all upsampling ratios, explicit
head width different from hidden width, and grouped KV heads. Seven cases cover
one/three/nine frames, batch two, the sliding-window boundary, both codebook
branches, suffix causality and clipping. Nonzero codebook sums and varied usage
exercise normalization and the minimum-usage clamp. Actual donor hooks capture
130 intermediate/output tensors per case. Native tests also check request
isolation, invalid shape/range/position admission, physical dtype rejection,
lease release and packed versus unpacked loading.

Use the same saved weights for the offline decoder backward check. It uses
three fixed frames, requires finite nonzero gradients on all 211 executed
decoder parameters, and checks that AdamW changes the final waveform convolution.
It exercises weight training, not gradient agreement with PyTorch or speech quality.
Use `fixed_codes_waveform_adapters` with the same fixture to train, one scope
per load, the decoder's input projection, both codebook output projections and
a vocoder residual's 1×1 convolution, checking each update and reset on the
returned waveform. It then requires a load that targets a depthwise
convolution to fail. `fixed_codes_projection_adapter_reload` saves the input
projection's trained PEFT factors and checks that a fresh, frozen decoder
reproduces the updated waveform byte-for-byte for the same three frames.

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --test qwen3_tts_codec fixed_codes_waveform_backward -- --ignored --exact --nocapture
CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait cargo test --locked --release \
  -p clumsy-transformer --features cuda,cublaslt --test qwen3_tts_codec \
  fixed_codes_waveform_backward -- --ignored --exact --nocapture
```

Streaming uses these same independent full-sequence references. The
`cpu_codec_streaming_reference_strict` and `cuda_codec_streaming_reference_strict`
tests compare one-frame, uneven and full chunks, including GQA, batch two and
sliding-window eviction. They retain the F32 gate above and check input/cumulative
bounds, reset, cancellation after state mutation and poisoned-stream recovery.
Select the backend test explicitly with `--ignored --exact --nocapture` and the
same features/environment as the corresponding offline test.

The private-state test checks compact allocation ownership and the bounded-state
plateau directly:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --lib \
  qwen::qwen3_tts::codec::stream::tests::stream_state_is_compact_and_bounded \
  -- --ignored --exact --nocapture
```

Use `CLUMSY_DEVICE=cuda`, `CLUMSY_DEVICE_LOCK=wait` and `--features cuda,cublaslt`
for that same shared path on CUDA. A native full/stream comparison is additional
evidence; it does not replace the independent donor comparison or waive the
retained stock intermediate failures.

Generate CUDA answers from the **same saved seeded weights** after CPU setup.
Hold the workload's shared GPU lock once around the external Python process:

```sh
flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_tts_codec.py \
  --device cuda --output clumsy-transformer/tests/fixtures/generated/qwen3_tts_codec

source tools/cuda-env.sh --gpu 0
CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer --features cuda,cublaslt \
  --test qwen3_tts_codec cuda_codec_reference_strict -- --ignored --exact --nocapture
```

Set `CLUMSY_DEVICE_LOCK_PATH` to the same absolute path used by other workloads
before those commands. Submit queued jobs immediately; do not poll for idle
hardware. Use the configured cuBLASLt library path where required by the
[CUDA setup](../../../docs/src/backends/cuda.md).

For the selected stock bundle, point `--checkpoint` at its existing
`speech_tokenizer` directory. The driver loads only `decoder.*` into the actual
donor decoder; it never copies the large checkpoint into the fixture directory.
Stock codec qualifications are manual-only; restore the selected registration
and ignore attributes before running the stock commands below. Run from the
repository root so the generator and the Cargo test share an absolute fixture path.

```sh
export CLUMSY_TTS_CODEC_CHECKPOINT=/models/qwen3-tts/speech_tokenizer
export CLUMSY_TTS_CODEC_REFERENCE="$PWD/target/tts-codec-reference"
.venv-tts-references/bin/python clumsy-transformer/tests/fixture_generators/qwen3_tts_codec.py \
  --device cpu --checkpoint "$CLUMSY_TTS_CODEC_CHECKPOINT" \
  --output "$CLUMSY_TTS_CODEC_REFERENCE"
flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-tts-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_tts_codec.py \
  --device cuda --checkpoint "$CLUMSY_TTS_CODEC_CHECKPOINT" \
  --output "$CLUMSY_TTS_CODEC_REFERENCE"

CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --test qwen3_tts_codec cpu_stock_codec_reference_strict -- --ignored --exact --nocapture
CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer --features cuda,cublaslt \
  --test qwen3_tts_codec cuda_stock_codec_reference_strict -- --ignored --exact --nocapture
```

The stock cases use one and three arbitrary code frames, with 172 observed
tensors per case. They are numerical decoder checks, not intelligible speech or
TTS completion. Every finite F32 element must satisfy
`abs(actual-reference) <= 3e-5 + 3e-5*abs(reference)` on each backend. TF32 is
disabled in the donor. BF16 codec execution, waveform encoding and longer
trained waveforms require separate qualification. Native HIP and bounded
offline/streaming results are scoped in the [HIP checks](../../MANUAL_TESTS.md#native-hip-non-text-checks).

For same-input diagnosis, the ignored library test
`qwen::qwen3_tts::codec::layers::tests::stock_operations_from_reference_inputs`
uses the same stock environment variables and the selected `CLUMSY_DEVICE`.
It evaluates actual native layers on saved donor inputs and decomposes the first
one-frame Snake mismatch into inherited input error and local operation error.
This diagnostic does not replace either strict end-to-end test.

The [codec guide](../../../docs/src/models/qwen3-tts.md) describes the public boundary;
the [notices](../../THIRD_PARTY_NOTICES.md#qwen3-tts-speech-synthesis-and-codec) identify source and
checkpoint provenance. Generated binaries and downloaded donor files remain
under ignored fixture/scratch paths.
