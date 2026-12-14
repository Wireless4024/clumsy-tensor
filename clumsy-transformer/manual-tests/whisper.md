# Whisper manual tests

Recipes for one architecture. What architectures share, including the numerical policy and the
cross-architecture qualification lists, is in the [crate guide](../MANUAL_TESTS.md).

## Whisper F32

Whisper has separate model, frontend, serving and trained-speech checks. The
seeded encoder/teacher-forced decoder has strict CPU and CUDA reference evidence.
Both synthetic frontend suites still fail strict comparisons in low-energy tone
bins, with the diagnostic evidence identifying FFT rounding compatibility.
Those diagnostics do not qualify the complete frontend or the A1 integration.
Keep the F32 gate on both CPU and CUDA:
`abs(actual - expected) <= 3e-5 + 3e-5 * abs(expected)` for every finite element.
The CPU BF16 perplexity allowance does not apply to these F32 checks. See the
[HIP checks](../MANUAL_TESTS.md#native-hip-non-text-checks) for its separate execution and limits.

The selected real CUDA utterance passes strict features, encoder states and all
1,711,512 teacher-forced logits, followed by exact greedy transcript agreement:
23 generated IDs including EOS. On CPU, features and encoder states pass, but
997 teacher-forced logits fail (maximum absolute difference `5.722e-5`). That
strict CPU test stops before greedy generation. The separate
`trained_cpu_decoder_with_reference_encoder` diagnostic feeds the exact saved
HF encoder states into the native CPU decoder and still fails 2,927 of 1,711,512
teacher-forced logits (maximum absolute difference `6.0558e-5`). The disagreement
therefore remains with reference encoder inputs; the original frontend/encoder
differences do not fully explain the CPU teacher-logit failure.

Separate public CLI runs on CPU and CUDA both return the exact saved HF text and
all 23 generated IDs, including terminal EOS `50256`, with
`finish_reason="stop"`. This establishes bounded transcript agreement for the
selected utterance. The strict CPU teacher-logit and synthetic frontend failures
remain unresolved.

The recorded CLI measurements for that 5.855-second clip are:

| Backend and source | Fresh-process wall time | Peak host RSS |
| --- | --- | --- |
| CPU, local pinned snapshot | 42.279 s | 501,624 KiB |
| CUDA, pinned Hub snapshot already cached, offline | 21.341 s | 3,404,188 KiB |

These measurements cover a fresh CLI process: asset resolution, device setup,
weight loading, inference and drain, with possible CUDA queue wait. They are
not steady-state inference or kernel timings. GPU memory was not measured;
the RSS column measures host process memory only.

Use the [reference Python environment](../../docs/src/development/testing.md#generated-binary-fixtures)
with Transformers **5.20.1**, PyTorch **2.13.0**, NumPy and safetensors. The saved
donor build is `2.13.0+cu130`, PyTorch revision
`cf30153c4c131c8164ee7798e5022d810682e2cb`; metadata records the actual version,
device and backend. Install prerequisites explicitly; fixture setup does not
install packages. On shared CUDA hardware, hold the workload's existing
`CLUMSY_DEVICE_LOCK_PATH` once around each Python reference command with `flock`.
Use `CLUMSY_DEVICE_LOCK=wait` for native jobs; see the
[shared-device rule](../../AGENTS.md#numerical-parity-and-available-hardware).

### Seeded model and synthetic frontend

For the F32 teacher-forced backward check, generate the named gradient
reference from the seeded checkpoint (add `--create` if it does not yet exist):

```sh
"$CLUMSY_TEST_PYTHON" clumsy-transformer/tests/fixture_generators/whisper_model.py \
  clumsy-transformer/tests/fixtures/generated/whisper --device cuda --training
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --no-default-features \
  --test whisper_model whisper_teacher_forced_backward -- --ignored --nocapture
```

Use `CLUMSY_DEVICE=cuda`, `--features cuda`, and matching kernel images
(including `conv`) for the native check. The test compares logits, shifted transcript loss and every named
gradient against the same HF CUDA run, then checks an AdamW update on the tied weight.
On the same fixture, `whisper_teacher_forced_adapters` trains one encoder attention
adapter and one decoder cross-attention adapter separately, checking each adapter's
effect on the logits and exact restoration after zeroing its B factor.
`whisper_frozen_peft_cross_attention_values` saves an AdamW-updated decoder
value projection as local PEFT factors, checks frozen inference against the
training model and the bare base, and compares prepared versus uncached logits
byte-for-byte. With `ggml`, `whisper_q8_0_cross_attention_value` uses the same
transcript to update a single F32 master, checks the other weights' bytes, and
compares a fresh Q8_0 deployment load against the trained logits exactly. Run
both with `--test whisper_model cross_attention_value -- --ignored --test-threads=1`.

These two recipes download no checkpoints or processor assets. They create CPU
answers and add CUDA answers when CUDA PyTorch and a GPU are available. Complete
metadata and files are reused, including an existing frontend reference created
with explicit checkpoint metadata. The default text-fixture recipe is unchanged.
The seeded model checks stay registered. The failing `hf_frontend_cpu/cuda/hip`
and enforcing frontend diagnostics require the
[manual re-enable step](../MANUAL_TESTS.md#manual-only-failing-qualifications) before an exact invocation.

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py whisper
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py whisper-frontend

CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test whisper_model -- \
  --ignored --skip cuda_ --skip whisper_teacher_forced_backward --nocapture --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --lib whisper::frontend::tests::hf_frontend_cpu -- \
  --ignored --exact --nocapture --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test whisper_transcription canonical_coefficients_match_hf -- \
  --ignored --exact --nocapture --test-threads=1
```

For CUDA, build the current native spectral/unary images and select the matching
backend setup. The library tests open CUDA device 0 explicitly:

```sh
source tools/cuda-env.sh --gpu 0
export CLUMSY_CUBLASLT_LIBRARY=/path/to/reference/libcublasLt.so
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' \
cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features cuda,built-in,cublaslt --test whisper_model cuda_whisper_reference_strict -- \
  --ignored --exact --nocapture --test-threads=1
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' \
cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features cuda,built-in,cublaslt --lib whisper::frontend::tests::hf_frontend_cuda -- \
  --ignored --exact --nocapture --test-threads=1
```

`whisper` saves a genuine locally initialized HF checkpoint under
`tests/fixtures/generated/whisper/`: two encoder and decoder layers, width 32,
four heads, 17 encoder positions, 16 decoder positions and a 32-token vocabulary.
Nontrivial biases and LayerNorm scales expose missing affine terms. The actual
HF modules supply convolution, normalization, attention, feed-forward, position,
encoder and logit observations for one-, three- and seven-token prefixes.
Different audio must change the logits; changed future tokens must leave the
shared causal prefix unchanged. Decoder output weights remain tied. The native
tests also check invalid inputs, physical dtype rejection, tied declarations and
retry after archive failures. These are model-composition checks with saved mel
inputs, independent of speech quality and of native frontend correctness.

`whisper-frontend` invokes the unchanged HF `WhisperFeatureExtractor` with
explicit standard defaults: 80 bins, 16 kHz, FFT 400, hop 160 and a 30-second
window. It records each backend's actual Hann window, full complex STFT,
magnitude, power, mel bank, raw mel, log10, dynamic floor and normalized features
under `tests/fixtures/generated/whisper_frontend/`. Cases cover silence, boundary
impulses, centered/off-bin tones, noise, strided rank-one/rank-two inputs, short
right-padded audio and the exact 480,000-sample limit. Each recording has its own
dynamic floor. The final STFT frame is removed after the transform.

The frontend oracle regenerates its Slaney bank in F64 and then casts to F32.
For an explicit comparison with an already acquired checkpoint, the generator
also supports the following local-only inspection; it does not replace existing
frontend reference answers:

```sh
.venv-test-references/bin/python \
  clumsy-transformer/tests/fixture_generators/whisper_frontend.py \
  clumsy-transformer/tests/fixtures/generated/whisper_frontend \
  --preprocessor-config "$CLUMSY_WHISPER_CHECKPOINT/preprocessor_config.json" \
  --coefficients-only --device cpu
```

The selected tiny.en serialized table differs from the unmodified HF-generated
bank at 118 coefficients, each by at most one F32 ULP (maximum absolute difference
`1.862645149230957e-9`). The native constructor follows the generated bank.
`--defaults` writes `coefficients-defaults.*` without a checkpoint comparison;
`--preprocessor-config` writes `coefficients.*`. An optional OpenAI NPZ comparison
is provenance evidence only and never replaces the selected HF coefficients.
Use the individual `whisper_model.py` or `whisper_frontend.py` generator's
`--device cpu|cuda:0` when preparing only one backend; `whisper_model.py --create`
deliberately recreates its shared synthetic checkpoint.

### Synthetic CLI and HTTP ownership

Supply an existing local snapshot's configuration and tokenizer assets from
`openai/whisper-tiny.en` revision
`87c7102498dcde7456f24cfd30239ca606ed9063`. No real weight payload is read or
downloaded by this recipe. The required local files are `config.json`,
`generation_config.json`, `preprocessor_config.json`, `tokenizer.json`,
`tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json`,
`normalizer.json`, `vocab.json`, `merges.txt` and `README.md`.

```sh
export CLUMSY_WHISPER_CHECKPOINT=/absolute/path/to/local/whisper-tiny.en/snapshot
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py whisper-serving \
  --whisper-checkpoint "$CLUMSY_WHISPER_CHECKPOINT"

CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test whisper_transcription bounded_transcription_admission_and_retry -- \
  --ignored --exact --nocapture --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --test transcribe transcribe_cli_json_and_text_report_length_stop -- \
  --ignored --exact --nocapture --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --test server audio_http_formats_prefixes_validation_and_admission_retry -- \
  --ignored --nocapture --test-threads=1
```

The genuine HF model under `generated/whisper-serving/` has width 16, one layer
and one head, with standard 1,500 audio positions, 448 text positions and the
51,864-token English vocabulary. Its parameters are zero except for canonical
sinusoidal audio positions. Two-token requests produce IDs `[0,0]`, text `!!`
and `finish_reason="length"`. This deliberate partial result checks loading,
WAV/HTTP transport, suppression, admission and cleanup; it has no speech-accuracy
claim. The separate `audio_fifo_cancellation_disconnect_and_text_restore` server
test also needs the established generated Qwen fixture; prepare it using the
[inference test instructions](../../clumsy-inference/MANUAL_TESTS.md).

### Optional trained speech qualification

Acquire the selected checkpoint separately and explicitly. Its F32
`model.safetensors` is 151,060,136 bytes; the twelve-file reference bundle,
including the above metadata/tokenizer files, is 155,013,603 bytes. The fixture
dispatcher does not acquire it. Use one bounded mono 16 kHz PCM16 WAV with saved
source provenance, permission and a human transcript. The selected sample is
LibriSpeech dev-clean `1272-128104-0000`: 93,680 samples, 5.855 seconds,
CC-BY-4.0. Preserve the source attribution and license with the sample. See
[the donor and data inventory](../THIRD_PARTY_NOTICES.md#whisper-speech-transcription).

`whisper_pretrained.py` reads an existing local checkpoint, WAV and provenance
JSON. The JSON includes `samples`, `sample_rate` and `reference_transcript`, plus
the recording's source, revision, attribution and license record. It uses actual
HF preprocessing, encoder, teacher-forced decoder and greedy generation; it
preserves normal English controls, permanent/beginning suppression and the raw
output sequence including EOS. It saves evidence and fails if generation reaches
the token bound without EOS. No fixture code inserts a synthetic EOS.
The trained CPU and HIP numerical checks are manual-only; restore their test and
ignore attributes before an exact invocation. The passing CUDA check stays registered.

```sh
export CLUMSY_WHISPER_REFERENCE=/absolute/path/to/whisper-speech-reference
.venv-test-references/bin/python \
  clumsy-transformer/tests/fixture_generators/whisper_pretrained.py \
  --model "$CLUMSY_WHISPER_CHECKPOINT" --audio /absolute/path/to/speech.wav \
  --provenance /absolute/path/to/provenance.json \
  --output "$CLUMSY_WHISPER_REFERENCE" --device cpu --max-new-tokens 64
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test whisper_transcription trained_cpu_reference -- \
  --ignored --exact --nocapture --test-threads=1
```

For CUDA, generate the same reference with `--device cuda:0` under the shared
external-tool lock, then run `trained_cuda_reference` with
`--features cuda,built-in,cublaslt` and `CLUMSY_DEVICE_LOCK=wait`. The trained test
checks frontend features, encoder states and teacher-forced logits before exact
generated-token/text/EOS agreement. Report human-transcript agreement separately.
Record synchronized native timings and peak host/device memory with their
measurement boundaries; the reference generator's instrumented stage timings
are not a clean throughput benchmark. Keep trained transcription unqualified
until its own checks pass, even when the seeded model and transport checks pass.
