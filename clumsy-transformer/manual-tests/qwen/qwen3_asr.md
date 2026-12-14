# Qwen3-ASR manual tests

Recipes for one architecture. What architectures share, including the numerical policy and the
cross-architecture qualification lists, is in the [crate guide](../../MANUAL_TESTS.md).

## Qwen3-ASR

Use unmodified Transformers 5.20.1 and PyTorch 2.13.0+cu130, with NumPy,
Tokenizers, huggingface_hub and safetensors in the reference environment.
The selected native HF artifact is `Qwen/Qwen3-ASR-0.6B-hf` at revision
`7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c`. Original `thinker.*` exports are
not interchangeable. Keep the TTS donor's Transformers 4.57.3 environment
separate.

For one clip and known transcript-token targets, generate a standalone seeded
gradient fixture (no downloaded assets or pretrained weights):

```sh
export CLUMSY_ASR_TRAINING_FIXTURE="$PWD/.agents/scratchpad/qwen3-asr-training-fixture"
flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-test-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_asr_training.py "$CLUMSY_ASR_TRAINING_FIXTURE"
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --no-default-features \
  --test qwen3_asr_training -- --ignored --nocapture --test-threads=1
```

For native comparison, use `CLUMSY_DEVICE=cuda`, matching kernel images and
`--features cuda`. Both implementations consume the same saved BF16 mel frames;
the full-training check compares model backward with the saved reference. The
adapter check uses the same clip and transcript rows to verify the projector
update, exact frozen PEFT reload, and restoration of base logits after
zeroing the trained residual. Add `--features ggml` (or `--features cuda,ggml`)
and select `one_clip_projector_qat` to check the Q8_0 projector update, frozen
weights and exact teacher-forced logits after inference reload. These checks
do not measure recognition quality.

Choose an ignored absolute root and place the selected `config.json`,
`processor_config.json`, `generation_config.json`, `tokenizer.json`,
`tokenizer_config.json` and `chat_template.jinja` under its `stock-metadata/`.
Alongside them, retain `reference.json` with `repo` and `revision` set to the
identities above. Numerical and serving fixture production does not need
trained weights. Capture references under the normal cooperative CUDA lock:

```sh
export CLUMSY_QWEN3_ASR_FRONTEND=/absolute/path/to/qwen3-asr
export CLUMSY_QWEN3_ASR_FIXTURE="$CLUMSY_QWEN3_ASR_FRONTEND/synthetic"
flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-test-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_asr_frontend.py \
  --assets "$CLUMSY_QWEN3_ASR_FRONTEND/stock-metadata" \
  --output "$CLUMSY_QWEN3_ASR_FRONTEND"
flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-test-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_asr.py \
  --assets "$CLUMSY_QWEN3_ASR_FRONTEND/stock-metadata" \
  --output "$CLUMSY_QWEN3_ASR_FIXTURE" --device cuda
```

The frontend recipe covers 1, 7,999, 8,000, 8,001, 15,999, 16,000, 16,001,
127,999, 128,000, 128,001 and 480,000 samples, valid masks, exact prompt IDs,
and forced English/Thai with context. The seeded model covers valid frames
7/8/9, 99/100/101 and 799/800/801, each convolution/chunk projection, packed
states, every encoder layer, the projector, embeddings, full teacher logits
and two single-token cached appends. A separate two-window probe changes only
the second window and checks an unwindowed negative control. The perturbation
must be observable after BF16 rounding before unchanged output can prove
isolation. These structural probe amplitudes do not represent normal log-mel
features or recognition quality.

The zero-weight `serving/` fixture retains the real tokenizer, template and
vocabulary, but intentionally emits `!!` and reaches a two-token cap. It
qualifies the transport/ownership contract only. The generated metadata records
processor revision, seed and reference versions.

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test qwen3_asr -- --ignored \
  --skip native_model_reference_strict --skip pretrained_ --nocapture --test-threads=1
CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features cuda,built-in,cublaslt --test qwen3_asr \
  -- --ignored --skip cpu_model_reference --skip pretrained_ --nocapture --test-threads=1
```

CPU BF16 logits gate on perplexity within 1% of saved HF CUDA answers, with
element differences diagnostic. Native BF16 references use the
[shared policy](../../../docs/src/development/testing.md#non-text-bf16-and-f32-references);
F32 frontend comparisons retain their original element gate. Shape, physical
dtype and finite values remain mandatory. Cache tests cover physical tied-weight
counts, capacity refusal without position publication, reset/retry and window
isolation.

### Trained speech and numerical checks

Add the pinned native `model.safetensors` to `stock-metadata/` for trained
checks. Supply provenance-recorded mono16k PCM16 English and Mandarin clips.
The selected English recording is LibriSpeech `1272-128104-0000` (5.855 seconds);
the Mandarin input is a four-second VoxCPM2-generated sample, converted from
48 kHz with the separately recorded SciPy recipe. See
[speech attribution](../../THIRD_PARTY_NOTICES.md#optional-speech-recording).

```sh
flock -x "$CLUMSY_DEVICE_LOCK_PATH" .venv-test-references/bin/python \
  clumsy-transformer/tests/fixture_generators/qwen3_asr_pretrained.py \
  --assets "$CLUMSY_QWEN3_ASR_FRONTEND/stock-metadata" \
  --english /path/to/1272-128104-0000.wav \
  --chinese /path/to/mandarin_voxcpm_zh_16k.wav \
  --output "$CLUMSY_QWEN3_ASR_FRONTEND/pretrained"
CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features cuda,built-in,cublaslt --test qwen3_asr \
  pretrained_speech_tokens_text_language_and_eos -- --ignored --exact --nocapture
```

The three selected CUDA cases match every generated ID, transcript, canonical
language and EOS: English auto, Chinese auto, and forced Chinese with context.
Observed native per-call times, including resident model materialization, were
0.515, 0.307 and 0.284 seconds respectively on one RTX 4080. These are bounded
smoke observations, not a benchmark or broad accuracy estimate.

For manual trained numerical qualification, first restore the registration and
ignore attributes, then use the same native command and filter
`pretrained_native_boundaries_strict`. It uses the current shared policy. The
decoder comparison supplies saved HF audio to isolate it from native encoder
differences. On CUDA and HIP the trained audio, embeddings and teacher logits
[fail their numerical checks](../../MANUAL_TESTS.md#current-bounded-qualification)
even though the seeded model, frontend and cache/window checks pass.
Transcript agreement cannot establish intermediate parity.
Trained CPU and recognition quality across all accepted languages require their
own qualification. See [native HIP checks](../../MANUAL_TESTS.md#native-hip-non-text-checks) for
separate functional evidence and reference commands.
