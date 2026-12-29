# Generated-model tests

## Workload history and explicit preparation

Prepare the ordinary tiny Smol fixture with the existing transformer fixture
setup. The tests use private copies with explicit EOS suppression; they never
download weights or invoke Python. CPU HTTP checks run with:

```sh
cargo test --locked --release -p clumsy-inference --no-default-features \
  --features ggml,fastrace --bin clumsy-inference server::tuning::
cargo test --locked --release -p clumsy-inference --no-default-features \
  --features ggml,fastrace --test server tuning::cpu_ \
  -- --ignored --nocapture --test-threads=1
```

The HTTP checks collect traffic, unload/save, load with explicit preparation,
generate again and stop normally. They cover empty, incompatible and malformed
history, shape-only persistence, bypass collection and serving without measured
search even when the child process has `CLUMSY_KERNEL_AUTOTUNE_EFFORT=2`.
The focused lifecycle checks `numerical_worker_release_and_reload_keeps_one_logical_owner`
and `fifo_cancelled_restore_can_retry_before_driver_reaps_its_worker` also retain
history across numerical replacement and cancellation. Select those generated
fixture checks explicitly with `--ignored` on the binary test target.

For native service acceptance, build embedded CUDA images and select the Q8 case:

```sh
CLUMSY_DEVICE_LOCK=wait cargo test --locked --release -p clumsy-inference \
  --features cuda,built-in,ggml,fastrace --test server \
  tuning::cuda_q8_workload_preparation_stays_out_of_serving \
  -- --ignored --exact --nocapture --test-threads=1
```

This widens a private tiny Smol fixture to complete Q8 blocks, exports a Q8
checkpoint and uses the actual HTTP CUDA load/generate/unload/reload path. It
requires measured preparation, zero further serving measurements and deterministic
output agreement. The CLI opens embedded images; `CLUMSY_KERNEL_IMAGES` alone
does not supply its kernels. This is initialized-model lifecycle qualification,
not trained-model quality or a whole-model performance claim.

## Cache modes and FIFO transitions

Prepare the existing generated SmolLM3 fixture. These checks exercise the
resident FIFO idle barrier/reload, failed enqueue ownership, and the existing
Host/Disk-preserving FIFO paths selected explicitly by their fixtures.

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference --features image-io \
  --bin clumsy-inference server::profiles::tests
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference --features image-io \
  --bin clumsy-inference server::lifecycle::tests::fifo_ -- --ignored --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference --features image-io \
  --bin clumsy-inference server::lifecycle::tests::cache_modes -- --ignored --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference --features image-io \
  --bin clumsy-inference resident_barrier_and_failed_enqueue -- --ignored --test-threads=1
```

Resident mode (`--cache-mode resident`) recreates completed numerical KV from the
full next-turn input after a media transition. The default Host mode and Disk
preserve exact encoded state within their backing limits. The Disk lifecycle case releases a real generation worker,
cancels before and during reload, rejects an incompatible live namespace, then
restores the same saved checkpoint on retry. These paths do not preempt a live turn.

With the Qwen3.5 and image fixtures described below, the real image FIFO case runs
Resident, Host and Disk in turn. It compares exact continuation with an uninterrupted
control, verifies mode-specific cached tokens and backing, and prints worker release
measurements before temporary logs are removed:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference --features image-io \
  --test server direct_image_fifo_preserves_qwen_text_state_and_restores_only_on_demand \
  -- --ignored --nocapture --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference --features image-io \
  --test server fifo_cancellation_disconnect_and_text_restore \
  -- --ignored --nocapture --test-threads=1
```

The audio filter selects Whisper, Qwen ASR and speech cancellation/disconnect/retry
with both Host and Disk text preservation. Set `CLUMSY_QWEN3_ASR_FIXTURE` to the
generated root containing `serving/`, as described in the ASR section below.
On CUDA/HIP, select the corresponding
device, features and compiled kernel images with `CLUMSY_DEVICE_LOCK=wait`. Native
image FIFO in a `logforth` build additionally compares raw free plus reusable allocator backing before
and after whole-worker release against the measured weight/cache footprint. CPU
state counters alone do not establish native physical release.

## Managed disk KV persistence

The profile tests above include required directory/cap validation, saved/null
configuration, CLI equivalence, and zero retained-host defaults. Prepare the
same generated SmolLM3 fixture for the real HTTP check:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference --features image-io \
  --test server disk_cache::disk_cache_survives_unload_and_process_restart_with_zero_retained_host_payload \
  -- --ignored --exact --nocapture
```

It loads a managed Disk cache, waits for completed optional backup, unloads and
reloads the model, then starts another server process against the unchanged
source files and cache directory. It checks cached tokens, actual read/write
routes, zero retained numerical host payload and bounded disk retention. It
does not simulate power-loss durability or recover active HTTP requests.
The transformer's [disk qualification](../clumsy-transformer/MANUAL_TESTS.md#managed-disk-kv)
covers the explicitly forced non-io_uring worker path and native transfer slots.

## Served LoRA adapters

Prepare the generated Qwen3.5, SmolLM3 and Gemma 4 text fixtures. The checks write PEFT adapter
directories for them and use the real HTTP load path on CPU:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --test server adapters:: -- --ignored
```

They cover an adapter named on the command line and in a management load, the
`<model>+<adapter>` registration beside the base, a reload of each registered ID
in the same process and after a restart, inspection and both download routes
with an adapter, a Hub adapter that keeps its recorded commit after its branch
moves (read from a cache directory the check writes), workload history not
reused between the base and its adapted model, and the refusals by name, a
refused preload included. The Gemma check loads a wrapped decoder target onto
the standalone text fixture and switches between the bare and adapted registered IDs.
Served text is compared between the base and the
adapted load, not against a reference; the transformer's
[adapter checks](../docs/src/training/lora.md#load-a-peft-adapter) own the numerics.
No Hub download and no full-size model is part of them.

## Retained embeddings and text restoration

Prepare the generated SmolLM3 and Qwen3.5 fixtures under
`clumsy-transformer/tests/fixtures/generated/` and the
[tiny Qwen3 embedding fixture](../clumsy-transformer/manual-tests/qwen/qwen3_embedding.md#qwen3-embeddings).
The CPU switch test pads declared backing and workspace to exercise the
12 GiB boundary without allocating gigabytes. It switches text models twice
with one retained embedding model, then exceeds the budget by one byte.
The cancellation regression loads real CPU embedding weights and pauses their
retirement at a controlled barrier while the text restoration is cancelled.
It requires the next FIFO request to remain blocked until retirement completes.

```sh
CLUMSY_DEVICE=cpu CLUMSY_EMBEDDING_MODEL=/absolute/path/to/tiny/model \
cargo test --locked --no-default-features -p clumsy-inference --bin clumsy-inference \
  -- --ignored text_switch_ cancelled_text_restore_retains_embedding_cleanup_admission
```

This checks cleanup ownership and cancellation ordering; native numerical and
OpenWebUI retrieval checks remain separate qualification.

For HTTP coexistence and
pressure fallback in Host and Disk modes:

```sh
CLUMSY_DEVICE=cpu CLUMSY_EMBEDDING_MODEL=/absolute/path/to/tiny/model \
cargo test --locked --release -p clumsy-inference --features image-io --test server \
  embedding_coexistence_pressure_and_text_restore_follow_cache_mode \
  -- --ignored --nocapture --test-threads=1
```

The same embedding batch first coexists with text and reuses its numerical owner.
A host cap derived from its observed joint admission then forces text suspension
and an admitted embedding-only retry. An impossible host cap verifies typed denial
and recovery. Both returns to text compare exact hybrid-state continuation with an
uninterrupted control. This is HTTP integration coverage; the stock SDK embedding
endpoint and a three-mode OpenWebUI browser matrix are separate qualifications.

## Qwen3-TTS speech output

Prepare the transformer's [CustomVoice/synthesis fixtures](../clumsy-transformer/manual-tests/qwen/qwen3_tts.md#qwen3-tts-customvoice-and-synthesis),
[VoiceDesign/Base fixtures](../clumsy-transformer/manual-tests/qwen/qwen3_tts.md#qwen3-tts-voicedesign-and-saved-speaker-prompts)
and ordinary tiny text fixtures. Set `CLUMSY_TTS_VOICES_REFERENCE` to the absolute
VoiceDesign/Base fixture root containing `base/model` and `voice_design/model`.
Speech tests reuse the seeded synthesis model and controlled EOS bundle; they
never download trained weights or invoke Python.

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --test server audio_speech -- --include-ignored --nocapture --test-threads=1

source tools/cuda-env.sh --gpu 0
CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-inference \
  --features cuda,built-in,clumsy-transformer/cublaslt \
  --test server audio_speech -- --include-ignored --nocapture --test-threads=1

cargo test --locked --release -p clumsy-inference --bin clumsy-inference synthesize::
cargo test --locked --release -p clumsy-inference --bin clumsy-inference server::output::
cargo test --locked --release -p clumsy-inference --bin clumsy-inference \
  retained_speech_response_changes_host_admission_until_last_drop
```

The HTTP cases cover schema/configuration errors, all route prefixes, native
24 kHz F32 WAV bytes, explicit PCM16 raw/SSE, standard usage, failed HTTP bodies,
EOS/cap headers, memory denial and retry, FIFO exclusion,
explicit cancellation, disconnect cleanup, preserved text continuation and
cached prefix reuse. Unit tests check F32 bit preservation through WAV encoding
and subsequent Whisper resampling, and retained response backing across body
frames, clones, slices and failed publication. Host admission stays denied until
the final response backing drops. The shared loading-cancellation unit
`loading_cancellation_retains_accepted_reads_and_fifo` covers accepted I/O drain.

Without `audio-io`, the speech route returns the documented feature-disabled
response. The same `server audio_speech` filter exercises that ordinary check
with `--no-default-features`.

For a real stock check, use the [CLI roundtrip recipe](../docs/src/inference/audio-speech.md#cli)
with an existing CustomVoice bundle and Whisper tiny.en. Run greedy and a fixed
native seed separately, each to a new WAV path. The selected CUDA sentence
"Hello, this is a speech test." produces intelligible speech and transcribes
back to that sentence in both modes. Record the generated frame count, native
sample rate, finish reason and transcript; this does not replace the retained
strict stock numerical tests or establish broad language/voice quality.

### VoiceDesign UI and persisted voices

Prepare the [VoiceDesign/Base reference fixtures](../clumsy-transformer/manual-tests/qwen/qwen3_tts.md#qwen3-tts-voicedesign-and-saved-speaker-prompts)
and the existing seeded synthesis codec. Build an executable with `audio-io`,
then reuse the [dashboard browser tooling](#management-dashboard):

```sh
CLUMSY_TTS_VOICES_REFERENCE=/absolute/path/to/generated/voices \
CLUMSY_INFERENCE_BIN="$PWD/target/release/clumsy-inference" \
CLUMSY_PLAYWRIGHT="$PWD/target/dashboard-browser-tools/node_modules/playwright" \
PLAYWRIGHT_BROWSERS_PATH="$PWD/target/dashboard-browser-tools/browsers" \
CLUMSY_DEVICE=cpu node clumsy-inference/tests/speech.browser.cjs
```

This test drives the real Speech UI: explicit Base/Designer configuration,
active-profile reload for both catalog/status response orders with native defaults,
preview invalidation on identical-profile configuration, design, WAV playback/download,
atomic voice saving, new-text synthesis, server restart and saved-profile reuse.
It verifies the manifest and single F32 prompt tensor, plays a saved local
voice after a Hub revision override, rejects unknown voices and a different
local Base source before inference, and checks mobile layout and
the served CSP. The local bundles pair the seeded generator models with the
seeded codec. This proves integration, not trained voice quality or numerical
parity. Evidence and owned process exit records remain under a unique
`target/speech-voices-browser-*` directory.

The profile storage tests and native preview decoder test run with:

```sh
cargo test --locked --release -p clumsy-inference --bin clumsy-inference speech_profiles::
cargo test --locked --release -p clumsy-inference --bin clumsy-inference audio_speech::enabled::voices::tests
```

### Voice worker cancellation and admission

With the same VoiceDesign/Base fixtures, the focused worker checks run with:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --features built-in --test server audio_speech::enabled::voices:: \
  -- --ignored --nocapture --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --features built-in --bin clumsy-inference \
  server::audio_speech::enabled::voices::lifecycle_tests::save_memory_denial_retains_preview_and_retries_same_id \
  -- --ignored --exact --nocapture --test-threads=1
```

Design tests observe generation before explicit cancellation or socket
disconnect, then require terminal cancellation, released FIFO/admission/output
ownership, no published preview and successful fresh generation. A private
Designer copy excludes EOS under the normal sampling policy; the shared
reference weights remain unchanged. A separate host-memory denial must occur
before loading weights and permit a corrected-policy retry.

The Save check sends actual HTTP requests through the native worker. It changes
only the idle test owner's memory policy after Design, because public
reconfiguration intentionally expires previews. A denied Save must retain that
preview without a staged or final voice directory; retrying the identical
preview and voice ID must publish all three assets and release the preview.
Select native backends with their normal features, `CLUMSY_DEVICE` and
`CLUMSY_DEVICE_LOCK=wait`; these tests do not substitute for numerical parity.

## Qwen3-ASR transcription

Prepare the [ASR model and serving fixtures](../clumsy-transformer/manual-tests/qwen/qwen3_asr.md#qwen3-asr).
Set `CLUMSY_QWEN3_ASR_FIXTURE` to the absolute generated root containing
`model/` and `serving/`. CLI and HTTP cases use the tiny zero-weight serving
checkpoint; they do not download weights or invoke Python.

```sh
export CLUMSY_QWEN3_ASR_FIXTURE=/absolute/path/to/generated/qwen3-asr
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --test transcribe qwen_asr -- --ignored --nocapture
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --features openai-client --test server qwen_asr \
  -- --ignored --nocapture --test-threads=1
```

The existing tiny Qwen text fixture is also required by cancellation/text
restoration. Cases cover CLI language/prompt forwarding, JSON/text output,
capabilities, aliases, admission refusal/retry, language validation, FIFO,
disconnect/cancellation, and the stock SDK's multipart fields. Use normal
backend features and shared locking for CUDA checks.

To check a trained ASR projector through HTTP, set `CLUMSY_ASR_PROJECTOR_CASE`
to an absolute directory containing `base/`, `adapter/` (local PEFT), `speech.wav`,
and independent `bare.json` and `adapted.json` answers (`text`, `tokens` including
EOS, and `finish_reason`). Use a forced-English clip with different bare and
adapted transcripts and a 64-token limit. Select `audio-io` and the backend used
for the answers. One case sends the same recording bare, adapted, and bare again.
The other removes an unrelated managed cache traversed by the adapter path,
rejects a wrong-width replacement, and checks that the adapted answer is unchanged:

```sh
cargo test --locked --release -p clumsy-inference --no-default-features \
  --features audio-io,cuda --test server served_projector_ \
  -- --ignored --format pretty --test-threads=1
```

For CUDA, set `CLUMSY_DEVICE=cuda` and supply matching native images for the
server via `CLUMSY_KERNEL_IMAGES`. The case uses no Hub download or training.

For Whisper `tiny.en`, use the same case layout with its local cross-attention
value adapter and Whisper reference answers. Set `CLUMSY_WHISPER_DECODER_CASE`
to the absolute case directory and run:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --no-default-features --features audio-io --test server \
  served_whisper_decoder_adapter_matches_reference_then_restores_bare -- --ignored --format pretty
```

The test also checks that a rejected replacement leaves the adapted recognizer
usable. It compares one recording, not transcription accuracy across a dataset.

The serving model's deterministic length-limited output qualifies transport
and ownership only. Forced-language metadata does not establish recognition
accuracy or generated language detection. Keep parser, independent numerical
references and trained speech evidence separate.

Selected stock CUDA acceptance also exercised the actual Chromium recorder
through Open WebUI 0.13.4 using a supplied microphone WAV. The native ASR source
was deliberately configured under the existing `whisper` alias, confirming
metadata-based dispatch. The WebM upload returned HTTP 200 and placed
`Hello. This is a speech test.` in the composer, with no page errors. Audio
settings were restored and both temporary services exited. This is not a
physical-microphone or browser-permission UX qualification.

Separate stock HTTP checks accepted the prior 6.6-second browser WebM, a native
24 kHz F32 TTS WAV and the original 48 kHz Mandarin PCM16 WAV. An over-30-second
WebM failed with HTTP 400 before a valid retry. TTS roundtrip is an ingress
compatibility check, not independent recognition-quality evidence.

## Stock OpenAI client protocol

Prepare the generated tiny text, Whisper, Qwen3-ASR, synthesis, image and visual/edit
fixtures used by the corresponding sections. These checks use released
async-openai 0.43.0 with ordinary typed builders and per-request headers:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --features image-io,openai-client --test server stock_async_openai \
  -- --ignored --nocapture --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --features image-io --test server chat_mounts \
  -- --ignored --nocapture --test-threads=1
cargo test --locked --release -p clumsy-inference --bin clumsy-inference \
  server::audio_speech::stream::tests
```

The stock checks cover models, Responses JSON/SSE, Chat JSON/SSE/usage, completed
history compaction, image generation and multipart multiple-reference editing,
Whisper/ASR JSON/text, WAV, raw PCM and PCM speech SSE. A cancellation after the first
speech delta must surface as a stock SDK stream error, with no successful done
event. Additional HTTP checks retain the same route, FIFO, cancellation and
retry coverage. Unit checks enforce PCM endpoints, maximum chunk extent,
backing ownership, producer stalls and failed-body propagation. The runnable
[example](examples/openai_client.rs) exercises the same public SDK types.
The text model/Responses/Chat/stream/compaction case repeats in Resident, Host and
Disk modes without changing the released client. The media cases retain their
own fixture coverage; this does not imply every media/client/backend combination
was exercised in every mode.

## WAV ingress resampling

The ordinary `audio_input::` unit tests compare the shared host resampler with the
checked-in TorchAudio v2.9.1 F64 reference, verify anti-aliasing, exact source
duration/count bounds and the unchanged 16 kHz path:

```sh
cargo test --locked --release -p clumsy-inference --bin clumsy-inference audio_input::
```

To regenerate the independent golden data, download the pinned
[`functional.py`](https://github.com/pytorch/audio/blob/v2.9.1/src/torchaudio/functional/functional.py)
and [license](https://github.com/pytorch/audio/blob/v2.9.1/LICENSE) into local
scratch, then run with a PyTorch environment. The generator executes the actual
donor AST functions without importing the compiled TorchAudio package. It records
the reference version, F64 arithmetic, filter parameters and postfilter saturation:

```sh
.venv-test-references/bin/python clumsy-inference/tests/fixture_generators/torchaudio_resample.py \
  --source /absolute/path/to/functional.py \
  --output clumsy-inference/tests/data/torchaudio_resample.json
```

Optional `--speech /absolute/path/to/mono16k.wav` and
`--speech-output-dir /absolute/path/to/output` produce 24/48 kHz F32 WAVs and
their independently resampled 16 kHz references. Use absolute paths because
Cargo tests run from the package directory. Supply known source provenance with
`--speech-license` and `--speech-attribution`; omitted values remain unspecified
rather than being inferred from the file. Source duration is checked separately
from normalized length, which can round up for odd-length clips:

```sh
CLUMSY_RESAMPLE_SOURCE_WAV=/absolute/path/to/output/speech-24000.wav \
CLUMSY_RESAMPLE_REFERENCE_WAV=/absolute/path/to/output/speech-24000-reference-16000.wav \
  cargo test --locked --release -p clumsy-inference --bin clumsy-inference \
  external_wav_actual_speech_resampling_reference -- --ignored --nocapture
```

Repeat with the 48 kHz pair. The waveform comparison uses absolute error at most
`1e-7`; it does not replace separate Whisper or ASR frontend/logit qualification.
With the transformer's generated `whisper-serving` fixture present, the
`transcribe` integration target and `server audio_transcription` filter exercise
CLI/HTTP resampling, 30-second 48 kHz F32 uploads, normalized `max_samples`, source
duration metadata, FIFO cleanup and cancellation. Select the intended backend
with `CLUMSY_DEVICE` and its normal Cargo features, and include ignored tests.

## Generated checkpoint setup

From the workspace root, [install the Python prerequisites](../docs/src/development/testing.md#generated-binary-fixtures) once, then:

```sh
cargo xtask fixture
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-inference --no-default-features \
  --features fastrace,ggml --bin clumsy-inference --test server --test rolling \
  -- --ignored --skip external_ --skip real_checkpoint_
```

Inference reuses the transformer-owned tiny checkpoints in
`clumsy-transformer/tests/fixtures/generated/`; it has no duplicate generator.
The command runs server, rolling and engine consumers with `fastrace` and `ggml`. CPU checkpoint generation and these consumers need no GPU.
Tests never invoke Python or download models. Repeating setup reuses the inputs.
Each HTTP fixture binds `127.0.0.1:0` in its server process and reads the assigned
address from startup output, so parallel tests keep their ports reserved.

Lifecycle checks cover idle startup, CLI/API configuration parity, failed-load
recovery, direct replacement over an existing keep-alive connection, unload and
retained conversation text. The engine/controller checks exercise admitted body
readers, cancellation cleanup, pending eviction, per-instance history publication
and terminal pending turns. Linux integration also verifies terminal use after an
HTTP retry. To include model-free checks alongside the generated-model cases:

```sh
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-inference \
  --bin clumsy-inference --test cli --test server \
  -- --include-ignored --skip external_ --skip real_checkpoint_
```

These CPU checks establish lifecycle and ownership behavior, not native GPU
allocation capacity or immediate completion of abandoned asynchronous file reads.

Catalog/download checks cover missing files, retry with captured source options,
durable hints without deployment-preference writes, read-only inspection, HTTP
validation and preservation of the serving instance during preparation. Unit
checks hold acquisition pending to verify cancellation ownership, frozen terminal
progress, bounded history and shutdown. Transformer-owned mock-Hub preparation
tests cover actual network acquisition, cache-only requests, auth errors and
cancel/retry without an external service; see its [test guide](../clumsy-transformer/MANUAL_TESTS.md).

### Explicit provider model loop

After preparing the same tiny text fixtures, run the focused CPU management
surface with Hub and GGUF support:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --no-default-features --features hf-hub,ggml --test server models:: \
  -- --include-ignored --nocapture --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --no-default-features --features hf-hub,ggml --bin clumsy-inference \
  server::profiles:: -- --nocapture
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --no-default-features --features hf-hub,ggml --bin clumsy-inference \
  server::catalog::tests:: -- --nocapture
```

The `models::` HTTP cases exercise preparation while another model serves,
registration in both catalogues, explicit load with real tiny-model generation,
wrong-model/instance rejection, busy admission, unload and restart discovery
from another child-process working directory. Relative sources must retain
their original location and public ID.
They require ordinary inference against an unselected registered ID to fail
without switching the model. SSE checks consume actual chunked HTTP events for
initial status, successful/failed completion and reconnection. Removal must return
`409 model_removal_unsupported` for those externally managed local fixtures and
leave their source files intact. Owned Hub allocations use the separate removal
checks below.
For persistence checks, distinguish a first native source/admission failure,
which creates no registry/profile state, from an explicit download, which
registers its source when acquisition starts and retains it after failure.

Profile tests cover captured revision/subfolder/cache/chat/image intent and
absolute local-path capture without resolving symlinks or changing Hub selectors,
ephemeral mode, missing local sources, atomic-write failure, named-GGUF keys,
traversal/depth rejection and symlink-free discovery. The model-registry owner
also checks private allocation, reuse, `running` reopening as `interrupted`,
external-cache protection, alias references, ownership markers and removal write
ordering. Local subfolder checks cover explicit and inherited selections, symlinks
into owned storage and missing descendants; ordinary external subfolders and
symlinks remain accepted. A removal marker must be published before deleting
files, and the final registry row must remain until deletion succeeds.
A stale fixed `models.json.tmp` must surface as an error rather than being
silently removed; these checks do not establish power-loss durability.

Acquisition-owner tests cover explicit cancellation, dropped waiters, frozen
terminal progress, bounded retained jobs and rejection of old-job retry after
removal or rebinding. Native job history and workers remain process-local;
the registry retains the latest phase, revision and error. Keep the existing
lifecycle and media FIFO checks: a released selected model restores the same
logical instance on demand, whereas
explicit unload retires it. Shared external cache deletion and automatic worker
recovery remain unsupported. Tiny checks do not establish trained quality.
Supported split models must load from a numbered filename or a local directory
with that filename as its subfolder. Missing or malformed members must reject
explicit loading while preserving the healthy selected instance and its resources.
Successful raw file acquisition does not certify model or device support.

### Bounded acquisition, recovery and removal checks

The tracked Transformer fixtures provide tiny valid GGUF parts and a loopback
Hub without downloading a trained checkpoint. Their owners are
[`split_gguf.rs`](../clumsy-transformer/tests/pretrained/split_gguf.rs) and
[`network.rs`](../clumsy-transformer/tests/pretrained/network.rs). Run the
complete-set and clean-short-transfer checks separately from server lifecycle
tests:

```sh
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer \
  --no-default-features --features hf-hub,ggml --test pretrained \
  split_gguf -- --nocapture --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer \
  --no-default-features --features hf-hub,ggml --test pretrained \
  short_hub_body -- --nocapture --test-threads=1
```

The split tests start from either local part and from remote part 2, move `main`
after anchor resolution, require all siblings from the captured commit and check
cache-only reuse. The short-body check advertises the full size in HEAD, returns
a clean but shorter GET, and requires failure without publishing a reusable blob;
a subsequent complete GET must succeed.

For manual HTTP acceptance, use a fresh profile root and external-cache sentinel,
an already-built CPU binary, and a controllable loopback Hub. Use the tracked
`MockHub` implementation above as the HTTP protocol reference: HEAD must provide
the commit, ETag and full asset size, and GET must serve the captured commit's
file. Reuse already-generated monolithic Qwen GGUF weights from the
[GGUF fixture recipe](../clumsy-transformer/MANUAL_TESTS.md#gguf-text-geometry-and-chat)
with matching tiny tokenizer/template assets; the 32-token chat fixture is owned
by [`tests/server.rs`](tests/server.rs). The split header builder is sufficient
for file acquisition, but is not a model for generation. Positive split inference
checks need a GGUF-aware split of the complete tiny model with unchanged tensor
payloads. Keep each response and per-file request log with the test evidence.

Start the disposable server with the mirror endpoint and a fresh profile root:

```sh
HF_ENDPOINT=http://127.0.0.1:MIRROR_PORT \
  target/release/clumsy-inference serve --listen 127.0.0.1:0 \
  --max-pending-requests 4 \
  --profiles-dir /absolute/path/to/fresh-test-profiles
```

Read the assigned listening address from startup output. Use the mirror's exact
model selectors in the requests below; do not point this test at a normal user
profile or cache. Idle startup does not establish deployment defaults for later
provider loads; save the model's CPU and context settings explicitly in step 1.

1. **Acquire and serve a named monolith.** Send `POST /models` with
   `{"model":"owner/repo/nested/tiny.gguf","chat_assets":"/absolute/path/to/tiny-chat"}`.
   Omit `cache_dir`. Require success-only acceptance, then poll `/models` until
   `download.state` is `succeeded`. Require `can_remove: true`; inspect the native
   job's `source.cache_dir` to identify its private
   `<profiles-root>/model-cache/<generated-key>/hub` allocation. Before loading,
   send `POST /api/models/defaults` with the same model ID:

   ```json
   {
     "model": "owner/repo/nested/tiny.gguf",
     "overrides": {"device": "cpu", "max_seq_len": 64, "lanes": 1},
     "generation": {"temperature": 0, "top_p": 1}
   }
   ```

   Require `200`, then explicitly load the same ID, wait for `/api/status` to be
   `ready` and verify `device: "cpu"`, `lanes: 1` and `max_seq_len: 64` in its
   effective settings. Send a short `/v1/responses` request with
   `max_output_tokens: 16`. Deletion while selected
   must return `409`. Unload, restart with the same profile root, require the ID
   to remain listed without an automatic load, then explicitly reload and chat
   with the same saved settings.
   A completed weight must not require a second GET.
2. **Cancel and retry a split.** Select part 2 of a tiny valid split. After part 2
   completes, hold part 1 after a small prefix and advance `main` to a different
   commit. `POST /models/unload` for this split ID must cancel acquisition without
   retiring a different selected text model. Wait for `cancelled`, restart, then
   repeat `POST /models` with the same ID. The request log must show the captured
   commit, reuse of complete part 2 and a new full GET for incomplete part 1
   starting at byte zero. For a supported model fixture, explicitly load the split,
   wait for readiness, generate a short response, reject deletion while selected,
   then unload. For a raw acquisition fixture, require the ordered `result.files`
   without inferring model support. Unsupported architecture or decoder errors
   must leave the selected healthy model and its instance ID intact.
3. **Interrupt the process.** Repeat with a fresh owned acquisition and a held
   sibling. Wait until public `/models` reports the expected
   `download.resolved_revision` before terminating only the disposable server.
   That field is the persisted checkpoint; live `progress.revision` alone is
   insufficient. Active revision changes are recorded on a 250 ms check and
   terminal/cancelled attempts save the revision immediately. Restart must show
   `interrupted`, with no restored native worker. Retry the same ID and verify
   pinned complete-file reuse. A kill before anchor resolution or persistence
   has no pinned-revision guarantee.
4. **Remove the entire owned allocation.** Cancel or finish acquisition, unload
   text references and clear media configurations that use the allocation, then
   send `DELETE /models?model=ID` with the ID URL-encoded and an empty body.
   Check both the absent catalogue row and the removed allocation, including
   all complete shards and partial files. A live `/models/sse` observer must
   receive `model_remove` for the removed ID. Neighbor allocations, external
   sentinels and saved deployment preferences must remain. Repeat once with
   an incomplete acquisition. A retained native job's `/retry` must return `409`
   after removal, and must not recreate the old allocation. Active raw downloads,
   loading/selected/released models and media references must block removal.
5. **Check protected storage and interrupted deletion.** Local files, a supplied
   external `cache_dir`, an existing external registration and a `--no-profile`
   acquisition must reject removal. Removing one of several owned aliases must
   retain the files for the others. A failed final deletion must leave a visible
   removal marker; after resolving its cause, retry the same DELETE explicitly.
   Restart must not start acquisition or garbage collection. Use the registry
   owner tests for deterministic filesystem faults and alias/write ordering.

Gate public response status, IDs and states independently of on-disk registry
contents. Filesystem inspection confirms allocation ownership and cleanup; it
does not substitute for the HTTP assertions. Record these runtime outcomes
separately from source review and unit results.

For the actual consumer, follow the
[stock Open WebUI connection recipe](../docs/src/inference/openwebui.md#manage-models-explicitly).
Use an isolated data directory with provider `llama.cpp`, API type Responses and
dynamic discovery. Check completion/cancellation through Clumsy's Downloads view
or native API, then retry, explicitly load, chat, unload and rediscover after restart.
Closing an event observer must not cancel acquisition. Record stock 0.13.4's
progress/cancel, picker-delete and chat-media behavior as upstream quirks.
Report browser and native runtime outcomes separately; Rust owner checks do not
establish the consumer workflow.

Ordinary Cargo runs ignore the fixture-dependent tests. Model-free CLI/server
checks remain ordinary. The engine tests use `--bin clumsy-inference`, not `--lib`.
CUDA/HIP rolling checks require the matching Cargo feature, device and native
images; setup does not build device code. Tiny-model results do not establish
full-model capacity or throughput.

## Still-image requests and retained continuation

Prepare the transformer-owned `vision` fixtures as described in its
[test guide](../clumsy-transformer/MANUAL_TESTS.md#native-vision-encoder-checks).
The service tests construct only tiny chat assets around those generated weights:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --no-default-features --features image-io --test server \
  image_http_cache_history_and_model_lifecycle -- --ignored --nocapture --test-threads=1
```

Both Qwen and Gemma exercise explicit image loading, ordered content, first-image
generation, positive actual cached tokens on the next text turn, stateless
Responses requests, lane eviction with feature-only replay, invalid-input rollback,
retirement/reload and deletion. Unit tests cover media reservations and cleanup
when cancellation or disconnection occurs before publication. Image-only input
and effective compaction rejection are included. These fixtures establish the
service contract. The real-checkpoint check below exercises the same ownership
and cache behavior with trained model assets; numerical quality has separate
transformer reference checks.

### GGML Q8 text weights with dense vision

Generate separate fixtures with complete 32-value text-projection rows. The
ordinary vision fixtures keep their existing shapes. Gemma also includes its
visual standardization and clipping constants:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture_generators/vision.py \
  clumsy-transformer/tests/fixtures/generated/vision_q8/qwen3_5 \
  --family qwen3_5 --create --q8-compatible --device cpu
.venv-test-references/bin/python clumsy-transformer/tests/fixture_generators/vision.py \
  clumsy-transformer/tests/fixtures/generated/vision_q8/gemma4 \
  --family gemma4 --create --q8-compatible --standardize --device cpu
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --no-default-features --features image-io,ggml --test server \
  q8_image_bundles_preserve_dense_vision_and_cached_followup \
  -- --ignored --nocapture --test-threads=1
```

This checks `export --images --quantize-weight q8_0`, retained dense visual bytes
and immutable roles, processor/chat/configuration metadata, ordinary re-export,
and serving from a moved standalone bundle after deleting its source and
sidecars. Both families run an image turn and two cached text follow-ups. Image
serving uses BF16 KV independently of the Q8 weight format.

### Existing trained checkpoints

Use an existing supported Qwen3.5 or causal Gemma4 checkpoint, or a complete
native image bundle. `CLUMSY_IMAGE_PNG` is optional; without it the test supplies
a small synthetic PNG. For CUDA:

```sh
source tools/cuda-env.sh
CLUMSY_IMAGE_MODEL=/mnt/models/Qwen3.5-0.8B CLUMSY_DEVICE=cuda \
  cargo test --locked --release -p clumsy-inference --no-default-features \
  --features built-in,cuda,ggml,image-io,clumsy-transformer/cublaslt --test server \
  real_checkpoint_image_http_cached_followup -- --ignored --nocapture --test-threads=1
```

Repeat with the selected Gemma checkpoint or exported Q8 bundle. The check uses
the original tokenizer, template, processor, EOS and model configuration. It
prints responses and verifies actual cached tokens, zero additional vision
passes on two consecutive follow-ups, committed history, and cleanup. A pass
establishes image/session integration; it does not assert caption accuracy or
logit parity with HF.

## Reasoning controls, history and closure

Check reasoning control validation, native template arguments, decoded marker
boundaries, alternate tokenization, output accounting and missing-end status:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-inference \
  --no-default-features --bin clumsy-inference reasoning
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --lib decoder::generation::tests::forced_suffix
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --lib chat::tests
```

The structured-tool tests below also exercise thinking across two calls with
both residency policies, exact cumulative reasoning usage, complete-output
replay, session mode changes, cancellation rollback and nonthinking compaction.
Forced output tokens must use the ordinary feedback path and consume the total
allowance without advancing the sampling RNG or losing prepared image state.
The capability regression checks templates that ignore reasoning history, with
the probe text present in user content or in the template itself. Those strings
must not make an unsupported template pass.

For template and capacity checks, require that Boolean-only templates render
identical enabled prompts for all positive efforts, while a template with native
levels receives the selected level and preserves its own default when effort is
absent. A native rejection must remain an error. Changing the output limit must
not change an explicit `thinking_budget`. Validate the automatic answer reserve
at 128/512/1,024/8,192 output tokens, explicit overrides, and the zero-reserve
opt-out. Capacity checks must include the closing sequence and bounded marker
grace. Test a context-limited turn and a later tool segment that switch to
nonthinking; their answers must not be counted or streamed as reasoning. Automatic
handover must finish before deciding the subsequent answer's effective mode.

For a cached native Qwen checkpoint, use the shared device lock and a temporary
`--no-profile` server. A launcher must terminate and wait for the process on
success, error and interruption. Check the rebuilt executable with:

- Buffered Responses using `thinking_budget`, then SSE using flat `low` and
  `high` efforts on a Boolean-only checkpoint. Keep the prompt and sampling
  settings fixed and compare effective controls, reasoning/answer deltas,
  final items and total output usage. Compare an omitted budget with
  `answer_reserve_tokens: 0` against an explicit budget to distinguish natural
  termination from a forced boundary.
- A short output request using the automatic reserve, and a context-limited
  request whose reserve disables thinking. Require the reported effective mode
  to agree with the actual prompt, output items and zero reasoning usage when
  disabled. Check both buffered and streamed responses.
- A thinking session turn followed by a turn with omitted controls. Inspect
  canonical history and require zero reasoning usage on the second turn.
- One exact `text_artifact` call with reasoning under each residency policy.
  Require the exact artifact, one call/result pair, two model segments and one
  reload only for `release_replay`. Replay the output with tools omitted and
  check that the saved call does not execute again.
- Cancellation after a reasoning delta, followed by an ordinary retry. The
  cancelled turn must leave the committed transcript and revision unchanged.
- NDJSON messages with explicit thinking budget/reserve controls and a thinking-off
  message, followed immediately by EOF. Queued replies must drain and their
  deltas must match the final items. Include a capacity-triggered nonthinking
  message to check that the stream follows the prepared mode.

Use finite output allowances and record incomplete responses honestly.
The short `Reply with exactly the word ready.` prompt with `temperature: 1`
and `seed: 42` is useful for protocol checks, not an instruction-following or
quality benchmark. Small forced budgets can leave verbose analysis in the
answer channel, and the 0.8B checkpoint can repeat even after the boundary.
See [thinking controls and accounting](../docs/src/inference/responses.md#thinking-mode).

## Structured tool calls and worker residency

Model-free engine tests exercise the real parser, artifact executor, operation
ownership and SSE transport using scripted model segments:

```sh
cargo test --locked --release -p clumsy-inference --no-default-features \
  --bin clumsy-inference resident_tools
```

They cover cumulative token/call budgets, multiple calls under one admission,
malformed and truncated calls, cancellation and context failure after publication,
history rollback, replay without execution, full-store failures, stable item IDs
and ordered SSE. Both residency policies cover two calls under one response,
budget exhaustion and context revalidation. Controlled release/restore replies
also cover exclusive admission, cancellation and restoration failure. These
scripted boundaries check the logical contract, not native memory reclamation.
The tokenizer fixture checks actual template rendering and requires visible
protocol markers and complete call envelopes.

The client-function tests also put the real HTTP routes and stock async-openai
SDK in front of the scripted worker. They cover buffered/streamed Responses and
Chat Completions, typed arguments, parallel IDs/results, continuation without
new functions, selection controls and rejection of partial calls. Run the
client subset with the same command and the filter
server::engine::tests::resident_tools::client. Scripted generation establishes
the protocol contract; a trained-checkpoint trial is separate evidence.

With the generated SmolLM3 fixture present, add `-- --include-ignored` to also
exercise cancellation after the actual worker reports cache reuse and tokens.
Final failed usage must retain those observations. The scripted continuation
case separately verifies the same accounting in failed SSE after publication.
The generated-fixture lifecycle check runs the actual worker through two release
and restore cycles, requiring its destructor to run before acknowledgement:

```sh
cargo test --locked --release -p clumsy-inference --no-default-features \
  --bin clumsy-inference numerical_worker_release_and_reload_keeps_one_logical_owner \
  -- --ignored --nocapture --test-threads=1
```

The same generated fixture directly exercises real restoration cleanup with
`real_restore_cancellation_and_source_failure_release_partial_owners`. It cancels
after the first completed weight group while more groups remain, and separately
rejects a truncated private copy of the retained checkpoint. Both cases require
absent readiness/device owners, released exclusive admission and management
recovery. This is CPU cleanup evidence; the native check below covers successful
CUDA reclamation.

The cancellation case also requires the loader's executed admission check in
live status and cleanup-reconciled request metrics, preserving a previously
recorded cancellation/error. `loader_memory_denial_retains_structured_error_and_artifact`
understates the detached estimate deliberately, then requires the actual loader
to reject before payload loading with `503 memory_admission_failed`, retaining
the already committed artifact. This tests the final admission boundary rather
than rejecting only in the lifecycle driver.

The same test also captures the real loaded component geometry, publishes a
retained artifact, then injects a capacity shortfall before restoration. It
requires rejection before the loader starts, retained artifact retrieval, an
honest error state and release of the cleanup-owned phase lease. The scripted
`phase_host_denial_precedes_worker_release_and_artifact_acceptance` and
`post_release_return_denial_rolls_back_before_publication` cases exercise early
host rejection and capacity changing between release and child acceptance. The
latter must perform a fresh rollback check without publishing an artifact.

For a supported trained checkpoint, use its original tokenizer and chat template:

```sh
source tools/cuda-env.sh
CLUMSY_GRAPH_CAPTURE=0 CLUMSY_TOOL_MODEL=/mnt/models/Qwen3.5-0.8B CLUMSY_DEVICE=cuda \
  cargo test --locked --release -p clumsy-inference --no-default-features \
  --features built-in,cuda,ggml,clumsy-transformer/cublaslt --test server \
  real_checkpoint_release_replay_tool_loop -- --ignored --nocapture --test-threads=1
```

This uses greedy sampling, BF16 KV and one lane. It requires exactly one call and two model
segments, exact artifact content, the same logical instance, a tools-omitted
follow-up with no new execution, and artifact retrieval after session deletion
and unload. The release/replay check additionally requires one worker-generation
increment, zero KV reuse after restoration, and native released capacity of at
least 90% of the measured resident-weight/cache footprint. Available capacity
includes reusable allocator-pool backing; unchanged raw GPU free bytes alone do
not indicate retained model allocations. It reports the before/after counters.
Use `real_checkpoint_resident_tool_loop` in the same command for the resident
control, which requires no worker replacement or release observations.

The response, status, exact artifact text and server log remain in the printed
`target/tool-<policy>-qualification-*` directory. A pass establishes this bounded
integration, not general instruction following or numerical model quality.
The load selects explicit device headroom through the normal configuration path;
saved evidence includes the detached load bundle. Both policies check child and
return reports. Release/replay additionally requires fresh post-release and
pre-restore checks plus the loader's check, with planned weight/state backing
equal to the measured released footprint. Set `CLUMSY_TOOL_MODEL` to a native
bundle exported with `--quantize-weight q8_0` to qualify the same path on GGML Q8.
Release/replay requires a text-only load with all weights resident on one
execution owner. Tool-enabled image conversations, split placement and a general
multi-model phase scheduler remain separate capabilities. The dashboard's
scripted release/restoration-failure checks below prove UI behavior; use this
trained native check for actual worker reclamation.

## Management dashboard

The dependency-free editor tests exercise stale source/inspection responses,
draft preservation during polling, inherited source preferences, automatic resets,
metadata refresh after loading/preparation, temporary applied-but-unsaved settings,
valid small numeric values and saving without a load. Run them with
Node 18 or newer:

```sh
node --test clumsy-inference/tests/dashboard.test.cjs clumsy-inference/tests/workbench.test.cjs
```

The workbench tests cover source debounce, stale responses, request cancellation,
local/Hub scopes, cooldown handling, explicit file selection, canonical alias
identity, cache availability and download notifications without contacting Hugging Face.

The Rust server target also checks explicit default saving during admitted work,
invalid edits without writes, temporary sampling overrides for existing and new
profiles, later inheritance,
disabled persistence, cached capability facts and embedded asset/security headers.
These are HTTP/owner checks; they do not execute browser JavaScript.

For real-browser acceptance, use the generated SmolLM3 fixture and a locally
installed Playwright package. Tooling stays under `target/`; the dashboard itself
has no npm build or runtime package dependency. For example:

```sh
cargo build --locked -p clumsy-inference
npm install --prefix target/dashboard-browser-tools --no-save playwright@1.58.2
PLAYWRIGHT_BROWSERS_PATH="$PWD/target/dashboard-browser-tools/browsers" \
  node target/dashboard-browser-tools/node_modules/playwright/cli.js install chromium --only-shell
CLUMSY_PLAYWRIGHT="$PWD/target/dashboard-browser-tools/node_modules/playwright" \
  PLAYWRIGHT_BROWSERS_PATH="$PWD/target/dashboard-browser-tools/browsers" \
  node clumsy-inference/tests/dashboard.browser.cjs
```

Install the browser's OS libraries using Playwright's documented prerequisites if
the host lacks them. `CLUMSY_INFERENCE_BIN` can select another explicitly built
binary; the default is `target/debug/clumsy-inference`.
`CLUMSY_DASHBOARD_MODEL` can select an existing local fixture directory containing
`config.json` and `model.safetensors`; the default is
`clumsy-transformer/tests/fixtures/generated/smollm3`. The runner supplies its own
tiny tokenizer and chat template, so use a matching small fixture for UI transport
checks, not an arbitrary trained checkpoint. Such a run does not establish
numerical correctness or model quality. The script owns a disposable
server on `127.0.0.1:0`, creates tiny tokenizer/profile fixtures under a unique
`target/dashboard-browser-*` directory, and stops the server and browser at exit.
Use `--reasoning-history-only` to run the focused saved-reasoning renderer check
against the selected executable, including incomplete items and separate answers.
Use `--source-dialog-only` for empty/visible combobox Escape ownership and native
Add model dialog focus at desktop and mobile sizes, without model execution.
It prints the evidence directory, including desktop/mobile screenshots and a
server log. It checks Models → Library as the initial page, sidebar and model-tab keyboard
navigation, desktop configuration width, drafts retained across page changes,
and the existing management/chat flows. The fixture remains available for diagnosis.

To include upload, preview, image history and cached text continuation, build
with `image-io` and set `CLUMSY_IMAGE_MODEL` to a complete supported image source
or standalone bundle. Include `ggml` when using Q8 weights. The image follow-up
must report positive cached tokens and zero vision passes.
Tool UI checks use scripted SSE/history over the real served dashboard: ordered
items, exact plain-text download, failure redraw, retained artifacts and reopened
history. Model/session transitions clear incompatible tool selections, and
ordinary requests omit inactive tool limits. The resident engine tests execute the real parser/executor with scripted
model tokens; a separate trained-checkpoint run establishes model tool behavior.
For the optional image-input flow, the browser runner selects CPU, a 1,024-token
context, one lane and a 16-token prefill chunk; `CLUMSY_DEVICE` does not override
these UI selections.

The browser checks generated schema shapes against real resolver requests,
served CSP and local-only assets, idle/source selection,
keyboard tabs, capability choices, valid numeric boundaries, polling without lost
edits, temporary loads with unsaved state, saving without live changes, reload,
load-time catalog/availability refresh, streamed chat with request sampling,
failed download/retry while serving, unload with conversation retention, narrow
layout and dialog focus/Escape. It also checks empty-string overrides and
save/inherit/save sampling preservation, inherited values after Check settings and
first successful loading, and visible settings-check errors in the action-error dialog.
Invalid loading settings reveal and focus the inline configuration field.
Advanced reply settings use a native modal dialog. The browser check verifies
that hidden invalid controls open before focus/validation, settings do not consume
an unsent message, and tool controls remain reachable in desktop/mobile dialogs.
Post-acceptance load failures remain visible inline with recovery actions and clear
after a successful retry. Repeated status polls do not open a modal or move focus.
It does not qualify full checkpoints or GPUs. Download cancellation ownership is
covered by the Rust owner tests; this browser flow does not interrupt a real Hub
payload transfer.

The focused Library runner starts a disposable Clumsy server and a loopback Hub
fixture, with its own profile and cache directories. It checks repository/tree
completion, metadata-only checkpoint inspection, selected-file downloads, GGUF
variants and numbered parts, component aliases, cache reuse/eviction, and alias
expansion into text/image/speech settings. Tiny synthetic file bodies verify the
transfer contract; this does not load or qualify a trained model. Run it with:

```sh
cargo build --locked -p clumsy-inference --no-default-features \
  --features ggml,hf-hub,image-io,audio-io,fast-cpu-compile
node clumsy-inference/tests/library.http.cjs
```

Add `--browser` to exercise the same real endpoints through the embedded UI,
including the file chooser, download notification, exact-file bypass, source
comboboxes, family/format search and speech roles. It uses the same Playwright
installation described above, with no intercepted browser API responses:

```sh
CLUMSY_PLAYWRIGHT="$PWD/target/dashboard-browser-tools/node_modules/playwright" \
  PLAYWRIGHT_BROWSERS_PATH="$PWD/target/dashboard-browser-tools/browsers" \
  node clumsy-inference/tests/library.http.cjs --browser
```

Both modes stop their child processes and retain the printed evidence directory
for diagnosis. They do not use the running user daemon or Hugging Face's public
network endpoint.

The schema renderer also has a focused Chromium test that needs no server, model
or network request:

```sh
CLUMSY_PLAYWRIGHT="$PWD/target/dashboard-browser-tools/node_modules/playwright" \
  PLAYWRIGHT_BROWSERS_PATH="$PWD/target/dashboard-browser-tools/browsers" \
  node clumsy-inference/tests/schema-form.browser.cjs
```

It checks omitted/custom/automatic values, optional parent groups, explicit zero,
false and empty strings, focus and selection preservation, validation revealing
Advanced settings, unfinished input surviving a resolved-value refresh, and a new
source discarding the previous source's unfinished input.

## Direct Qwen Image 2.1 API and dashboard

Resolution acceptance is independent of full-model device qualification. The
ordinary image/profile and dashboard tests cover all seven published 2K shapes,
side/alignment/area rejection, preset defaults and saved smaller pixel budgets.
Reference tests cover matching native geometry, post-rounding area checks and a
2400x1792 RGBA PNG decode above the former 16 MiB input limit. These checks do not
need GPU inference. A full-resolution run is optional device-capacity evidence;
record its actual size, precision, memory result and cleanup without treating
untested sizes as unsupported.

Prepare the transformer-owned `qwen3-vl`, `qwen3-vl-visual`, `qwen-image21-dit`,
`qwen-image21-scheduler` and `qwen-image21-vae` fixture groups first. The generated
VAE fixture is dense BF16; editing uses its complete `reference-vae` archive.
These tests use seeded tiny components, never download
trained weights, and do not qualify full-checkpoint visual quality.

```sh
CLUMSY_DEVICE=cpu cargo test --release --locked -p clumsy-inference \
  --no-default-features --features image-io,fastrace,ggml \
  --test server direct_image -- --ignored --nocapture --test-threads=1

source tools/cuda-env.sh
CLUMSY_DEVICE=cuda cargo test --release --locked -p clumsy-inference \
  --no-default-features \
  --features built-in,cuda,clumsy-transformer/cublaslt,image-io,ggml,logforth \
  --test server direct_image -- --ignored --nocapture --test-threads=1
```

Use the normal cuBLASLt library setup for the native command. The HTTP checks
cover decoded RGBA PNG geometry, seeded repeatability after cleanup, fresh omitted
seeds with explicit replay, prompt tokenizer errors, all API
prefixes, unsupported fields/bounds, preservation after rejected configuration,
FIFO text/image switching, Qwen3.5 Q8/recurrent continuation after worker destruction,
on-demand restoration, queued disconnects, terminal status/cancellation while
waiting, explicit cancellation, stale cancellation IDs, disconnect, retry,
shutdown, native Q8 encoder/DiT weight-archive overrides and a DiT GGUF
with the same packed weights and one-dimensional BF16 norms. Cancellation,
disconnect and shutdown also run after at least one denoising step completes.
Each format must reproduce its own PNG for a fixed seed. The GGUF and its
native copy must preserve all DiT tensor payloads and produce identical PNGs.
Plain native Q8 and GGUF can use different arithmetic even on CPU. For this
CPU fixture, compare decoded 8-bit RGBA values: each channel must have RMSE
at most 1 and no absolute difference above 4. Transformer-owned GGUF loader
tests check native packed selection.

For a two-GPU check, use the [chat and image presets](../docs/src/inference/index.md)
on `cuda(0)` and `hip(0)` in one server. Use separate HTTP connections and the
direct Images endpoint, not a model-selected tool. Record `/api/status` with
timestamps alongside the streaming Responses events and the PNG result.

1. Run a deterministic plain-text prompt and an exact continuation without an
   image. Require positive `usage.input_tokens_details.cached_tokens`. Replay
   the same pair from a fresh text load for each comparison below.
2. Send the continuation during denoising. Then reverse the order: start a long
   streamed continuation and submit the image after its first text delta. In
   both runs require text deltas during the image job, a decoded PNG of the
   requested size, unchanged `instance_id` and `worker_generation` within the
   run, and continuation cache hits matching the control.
3. Cancel during denoising. Separately set the image `phase_memory.host_bytes`
   to `1` and check for a 503 naming conditioning and `hip(0)`. After each
   case, check chat and retry the image with normal limits after cleanup.
4. Select the same GPU for both. Check queue order, automatic text release
   and restoration on the next turn as in the single-device fixture above.

The one- and multiple-reference edit cases additionally cover multipart `image`/`image[]`
through all three mounts, Open WebUI's scalar fields, a missing visual source,
malformed uploads, same-seed PNG repeatability, mixed generation/edit FIFO
order, ordered repeated upload fields and count bounds, explicit cancellation,
disconnect cleanup, admission denial and retry with two references.
Prompt checks reject reserved media tokens and context overflow, including a
case that fits the plain prompt but exceeds the cap after visual expansion.
They require a request error before weight loading and a valid shorter retry.
Ordinary parser/codec/resize unit tests need no generated model or GPU:

```sh
cargo test --locked --release -p clumsy-inference --features image-io \
  --bin clumsy-inference server::image_generation::edit -- --test-threads=1
```

Codec checks include oriented nonsquare JPEG pixels with opaque alpha and
lossless WebP pixels with transparent/partial alpha, reflection and rotation.
The checked-in 12-case RGBA resize goldens were produced by Pillow 13.0.0.
To regenerate them deliberately with that exact dependency:

```sh
.venv-test-references/bin/python clumsy-inference/tests/fixture_generators/pillow13_rgba_resize.py
```

They check premultiplied alpha, integer coefficient rounding, both axis orders,
intermediate clipping, noninteger resize ratios and untouched geometry. See the
[Open WebUI guide](../docs/src/inference/openwebui.md) for the separate actual
browser edit trial and its saved-file versus playground-state distinction.

Run the dependency-free dashboard controller checks with the existing Node
command above. For actual generation through the served UI, select an executable
built with `image-io`, prepare the same image fixtures, and set
`CLUMSY_IMAGE_GENERATION=1` in the real-browser recipe. This verifies named profile
identity after a page reload, failed profile selection, valid initial dimensions,
inherited defaults immediately after first configuration,
exact pinned-memory limits, generation across page changes, decoded PNG preview, download,
visible error dialogs, preview retention after invalid local input and desktop/mobile layout. It also
runs text → image → text, checks retained host state and stable instance identity,
disconnects/reconnects while text is suspended, and sends the next text turn to
verify on-demand restoration without a manual load. It is independent of
`CLUMSY_IMAGE_MODEL`, which enables still-image input to text chat.

### Stock Open WebUI Native image chat

Use the [Native image recipe](../docs/src/inference/openwebui.md#generate-and-edit-with-native-chat-tools)
with an isolated stock client data directory and existing cached models. The
bounded setup uses Open WebUI 0.13.4, Qwen3.5-0.8B with BF16 KV and an 8192-token
context, Native streaming tools at temperature zero, and the Qwen Image editing
preset at 512x512/40 steps. Keep Vision disabled, enable only the image builtin
category and chat Image feature, and remove explicit `tools` Custom Params.
Do not patch the client or attach user images to this tool-enabled chat.

Check the browser's saved messages and the actual provider requests separately:

1. Generate a simple image, edit its exact returned file URL, then edit the
   newest result. Require one completed function call, its matching successful
   textual result, one distinct saved PNG and a post-tool assistant reply per turn.
   Retrieve each file and confirm its dimensions and rendered preview; inspect
   the pixels separately from the model's confirmation.
2. Reload the saved conversation, then restart both services with the same
   client data directory and reconfigure Clumsy's image pipeline. Confirm that
   saved file IDs, URLs and call/result pairs survive without new image
   execution. Edit the retained latest result after reload.
3. Generate a second reference and explicitly request a two-image composition
   with both result URLs in order. Inspect the ordered multipart image parts
   reaching Clumsy and compare them with those saved PNGs; the model's URL
   arguments alone do not prove the byte handoff.
4. Connect the stock image provider directly to Clumsy. Observe a new edit job
   executing, click the actual chat **Stop** button, and require that same job
   to become cancelled and idle before test cleanup. Check the incomplete saved
   call and absence of an early-stopped image. Retry from the last completed
   reference in the same chat, then send an ordinary text-only follow-up.
5. Exercise one bounded rejection, such as a requested size above the configured
   pixel limit, and complete a valid edit in that same conversation. Preserve
   the original failure and distinguish model retries from provider errors.

Capture complete successful image HTTP transactions and stateless Responses
history with the stock `generate_image` / `edit_image` definitions. Retained
calls and results must stay paired and textual, without `input_image` parts or
duplicate execution. Any capture proxy must propagate disconnects in both
directions; a proxy-held request or runner teardown is not evidence that stock
Stop cancels image work. Stop all test-owned processes and verify released
listeners/device ownership afterward. These checks establish client integration,
not uploaded-image/tool support, arbitrary-model reliability or numerical parity.
