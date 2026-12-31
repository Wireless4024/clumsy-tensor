# Qwen3-TTS speech output

The Speech UI and `/v1/audio/speech` route generate bounded speech using
**CustomVoice presets** or saved **Base speaker prompts**. The UI can create a
reference with **1.7B VoiceDesign**, prepare it with **0.6B Base**, and save it for
later TTS. The `synthesize` CLI retains its stock CustomVoice preset workflow. The CLI and default HTTP response return
the codec's original **24 kHz, mono IEEE F32 WAV**. The HTTP route also supports
[incremental PCM16 audio](#streaming-audio), either raw or in standard speech SSE.
WAV preserves native F32 samples. An explicit `pcm` request converts only the
output encoding to signed 16-bit little-endian; synthesis remains F32 and neither
format is resampled or normalized. Whisper's [WAV ingress](audio-transcription.md) performs its own
conversion to 16 kHz when that speech is transcribed.

This integration has working seeded synthesis and short real CUDA roundtrip
evidence. Stock CPU/CUDA numerical differences remain in the unchanged strict
checks; consult the [model qualification limits](../models/qwen3-tts.md#qualification-boundary).
Saved voices use x-vector-only conditioning. Full ICL reference-code cloning,
compressed output, incremental text input and speech beyond the current
24-second cap remain separate capabilities.

For microphone input and read-aloud playback in Open WebUI, use the
[speech connection settings](openwebui.md#connect-speech-playback). Its TTS
connection points directly to this API and preserves native WAV in slim mode.

## CLI

Build a CUDA executable with its kernel images, then reuse it:

```sh
source tools/cuda-env.sh --gpu 0
cargo build --locked --release -p clumsy-inference \
  --features cuda,built-in,clumsy-transformer/cublaslt

target/release/clumsy-inference synthesize \
  --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --text 'Hello, this is a speech test.' --voice ryan --language english \
  --device cuda --max-frames 125 --seed 721 --output ./speech.wav

target/release/clumsy-inference transcribe \
  --model openai/whisper-tiny.en --audio ./speech.wav --device cuda \
  --max-new-tokens 64 --output json
```

Set the cuBLASLt library path as described in the [CUDA setup](../backends/cuda.md).
The default build enables `audio-io` and `hf-hub`; add them explicitly when
disabling default features. CPU needs no CUDA feature. Local bundles support
`--offline`; normal Hub options include `--revision` and `--cache-dir`.

`--output` creates a new file and rejects an existing path. Standard output is
JSON metadata: frames, samples, sample rate, duration, stop reason, resolved
native seed and elapsed synthesis time. WAV data is written to the selected file.

| Control | Default | Behavior |
| --- | --- | --- |
| `--max-frames` | 125 | Complete frames; 1–300, constrained by both model contexts |
| `--repetition-penalty` | 1.05 | Positive finite penalty on previous semantic IDs |
| `--temperature`, `--top-k`, `--top-p` | 0.9, 50, 1 | Semantic sampling policy |
| `--predictor-temperature`, `--predictor-top-k`, `--predictor-top-p` | 0.9, 50, 1 | Separate residual sampling policy |
| `--greedy` | false | Greedy selection for both stages |
| `--talker-greedy`, `--predictor-greedy` | false | Disable sampling for only the named stage |
| `--seed` | random | Replays native draws for identical logits/options; not PyTorch RNG parity |

Temperature must remain positive and finite in F32 when sampling. Top-k 0
disables that filter; a tied kth score retains all tied codes. Top-p is in [0,1];
zero retains at least one code. A top-p tie uses deterministic lower-ID retention.
One frame is 1,920 samples / 80 ms, so the maximum is 24 seconds and the default cap
is 10 seconds. EOS can end speech earlier. `stop` means EOS; `length` means the
requested complete-frame cap was reached, which can truncate the spoken text.

## Configure a server

Open **Speech → Configure** for the source roles. Acquire files in the
[Model library](model-library.md). Use a CustomVoice
source for named preset voices, a Base source for prepared voices, or Base plus
the 1.7B VoiceDesign source to design and save voices. Source fields accept
library aliases such as `@speech-base` and `@voice-designer` as well as explicit
Hub IDs and paths. Model families and role descriptions are searchable in
**Model library → Build support**. A Base-to-CustomVoice adapter enables stock
voices, not voice design. Remove it before configuring the designer.

Start `serve` without a text model, or use the existing text server. Configure
speech independently:

```sh
curl --fail http://127.0.0.1:8000/api/speech/configuration \
  -H 'Content-Type: application/json' \
  -d '{"profile":"qwen-presets","overrides":{
       "source":"Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
       "model":"qwen3-tts","device":"cuda(0)","max_frames":125}}'
```

Configuration resolves metadata and captured weight sources. It opens no
numerical device and materializes no model weights. Invalid replacement preserves
the previous configuration. Required source files remain immutable while retained.
Hub resolution can download missing assets; `offline: true` uses cached files only.

| Field | Default | Contract |
| --- | --- | --- |
| `source` | required | Explicit Base or CustomVoice Hub ID or local bundle/weight path, 1–4096 bytes |
| `adapter` | null | Local Base-to-CustomVoice PEFT directory; see the Cantonese example below |
| `designer_source` | null | Explicit VoiceDesign source; saving designs requires Base as `source` |
| `designer_revision` | `main` | Revision for the designer source |
| `model` | `qwen3-tts` | Request alias, 1–128 bytes |
| `device` | Discovered CUDA, then HIP, then CPU | Saved and explicit selectors take precedence |
| `revision` | `main` | Nonblank Hub revision, at most 256 bytes |
| `cache_dir` | null | Optional normal Hub cache location |
| `offline` | false | Use local/cached files only |
| `max_frames` | 125 | 1–300 and within paired codec context |
| `max_text_bytes` | 16384 | 1–16384 UTF-8 text bytes |
| `weight_budget` | 18446744073709551615 | Positive resident weight-byte limit, applied separately to generator/codec |
| `workspace_bytes` | 0 | Extra device workspace beyond declared tensors |
| `phase_memory` | {} | Nullable `host_bytes`/`pinned_bytes` caps and `device_headroom_bytes` reserve |

The request contains a bounded lowercase `profile` ID and an `overrides` object.
Omitted settings inherit that profile's saved defaults; unknown fields are
rejected. A new successful configuration saves its initial defaults. Later
`POST /api/speech/defaults` updates saved settings explicitly; configuring an
existing profile can apply temporary overrides. `POST /api/speech/resolve`
returns the merged settings, and `GET /api/speech/profiles` lists saved profiles.
Saved preferences can name a device from another build. Configuring speech
requires that backend to be compiled into the running server.
After a restart, select the profile and configure it again before synthesis.
Configuration/clearing returns 409 while inference or cleanup is active. Clear
with `DELETE /api/speech/configuration`.

For Cantonese, configure the **1.7B Base**, not the stock CustomVoice checkpoint.
Use the local directory of `jmtl/hk-cantonese-cc0-qwen3-tts` containing
`adapter_config.json`, `adapter_model.safetensors`, and `extra_tensors.safetensors`:

```sh
curl --fail http://127.0.0.1:8000/api/speech/configuration \
  --json '{"profile":"cantonese","overrides":{"source":"Qwen/Qwen3-TTS-12Hz-1.7B-Base","adapter":"/models/hk-cantonese-cc0-qwen3-tts","device":"cuda(0)"}}'
curl --fail http://127.0.0.1:8000/v1/audio/speech --output hello.wav \
  --json '{"model":"qwen3-tts","input":"你好呀！","voice":"hk_voice_343","clumsy":{"language":"chinese"}}'
```

The configured source offers the adapter's named presets (`hk_voice_343` and
`hk_voice_777` at revision `2d8c6efd`). Synthesis uses unmerged talker factors
and the supplied speaker rows, without writing a merged checkpoint or adapting
the code predictor or codec. This is not bitwise equivalence to a BF16 merge.
Set `"adapter":null` in the profile overrides to return to bare Base behavior.

`GET /api/status` reports `audio_speech`, including configuration, stock voices,
languages, current job, loading progress and memory admission. `GET /v1/models`
lists the configured alias with its speech capabilities. Text `/health` readiness
is independent of speech configuration.
Streaming jobs also report `streamed_samples` and `first_chunk_seconds`; the
latter measures the first chunk's enqueue time, not network arrival or playback.

## Design, preview and save a voice

Open **Speech → Configure** and enter or select a profile name. The common fields include
the source, device, model alias and optional Designer source. Clear **Use inherited
value** for each setting you want to supply explicitly:

- Base: `Qwen/Qwen3-TTS-12Hz-0.6B-Base`.
- Designer: `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`.
- Device: the desired compiled CPU/CUDA/HIP selector.
- Model alias: the exact name ordinary speech clients will send.

Choose **Activate profile**, then **Voice design**. Enter a voice description
and a short preview sentence, select a language and optionally a seed, and generate
a preview. Listen before assigning a display name and stable lowercase voice ID.
**Save and use voice** prepares the Base speaker embedding and publishes the complete voice directory.
The saved voice then appears in the ordinary speech selector for new text.
Progress and cancellation use the speech job owner and shared inference queue.

The equivalent management API is:

```sh
curl --fail http://127.0.0.1:8000/api/speech/configuration \
  -H 'Content-Type: application/json' \
  -d '{"profile":"qwen-voices","overrides":{
       "source":"Qwen/Qwen3-TTS-12Hz-0.6B-Base",
       "designer_source":"Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
       "model":"qwen3-tts","device":"cuda(0)","max_frames":125}}'

curl --fail http://127.0.0.1:8000/api/speech/design \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello. It is good to meet you.",
       "instructions":"A warm, calm adult voice with clear diction.",
       "language":"english","seed":721}' \
  --dump-header preview.headers --output preview.wav
```

Read `X-Clumsy-Preview-Id` from the successful preview response, then save it:

```sh
curl --fail http://127.0.0.1:8000/api/speech/voices \
  -H 'Content-Type: application/json' \
  -d '{"preview_id":"PREVIEW_ID","id":"calm-guide","name":"Calm guide"}'
```

`GET /api/speech/voices` lists metadata and compatibility with the configured Base.
The server retains one accepted preview until replaced, saved or cleared; preview
IDs are process-local. Saved voices survive restart. Existing voice IDs are
immutable; choose another ID to save a different design.

Under the normal profile root, each voice lives at
`speech/<profile>/voices/<voice-id>/`, beside `speech/<profile>/speech.json`.
The directory contains `voice.json`, `reference.wav` and `prompt.safetensors`.
The manifest records description, preview text/language/seed, both resolved model
identities and the prepared embedding format. Model weights stay in their normal
source/cache. The default root is `$XDG_CONFIG_HOME/clumsy-inference/profiles`, or
`$HOME/.config/clumsy-inference/profiles`; `--profiles-dir` overrides it.
`--no-profile` permits disposable configuration and previews but disables saving.

The saved embedding is bound to its Base source. A Hub source uses its resolved
commit; a local source uses its canonical path and the lengths and modification
times of the config and generator shards, independent of the requested Hub revision.
A mismatch is rejected before healthy text residency is released. Changing the
designer alone does not invalidate an already prepared Base voice. X-vector-only mode does not reproduce
all prosody or delivery of the reference; listen to both the preview and a saved
voice reading different text. The reference WAV is retained for future preparation.

## Speech request

The WAV and streaming examples below use `ryan` from the earlier CustomVoice
configuration. If the Base workflow above is active, use `"voice":"calm-guide"`
instead, with the exact model alias configured for that profile.

```sh
curl --fail http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -H 'X-Clumsy-Options: {"language":"english","seed":721}' \
  -d '{"model":"qwen3-tts","input":"Hello, this is a speech test.",
       "voice":"ryan","response_format":"wav"}' \
  --output speech.wav
```

The route also exists at `/api/openai/audio/speech` and
`/api/openai/v1/audio/speech`. Standard fields are `model`, `input`, `voice`,
optional `response_format` (`wav` or `pcm`, default `wav`), `stream_format`
(`audio` or `sse`, default `audio`) and `speed` (only 1). Model names must match
the configured alias exactly; names such as `gpt-4o-mini-tts` are never remapped.
The JSON body is bounded to 128 KiB. A blank/oversized input, unknown or incompatible voice
or language, or an over-context prompt is rejected before text residency changes.

Native controls can be sent as a JSON object in `X-Clumsy-Options` using stock
clients' per-request headers. The existing `clumsy` body object accepts the same
controls; send only one of these locations. The header is limited to one value
of at most 4096 bytes and rejects unknown fields. Controls are:

| Fields | Default |
| --- | --- |
| `language` | `english`; `auto` also supported |
| `max_frames` | Configured cap; request may lower it |
| `repetition_penalty` | 1.05 |
| `do_sample`, `temperature`, `top_k`, `top_p` | true, 0.9, 50, 1 |
| `predictor_do_sample`, `predictor_temperature`, `predictor_top_k`, `predictor_top_p` | true, 0.9, 50, 1 |
| `seed` | Random native seed |
| `chunk_frames` | Streaming only: 4, accepted range 1–16; rejected for WAV |

For WAV, the success body is binary `audio/wav`. Headers include `x-request-id`,
`x-clumsy-finish-reason`, `x-clumsy-sample-rate` and `x-clumsy-seed`.
No JSON envelope or base64 encoding surrounds the WAV. Both stages can be made
greedy by setting their `do_sample` fields to false.

## Streaming audio

The supported combinations use OpenAI's separate audio encoding and transport
fields. The complete text remains one request.

| `response_format` | `stream_format` | Body |
| --- | --- | --- |
| `wav` or omitted | `audio` or omitted | Completed native F32 WAV with final RIFF/data lengths |
| `pcm` | `audio` or omitted | Incremental mono 24 kHz signed PCM16, no header |
| `pcm` | `sse` | Incremental PCM16 in standard speech SSE |
| `wav` | `sse` | Rejected |

Unsupported formats, including `response_format: "sse"`, are rejected. PCM follows
[OpenAI's documented 24 kHz signed 16-bit little-endian encoding](https://developers.openai.com/api/docs/guides/text-to-speech).
Conversion rounds `sample * 32768` to the nearest integer, with half values away
from zero, then saturates to [-32768, 32767]. The WAV path keeps the original bits.

```sh
curl --fail --no-buffer http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -H 'X-Clumsy-Options: {"language":"english","seed":721,"chunk_frames":4}' \
  -d '{"model":"qwen3-tts","input":"Hello, this is a speech test.",
       "voice":"ryan","response_format":"pcm","stream_format":"sse"}'
```

For raw PCM, use `stream_format: "audio"` and `--output speech.pcm`. Its content
type is `application/octet-stream`; SSE uses `text/event-stream`. Both expose
`x-request-id`, `x-clumsy-sample-rate: 24000` and
`x-clumsy-audio-format: pcm_s16le` after FIFO admission. A request waiting for its
turn has not received streaming headers.

| SSE event | JSON `data` |
| --- | --- |
| `speech.audio.delta` | `{"type":"speech.audio.delta","audio":"<base64 PCM16>"}` |
| `speech.audio.done` | `{"type":"speech.audio.done","usage":{"input_tokens":…, "output_tokens":…, "total_tokens":…}}` |

Decode each audio payload from base64 and append its two-byte little-endian
samples in arrival order. There is no WAV header. One codec frame contains 1,920
samples (80 ms); the default four-frame chunk contains 7,680 samples (320 ms,
15,360 PCM bytes). These durations do not promise first-chunk latency. The last
chunk may be shorter.

Usage counts actual Qwen talker conditioning positions as input and generated
codec IDs as output: sixteen IDs per complete frame plus EOS if generated.
Total is their sum. These are local model counts, not OpenAI billing estimates.
The completed event is sent only after successful generation and cleanup.

Require `speech.audio.done` for SSE success. A failed or cancelled stream aborts
its HTTP body; it does not emit a custom speech error event or successful
chunked terminator. A client read error means any saved audio is incomplete.
An HTTP 200 or a bare EOF without the done event does not establish SSE success.
Cancellation cannot retract already delivered audio. Streaming finish reason,
seed, frame count and failure details remain in `audio_speech.job` status rather
than custom protocol fields.

The server bounds queued audio and charges serialized buffers until their last
HTTP owner drops. It pauses generation when the consumer falls behind. If a send
cannot obtain capacity for 30 seconds, the request fails and releases model and
device ownership after cleanup. Successful generation releases inference
admission before the terminal event is consumed.

The [stock Rust client example](openai-clients.md#speech) consumes typed speech SSE
without a fork and checks for the done event. Its buffered `.create()` method
also handles WAV and raw PCM; it has no public incremental raw-byte helper.

Open WebUI 0.13.4's OpenAI speech adapter buffers the provider response in its
cache. Keep its `response_format: "wav"` setting. Selecting SSE there does not
enable progressive playback.

## Queue, cancellation and memory

Speech uses the shared [FIFO](serving.md#fifo-model-residency). A valid request
suspends the current text model under the selected cache mode, which controls
whether compatible completed text state is preserved. Offline synthesis runs BF16
generation, releases it, then loads the F32 codec. Streaming admits both speech
components together and retains bounded codec history while producing chunks.
Text reloads on its next admitted request and uses a compatible saved checkpoint
when available. This does not enable unrelated
models to execute simultaneously.

Cancel an active job with `POST /api/speech/{request_id}/cancel` and `{}`.
Read the running ID from `audio_speech.job.id` in `/api/status`; the success
WAV response's `x-request-id` arrives after synthesis completes. Streaming
exposes the ID in its headers.
Disconnect also signals cancellation. The owned worker drains accepted file I/O,
synchronizes its numerical device, and releases all model/cache owners before
releasing inference admission. WAV errors/cancellation return no partial audio;
streaming failures abort the HTTP body after any already delivered chunks.

The memory plan includes physical resident weights, KV, bounded attention and
codec work, selection/rotary buffers, temporary pinned transfers, PCM readback,
retained text/artifacts/media, bounded ingress and pending output. Pinned
bytes count toward both host and pinned limits. These are declared managed
backings, not total process RSS, allocator/registration overhead or a reservation
against external GPU users. Before streaming headers, memory rejection returns
503 with `memory_admission_failed`; after headers it aborts the HTTP body.
The detailed report remains in job status.

WAV encoding and PCM release finish before the FIFO permit is released. A
separate byte owner keeps output charged until the final HTTP buffer reference
is gone. Outstanding reservations are bounded by server request capacity times
2,304,056 bytes; another speech request returns 429 `speech_output_busy` if that
bound is occupied. Later text, image and Whisper admissions include those bytes.
Streaming reserves 121,856 bytes at the default four-frame chunk size, or
382,976 bytes at sixteen frames, for its bounded output buffers and encoding
scratch. Retaining a final byte clone or slice retains that reservation, but
does not retain model/device ownership after the worker finishes.
