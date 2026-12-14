# Audio transcription

Whisper and native HF Qwen3-ASR transcribe one bounded WAV or WebM/Opus recording
through the same `transcribe` CLI and multipart audio API. Checkpoint metadata
selects the recognizer; the configured request alias does not select an
architecture. Both compute features, encoder states and greedy decoder output
on the selected device.

| Backend | Selected checkpoint | Input controls | Decoder |
| --- | --- | --- | --- |
| Whisper | `openai/whisper-tiny.en`, dense F32 | English; no context prompt | F32 full-prefix evaluation, at most 446 new tokens |
| Qwen3-ASR | `Qwen/Qwen3-ASR-0.6B-hf`, native BF16 | Automatic detection or a forced language from the 30-language processor set; optional context/hotwords | BF16 with request-owned paged KV, at most 512 new tokens |

Both default to 128 new tokens and accept at most 30 seconds of audio. ASR's
language controls do not establish that every language has been qualified.
Audio transcription has its own model configuration; Responses chat inputs
continue to accept only their documented text and still-image content.

`audio-io` is enabled in the default `clumsy-inference` build. It supplies the
CLI audio boundary and multipart HTTP adapter without Python or FFmpeg at runtime.
The native WebM/Opus decoder builds bundled libopus using a C compiler and CMake
3.16 or newer; its container and codec dependencies are enabled by `audio-io`.
See [Cargo features](../getting-started/features.md#transformer-and-inference)
and [current limitations](limitations.md) for the separate
model, backend and qualification boundaries.

Open WebUI can send its microphone recordings directly to this endpoint. See
[the microphone settings](openwebui.md#connect-the-microphone).

## Transcribe a file

Run from the workspace root with the repository's nightly toolchain:

```sh
cargo run --locked --release -p clumsy-inference -- \
  transcribe --model openai/whisper-tiny.en --audio ./speech.wav \
  --device cpu --max-new-tokens 128 --output json
```

For native HF Qwen3-ASR:

```sh
cargo run --locked --release -p clumsy-inference -- \
  transcribe --model Qwen/Qwen3-ASR-0.6B-hf --audio ./speech.wav \
  --device cpu --language th --prompt 'Clumsy Tensor' --output json
```

Omit `--language` for ASR language detection. Codes and full language names are
case-insensitive, for example `th` or `Thai`. `--prompt` supplies context/hotwords
through the checkpoint's template.

The first Hub resolution acquires the required checkpoint and processor assets
into the ordinary HF cache. A local checkpoint works through the same loader:

```sh
cargo run --locked --release -p clumsy-inference -- \
  transcribe --model ./models/whisper-tiny.en --audio ./speech.wav \
  --offline --output text
```

To select CUDA, build its backend and matching embedded images:

```sh
CLUMSY_DEVICE_LOCK=wait \
cargo run --locked --release -p clumsy-inference --features cuda,built-in -- \
  transcribe --model openai/whisper-tiny.en --audio ./speech.wav \
  --device 'cuda(0)' --output json
```

| CLI option | Default | Meaning |
| --- | --- | --- |
| `--model SOURCE` | Required | Local HF checkpoint directory/weight file or Hub repository ID |
| `--audio PATH` | Required | One local WAV or WebM/Opus file; no URL acquisition or stdin audio |
| `--device SELECTOR` | `cpu` | Explicit execution device, for example `cuda(0)` in a CUDA build |
| `--revision REVISION` | `main` | Hub branch, tag or commit |
| `--cache-dir PATH` | HF cache default | Override the Hub cache root |
| `--offline` | Off | Require the assets to exist locally or in cache |
| `--max-new-tokens N` | `128` | 1–512 for ASR or 1–446 for Whisper, also limited by the model context |
| `--language LANGUAGE` | Omitted | ASR detects language when omitted; otherwise use a supported code or full name. Whisper accepts English only |
| `--prompt TEXT` | Omitted | ASR context/hotwords, at most 4,096 UTF-8 bytes; unsupported by Whisper |
| `--output text\|json` | `text` | Output format on stdout; redirect stdout to save it |

JSON contains `text`, `tokens`, `finish_reason`, `duration_seconds` and a language
when available, described
under [Output](#output). Text output prints the transcript, and writes an explicit
`finish_reason=length` notice to stderr when the token bound is reached.
Handled loading or inference errors drain the opened device before the command
returns an error.

With default features disabled, add `audio-io` explicitly. For local files,
`--no-default-features --features audio-io,logforth` is sufficient for the CPU
adapter; Hub IDs additionally need `hf-hub`. A build without `audio-io` keeps an
explicit unavailable-feature CLI error and HTTP 501 responses.

## WAV contract

The CLI and HTTP route inspect the actual bytes and share the same bounded
decoders. WAV input retains the following contract:

| Property | Accepted input |
| --- | --- |
| Container | Little-endian RIFF/WAVE with one format chunk and one data chunk |
| Encoding | Signed PCM16 or IEEE F32 |
| Channels and rate | Mono, integer sample rate from 8,000 through 48,000 Hz |
| Source duration | Nonempty, at most 30 seconds at the source rate |
| Float values | Finite and within `[-1,1]` |
| Encoded WAV size | At most 5,825,536 bytes, including headers and ancillary chunks |

PCM16 converts to F32 by division by 32,768. Unknown RIFF chunks are skipped
within their validated extents. Duplicate chunks, truncated data, inconsistent
sample alignment/byte rate and trailing bytes outside the RIFF extent fail.
WAV codecs other than PCM16/F32, stereo WAV and WAV rates outside 8–48 kHz
are unsupported. WebM/Opus has the separate contract below.

Input at 16 kHz passes through unchanged. Other accepted rates use a CPU
Hann-windowed sinc filter to produce 16 kHz samples before model execution.
Filtering includes anti-aliasing, zero padding at the boundaries and explicit
saturation of filter overshoot to `[-1,1]`. The normalized sample count is
`ceil(source_samples * 16000 / source_rate)`, at most 480,000. This conversion
belongs to shared transcription ingress; a speech generator can retain its native output
rate. The implementation and filter constants are in
[the resampler](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/audio_input/resample.rs).

Whisper pads short audio to its fixed 30-second window. ASR pads waveforms
shorter than 0.5 seconds, then pads mel features to complete 100-frame chunks
while retaining the valid feature length. Both report the original input
duration after any codec trimming.

## WebM/Opus contract

WebM input contains exactly one unencrypted Opus audio track, with mono or stereo
channel mapping family zero. The decoder handles ordinary browser SimpleBlocks
and BlockGroups. Laced blocks, codec-state changes, video/additional tracks,
other codecs and other containers are rejected explicitly.

Opus decodes at its 48 kHz clock. The original input-rate hint does not change
that clock. The decoder applies OpusHead pre-skip and gain, validates any
container codec delay against the pre-skip, and removes declared discard padding
from the corresponding block. Stereo samples are averaged to mono before the
same native 16 kHz resampler used for WAV.

The nonempty decoded recording must be at most 30 seconds after codec trimming.
The decoder counts actual samples, preserves legitimate priming/final padding,
and rejects excess audio without truncation. Encoded input has the same
5,825,536-byte bound as WAV. Packet buffers, container elements and total decoded
work are bounded independently of declared duration metadata. See
[the native decoder](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/audio_input/webm.rs)
for these checks.

Use the same CLI with `--audio ./recording.webm`, or upload
`-F 'file=@./recording.webm;type=audio/webm'` to the multipart route.

## Configure the server

Start an idle server; no text model is required:

```sh
cargo run --locked --release -p clumsy-inference -- serve
```

Configure one speech source and its request alias:

```sh
curl --fail http://127.0.0.1:8000/api/audio/configuration \
  -H 'Content-Type: application/json' \
  -d '{
    "source": "openai/whisper-tiny.en",
    "model": "whisper",
    "device": "cpu",
    "max_new_tokens": 128
  }'
```

`POST /api/audio/configuration` accepts the following fields and rejects unknown
fields. Omitted fields use the listed defaults; the request replaces the complete
audio configuration rather than merging it with the previous one.

For Qwen3-ASR, use `"source":"Qwen/Qwen3-ASR-0.6B-hf"` and an explicit alias
such as `"model":"qwen-asr"` in the same request. Clients send that alias;
metadata in `source` determines the backend.

To serve a [Whisper decoder adapter](../models/whisper.md), include
`"decoder_adapter": "/models/whisper-lora"` in the Whisper configuration.
For a [Qwen3-ASR projector adapter](../models/qwen3-asr.md), use
`"projector_adapter": "/models/quilter-projector"` instead. Both take local
PEFT directories. To return to the base recognizer, post the same configuration
without the adapter field (or set it to `null`). The multipart request stays unchanged.

| Field | Default | Contract |
| --- | --- | --- |
| `source` | Required | Nonblank local path or Hub ID, at most 4,096 bytes |
| `model` | `"whisper"` | Nonblank request/model-list alias, at most 128 bytes |
| `device` | `"cpu"` | A compiled device selector, such as `"cuda(0)"` |
| `revision` | `"main"` | Nonblank Hub revision, at most 256 bytes |
| `cache_dir` | `null` | Optional Hub cache directory |
| `projector_adapter` | `null` | Qwen3-ASR only. Local PEFT directory targeting `model.multi_modal_projector.linear_2`. Both factor widths must fit the selected projector. |
| `decoder_adapter` | `null` | Whisper only. Local PEFT directory targeting `model.decoder.layers.N.encoder_attn.v_proj`. Layer indices and factor widths must fit the selected decoder. |
| `offline` | `false` | Disable Hub acquisition; require cached or local assets |
| `max_new_tokens` | `128` | 1–512 for ASR or 1–446 for Whisper, subject to model context; ASR also checks the actual audio/prompt/output extent per request |
| `max_samples` | `480000` | Integer from 1 through 480,000, checked after normalization to 16 kHz |
| `weight_budget` | `18446744073709551615` | Positive byte limit for resident physical weights |
| `workspace_bytes` | `0` | Extra device working storage declared beyond the known frontend/encoder/decoder tensors |
| `phase_memory` | `{}` | Managed-memory policy described below |

Resolution validates metadata, tokenizer and captured safetensors sources:
F32 for Whisper and BF16 for ASR.
It may download missing Hub files, but it creates no numerical execution device
and loads no weight payload onto a device. A successful configuration returns
HTTP 200 with audio status. Invalid replacement configuration preserves the
previous usable source and settings. Device opening and workload admission still
occur when a transcription reaches the FIFO head.

Audio settings live in the current server process; they do not use text/image
saved profiles. Configuration and clearing return 409 while inference is queued,
running or draining. Clear the source with:

```sh
curl --fail -X DELETE http://127.0.0.1:8000/api/audio/configuration
```

### Loading and cache behavior

Hub loading uses the normal `PretrainedOptions` path and pins required files to
the commit resolved for `config.json`, including architecture selection.
Required assets include model, generation and tokenizer configuration,
`tokenizer.json`, and `model.safetensors`. Whisper uses
`preprocessor_config.json`; ASR uses `processor_config.json` and
`chat_template.jinja`. A local HF directory or weight-file path also supports the
normal safetensors index with matching sidecars. Keep configured checkpoint
files immutable while the server retains their captured file generation.

The Whisper contract requires English-only generation metadata, the
matching tokenizer, an 80-mel/3,000-frame frontend and dense F32 model tensors.
GGUF, quantized weights, BF16 source conversion and portable chat bundles are
outside this loader's contract. The `ggml` feature does not change Whisper's
dtype or enable a decoder cache.

ASR requires the native HF `audio_config`/`text_config` layout, a 128-mel
processor and dense BF16 weights. Original `thinker.*` exports, forced-alignment
models, GGUF and quantized sources are unsupported. It uses the shared dense
Qwen decoder and request-owned BF16 paged KV. Capacity follows the actual prompt
and output budget, rounded to physical pages; it does not allocate the full
configured context. Neither backend retains audio or cache across requests.

### Memory policy

`phase_memory` accepts `host_bytes` and `pinned_bytes` as nullable byte limits,
and `device_headroom_bytes` as a byte reserve. Defaults are `null`, `null` and
`0`. An explicit zero host/pinned limit is a zero-byte budget. Pinned host
backing counts toward both the host and pinned-host limits. Byte extents must
fit the target's addressable range.

Admission includes resident weights, transfer staging, known frontend and
eager attention/decoder working storage, input PCM, coefficient and output
buffers, ASR prompt/audio embeddings and physical KV pages, and caller-declared
workspace. The server also charges retained text
state, managed artifacts/media and a conservative reservation for the bounded
transport population using the largest enabled ingress limit. These checks are
managed-backing snapshots, not a process RSS limit or a memory reservation.
`workspace_bytes: 0` adds no extra coverage for backend scratch; device headroom
can reserve additional capacity beyond declared allocations.

A rejected phase policy returns HTTP 503 with
`error.code = "memory_admission_failed"`. The latest job retains its structured
admission report. Other allocation and execution failures remain generation
errors. See [resource preflight](../models/resource-preflight.md).

## Multipart transcription API

The same handler is available at all three mounts:

- `POST /v1/audio/transcriptions`
- `POST /api/openai/audio/transcriptions`
- `POST /api/openai/v1/audio/transcriptions`

Send a multipart body with one WAV or WebM/Opus upload:

```sh
curl --fail http://127.0.0.1:8000/v1/audio/transcriptions \
  -F 'model=whisper' \
  -F 'file=@./speech.wav;type=audio/wav' \
  -F 'language=en' \
  -F 'temperature=0' \
  -F 'response_format=json'
```

| Field | Requirement |
| --- | --- |
| `model` | Required; exactly matches the configured audio alias |
| `file` | Required; one file under the [WAV contract](#wav-contract) or [WebM/Opus contract](#webmopus-contract) |
| `language` | Optional, 1–64 bytes when supplied; ASR supports codes/full names or detection when omitted. Whisper accepts English only |
| `prompt` | Optional ASR context/hotwords, at most 4,096 UTF-8 bytes; unsupported by Whisper |
| `temperature` | Optional; only zero, selecting greedy decoding |
| `response_format` | Optional; `json` by default, or `text` |

For a configured `qwen-asr` alias, send `model=qwen-asr` and optionally
`language=th` and `prompt=Clumsy Tensor`. Controls are validated against the
selected backend before text suspension or device opening.

Duplicate fields, unknown fields and file uploads in scalar fields fail.
Translation, timestamps, verbose JSON, streaming and extra sampling controls
are not accepted. There is no URL-fetching
form of `file`. The complete multipart body is limited to 5,891,072 bytes;
individual scalar fields are limited to 4,096 bytes, with the tighter alias
limit still enforced. The file limit remains 5,825,536 bytes.

The existing local HTTP policy applies: Host must be `localhost` or a literal
IP address, browser requests must use the same origin, and this route requires
`multipart/form-data` with a boundary. A JSON transcription body is rejected.
The server's [optional HTTP bearer key](serving.md#optional-http-bearer-key) also covers transcription.

### Output

A JSON response contains:

| Field | Meaning |
| --- | --- |
| `text` | Decoded transcript text |
| `language` | Canonical language name when available: English for Whisper, or ASR's forced/detected language; omitted when unavailable |
| `tokens` | Generated token IDs, excluding the complete input prompt and including EOS when emitted |
| `finish_reason` | `stop` when EOS is emitted; `length` when `max_new_tokens` is reached |
| `duration_seconds` | Original sample count divided by the source sample rate |
| `usage` | Standard duration usage: `{"type":"duration","seconds":...}` using that same source duration |
| `clumsy.request_id` | Server audio request ID |

`response_format=text` returns only the transcript as `text/plain; charset=utf-8`.
Both HTTP formats include `x-clumsy-finish-reason` and `x-request-id` headers.
Treat a `length` result as bounded partial output; it does not establish that
the complete recording was transcribed. No timestamps or segment records are
returned. Each request loads its own model. Whisper reuses the encoder keys and
values while evaluating each full decoder prefix with F32 eager attention; ASR prefills audio-conditioned
embeddings and appends tokens through request-owned BF16 KV. Neither route
supplies native decode replay, streaming output or cross-request audio state.
ASR parsing separates the language header and first `<asr_text>` delimiter
from transcript text.

## Status, FIFO and cancellation

`GET /api/status` includes `audio_transcription.configuration`, capabilities,
`busy`, loading progress and the latest job. The configured alias appears in
`GET /v1/models` and its equivalent mounts with
`capabilities.task = "audio_transcription"`. Audio configuration does not make
the text worker ready: `/health` still reflects text readiness. There is no
speech dashboard or persistent audio job store in this interface.

Status and model discovery expose the same selected-backend capabilities:
`architecture`, `languages`, `language_detection`, `prompt`, `dtype`,
`cached_decoding` and `max_new_tokens`, alongside shared audio limits.
These describe the implemented interface, not per-language accuracy results.

Text, image and audio requests share the existing bounded FIFO. Audio registers
its place and captures the selected logical text model before reading the body.
At the head it validates and decodes the audio, then releases the text numerical
worker before opening its own device. The selected cache mode controls whether
compatible completed text state is preserved. Text stays `released` after audio
finishes; the next text request reloads the captured worker and uses a compatible
saved checkpoint when available. See [FIFO model residency](serving.md#fifo-model-residency)
for cache-mode behavior. Invalid audio fails before suspending text.
The overall admission limit also bounds queued uploads;
when all slots are occupied, requests receive `429 server_busy`.

For an active request, obtain `audio_transcription.job.id` from status and cancel
it with an empty JSON object:

```sh
curl --fail http://127.0.0.1:8000/api/audio/AUDIO_REQUEST_ID/cancel \
  -H 'Content-Type: application/json' -d '{}'
```

The cancellation route returns the job status; the pending transcription returns
`400 request_cancelled`. An ID other than the latest recorded job returns 404;
cancelling an already completed latest job returns its unchanged status. Closing
the HTTP connection also cancels an active request or removes a queued request.
Cancellation does not preempt an executing CPU operation or GPU kernel. An independent worker
retains the admission permit while it drops request tensors, awaits accepted
weight-file I/O in its request-owned runtime scope, and drains the native
device, so the next FIFO job and configuration changes cannot race that cleanup.
`busy` remains true through draining. Failed and cancelled requests retain no
audio model or decoder state for the next request.

Implementation owners:
[CLI](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/transcribe.rs),
[shared audio ingress](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/audio_input.rs),
[recognizer selection](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/transcribe/backend.rs),
[HTTP adapter and cleanup owner](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/server/audio_transcription.rs),
[Whisper transcription](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/whisper/transcription.rs),
and [Qwen3-ASR transcription](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/qwen/qwen3_asr/transcription.rs).
