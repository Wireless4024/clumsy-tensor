# Stock OpenAI clients

Clumsy serves a bounded OpenAI-compatible API subset. Point an ordinary client
at `http://127.0.0.1:8000/v1` and use the exact model alias returned by `/models`.
The `/api/openai` and `/api/openai/v1` bases expose the same handlers. The local
server accepts the SDK placeholder `local` unless you configure an
[HTTP bearer key](serving.md#optional-http-bearer-key). For a protected
server, use its key as the SDK's API key. The Rust example below reads it
from `CLUMSY_INFERENCE_API_KEY` in the client environment.

Model selection is explicit. A request for `gpt-4o-mini-tts`, for example, does
not select Qwen3-TTS. Configure a local alias and send that alias. Unsupported
options return errors rather than being silently reinterpreted.

## Rust with async-openai

The runnable [openai_client example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/examples/openai_client.rs)
uses the unmodified **async-openai 0.43.0** crate with typed builders, responses
and streams. It requires no BYOT feature, fork or custom HTTP client. Upstream
references are the [release source](https://github.com/64bit/async-openai/tree/async-openai-v0.43.0)
and [request-options trait](https://github.com/64bit/async-openai/blob/async-openai-v0.43.0/async-openai/src/traits.rs).

```sh
cargo build --locked --release -p clumsy-inference \
  --features openai-client --example openai_client

target/release/examples/openai_client \
  --base-url http://127.0.0.1:8000/v1 models
```

Start and configure the server separately using the [serving](serving.md),
[image](image-generation.md), [Whisper](audio-transcription.md) and
[speech](audio-speech.md) guides. The example does not load or swap models.

| Endpoint | Stock method | Supported example |
| --- | --- | --- |
| `GET /models` | `models().list()` | Typed model list |
| `POST /responses` | `responses().create()` / `create_stream()` | Text, optional initial image, Responses SSE |
| `POST /chat/completions` | `chat().create()` / `create_stream()` | Text JSON/SSE and streamed usage |
| `POST /responses/compact` | `responses().compact()` | Compact completed text history |
| `POST /images/generations` | `images().generate()` | One base64 PNG |
| `POST /images/edits` | `images().edit()` | Multipart references, one base64 PNG |
| `POST /audio/transcriptions` | `audio().transcription().create()` / `create_raw()` | JSON with duration usage / plain text |
| `POST /audio/speech` | `audio().speech().create()` | Completed WAV or buffered raw PCM |
| `POST /audio/speech` | `audio().speech().create_stream()` | Standard PCM speech SSE |

### Native controls through headers

`X-Clumsy-Options` carries one endpoint-specific JSON object, at most 4096 bytes.
Stock SDKs already expose per-request headers. Unknown fields, duplicate headers
and conflicting explicit values fail before generation.

| Endpoint | Header controls |
| --- | --- |
| Responses / Chat Completions | `seed`, `thinking_budget`, `answer_reserve_tokens` |
| Image generation / editing | `seed`, `steps` |
| Speech | The [native speech controls](audio-speech.md#speech-request), including language, sampling, frame cap and chunk size |

For text and images, a body value and header value must agree when both are
present. Speech accepts the header or its native `clumsy` body object, not both.
Compaction, models and transcription have no header controls in this subset.
The header cannot select another model or change server admission policy.

```rust
use async_openai::traits::RequestOptionsBuilder;

let responses = client.responses()
    .header("x-clumsy-options", r#"{"thinking_budget":128}"#)?;
let response = responses.create(request).await?;

// Retain the audio group and attach options to the final speech subgroup.
let audio = client.audio();
let speech = audio.speech()
    .header("x-clumsy-options", r#"{"language":"english","seed":721}"#)?;
```

In Python, the corresponding standard escape hatch is
`extra_headers={"X-Clumsy-Options": '{"thinking_budget":128}'}`. Ordinary supported
fields continue to use normal SDK arguments.

### Text and vision

```sh
target/release/examples/openai_client responses \
  --model local-chat --prompt 'Explain what a KV cache does.' --max-tokens 128

target/release/examples/openai_client chat \
  --model local-chat --prompt 'Explain what a KV cache does.' --stream

target/release/examples/openai_client \
  --options '{"thinking_budget":128,"answer_reserve_tokens":64}' \
  responses --model local-chat --prompt 'What is 17 multiplied by 23?' \
  --max-tokens 512 --stream

target/release/examples/openai_client responses \
  --model local-vision --prompt 'Describe the picture.' --image ./reference.png
```

The optional image is converted to a data URL with stock input types. It requires
an image-enabled model and follows the [existing vision limits](images.md).
Chat Completions uses the same execution path; it emits answer text, separate
reasoning content, token usage and [client function calls](responses.md#client-function-calling).
Use Responses for separate reasoning events and server-owned tools.
The client checks for a terminal event/finish reason rather than treating every
EOF as success. A token-limited answer remains explicitly incomplete/`length`.

### Compact completed history

```sh
target/release/examples/openai_client compact --model local-chat \
  --user "$(cat ./completed-user-turn.txt)" \
  --assistant "$(cat ./completed-assistant-turn.txt)"
```

Supply the two completed turns from saved UTF-8 text files. History must be long
enough to shorten usefully; a short exchange can return `compaction_not_useful`.
Compaction also requires a server context and compaction allowance large enough
for the handover template. It produces a lossy assistant summary. Keep the next user
message locally and append it after the compacted output. This completed-history
shape is compatible with the SDK's typed `CompactResource` output. The local
API can also return a pending user message, which that SDK output enum cannot
represent; the example avoids that shape. There is no encrypted hosted-OpenAI
compaction state. See [compaction](sessions.md#terminal-handover-compaction-and-shared-kv-pages).

### Images

```sh
target/release/examples/openai_client --options '{"seed":2026,"steps":40}' \
  image --model qwen-image-2.1 --prompt 'A red cube on a blue table.' \
  --size 512x512 --output ./generated.png

target/release/examples/openai_client --options '{"seed":2026,"steps":40}' \
  image --model qwen-image-2.1 --prompt 'Put the object from the first image in the second scene.' \
  --reference ./object.png --reference ./scene.png \
  --size 512x512 --output ./edited.png
```

The example selects `ImageModel::Other(alias)`, `ImageSize::Other(size)`, PNG and
base64 explicitly. Repeated references use the stock SDK's multipart `image[]`
support. Editing requires the [complete edit sources](image-generation.md#edit-reference-images),
including vision and the VAE encoder, and accepts up to four references under
the server's bounds. The example decodes the returned base64 and saves one PNG.

### Transcription

```sh
target/release/examples/openai_client transcribe \
  --model whisper-tiny-en --file ./speech.wav

target/release/examples/openai_client transcribe \
  --model whisper-tiny-en --file ./speech.wav --text
```

JSON contains text and standard duration usage. The text response uses the SDK's
`create_raw()` method. Multipart files from this client need no explicit per-part
MIME type; ingress validates their bytes. Supported WAV/WebM input still follows
the [audio ingress limits](audio-transcription.md).

### Speech

```sh
target/release/examples/openai_client --options '{"language":"english","seed":721}' \
  speech --model qwen3-tts --voice ryan --input 'Hello from the local server.' \
  --format wav --output ./speech.wav

target/release/examples/openai_client --options '{"language":"english","seed":721,"chunk_frames":4}' \
  speech --model qwen3-tts --voice ryan --input 'Hello from the local server.' \
  --format pcm --stream --output ./speech.pcm
```

WAV retains native mono 24 kHz F32 samples. PCM is mono 24 kHz signed 16-bit
little-endian, without a WAV header. `--stream` selects `response_format: "pcm"`
and `stream_format: "sse"`; each typed `SpeechAudioDelta` is decoded and written
immediately. `SpeechAudioDone` supplies usage. No custom event parser is needed.
The example rejects EOF without that done event and propagates client errors;
on failure the output file may contain incomplete audio.

Without `--stream`, the SDK's `.create()` buffers the response, including raw
PCM. The server streams raw PCM, but async-openai 0.43.0 has no public incremental
raw-byte helper. Use its stock PCM SSE method for incremental consumption.
Its internal SSE reader queue is unbounded; server backpressure bounds do not
guarantee bounded buffering inside every client. Consume deltas promptly.

WAV-over-SSE, compressed output, cloning and incremental text input are outside
this subset. Open WebUI should continue requesting WAV. See the
[speech wire contract](audio-speech.md#streaming-audio) for usage semantics,
cancellation and output encoding.
