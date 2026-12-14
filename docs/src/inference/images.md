# Still-image chat

Qwen3.5 and causal Gemma4 E2B can load their paired image processor, vision tower
and language projector through the ordinary model loader. Image loading is an
explicit choice. A text load does not declare visual weights or acquire processor
assets. Both components use the same resident placement and capacity preflight.

## Load a model

Build the optional `image-io` feature for PNG, JPEG and WebP input. For example,
with a prepared local checkpoint and the CUDA build prerequisites:

```sh
source tools/cuda-env.sh
cargo run --locked --release -p clumsy-inference \
  --features built-in,cuda,clumsy-transformer/cublaslt,image-io -- \
  serve /mnt/models/Qwen3.5-0.8B --images --device 'cuda(0)' \
  --kv-format bf16 --max-seq-len 2048 --prefill-chunk-size 128
```

Use the same executable and options with a causal Gemma4 E2B checkpoint. CPU
uses `--device cpu`; it needs no CUDA feature. These image paths keep their
weights resident on one device and use eager execution. Dense BF16 visual
weights are supported; visual Q8, streamed visual weights, video and audio are
outside this path.

Image conversations currently require BF16 KV state. Automatic KV selection
chooses BF16 for image-enabled loads; an explicit FP8, Q8 or TurboQuant choice
is rejected before loading weights. If a saved profile selects one of those
formats, open **Customize → Advanced settings** and use **Use automatic** for KV
format, or clear **Use inherited value** and select BF16. This permits complete host
checkpoints for templates that rewrite earlier assistant delimiters. Text-only loads retain
their ordinary KV selection policy.

In **Models → Text models**, select the model, open **Customize**, clear **Use
inherited value** for **Load image input**, then enable it and load. Open **Chat**
to attach an image. The management API accepts the equivalent top-level field:

```json
{
  "model": "/mnt/models/Qwen3.5-0.8B",
  "images": true,
  "overrides": {
    "device": "cuda(0)",
    "kv_format": "bf16",
    "max_seq_len": 2048,
    "lanes": 1
  }
}
```

`images` is an explicit option for this load, not a saved profile preference.
The admitted instance reports `configuration.capabilities.image_input`; the
composer uses that fact to enable attachments. The `image_io` build capability
is reported separately. Checkpoint support does not imply that a text-only
loaded instance owns a vision tower.

## Send an image and follow up

Create a new named session, then use **Attach image**. A turn can contain an
image without accompanying text. The preview can be removed before submission.
After a successful first response, later turns use ordinary text. History keeps
the image preview when the session is reselected or the page is reloaded.

The named-session `input` accepts a string or ordered parts:

```json
{
  "input": [
    {"type": "input_text", "text": "Describe the foreground."},
    {"type": "input_image", "image_url": "data:image/png;base64,..."},
    {"type": "input_text", "text": "Mention its colors."}
  ],
  "max_output_tokens": 128,
  "stream": true
}
```

Send this to `POST /api/sessions/SESSION_ID/responses`. A subsequent request
such as `{"input":"What is behind it?","stream":true}` retains the image.
Parts retain their order through the checkpoint's chat template. Family-owned
preparation expands the actual image placeholders to the planned feature rows;
the service does not construct family-specific prompts.

All three [Responses mounts](responses.md) accept the same parts inside a user
message's `content`. Those requests remain stateless: clients resend the complete
image-bearing history. Use named sessions for retained image features and
numerical continuation. Responses image parts also accept `"detail":"auto"`;
omitting it or using null selects the same model-owned preprocessing. Explicit
`low` and `high` presets are unsupported. The [Open WebUI connection](openwebui.md#attach-an-image-for-chat)
uses this stateless path and stores the uploaded image with its conversation.

Only one image in the initial user turn is supported. A later attachment, a
second image, images in assistant messages, remote URLs and file references fail
explicitly. `image_url` must be a base64 PNG/JPEG/WebP data URL. Detail presets
and image editing are not implemented. [Direct image generation](image-generation.md)
uses a separate endpoint and **Images**.

## Retained continuation

A completed image session may retain one generator lane containing attention,
recurrent/windowed state and its prepared image context. The next text turn
first tries the complete committed token prefix. With `--cache-mode host`, it can instead restore an
earlier, exact checkpoint when the template rewrites the assistant preamble or
trims earlier text. The stable boundary comes from the checkpoint's own chat
template with its generation prompt disabled, and must still match the expanded
image-bearing prompt exactly. The final sampled token is not yet committed;
the actual rendered assistant boundary and next turn supply the suffix to append.

In host mode each retained lane can own one stable checkpoint containing the
complete numerical state. Image-enabled serving defaults to Host mode with a combined 256 MiB
host payload limit per instance, adjustable with `--max-host-bytes`, outside the
source-image reservation below. Library callers select `CacheMode::Host` and
set `DecoderConfig::max_host_bytes` to `CacheBudget::Bytes(n)` for an explicit
limit. The library API retains its Resident default,
which creates no host checkpoint.
If the host budget cannot
hold a checkpoint, capturing it is skipped;
complete-lane reuse remains available when its prefix matches.

Retained lanes form an evictable cache bounded by `--lanes` and the shared resident
byte pool. Idle conversations
do not prevent other requests from running. An evicted handle, or a prompt that
matches neither retained prefix, rebuilds using saved immutable image features and
reports zero cached input tokens. It does not rerun the visual encoder while
those features belong to the current loaded instance. Positive
`cached_tokens` counts only positions actually skipped by numerical execution;
`vision_passes` in request metrics counts visual encoding for that operation.

Image histories never enter the shared token-only prefix index. Two images with
identical placeholder IDs cannot acquire each other's retained condition.

Cancellation leaves the committed transcript and image intact. A continuation
checks out its optional numerical cache destructively; a failed turn can
invalidate that cache, and a retry rebuilds it. Provisional results remain owned
until session publication or cleanup, including failures after the terminal
token. Session deletion releases the context and media. Model retirement drops
that instance's contexts/features while preserving the source image and logical
history; another compatible image-enabled load re-encodes the source.

Image-session compaction is unsupported. Effective automatic compaction is
disabled for these sessions, while their saved preference is retained. When the
token context is full, start a new conversation or load a larger supported
context. The fixed limits of 64 completed turns and 1 MiB of retained text require
a new conversation. A text-only loaded model rejects an image-bearing session.

## Request bounds

| Resource | Limit |
| --- | --- |
| Images per conversation | One, in its initial turn |
| Encoded image bytes | 4 MiB |
| Individual decoded RGB/codec output | 16 MiB |
| Width or height | 8192 pixels |
| Image-capable generation body | 8 MiB |
| Conversation text, instructions and management bodies | Existing 1 MiB limits |
| Retained data URL plus RGB owners, including pending turns | 128 MiB per process |
| Retained numerical checkpoint tensor payload | 256 MiB per loaded instance |
| Aggregate image patch rows per request | 4096 |
| Processor output buffers per request | 64 MiB |
| Expanded prompt | Must leave at least one output position |

The checkpoint's processor retains its own geometry and image-token budget.
Requests exceeding a bound fail; the service does not silently change processor
settings. Gemma's rectangular images can produce fewer visual rows than its
configured soft-token maximum.

The worker serializes visual encoding with model execution. Resident weights
and configured decoder state share the ordinary load preflight. The request
bounds above account for particular inputs and outputs; they are not a complete
activation-peak estimate or a global memory reservation. Tiled visual attention
does not allocate a quadratic score matrix. Codec scratch, activations,
projected-feature retention, allocator overhead and unrelated device users
remain separate from the listed buffer limits.

## Portable image bundles

Add `--images` to ordinary export to include the declared visual weights,
projector, immutable numerical constants and exact processor JSON:

```sh
cargo run --locked --release -p clumsy-inference -- \
  export /mnt/models/Qwen3.5-0.8B ./qwen-image-chat.safetensors --images --offline
```

Load the resulting bundle with `serve ./qwen-image-chat.safetensors --images` in
an `image-io` build. The processor metadata is authoritative on native reload.
For quantized text projections in an image bundle, add
`--quantize-weight q8_0` with the `ggml` feature enabled. This uses GGML Q8_0
while retaining the dense visual tower and projector.

Text-only export contains only its declared text component and does not claim
to be a complete visual bundle. Text projection quantization keeps visual
weights and protected constants unchanged; a complete mixed-precision image
quality qualification is separate from dense image support.

Library callers select `ModelLoadOptions::images` and obtain `image_input()`
from the Auto model or generator. Its `plan`, `encode` and `prepare` phases allow
early admission and explicit reuse of immutable `EncodedImage` features.
`ChatTokenizer::render_structured` supplies ordered text/image markers without
owning pixels. See [native image models](../models/transformers.md#native-vision-encoders)
and [prepared lane ownership](../models/decoding.md#prepared-prompt-ownership).
