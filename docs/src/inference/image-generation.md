# Direct image generation and editing

The server exposes a bounded subset of the
[OpenAI Images API](https://developers.openai.com/api/reference/resources/images)
using the existing [Qwen-Image 2.1 pipeline](../models/image-pipeline.md).
It produces one RGBA PNG from a prompt and a seed, optionally conditioned on
ordered uploaded references. The dashboard's **Images**
view provides prompt-only generation, phase/step progress, cancellation,
preview and download. It works without a chat session. Submit reference edits
through the multipart endpoint below or
[Open WebUI's Images playground](openwebui.md#edit-reference-images).
For generated-file editing inside a saved conversation, stock
[Open WebUI Native image functions](openwebui.md#generate-and-edit-with-native-chat-tools)
use these same image endpoints and return textual file references to the chat model.

This direct interface lets you keep chatting on a separate GPU.
The [Responses image tool](responses.md#image-generation-tool) provides
model-selected prompt-only generation. Reference/edit inputs through that tool,
masks and batch generation are unsupported. Seeded CPU/CUDA fixtures exercise the serial pipeline
and compare stock GGUF layouts with the same weights in native archives. Those
checks do not establish trained image quality or memory capacity for arbitrary
resolutions. The existing numerical qualification limits remain recorded in the
pipeline documentation. Reference editing adds visual and VAE encoding;
its reference-parity diagnostics remain separate from successful API transport.
The interface does not establish trained edit quality or new performance guarantees.

## Start and configure

Build with `image-io`. For the native CUDA executable:

```sh
cargo run --release --locked -p clumsy-inference --no-default-features \
  --features built-in,cuda,clumsy-transformer/cublaslt,image-io,ggml,logforth,hf-hub \
  -- serve --listen 127.0.0.1:8080
```

Use the normal [native setup](../backends/cuda.md) for the CUDA libraries and
kernel images. CPU execution can use `--no-default-features --features image-io,ggml`.
An executable without `image-io` reports execution unavailable and returns
HTTP 501 from image execution routes. Profile resolution and saved preferences
remain available. Recipe acquisition requires `hf-hub`.

For a first setup, open **Models → Image models** and choose a built-in
Qwen-Image-2.1 recipe: the Q8 generation recipe, the separate Q8 editing recipe,
or the Q4_K_M Turbo recipe. Its pinned download plan supplies matching
processor/tokenizer, component configuration, scheduler and weight files.
Download the recipe's assets, then **Use this model**. The recipe's readiness
state distinguishes missing downloads from a build that lacks a required loader.

For existing files, choose a local profile. Its common fields show
the device and five component paths; **Advanced settings** contains the model alias
and workload limits. For a built-in recipe, the common fields instead show device,
maximum pixels and maximum steps. Clear a field's **Use inherited value** checkbox to
set an explicit value in the configuration form. **Save defaults** persists those
preferences; **Use this model**
validates and activates them, then opens **Images** to enter a prompt
and generate an image. The selected device appears beside that action, and the
Images view shows the active profile and device separately from
the draft being edited in Models. The original flat local configuration API remains
available for scripts:

```sh
curl http://127.0.0.1:8080/api/images/configuration \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen-image-2.1",
    "processor": "/models/qwen-image/processor",
    "text_encoder": "/models/qwen-image/text_encoder",
    "transformer": "/models/qwen-image/transformer",
    "decoder": "/models/qwen-image/vae-bf16.safetensors",
    "scheduler": "/models/qwen-image/scheduler",
    "device": "cuda(0)"
  }'
```

These are paths on the server, not uploads or Hub repository names. The decoder
accepts a dense BF16 directory or an artifact created by
[VAE preparation](../models/image-decoding.md#loading-and-arithmetic).
Alternatively, supply its original configuration and a separate BF16 weight file
as described below. Original F32 VAE weights must be prepared explicitly. Configuration validates
metadata and opens a device; it does not load a heavy model. The flat endpoint
sets process-local configuration. Named profiles below retain settings across
restarts; select and configure one again when starting a new server.

Each generation reopens and validates the configured locations, then captures
file-backed sources for that request. Keep those files immutable during the
request. This lets the pipeline charge the current retained host backing and
release every heavy component between phases. It does not retain a resident
image model between requests.

Optional `text_encoder_weights`, `transformer_weights` and `decoder_weights`
select each component's weight file independently. With an override, the
corresponding component path supplies only `config.json` or the path to that
JSON file; no original weight archive is opened or required. Encoder and DiT
sources accept native exports and supported GGUF layouts with `ggml`. The VAE
source must remain dense BF16. Configurations and weights must describe the same
component. Without an override, the DiT and VAE search their directory for
`diffusion_pytorch_model.safetensors` before `model.safetensors`, preferring the
`.index.json` file for each name. The DiT checks for GGUF only after safetensors.
A standalone prepared VAE file supplies both its weights and its embedded config.

### Reuse files from ComfyUI

Keep existing files in their current server directories and select them through
the source picker, or use a downloaded Library alias. The
[ComfyUI Qwen-Image-2.1 guide](https://docs.comfy.org/tutorials/image/qwen/qwen-image-2-1)
groups weights by their role. Those roles map to Clumsy as follows:

| ComfyUI location | Clumsy weight or adapter field | Matching metadata |
| --- | --- | --- |
| `models/diffusion_models/` (legacy `models/unet/`) | **Denoiser weights** (`transformer_weights`) | **Denoiser configuration** (`transformer`): matching `config.json` or component directory |
| `models/text_encoders/` (legacy `models/clip/`) | **Text encoder weights** (`text_encoder_weights`) | **Text encoder configuration** (`text_encoder`): matching Qwen3-VL `config.json` or component directory |
| `models/vae/` | **VAE weights** (`decoder_weights`): dense BF16 | **VAE configuration** (`decoder`): matching configuration; a Clumsy-prepared archive can instead supply both |
| `models/loras/` | **Denoiser LoRA file** (`denoiser_adapter.path`) | A LoRA compatible with the selected denoiser; configure its strength separately |

The processor/tokenizer and scheduler still need their original pipeline assets.
A weight filename alone cannot provide those settings. Starting from a built-in
recipe supplies them before individual component overrides are chosen.
When an alias contains several component files, select the specific member for a
weight field; select the matching component directory or configuration file for
its metadata field.

These folder names describe component roles, not encoding compatibility. The
ComfyUI guide also offers ConvRot INT8 archives; Clumsy's language/denoiser
loaders require explicit preparation for those tensors. Choose a supported
GGUF/native encoder and denoiser layout and a dense BF16 VAE as described above.
The [ComfyUI folder registry](https://github.com/Comfy-Org/ComfyUI/blob/master/folder_paths.py)
defines the current and legacy directory names.

To apply one frozen [denoiser LoRA](../models/image-velocity.md#apply-a-denoiser-lora),
add `"denoiser_adapter": {"path": "/models/style.safetensors", "strength": 1.0}`
to the image configuration, not the generation request. The path is local to
the server and may also name a directory containing `pytorch_lora_weights.safetensors`.
Strength defaults to `1`; `0` keeps the base output but still checks the adapter.
Omit the setting for a bare configuration, or set it to `null` to clear a saved override.

To adapt the Qwen3-VL **text conditioner** instead, configure
`"text_encoder_adapter": "/models/ref-parsing"` with a local PEFT directory
containing `adapter_config.json` and `adapter_model.safetensors`. It accepts
the language layers' attention and MLP projections under `model.language_model.layers`.
Their names and widths must fit the selected encoder. This setting changes the
prompt features used by the denoiser, not the denoiser or visual weights;
it does not replace the image pipeline's processor or chat template. Set it
to `null` to return to the base encoder.

For a DiT GGUF, put its matching `config.json` and
`diffusion_pytorch_model.gguf` (or `model.gguf`) in the transformer directory and
leave `transformer_weights` unset. Local symlinks may point to an existing file.
This supports Diffusers names and the stock `model.diffusion_model.` prefix with
fused gate/up weights, retaining packed storage. The Qwen3-VL GGUF encoder uses
its explicit weight override. Unrecognized layouts, Comfy ConvRot INT8 language
or DiT tensors, and Comfy VAE names require explicit preparation. A mixed
Qwen3-VL archive can supply its dense BF16 `model.visual.*` tensors through
`vision_encoder_weights`; that loader does not load the archive's INT8 language
tensors. Formats are not inferred from a filename or silently reinterpreted.

Both DiT GGUF loading paths enable [packed Q8 inference](../tensors/quantization.md).
Eligible native multi-row projections pack BF16 activations for integer MMQ,
accumulate with the original Q8 block scales in F32, and return BF16 outputs.
Single-row projections can use MMVQ; unsupported products retain logical BF16
reconstruction. The weights stay packed. Activation quantization and the use of
physical block scales can change results from per-weight BF16 reconstruction.

### Enable editing

Choose **Qwen Image 2.1 · Q8 GGUF · Editing** in Models to acquire and
configure all editing components. Its preset ID is
`qwen-image-2.1-q8-gguf-edit`; it also supports prompt-only generation.
The original `qwen-image-2.1-q8-gguf` preset keeps its generation-only downloads
and limits. For local components, configure the visual source explicitly below.

Set optional `vision_encoder_weights` in the same configuration or profile
overrides to the dense BF16 Qwen3-VL visual archive. It defaults to `null`;
prompt-only generation does not need it. The existing `text_encoder` location
must supply the full matching Qwen3-VL wrapper configuration, including its
visual configuration, and `processor` must contain the matching image processor
settings. The language weights remain selected independently through
`text_encoder_weights`, so a supported language GGUF can be paired with dense
BF16 visual weights.

The VAE source must contain both encoder and decoder tensors in BF16. A prepared
decoder-only VAE archive remains valid for generation but cannot encode an edit
reference. Use a complete BF16 VAE archive with its matching configuration, or
set `decoder_weights` to that archive and `decoder` to the original configuration.
The server returns `image_edit_not_configured` when an edit is requested without
`vision_encoder_weights`; supplying that path does not waive the other component
requirements.

The editing preset allows 4,300,800 output/reference pixels and 40 steps. Its
default 1,024 prompt/template tokens, 1,536 MiB prefix cache and 128 MiB workspace
cover the bounded 512x512 editing workflow. Larger references require explicit
token and prefix budgets even when the output dimensions are supported. These
budgets include the visual features and expanded reference prefix described under
[Resource settings](#resource-settings); they are not a general activation-memory
estimate. Prompt limits include the image template and visual placeholders.
Start with a smaller area when qualifying a different device or source.
Previously saved recipes keep their saved defaults. For an existing 768 MiB
editing profile, explicitly raise `max_prefix_cache_bytes` to `1610612736`
when enabling a pair of references at this area, then save that profile.

### Shared FIFO residency

Select one device for the whole image preset. The prompt encoder, vision and
reference path for edits, denoiser and VAE run there, one phase at a time.
Their weights need not all fit at once. A resident plain-text model on another
GPU can continue generating without unloading. Both jobs count against the
same request capacity and host memory limits, including pinned staging.

On the same GPU, the controller waits for earlier work to finish, releases
the text worker and runs the image job. The selected cache mode controls whether compatible
completed text state is discarded or preserved before that release. Text stays
`released` after the image finishes; the next queued text request reloads the
captured model and uses a compatible saved checkpoint when available. See
[FIFO residency](serving.md#fifo-model-residency) for cache and failure limits.

Image configuration and clearing are allowed with an idle loaded text worker.
They return 409 while inference is queued/running or cleanup is pending. Text
model replacement/unload is also blocked until admitted work finishes.

`DELETE /api/images/configuration` clears the configuration. Invalid replacement
configuration leaves the previous settings usable. The configured alias also
appears in the ordinary `GET /v1/models` list.

## Shared saved profiles

Text and image preferences use the same `--profiles-dir` / `--no-profile` policy.
The default root is `$XDG_CONFIG_HOME/clumsy-inference/profiles`, or
`$HOME/.config/clumsy-inference/profiles`. An image profile is a versioned
`images/<profile-id>/image.json` record. Its ID is independent of the served
model alias and Hub cache paths. IDs contain 1–80 ASCII letters, digits, dots,
underscores or hyphens, beginning with a letter or digit.

The three profile operations accept the same request:

```sh
curl --fail http://127.0.0.1:8080/api/images/resolve \
  -H 'Content-Type: application/json' \
  -d '{"profile":"my-qwen-image","overrides":{"device":"cuda(0)","max_steps":40}}'
```

`resolve` reads preferences without acquiring weights, opening a device or
saving. `POST /api/images/defaults` validates and saves intent without changing
the active pipeline. `POST /api/images/load` performs ordinary local component
configuration, initializes an absent profile after successful validation, and
preserves existing defaults. Supply the five local paths when first creating a
local profile. Clearing the active pipeline does not remove saved preferences.
You can save a device selector for another build. Loading or configuring the
pipeline requires that backend to be compiled into the running server.
Status includes the active profile ID and directory so a browser reload retains
the correct editing identity.

Omitted override members inherit. Nullable weight-archive fields accept explicit
`null` to remove an override; `cache_dir: null` restores ordinary Hub cache
selection. Nonnullable scalar fields reject null. A supplied
memory-policy object replaces that policy as a whole. Both editors consume
[`GET /api/configuration/schema`](serving.md#configuration-schemas), and byte
budgets remain exact integers. Profiles remain discoverable after server restart
through `GET /api/models/catalog` in its `image_profiles` list. With `--no-profile`,
resolution and temporary configuration work but profile writes are disabled.

## Download a Hub recipe

The built-in recipes acquire their required files through the existing
download-job owner. Shared files reuse the same Hub cache entries.

| Recipe | Preset ID | Files | Total selected bytes |
| --- | --- | ---: | ---: |
| Qwen Image 2.1 · Q8 GGUF | `qwen-image-2.1-q8-gguf` | 17 | 17,037,368,593 (17.04 GB) |
| Qwen Image 2.1 · Q8 GGUF · Editing | `qwen-image-2.1-q8-gguf-edit` | 18 | 22,035,425,145 (22.04 GB) |
| Qwen Image 2.1 Turbo · Q4_K_M GGUF · Generation and editing | `qwen-image-2.1-turbo-q4-k-m` | 20 | 18,594,167,564 (18.59 GB) |

The Turbo preset serves `qwen-image-2.1-turbo`. It shares the editing preset's
Q8 text encoder, BF16 vision weights and VAE. Its denoiser is the 4.20 GB
`qwen-image-2.1-turbo-Q4_K_M.gguf` from `unsloth/Qwen-Image-2.1-Turbo-GGUF`.
It uses the eight `sample_sigmas` from the pinned `Qwen/Qwen-Image-2.1-Turbo`
pipeline index, without dynamic shifting or terminal stretching. **Omit `steps`
or send `8`**, for both generation and editing. Requesting eight steps on the
base model is not equivalent. A saved Q8 profile does not change on upgrade.

Each source is a repository ID, immutable commit and repository-relative path;
the [generation recipe](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/server/presets/qwen-image-2.1-q8-gguf.json)
and [editing recipe](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/server/presets/qwen-image-2.1-q8-gguf-edit.json)
contain the complete selections. `hf-hub` handles credentials, transfers and
cache layout. No checkpoint conversion or duplicate weight copy is performed.

| Component | Selected stock format | Repository |
| --- | --- | --- |
| Text encoder | Q8_0 GGUF | `unsloth/Qwen3-VL-8B-Instruct-GGUF` |
| Denoiser | Q8_0 GGUF | `unsloth/Qwen-Image-2.1-GGUF` |
| Vision, editing preset only | BF16 tensors from the original first text-encoder shard | `Qwen/Qwen-Image-2.1` |
| VAE | BF16 safetensors | `unsloth/Qwen-Image-2.1-FP8` |
| Processor, configurations and scheduler | Original sidecars | `Qwen/Qwen-Image-2.1` |

The selected VAE file is BF16 despite its repository's name. The recipe includes
the model cards and original image model's `LICENSE`; Qwen Image uses the
`qwen-research` license, while the selected text encoder is Apache-2.0.

The editing recipe adds the original `text_encoder/model-00001-of-00004.safetensors`
at the same pinned revision as the configuration. That 4,998,056,552-byte shard
contains all 351 BF16 visual tensors. The visual owner reads only its declared
`model.visual.*` tensors; the other language tensors and the other three original
shards are not loaded. Language conditioning still uses the separate Q8 GGUF.
The visual parameter payload is 1,152,776,672 bytes, distinct from download size
and total runtime memory.

Choose the recipe in **Models → Image models**, then **Download model files**.
**Downloads** supplies per-file progress, cancel and retry. The API equivalent
is:

```sh
curl --fail http://127.0.0.1:8080/api/presets/download \
  -H 'Content-Type: application/json' \
  -d '{"preset":"qwen-image-2.1-q8-gguf"}'
```

Use `qwen-image-2.1-q8-gguf-edit` in the same requests for the editing recipe.

The response is HTTP 202 with an owned job ID. The request also accepts optional
`profile`, `cache_dir`, and `offline` fields. `POST /api/presets/inspect` accepts
the same body and checks cached files only. With no override, hf-hub uses its
normal home cache, typically `$HOME/.cache/huggingface/hub`, honoring
`HF_HUB_CACHE`, `HF_HOME` and XDG settings. The profile stores the logical recipe;
returned acquisition results include resolved cache paths and every repository's
commit. Successful acquisition initializes an absent profile without replacing
saved deployment preferences or activating a model.

Availability is **downloaded**, separately from runtime readiness. Acquisition
requires every selected file, its expected length and readable JSON sidecars;
a partial snapshot directory does not count. Cancellation retains reusable cache
files, and retry uses the attempt's frozen recipe. A failed attempt cannot
replace a previously saved profile.

With `image-io`, `ggml` and `hf-hub`, the recipe can be configured directly from
the cache. Selecting a recipe checks its files automatically. **Check files again**
shows checking progress and a completion result; it does not activate a model.
When the files are available, choose **Use this model** to activate the selected
profile and open **Images**. Missing files show a download action
beside the result. The displayed device is the selected configuration's device;
new profiles prefer discovered CUDA, then HIP, then CPU. Saved and explicit
device choices take precedence. The form's device suggestions show hardware
names and total memory. Components load when generation starts.
Configuration resolves original sidecars and independently selected weight files
from their pinned snapshots without downloading, converting or copying weights.
Missing cache files fail configuration; download the preset before retrying.
Builds missing a required feature report the loader as unavailable. Cached
availability and loader capability are separate status fields; neither guarantees
that a chosen workload fits the execution device.

The equivalent configuration request is:

```sh
curl --fail http://127.0.0.1:8080/api/images/load \
  -H 'Content-Type: application/json' \
  -d '{
    "profile": "my-qwen-image",
    "preset": "qwen-image-2.1-q8-gguf",
    "overrides": {"device": "cuda(0)"}
  }'
```

The saved profile retains recipe identity, execution settings and an optional
`cache_dir`, rather than resolved snapshot paths. Download and inspection requests
inherit a saved cache location when `cache_dir` is omitted; explicit `null` uses
the ordinary default. Local path overrides still take precedence when configuring
a recipe. For recipe-provided weights, setting a path override to `null` restores
that recipe's source. Reopening a saved profile preserves its frozen recipe;
select the Editing recipe explicitly to change a generation profile to editing.

The encoder retains its Q8_0 token table and projections, decoding only requested
embedding rows. The DiT binds its fused gate/up halves without expanding the
whole model. Each component executes and releases before the next loads; the
VAE reads its stock BF16 safetensors directly. The generation recipe defaults to a
4,300,800-pixel cap, 40 steps and 128 total prompt/template tokens.
Its 64 MiB workspace reserve is an admission setting, not a complete activation
estimator. Q8 weight storage does not quantize the VAE's floating-point working
tensors or the retained reference cache. Supported geometry can still exceed
available device memory; memory admission and allocation failures remain explicit.
The editing recipe uses the larger defaults listed under
[Enable editing](#enable-editing).

### Native resolution sizes

Both built-in Q8 presets allow the model's
[published 2K sizes](https://github.com/QwenLM/Qwen-Image-2.1), including the
nonsquare shapes whose area is slightly above 2048 squared:

| Aspect ratio | Output size |
| --- | --- |
| 1:1 | `2048x2048` |
| 4:3 | `2400x1792` |
| 3:4 | `1792x2400` |
| 3:2 | `2528x1696` |
| 2:3 | `1696x2528` |
| 16:9 | `2752x1536` |
| 9:16 | `1536x2752` |

The API and dashboard accept positive multiples of 32 up to 2752 per output
side, within the selected pixel budget. An omitted API size remains `1024x1024`.
These bounds describe accepted dimensions, not a guarantee that a particular GPU
can execute them. There is no automatic resolution downgrade or VAE tiling.

Saved profiles retain their explicit settings. To unlock a profile saved with
the former 262,144-pixel cap, set `max_pixels` to `4300800` and save/configure it.
Reselecting the same preset does not replace saved limits. Keep an explicit
smaller cap when desired. Editing retains separate token, reference, upload and
memory checks described below.

The management UI does not yet export native Q8 bundles or delete Hub originals.
Image exports must retain all sidecars independently. Cache cleanup must account
for shared blobs, saved profiles and open source handles.

## Generate a PNG

The endpoint is available at all three existing API prefixes:

- `POST /api/openai/v1/images/generations`
- `POST /api/openai/images/generations`
- `POST /v1/images/generations`

```sh
curl http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen-image-2.1",
    "prompt": "A red cube on a pale wooden table, soft morning light.",
    "size": "512x512",
    "n": 1,
    "response_format": "b64_json",
    "output_format": "png",
    "seed": 2026,
    "steps": 40
  }' > image.json

python3 - <<'PY'
import base64, json
from pathlib import Path
response = json.loads(Path("image.json").read_text())
Path("image.png").write_bytes(base64.b64decode(response["data"][0]["b64_json"]))
print(response["clumsy"])
PY
```

The ordinary JSON response is:

```json
{
  "created": 1795410000,
  "data": [{"b64_json": "<raw PNG base64>"}],
  "output_format": "png",
  "size": "512x512",
  "clumsy": {"seed": "2026", "steps": 40, "request_id": "image_..."}
}
```

`created` is Unix time in seconds. The base64 string has no data-URL prefix.
The local `clumsy` extension reports the actual seed as a decimal string so
clients can preserve all `u64` bits, together with the request ID. There is no fabricated usage or revised
prompt. The server retains job metadata only; the response/browser owns the PNG.
The dashboard keeps that PNG when local input validation fails. Starting a valid
new request replaces the previous preview, so download images you want to keep.

| Request field | Supported values |
| --- | --- |
| `prompt` | Required, nonblank, at most 32,000 UTF-8 bytes; tokenizer length is checked separately; image/video special tokens are rejected |
| `model` | Configured image alias; omitted selects that alias |
| `size` | `WIDTHxHEIGHT`, default `1024x1024`; each side is a positive multiple of 32, at most 2752, within the configured pixel cap |
| `n` | Omitted or `1` |
| `response_format` | Omitted or `"b64_json"` |
| `output_format` | Omitted or `"png"` |
| `stream` | Omitted or `false` |
| `seed` | Optional local extension: unsigned 64-bit integer |
| `steps` | Optional local extension: base defaults to 40, from 2 through the configured cap. Turbo requires 8 and selects it when omitted. |

Stock SDK clients can send `seed` and `steps` in one `X-Clumsy-Options` JSON
header for either generation or multipart editing. Values also supplied in the
body must agree; unknown header fields, duplicate headers and headers over
4096 bytes are rejected. See the [stock client example](openai-clients.md#images).

The dashboard accepts only exactly representable JavaScript integer seeds;
direct API callers can send the full unsigned range. Omitted seeds are random
53-bit values. Repeating a seed is reproducible for the same checkpoint,
settings and backend; it does not promise matching Torch or another backend's
random sequence.

Unsupported fields or values return explicit HTTP 400 errors. This interface
does not implement URL results, streaming images, quality presets, background
selection, compression controls, usage accounting or multiple outputs.
Existing request-body limits and browser-origin checks apply.

## Edit reference images

The edit route uses `multipart/form-data` at the same three API prefixes:

- `POST /api/openai/v1/images/edits`
- `POST /api/openai/images/edits`
- `POST /v1/images/edits`

Upload one through four files in reference order under repeated `image` or
`image[]` fields. Use one field spelling consistently in a request. Scalar fields use the same
names, defaults and validation as generation; integers and `stream` are sent
as text multipart values. Do not send JSON in place of the multipart body.

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/images/edits \
  -F 'image=@/absolute/path/to/reference.png;type=image/png' \
  -F 'model=qwen-image-2.1' \
  -F 'prompt=Make the red cube blue while preserving the composition.' \
  -F 'size=256x256' \
  -F 'n=1' \
  -F 'response_format=b64_json' \
  -F 'output_format=png' \
  -F 'seed=2026' \
  -F 'steps=40' > edit.json
```

The result has the same PNG response and `clumsy` metadata as generation. Decode
`data[0].b64_json` using the preceding example. `size` sets the output dimensions;
it does not require the uploaded reference to have those dimensions.

| Upload boundary | Supported values |
| --- | --- |
| File count | 1–4 ordered `image` parts or 1–4 ordered `image[]` parts; mixing the names is rejected |
| Image bytes | PNG, JPEG or WebP, from 1 byte through 32 MiB; a declared image MIME type must match the bytes |
| Source pixels | 8-bit gray, gray/alpha, RGB or RGBA; each source side at most 8192; decoded RGBA at most 32 MiB per image, hence at most 128 MiB across four inputs |
| Request body | At most 128 MiB including multipart framing and scalar fields |
| Other fields | The generation fields above; duplicate scalar fields, masks and unknown fields are rejected |

The server applies image orientation, converts to RGBA8, then resizes with the
Pillow 13 LANCZOS arithmetic used by the reference path, including premultiplied
alpha. That fidelity applies to resizing the decoded RGBA bytes; it does not
claim byte-identical JPEG or WebP decoding across libraries. It preserves the
reference aspect ratio at the requested output area, rounding each side
independently to a multiple of 32 with ties to even. Both
rounded sides must remain within 32–4096, and the rounded reference area must fit
`max_pixels` independently of the output. Rounding can make the reference area
slightly larger than the output; an extreme aspect ratio or an exceeded cap is
rejected rather than silently changing the geometry. An already matching
reference size preserves its original RGBA bytes.

The edit upload limits admit the listed native-resolution PNGs as inputs;
chat-image upload limits are separate. Reference rounding can require a slightly
larger pixel budget: a square reference for a `2400x1792` output becomes
`2080x2080`, requiring `max_pixels` of at least `4326400`. The matching visual
processor must also preserve the prepared geometry.

References are decoded and resized in upload order only when the request reaches
the FIFO head. Each resized reference obeys `max_pixels`, so total retained
reference area is at most four times that cap. Numerical admission uses the
actual aggregate area and expanded prefix, not the output area alone.
The pipeline then runs visual encoding, text conditioning, VAE reference
encoding, denoising and output decoding serially, loading the VAE encoder once
for all references. It preserves alpha for the VAE
and composites over white for the visual encoder. Initial target noise comes
from the seed independently of the references. Multiple inputs still produce
one output (`n=1`). There is no mask, strength control or batch edit. See the
[pipeline contract](../models/image-pipeline.md#edit-reference-images) for
the component handoffs and numerical limits.

Two square 512x512 references require 1 GiB of prefix K/V before text with the
original DiT. Configure enough prefix capacity for the combined references and
prompt; a saved single-reference profile with a 768 MiB cap cannot admit them.
The upload count bound alone does not guarantee a workload fits its token,
attention, cache or phase-memory limits.

For a background/person composition, submit the background first, then the
person, and refer to that order explicitly:

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/images/edits \
  -F 'image[]=@/absolute/path/to/background.png;type=image/png' \
  -F 'image[]=@/absolute/path/to/person.png;type=image/png' \
  -F 'model=qwen-image-2.1' \
  -F 'prompt=Place the person from image 2 into the room in image 1.' \
  -F 'size=512x512' -F 'steps=40' -F 'n=1' > edit.json
```

## Progress and cancellation

`GET /api/status` includes a separate `image_generation` object:

- `enabled`: whether this executable includes image generation.
- `configuration`: admitted component settings or null.
- `busy`: true until the operation and cleanup have completed.
- `job`: latest generation or edit ID, state, phase, completed/total denoising steps,
  actual seed, dimensions, latest phase admission report and error.

The job state is `running`, `cancelling`, `succeeded`, `cancelled` or `failed`.
The `preparing` phase means the server is preparing the image device. It does
not imply that chat has been suspended. Other phases identify component opening,
noise creation, conditioning, denoising, decoding or PNG encoding. Edits also
report `vision` and `reference_encoding` phases.
Step progress measures denoising only; reaching the last step
does not mean VAE decoding or output encoding has finished. Text `ready` stays
false when only image components are configured.

Top-level `scheduler` reports `policy: "fifo"`, `active`, `waiting` and `capacity`.
`active` means at least one request owns a turn. `waiting` excludes all active turns.
Waiting image requests do not replace the current job or acquire a job ID until
dispatch. Disconnect their HTTP request to cancel while waiting. The FIFO slot
remains occupied through native cleanup for requests that have started.

Send `POST /api/images/{id}/cancel` with the JSON body `{}` to cancel the
current request. An old ID cannot cancel a newer request. The cancellation
response acknowledges the request; wait for `busy: false` before replacing
configuration or loading a text model. The image response then returns
`request_cancelled` and no partial image.

Generation and editing share the same FIFO permit, job state and cancellation
contract. A disconnected image client also cancels its worker. Cancellation races
the entire execution future. Direct requests and image tools keep their FIFO
turn until accepted weight reads finish, staging buffers are released and
device work drains. Server shutdown cancels and awaits the
worker. HTTP pipelining during generation is unsupported and closes the connection.

The playground's Cancel button first reports **Cancellation requested.** It
reports the terminal result from server status after cleanup. A locally queued
request is cancelled through its own HTTP connection; repeated clicks do not
cancel another client's currently running job. This protection remains until a
fresh status check started after the cancellation reports no active or queued
work. Older responses, or responses without known freshness, cannot lift it.
Submitting another valid local generation gives that request its own Cancel action.
Already-submitted GPU work still has to finish before its buffers can be released.

## Resource settings

Each GPU execution owner lazily retains 32 registered 64 KiB transfer slots for
small uploads and readbacks. Phase admission includes that planned 2 MiB once
per distinct owner in both host and pinned totals, including before first use.
The same slots are reused across the serial image components and released with
the owner after the request. Larger transfers and exhausted slots use temporary
staging rather than enlarging the retained pool.

The local configuration accepts these optional limits:

| Setting | Default | Meaning |
| --- | --- | --- |
| `max_pixels` | 1,048,576 | Cap for output and rounded reference areas separately; allowed range 1,024–16,777,216; output sides still have their independent 2752 limit |
| `max_steps` | 100 | Request step cap; allowed range 2–1,000 |
| `max_tokens` | 8,192 | Prompt token cap, including template tokens and visual placeholders for editing |
| `max_prefix_cache_bytes` | 268,435,456 | Retained denoising text/reference prefix K/V limit |
| `workspace_bytes` | 0 | Extra device activation/workspace reserve declared for each phase |
| `max_attention_score_bytes` | 67,108,864 | Limit for each encoder or decoder VAE F32 attention-score tensor |
| `phase_memory` | Empty policy | Existing `host_bytes`, `pinned_bytes` and `device_headroom_bytes` policy |

The dashboard expresses byte limits in MiB and accepts fractions that resolve
to whole bytes. Blank host or pinned-host budgets mean no policy limit; zero is
an explicit zero-byte budget. Reconfiguring preserves both limits.

The pipeline already charges weights/staging, latents, conditioning, prefix
cache and RGBA outputs. The inference caller additionally declares 64 bytes per
output pixel plus 1 MiB for known host conversion/PNG/base64/JSON buffers and
includes currently managed text artifacts and retained source-image buffers. Conversion buffers are dropped when
no longer needed. These are managed-backing admission estimates, not a process
RSS limit or an automatic full-model activation estimator.

Editing additionally carries resized reference pixels on the host, main and
DeepStack visual features into text conditioning, and normalized reference
latents into denoising. Visual and VAE encoder weights load in their own phases;
`workspace_bytes` reserves extra activation/workspace capacity for those phases
as well. The prefix cache contains reference latent rows as well as text, so its
size cannot be estimated from prompt length alone.

For the original 32-layer, width-4096 DiT, each retained prefix row costs
524,288 bytes. A 256×256 reference adds 128 MiB of K/V, a 512×512 reference adds
512 MiB, and a 1024×1024 reference adds 2 GiB, all before text rows. The default
256 MiB prefix cap therefore does not admit a 512×512 reference. The pipeline
checks the expanded cache requirement before loading numerical components;
set an explicit cap and phase budgets for the intended reference geometry.
The image-size limit alone is not a memory-capacity qualification.

At the published 2K sizes, one full-resolution reference adds about 8–8.2 GiB
of prefix K/V before text, and 4,096–4,200 visual placeholders before the prompt
and template. The editing preset's default 1,024-token and 1.5 GiB prefix budgets
therefore do not admit that workload. For a single such reference and a short
prompt, `max_tokens: 8192` and `max_prefix_cache_bytes: 9663676416` (9 GiB)
provide larger ceilings; the actual expanded prefix and phase memory are still
checked. These ceilings are not preallocated reservations or a claim that the
workload fits 16 GB. Multiple references add their requirements together.

Phase memory rejection or a recognized device memory shortage returns HTTP 503
with `error.code = "memory_admission_failed"`. The error names the phase and
device; the job retains the admission report when available. The server does
not move the work or unload a resident chat model on another GPU to make room.
Cleanup completes before another image runs. Other execution failures remain
ordinary generation errors.

For example, a 1024×1024 output has a 0.5 MiB initial BF16 latent, an 8 MiB BF16
RGBA output and a 16 MiB F32 conversion before interleaving/PNG encoding.
A zero workspace reserve declares no extra activation coverage. The attention
score limit is per tensor; probabilities and other decoder temporaries can
coexist. Set reserves from measured workload requirements before qualifying
a full checkpoint.
