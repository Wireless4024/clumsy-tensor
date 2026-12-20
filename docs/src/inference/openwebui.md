# Connect Open WebUI

Use Open WebUI for conversations and uploaded/generated files while Clumsy owns
model loading and inference. The connection uses Clumsy's existing
[Responses API](responses.md) for text, uploaded-image chat and model-selected
image generation. The [Images API](image-generation.md) serves direct generation
and ordered-reference editing. The llama.cpp provider exposes explicit model
download/load/unload controls over Clumsy's existing owners. In default no-key
mode, Clumsy's dashboard remains available for deployment settings, memory
admission and detailed image progress.

This recipe targets **Open WebUI 0.13.4**, Python 3.12 on Linux, and a local
single-user trial. Python 3.11 is also accepted by that release. Open WebUI's
Responses provider is experimental upstream; inspect and retest the consumer
when changing versions.

For a Linux container deployment instead of the Python trial, use the
[standalone Open WebUI Compose project](https://github.com/Wireless4024/clumsy-tensor/blob/main/deploy/openwebui/README.md).
For shared access, follow its [remote access and admin trust guidance](https://github.com/Wireless4024/clumsy-tensor/blob/main/deploy/openwebui/README.md#remote-access-and-the-admin-trust-boundary):
ordinary chat users do not need the Clumsy credential; trusted WebUI administrators can retrieve it.

## Supported scope

| Workflow | Configuration and limits |
| --- | --- |
| Text chat and follow-ups | Use the Responses provider. Open WebUI resends full history; keep stateful Responses disabled. |
| Client function tools | Select Native function calling on a Qwen XML tool-capable model and keep Stream Response enabled. Open WebUI executes its enabled functions and sends their results back; Clumsy supports bounded parallel calls and text results. |
| Uploaded-image chat | Attach one image in the first user message to an image-enabled chat model. Later turns contain text; Open WebUI keeps the original image with the conversation. |
| Native image tools in chat | Enable stock `generate_image` and `edit_image` with Native function calling, streaming and an edit-capable Images connection. Generate, edit saved results, re-edit and reuse them after reload; the chat model receives textual file references. |
| Server-owned image generation | Enable the server's `image_generation` tool through Custom Params and use streamed Responses. One prompt-only 512x512 PNG is generated inside the response, then text continues. |
| Manual image generation in chat | Use **+ → Image** with legacy function calling and a separately configured image connection. |
| Direct image generation | Use **Playground → Images**, at `/playground/images`. This avoids a post-image text-model reply. |
| Uploaded-reference editing | With complete BF16 visual and VAE sources configured, use **Add Image → Run** in the Images playground. Attach 1–4 PNG, JPEG or WebP references in order, subject to combined resource limits. Masks are unsupported. |
| Speech playback | Point TTS directly at Clumsy; select a CustomVoice preset or a saved Base voice using its exact model alias and voice ID. |
| Voice creation and storage | Design, preview and save in Clumsy's Speech playground; the model-bound prompt and reference WAV live beside its speech profile. |
| Conversation/image storage | Open WebUI stores its database and image uploads under its configured data directory. |
| FIFO text/image switching | Direct Images requests can run alongside plain chat on a separate GPU. On one GPU, the next text request restores chat. A server image tool releases and restores text within its parent response. |
| Stop | Cancels active streamed text, queued text and active Native image generation/editing in chat through the client transport. |
| Model management | Use provider `llama.cpp` with Responses and dynamic discovery for explicit download, load and unload. Clumsy retains source mappings and the latest acquisition state. Use Clumsy's API to remove eligible owned downloads; the stock picker has deletion limitations below. |
| Document retrieval | Configure the dedicated Qwen3 embedding task and select OpenAI embeddings under Documents. Keep the normal chat model for answering; see [document retrieval](#document-retrieval). |

Strict function schemas and image-valued tool results are outside this recipe.
The server-owned image tool supports prompt-only generation. Use the
[stock Native image functions](#generate-and-edit-with-native-chat-tools) for
editing generated files in chat, or the Images playground for uploaded references.
Enable editing only after configuring its additional server components and
memory limits below.
Describing an uploaded image uses the chat model's vision component; generating
or editing pixels uses the separately configured Qwen Image pipeline. A chat
model's Vision capability does not enable the image-edit endpoint.

Strict whole-pipeline reference parity remains incomplete. See the
[pipeline's numerical limits](../models/image-pipeline.md#independent-reference-and-numerical-limits)
for the component diagnostics and current qualification policy.

## Start Clumsy

Use a prepared local checkpoint and a backend-enabled executable. For a CUDA
build with image generation, complete [CUDA setup](../backends/cuda.md), including
cuBLASLt discovery, then run from the selected checkout:

```sh
source tools/cuda-env.sh --gpu 0
cargo run --locked --release -p clumsy-inference \
  --features cuda,built-in,image-io,clumsy-transformer/cublaslt -- \
  serve /absolute/path/to/Qwen3.5-0.8B \
  --served-model-name local-chat --device 'cuda(0)' \
  --max-seq-len 4096 --offline --listen 127.0.0.1:8000
```

Replace the checkpoint path. The explicit alias `local-chat` is used in the
Open WebUI settings below. The short context is a trial limit; output and full
conversation history must fit it. The normal profile root retains model
preferences and the registered source mapping. Use `--profiles-dir DIR` for a
separate durable root, or `--no-profile` for a disposable in-memory registry.
See the [serving guide](serving.md) for
other models/backends and their loading constraints.

For chat image attachments, load the checkpoint's paired visual assets with
`--images --kv-format bf16`. For example, replace the invocation above with:

```sh
cargo run --locked --release -p clumsy-inference \
  --features cuda,built-in,image-io,clumsy-transformer/cublaslt -- \
  serve /absolute/path/to/Qwen3.5-0.8B \
  --served-model-name local-chat --device 'cuda(0)' \
  --images --kv-format bf16 --max-seq-len 4096 \
  --offline --listen 127.0.0.1:8000
```

An image-enabled load requires a supported checkpoint with its visual weights
and processor assets, plus an `image-io` build. Check
`GET http://127.0.0.1:8000/api/status`: the model must be ready and
`configuration.capabilities.image_input.supported` must be `true`. A client
vision checkbox cannot add those assets to a text-only load. Management loads
use top-level `"images": true` and `"kv_format": "bf16"` inside `overrides`;
the image flag is an invocation option, not a deployment preference. Its registered
alias retains that requested mode for an explicit provider reload. See
[Still-image chat](images.md#load-a-model) for loading and input bounds.

Wait for `GET http://127.0.0.1:8000/health` to return 200. To enable image
generation, prepare the five components and configuration described in
[Direct image generation](image-generation.md#start-and-configure), then send
the configuration in a second terminal:

```sh
curl --fail-with-body http://127.0.0.1:8000/api/images/configuration \
  -H 'Content-Type: application/json' \
  --data-binary @/absolute/path/to/image-api-configuration.json
```

Use image alias `qwen-image-2.1` for the settings below. The example client asks
for one `512x512` PNG and 40 steps, so the server must allow at least 262,144
pixels and 40 steps. Asset formats, component precision and device memory still
have to satisfy the image guide. Configuration does not load all components at
once. Resend this configuration after each Clumsy restart.

For editing, choose **Qwen Image 2.1 · Q8 GGUF · Editing** in Clumsy's image
management view, or use preset `qwen-image-2.1-q8-gguf-edit` through the
[preset configuration API](image-generation.md#download-a-hub-recipe). It supplies
the visual source and 512x512 editing budgets. A saved generation profile must
explicitly select this editing recipe; reopening it retains its original source.

For local components, set `vision_encoder_weights` to the matching dense BF16
Qwen3-VL visual archive and use a complete BF16 VAE source containing both its
encoder and decoder. A generation-only prepared VAE is insufficient. Retain the
full matching Qwen3-VL configuration and image processor settings. See
[Enable editing](image-generation.md#enable-editing)
for the precise source contract. Use `256x256` for an initial local-source trial and allow
40 steps. A square reference at that size adds 128 MiB of prefix K/V before text;
larger references need an explicitly increased cache cap and checked phase
budgets. The prompt cap includes visual placeholders as well as text.

## Install an isolated client

From the checkout root, install Open WebUI in a disposable virtual environment.
For the trial, choose a **new, private directory outside the checkout** for
`DATA_DIR`. Keep it across restarts and build cleanups.

If you already have conversations, preserve the entire existing data directory
(including `webui.db` and uploads) and the launch directory's `.webui_secret_key`
before cleaning up an installation. If you used `OPENWEBUI_ROOT`, check
`$OPENWEBUI_ROOT/data` before removing anything. A new directory starts an empty
client; it does not migrate your data.

```sh
OPENWEBUI_VENV="$PWD/target/openwebui-venv"
python3.12 -m venv "$OPENWEBUI_VENV"
"$OPENWEBUI_VENV/bin/python" -m pip install --no-cache-dir \
  'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
"$OPENWEBUI_VENV/bin/python" -m pip install --no-cache-dir 'open-webui==0.13.4'
"$OPENWEBUI_VENV/bin/python" -m pip check
```

Preinstalling CPU PyTorch avoids the CUDA dependency set of a normal Linux
PyTorch installation. Clumsy performs GPU inference in its own process. The
stock Open WebUI wheel includes its frontend; no separate Node build is needed.
See the upstream [pip quickstart](https://docs.openwebui.com/getting-started/quick-start/).

## Launch the trial

The following environment seeds a **fresh** Open WebUI data directory. Existing
database settings take precedence over environment defaults. For an existing
installation, preserve its data and edit the corresponding admin settings.
The example keeps `vision: false` for the text-only Clumsy invocation. When
using the image-enabled invocation, change that capability to `true` before
the first launch, as described under
[Attach an image for chat](#attach-an-image-for-chat).

In a new shell, set `OPENWEBUI_VENV` again from the checkout root. Use the
same absolute `DATA_DIR` each time you launch this trial. For a
[protected Clumsy server](serving.md#optional-http-bearer-key), supply its
`CLUMSY_INFERENCE_API_KEY` privately in the WebUI backend environment before
these exports. Leave it unset for the no-key trial. Pip installations do not
automatically load a working-directory `.env` file.

```sh
export DATA_DIR="$HOME/.local/share/clumsy/openwebui-trial"
mkdir -p -m 700 "$DATA_DIR"

# Isolated single-user trial, served only on loopback below.
export WEBUI_AUTH=false
export ENABLE_PERSISTENT_CONFIG=true

# This client uses external inference rather than local embedding/speech models.
export USE_SLIM_DOCKER=true
export USE_CUDA_DOCKER=false
export OFFLINE_MODE=true
export BYPASS_EMBEDDING_AND_RETRIEVAL=true
export ENABLE_RAG_HYBRID_SEARCH=false
export ENABLE_OLLAMA_API=false

# This guide uses the Responses connection for reasoning and server tools.
export ENABLE_OPENAI_API=true
export OPENAI_API_BASE_URLS=http://127.0.0.1:8000/v1
export OPENAI_API_KEYS="${CLUMSY_INFERENCE_API_KEY:-}"
export OPENAI_API_CONFIGS='{"0":{"enable":true,"auth_type":"bearer","provider":"llama.cpp","api_type":"responses"}}'
export ENABLE_RESPONSES_API_STATEFUL=false
export DEFAULT_MODELS=local-chat
export DEFAULT_MODEL_PARAMS='{"function_calling":"legacy","max_tokens":256}'
export DEFAULT_MODEL_METADATA='{"capabilities":{"builtin_tools":false,"vision":false}}'
export ENABLE_TITLE_GENERATION=false
export ENABLE_TAGS_GENERATION=false
export ENABLE_FOLLOW_UP_GENERATION=false

# Separate Images provider. These seed the connection on its first launch.
export ENABLE_IMAGE_GENERATION=true
export ENABLE_IMAGE_PROMPT_GENERATION=false
export ENABLE_IMAGE_EDIT=false # Enable only with complete edit sources.
export IMAGE_GENERATION_ENGINE=openai
export IMAGE_GENERATION_MODEL=qwen-image-2.1
export IMAGE_SIZE=512x512
export IMAGE_STEPS=40
export IMAGES_OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1
export IMAGES_OPENAI_API_KEY="${CLUMSY_INFERENCE_API_KEY:-}"
export IMAGES_OPENAI_PARAMS='{"steps":40}'

cd "$DATA_DIR" &&
  exec "$OPENWEBUI_VENV/bin/open-webui" serve --host 127.0.0.1 --port 8080
```

For a fresh client with edit-capable Clumsy sources, add these overrides to the
launch environment **before** the `open-webui serve` command:

```sh
export ENABLE_IMAGE_EDIT=true
export IMAGE_EDIT_ENGINE=openai
export IMAGE_EDIT_MODEL=qwen-image-2.1
export IMAGE_EDIT_SIZE=256x256
export IMAGES_EDIT_OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1
export IMAGES_EDIT_OPENAI_API_KEY="${CLUMSY_INFERENCE_API_KEY:-}"
```

The first-launch migration folds generation and editing into one connection
when their engine, URL and key match. It sets separate generation and edit
default models and sizes. Existing installations must change their saved Images
settings instead; environment exports do not replace `images.connections`.
Keep prompt rewriting, native tools and automatic model-selected image tools
disabled for this manual workflow.

Open `http://127.0.0.1:8080/`. The default text model should be `local-chat`.
Check `/ready` if startup is still in progress. Clumsy management stays at
`http://127.0.0.1:8000/`; the two services use different ports.

`USE_SLIM_DOCKER` is also honored by a pip installation. It skips local
SentenceTransformer initialization and local Whisper loading. `OFFLINE_MODE`
alone does not provide the same local-model-loading behavior. These settings
leave retrieval, local transcription and Ollama integration outside the basic
image/chat trial. For document retrieval, apply the settings below.

For a normal account-based installation, use a new or existing account-mode
data directory with `WEBUI_AUTH=true`; on first startup, create the initial
admin account in the UI. Do not toggle an existing database between no-auth
and account modes. This recipe uses the isolated no-auth mode.

The launch command changes to `DATA_DIR` so the CLI creates `.webui_secret_key`
alongside the database and uploads. A stable `WEBUI_SECRET_KEY` is another
supported option.

## Document retrieval

Configure Clumsy's [embedding preset](embeddings.md#configure-the-q8-preset)
before enabling document ingestion. For a fresh OpenWebUI data directory, use
these overrides before starting the same stock server:

```sh
export USE_SLIM_DOCKER=false
export BYPASS_EMBEDDING_AND_RETRIEVAL=false
export RAG_EMBEDDING_ENGINE=openai
export RAG_EMBEDDING_MODEL=qwen3-embedding-0.6b
export RAG_OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1
export RAG_OPENAI_API_KEY="${CLUMSY_INFERENCE_API_KEY:-}"
export RAG_EMBEDDING_QUERY_PREFIX=$'Instruct: Given a question, retrieve relevant passages that answer the question\nQuery: '
export RAG_EMBEDDING_CONTENT_PREFIX=''
export RAG_EMBEDDING_BATCH_SIZE=1
export RAG_EMBEDDING_CONCURRENT_REQUESTS=1
export RAG_FULL_CONTEXT=false
export ENABLE_RAG_HYBRID_SEARCH=false
```

Stock 0.13.4 requires non-slim mode for its embedded Chroma database. The
embedding engine remains external, so this configuration uses Clumsy rather
than loading a SentenceTransformer in OpenWebUI. Keep `OFFLINE_MODE=true` and
the existing external speech settings when using those services.

For existing data, change the corresponding saved settings under **Admin
Settings → Documents**; environment variables do not replace persisted values.
Select the OpenAI engine, the exact embedding alias and the `/v1` base URL.
Set Query Prefix to the instruction above, including the newline and trailing
space, and leave Content Prefix empty. Leave
`RAG_EMBEDDING_PREFIX_FIELD_NAME` unset: OpenWebUI prepends the query prefix to
the input text. Clumsy does not add a second prefix.

Keep the ordinary chat model selected for answers. For Native function calling,
enable its **Preload files** (`file_context`) capability to retrieve attached
file context automatically. Legacy file-context mode also performs ordinary
RAG. Upload text/PDF documents through the stock file control and wait for
processing to finish before asking about them. Parsing and supported document
formats remain OpenWebUI responsibilities.

The embedding preset retains weights between batches by default and keeps a
supported resident chat worker loaded when combined memory admission permits.
This needs no OpenWebUI changes. See the [residency policy](embeddings.md#lifecycle-and-observability)
for eviction, explicit release mode, status counters and memory headroom.

OpenWebUI can include short files in full. To explicitly exercise vector
retrieval, set `RAG_FULL_TEXT_CHAR_THRESHOLD=0`, keep full context off, and check
that ingestion and queries call `/v1/embeddings`. Source citations should point
to the uploaded file and its retrieved passages. File uploads and vector data
persist under the selected `DATA_DIR`; preserve that directory across restarts.

Changing the embedding checkpoint, dimensions, or document prefix requires
re-embedding existing data. Reindex knowledge bases in Documents; standalone
chat-file embeddings require re-uploading their files. Reranking and hybrid
search can be configured separately after the basic dense retrieval path works.

## Configure an existing installation

In **Admin Panel → Settings → Connections**, configure the OpenAI connection:

| Setting | Value |
| --- | --- |
| URL | `http://127.0.0.1:8000/v1` |
| Provider | llama.cpp |
| API type | Responses |
| Authentication | Bearer with the Clumsy key for a protected server; None for a no-key server |
| Model IDs | Leave empty for dynamic discovery; remove a saved fixed list |

The provider selects management behavior; API type selects the inference
transport. Retain both settings above. A fixed `model_ids` list prevents new
registered IDs from appearing. Image, recognition and speech aliases remain in
Clumsy's discovery API with `capabilities.chat: false`. Stock 0.13.4 does not use
that marker to filter its chat selector, so select the intended text ID explicitly.

Under **Workspace → Models → Edit**, select **Native** in the advanced
Function Calling parameter when enabling client tools, and enable only the
functions you intend Open WebUI to execute. Keep **Stream Response** enabled:
stock 0.13.4 executes native client tools only on its streaming path. Use
text-only input/results and leave **Vision** disabled for this client-tool setup;
image-bearing tool conversations are not supported. The loaded Clumsy model must report
`configuration.capabilities.tools.client_functions.supported:true`. The older
manual **+ → Image** recipe below still uses its documented legacy path.
The [Native image recipe](#generate-and-edit-with-native-chat-tools) uses textual
file references and a separate Images connection, so it works with this
text-only client-function setup.

For ordinary image chat without functions, enable the model's **Vision**
capability only when Clumsy reports an image-enabled loaded model;
leave it disabled for a text-only load. A saved per-model capability overrides
`DEFAULT_MODEL_METADATA`, so a persisted `vision: false` must be changed on that
model even if new environment defaults say `true`.

The Responses converter defaults function definitions to `strict:false`;
a custom definition that explicitly requests `strict:true` is rejected.
Call IDs and returned text results are preserved on follow-up requests.
See [client function calling](responses.md#client-function-calling) for selection,
parallel-call and schema limits. Use the explicit Custom Params below for the
[server image tool](#generate-through-the-chat-model) and leave unsupported
advanced parameters unset; Clumsy rejects unknown fields. Keep
`ENABLE_RESPONSES_API_STATEFUL=false` so
Open WebUI sends full history without response-storage dependencies.
This flag is read directly from the launch environment and requires a restart
to change; the connection settings are persisted in the database.

Open WebUI's browser-facing `/api/chat/completions` request is normal. Its
backend converts that request; with the Responses connection selected here,
the call arriving at Clumsy uses `/v1/responses`. A separate
[Chat Completions subset](responses.md#chat-completions) is available for clients
that use that API.

In **Admin Panel → Settings → Images** (direct link
`/?settings=admin%3Aimages`), enable generation and disable prompt rewriting.
Enable **Image Editing** only when Clumsy has the complete edit sources described
above. Configure an OpenAI image connection:

| Setting | Value |
| --- | --- |
| URL | `http://127.0.0.1:8000/v1` |
| Authentication | Bearer with the Clumsy key for a protected server; None for a no-key server |
| Model IDs | `qwen-image-2.1` |
| Capabilities | Generate enabled; Edit enabled only for an edit-capable server configuration |
| Default generation model | This connection's `qwen-image-2.1` model |
| Default edit model | This connection's `qwen-image-2.1` model, when editing is enabled |
| Advanced → Image Size | `512x512` for generation |
| Advanced → Edit Image Size | `256x256` for the first edit trial |
| Additional parameters | `{"steps":40}` for generation |

Set the model ID explicitly. This consumer does not infer Clumsy's image model
from a plain `/models` entry. Additional parameters are how the OpenAI image
generation adapter forwards `steps`; its generic Steps setting alone does not
forward that field. Generation sends `n=1` and `response_format=b64_json`.

The OpenAI **edit** adapter in 0.13.4 does not forward `steps`, `seed` or the
connection's additional parameters. Edits therefore use Clumsy's default 40
steps and a randomly selected seed. Use the direct multipart API if an exact
seed or another step count is needed. Leaving Edit Image Size blank omits
`size`, which makes Clumsy use `1024x1024`; set `256x256` explicitly for the
bounded first trial. Do not set background or other unsupported edit options.

The image-configuration API fields are `ENABLE_IMAGE_EDIT`, `IMAGE_EDIT_DEFAULT_MODEL` and
`IMAGE_CONNECTIONS`. Within the connection, use `config.enable: true`,
`config.capabilities.image_edit: true`, `config.model_ids: ["qwen-image-2.1"]`,
`config.auth_type: "bearer"` with the connection key (or `"none"` for a no-key server)
and `config.edit_size: "256x256"`. Default model
values are connection-qualified: `<connection-id>:qwen-image-2.1`. Selecting
the model from the admin dropdown preserves that identity. Save both the
connection and the global toggle/default settings; connection edits save
independently of the surrounding settings form.

`IMAGE_CONNECTIONS` and `IMAGE_EDIT_DEFAULT_MODEL` are API/configuration fields,
not accepted environment variables in 0.13.4. To set an exact connection ID
programmatically, sign in to the client, read `/api/v1/images/config`, preserve
the other settings and connections, then post the complete configuration to
`/api/v1/images/config/update`. The fresh-directory environment migration above
chooses its own connection ID.

The fresh-directory environment recipe uses Open WebUI's legacy image-settings
migration to create this connection. That migration runs only when the database
has no `images.connections` setting. Later changes belong in the Images admin
page, not just new environment exports.

## Manage models explicitly

In **Admin Settings → Models → Actions → Manage**, open **Manage Models** and select
the Clumsy llama.cpp connection. If multiple provider types are enabled, choose
the provider first.

1. Enter a supported server-side path, Hub repository ID or named Hub GGUF
   selector in **Type a model ref**, then choose **Download Model**. For GGUF,
   the selector is `owner/repository/path/model.gguf`. Selecting a standard
   numbered GGUF part acquires its complete sibling set.
2. Confirm completion through Clumsy's Downloads view or `GET /api/downloads`.
   Stock 0.13.4 can treat acceptance as completion and does not reliably display
   the provider's live progress. To cancel acquisition, use Clumsy's download
   control or `POST /models/unload` with that exact model ID. Closing the modal
   or event observer does not cancel acquisition.
3. For a source with `can_load: true`, choose **Load Model** and wait for loaded
   status. Select that exact ID in chat and send a message plus a follow-up.
   Loading uses the source's saved Clumsy device, context and memory settings;
   edit them in Clumsy before loading when the defaults are unsuitable.
4. Choose **Unload Model** after inference finishes. Busy work must finish or
   drain cancellation before retirement. The catalogue keeps the ID available
   for another explicit load.
5. Restart Clumsy with the same profile root and confirm the source is still
   listed. Reload a completed, loadable model explicitly before sending another
   chat request. An interrupted acquisition instead needs another explicit
   download of the same ID.

The chat selector also offers a **Download** action for a typed reference.
Its progress/cancel controls have the upstream limitations below. Selecting an ID
does not automatically load or switch the server model.
Responses continues to require the exact selected ID; discovery may include
other registered models. Clumsy's existing automatic suspension remains active:
a media request can leave text `released`/`sleeping`, and the next text request
restores that same logical instance. An explicit unload retires the instance.

With profiles enabled, Clumsy stores captured source/revision/subfolder,
cache and chat-asset paths, and the alias's requested image-input mode in
`<profiles-root>/models.json`. Explicit downloads register when acquisition starts.
Native loads register only after successful numerical admission and profile saving;
a first-load source or admission failure creates no registry/profile state.
The registry retains the latest acquisition phase, resolved revision and error;
native jobs, live progress and active workers remain process-local. After restart,
a previously running acquisition appears as `download.state: "interrupted"` in
`GET /models`. Repeat `POST /models` with the same ID to retry. Complete files
are reused; incomplete files restart at byte zero. Retry after restart keeps a
resolved commit only if it was persisted; an interruption before that checkpoint
does not promise the same revision. See the
[recovery contract](serving.md#recover-an-interrupted-acquisition) for the checkpoint
and cancellation details.

A new Hub ID with profiles enabled and no cache override gets a private
Clumsy-owned allocation under `<profiles-root>/model-cache/`. Such a row has
`can_remove: true`. Existing external records, local paths, explicit external
caches and `--no-profile` acquisitions remain externally managed and cannot be
deleted through Clumsy. For eligible removal, unload and wait for downloads to
stop, then send the URL-encoded `model` query parameter with an empty body:

```sh
curl --fail-with-body -G -X DELETE http://127.0.0.1:8000/models \
  --data-urlencode 'model=owner/repository/path/model.gguf'
```

The final registered reference removes the whole owned allocation, including
shards and partial files, while preserving deployment preferences. Other aliases
retain its files. Selected models, configured media references and active
downloads block deletion; clear a media configuration that uses the allocation
before removing it. An interrupted deletion stays visible and needs another
explicit delete; see
[owned removal](serving.md#remove-an-owned-acquisition). Do not rely on the stock
picker's Delete action to perform this request.

A completed split GGUF with a supported architecture and weight format can load
using that same registered ID. Choose **Load Model**, wait for readiness, then
select the ID for chat. Acquisition and inspection validate the complete file set;
model loading also checks architecture, decoder, chat assets and device admission.
A missing or malformed member is rejected before replacing the selected healthy
model. Retry and eligible whole-allocation removal follow the same rules as other
registered sources.

### Stock 0.13.4 management quirks

These are upstream client behaviors; use the native status and operation results
when checking what Clumsy actually did.

| Client behavior | Native check or control |
| --- | --- |
| Download acceptance may be shown as completion; live byte progress is incomplete | Check Clumsy's Downloads view or `/api/downloads/{id}` for a terminal state. After restart, use the latest `download` record in `/models`. `/models/sse` exposes live progress and completion events. |
| A client Cancel action may stop observation without cancelling acquisition | Cancel through Clumsy's Downloads view, `/api/downloads/{id}/cancel` or `/models/unload` with the exact model ID; wait for terminal cancellation. |
| Picker Delete does not reliably use the selected provider's deletion operation | Send `DELETE /models?model=ID` directly, with the ID URL-encoded and no body, for an eligible `can_remove: true` source. Local/external/no-profile sources return `409 model_removal_unsupported`; runtime use can also block an owned removal. |
| Media aliases can appear in the chat selector despite `capabilities.chat: false` | Select the exact loaded text ID for chat; configure image, transcription and speech aliases in their separate settings. |

See the [management API contract](serving.md#explicit-provider-model-management)
for routes, event names, ID guards and source limits. These client limitations
remain upstream behavior; this recipe uses stock Open WebUI without a client
fork or patch.

## Try chat, generation and editing

For text chat, send a short message and a follow-up that refers to it.

### Attach an image for chat

First load the image-enabled chat checkpoint described above and check its
actual `/api/status` capability. For a fresh Open WebUI data directory, use this
model metadata in the launch environment:

```sh
export DEFAULT_MODEL_METADATA='{"capabilities":{"builtin_tools":false,"vision":true}}'
```

For an existing installation, enable **Vision** on the selected model under
**Workspace → Models → Edit**. Saved global settings and per-model overrides
take precedence over new environment defaults. The served alias must still
match the chat connection's model ID.

Start a new chat, use **+ → Upload Files**, choose one PNG, JPEG or WebP, and
send a question about it in the first user message. Wait for the upload to
finish before sending. Ask a text-only follow-up about the same image, reload
the conversation, then ask another image-dependent question. This checks both
model input and stored history. Caption accuracy depends on the checkpoint;
successful transport alone does not establish that an answer describes the
image correctly.

Open WebUI stores the upload and its reference in the conversation under
`DATA_DIR`. On each request it resolves the stored file into a base64 data URL,
then converts the browser's chat content into a Responses part like:

```json
{"type":"input_image","image_url":"data:image/png;base64,...","detail":"auto"}
```

Clumsy accepts omitted, null or `"auto"` detail and uses the checkpoint's own
image processor. Explicit `"low"` and `"high"` detail presets are rejected.
The provider request must contain the data URL: Clumsy does not fetch remote
image URLs or resolve Open WebUI file IDs. Open WebUI owns file access and the
conversion; the Responses connection does not need a Clumsy upload directory.

Keep stateful Responses disabled. Open WebUI resends the full history, including
the original image, on text follow-ups and after a page reload. These are
stateless Clumsy requests: the visual encoder and prompt prefill run again.
Open WebUI persistence does not retain a Clumsy numerical KV context. Clumsy's
[named image sessions](images.md#retained-continuation) provide a separate
continuation mechanism, which this connection does not use.

Only one image in the initial user message is supported. A second image or a
new attachment in a later turn is rejected; start a fresh chat to use another
image. Keep text and the expanded image prompt within the configured context.
This workflow describes images with the chat model. It does not invoke Qwen
Image generation or edit the uploaded pixels.

### Generate and edit with Native chat tools

Stock Open WebUI can execute `generate_image` and `edit_image` as client
functions. It includes their definitions in its Responses requests to Clumsy.
The chat model chooses a function; Open WebUI executes it through its configured
Images connection and returns a textual result. This supports editing a
generated image in the same conversation, repeated edits and saved-reference
reuse after reload.

First configure the edit-capable Qwen Image pipeline and the OpenAI Images
connection above. For the bounded 512x512 workflow, use the
`qwen-image-2.1-q8-gguf-edit` preset and set **both** the generation and edit
sizes in Open WebUI to `512x512`. The earlier `256x256` local-source trial is
not this preset's tested setup. Keep generation and editing enabled, select
their connection-qualified default model, and disable prompt rewriting.
The stock edit adapter uses the configured checkpoint's default (40 for this
Q8 preset, 8 for Turbo); it does not forward additional generation parameters.

Create a separate workspace model based on the loaded chat alias, such as
`local-chat`, under **Workspace → Models**. Use these settings:

| Setting | Value |
| --- | --- |
| Function Calling | Native |
| Stream Response | Enabled |
| Builtin Tools | Enabled; keep the Image Generation category enabled and disable unrelated categories for the first trial |
| Image Generation capability | Enabled |
| Vision | Disabled |
| Temperature | `0` |
| Max Tokens | `1024` |
| Custom Params | Remove the `tools`, `max_tool_calls` and `tool_residency` keys used by the server-owned image recipe |

Keep `ENABLE_RESPONSES_API_STATEFUL=false`. For a fresh
environment, use `IMAGE_EDIT_SIZE=512x512` before first launch; for an existing
database, change the saved connection's **Edit Image Size**. The model's Native
settings and capabilities also need to be saved on the workspace model.
Use **+ → Image** to enable the Image feature in the conversation. With Native
function calling selected, that feature exposes the stock image functions.

Give the chat model an explicit system instruction that matches the configured
image limit, for example:

```text
For this generation-and-editing workflow, always set size to "512x512".
Use generate_image for a new image and edit_image for an edit. For editing,
copy the exact image URL from the successful prior tool result. After success,
briefly confirm completion without claiming to have visually inspected the pixels.
```

The connection's default size is not a restriction on model-supplied arguments.
Stock tool descriptions include larger size examples, and an explicit tool
argument overrides that default. A saved profile with a `262144` pixel cap
rejects a `1536x1024` request even if a fresh preset allows it. A small
model may repeat a failed call; specify a size within the active budgets and
check the actual tool result before treating the operation as successful.

For larger images, fresh Q8 presets allow all
[published 2K sizes](image-generation.md#native-resolution-sizes), including
`2048x2048` and `2752x1536`. Update `max_pixels` explicitly on an existing saved
profile, then change the connection's **Image Size** or give `generate_image`
an explicit supported `size`. Remove the 512x512-only workflow instruction when
using those sizes. Do not set `size` in additional provider parameters: those
parameters override the function argument. The Q8 language encoder and denoiser
remain the preset defaults; available device memory determines whether execution
succeeds.

For native-resolution edits, configure the separate
[reference token and cache budgets](image-generation.md#resource-settings) and
set **Edit Image Size** accordingly. The 512x512 recipe below remains the bounded
one- and two-reference workflow; larger accepted dimensions do not establish
that those edits fit the same GPU. The separate server-owned prompt-only image
tool retains its fixed 512x512 contract.

Start a new text-only conversation and ask for a simple image, then ask to
change one color while preserving its composition. Ask for another edit of
the latest result. Each successful operation should create a new displayed
image and a saved file reference. Reload the conversation and ask to edit the
latest result again; old operations must remain history rather than run again.

For a bounded two-reference composition, generate a second image in that chat
and name the two saved result URLs in the required order. For example, ask to
place the object from image 2 beside the object from image 1. The model's
`image_urls` array determines the order. Open WebUI resolves those saved files
and sends the image bytes as ordered `image[]` parts to `/v1/images/edits`.
The backend accepts up to four references within its combined resource limits;
this Native chat recipe qualifies one- and two-reference use. Choosing the
intended references from an ambiguous conversation still depends on the model.

Successful stock functions save their PNGs as Open WebUI Files and attach them
to the assistant message. Their textual JSON results include stable `id` and
`url` fields, such as `/api/v1/files/FILE_ID/content`. Keep the same Open WebUI
data directory to retain the files and conversation across client and Clumsy
restarts. Reloading the chat does not execute its completed calls again.
Clumsy neither resolves those file IDs nor receives their pixels in the text
model prompt; the stock Images adapter resolves them for the separate edit
request. A successful edit and a displayed PNG do not imply that the chat model
has visually inspected the output.

Use the stock chat **Stop** control while an edit is active. Confirm in Clumsy's
Images status that the same job is cancelled and the service is idle before
retrying. An early stop leaves an incomplete function call and no new image;
retry from the last completed file. A stop after publication can retain an
already completed image. Ordinary text chat can continue after a successful
retry without manually reloading the text model.

This workflow is qualified with stock Open WebUI 0.13.4, greedy Qwen3.5-0.8B
text chat using BF16 KV and an 8192-token context, and the 512x512/40-step CUDA
image recipe. Generation, repeated editing, restart/reload reuse, ordered
two-reference composition, stock Stop/retry and recovery from a rejected size
are covered. Keep long conversation history within the configured context.
Uploaded images combined with function tools remain unsupported; disabling
Vision does not remove user-uploaded images from a request. Files created by
the separate server-owned image tool below are not automatically Open WebUI
Files and cannot be assumed to work as Native edit references. Masks, broad
model-selection reliability and numerical image quality are outside this recipe.

### Generate through the chat model

Configure a Qwen Image pipeline in Clumsy before enabling this tool. Select a
downloaded image preset in Clumsy's management view and choose **Use this model**,
or configure its saved profile through the
[image profile API](image-generation.md#download-a-hub-recipe):

```sh
curl --fail http://127.0.0.1:8000/api/images/load \
  -H 'Content-Type: application/json' \
  -d '{
    "profile": "my-qwen-image",
    "preset": "qwen-image-2.1-q8-gguf",
    "overrides": {"device": "cuda(0)"}
  }'
```

Use a device supported by the executable. Configuration resolves already
downloaded components; download missing preset files before retrying. Configure
the selected profile again after a Clumsy restart. The server uses this image
configuration for the child operation. The model supplies only the image prompt;
it cannot choose component paths, download sources or another image profile.

The chat model must expose Clumsy's supported structured-tool protocol in
`configuration.capabilities.tools` at `/api/status`. In
**Workspace → Models → Edit**, retain **Legacy** function calling, disable
built-in tools, and keep **Stream Response** enabled. Add these **Custom Params**:

```json
{
  "tools": [{"type": "image_generation"}],
  "max_tool_calls": 1,
  "tool_residency": "release_replay"
}
```

Set **Max Tokens** explicitly, for example `512`, so the model can emit the tool
call and a final text reply within the same output budget. For a reproducible
tool-use trial, set **Temperature** to `0` for greedy text decoding. Image
generation still uses a fresh image seed. Qualify positive-temperature sampling
separately for the selected chat model, including its post-tool explanation and
text-only follow-up. Keep
`ENABLE_RESPONSES_API_STATEFUL=false`. Leave **+ → Image** off for this workflow;
that control starts the separate manual generation flow below. The server tool
uses the Responses connection and Clumsy's active image configuration, so it does
not require Open WebUI's separate Images connection.

Start a text-only conversation and ask for a short image description to be
generated. The tool accepts one prompt-only `512x512` PNG operation per response.
Uploaded references, masks, batches and other output sizes are not part of this
tool. Clumsy releases the text worker, runs the image components under the
parent response's admission and cancellation ownership, then restores the text
model with the completed operation in its transcript. The model can continue
the same reply without sending a second client request. Use Clumsy's Images
panel for component and denoising progress; **Stop** in chat cancels the parent
response and its active image child.

The streamed result contains a completed function call and its compact result,
plus an `image_generation_call` item with a stable artifact ID, the effective
prompt and a base64 PNG result. Open WebUI 0.13.4 renders the image item and saves
the complete structured output. The paired result tells the client that Clumsy
has already executed the call; Open WebUI does not execute it again. Its
non-streaming Responses adapter does not preserve the image item, so leave
streaming enabled. A failed image call carries an error result and no PNG;
check the tool result and Clumsy status when no image appears.

Reload the saved conversation, confirm that its image still renders, and ask a
text-only follow-up. Open WebUI rebuilds that request from the saved compact
function call/result pair and assistant text; it keeps the image bytes in the
saved chat and omits the image item from the provider request. Clumsy validates
the replayed operation record without executing it again. The function result
uses an `input_text` content part on output so this client can display it and
convert it back into a compact result string for replay.

Direct Responses clients may also resend the full native output, including the
image item. Clumsy validates the bounded PNG payload and compacts it before
rendering the model prompt; the image and its matching call/result pair represent
one historical operation. Neither path puts the PNG bytes into the text model's
prompt. Requesting a new image can create a new operation; reloading or replaying
the completed one cannot.

Open WebUI retains the base64 image in its own chat database. Clumsy's artifact
store is process-local and is cleared by a server restart; the saved chat image
does not depend on that store surviving. Keep Open WebUI's `DATA_DIR` to preserve
the conversation. This structured image result is stored with the chat and does
not automatically create a separate Open WebUI Files entry. The text model's
post-tool reply receives the operation result, not a visual inspection of the
generated pixels.

To disable the tool, remove its Custom Params or set `tools` to `[]` and
`tool_residency` to `"resident"` together. A release/replay policy requires an
enabled server tool.

### Generate an image

Select **+ → Image**, describe the image, and send. Open WebUI stores the PNG
returned by Clumsy and shows it in the conversation. Turn Image off for ordinary text.
Reload the conversation to check its stored image and history.

The legacy chat workflow calls the text model after generation to write a reply.
That extra text request restores Clumsy's text worker immediately. Disabling
image prompt generation only removes the earlier prompt-rewriting call; it does
not remove this final reply. A small chat model may give an inaccurate caption,
including claiming it cannot generate images beside a successful image. The
image file and generation status are the provider result. A per-model System
Prompt under **Workspace → Models → Edit** can explain that successful image
context represents an already-completed external operation.

For an image without that extra reply, open `/playground/images`, enter the
prompt and generate. The playground calls the image endpoint directly. Clumsy
can leave the text worker released until another text request arrives.
Provider validation errors appear in a popup in this playground.
Download a result before leaving. The playground's generated and edited image
grid is temporary component state and clears on reload; it has no saved
conversation history. A file stored by Open WebUI may remain retrievable through
its file URL, but the playground does not rebuild the grid from those files.
This playground has no Stop control in the pinned release; use Clumsy's Images
panel to cancel its active image job.

Chat shows a general image status; use Clumsy's Images panel for component,
step and memory details. In chat, **Stop** cancels tasks belonging to that chat.
Use separate chats when checking isolation: stopping queued text in chat B must
not cancel an image already running in chat A.
An image failure appears with the current assistant message. The chat model's
wording of the failure can differ from the provider's exact error.

### Edit reference images

After saving the edit-capable connection, open `/playground/images`. Choose
**Add Image**, select a PNG, JPEG or WebP, and wait for its thumbnail.
The prompt field becomes **Describe the edit...**. Enter a short instruction,
such as "Make the red cube blue while preserving the composition", then choose
**Run**. For a two-image composition, add the background first and wait for its
thumbnail, then add the person and check the displayed order. Use an instruction
such as "Place the person from image 2 into the room in image 1." Clumsy accepts
up to four references subject to its combined resource limits. Add images one
at a time when order matters: this pinned UI appends files as their reads finish,
so simultaneous multi-selection can reorder them.

With one attachment, the playground calls Open WebUI's `/api/v1/images/edit`
route with the source data URL and prompt. That backend selects the configured
default edit model, resolves the connection's `edit_size`, and sends multipart
`image`, `model`, `prompt`, `size` and `response_format=b64_json` to Clumsy's
`/v1/images/edits`. Multiple attachments use an ordered data-URL array and
repeated `image[]` multipart parts. The sources do not become Responses chat attachments, and
the playground makes no post-edit text-model request. Open WebUI may normalize
an oriented JPEG before upload; PNG is a useful first transport check.

Check the returned dimensions and download the PNG. Treat the HTTP result,
visible pixels, reference-parity diagnostics and edit quality as distinct checks.
Clumsy's status reports `vision`, `conditioning`, `reference_encoding`,
`denoising` and `decoding` as those phases run. Edits share the text/image FIFO,
so text reloads on the next text request after the edit completes.

The pinned playground shows a disabled **Running...** button while waiting; it
has no Stop action. Cancel an active edit through Clumsy's image job control or
`POST /api/images/{id}/cancel`, and wait for `busy: false` before reconfiguring.
A queued request is cancelled through its own provider connection, and the
server retains its FIFO permit through cleanup once dispatched. Do not infer
provider cancellation merely from navigating away in Open WebUI.

## Thinking controls

The Responses endpoint accepts the pinned client's **Reasoning Effort** setting.
Default or `none` keeps thinking off. `minimal`, `low`, `medium`, `high` and
`xhigh` enable thinking and pass the selected level to the checkpoint template.
For a Boolean-only template such as Qwen3.5's, all positive levels enable the same
thinking mode. Templates with native effort support use their own levels and can
reject unsupported values. Effort does not select a token budget.

The native API's optional `thinking_budget` and `answer_reserve_tokens` controls
set an explicit thinking threshold and output headroom separately. The automatic
[answer reserve](responses.md#thinking-mode) also applies to Open WebUI requests.
At the server's default 128-token output limit it reserves 32 tokens; insufficient
context headroom disables thinking for that model segment. The combined thinking
and answer still use `max_output_tokens`. Set a larger explicit output limit for
requests that need a substantial answer after thinking.

Open WebUI 0.13.4 forwards the flat `reasoning_effort` field when using Responses.
Clumsy accepts that field as well as the canonical
`"reasoning": {"effort": "medium"}` form. Conflicting values are rejected.
The loaded template/tokenizer must expose the supported `<think>` mode.
Native Responses can combine thinking with text-artifact tools and replayed tool
history; configuring a client's tool UI is separate from the reasoning setting.

Keep **Stream Response** enabled to show thinking separately. Clumsy emits a
Responses `reasoning` item with `reasoning_text` content, followed by the final
answer message. The pinned client's Responses path requires structured reasoning
items; its chat-completion tag detector does not process Responses text.
Open WebUI 0.13.4's non-streaming adapter displays only the final answer.

In **Model controls → Controls → Advanced Params**, set **Reasoning Effort** to
`medium`, **Temperature** to `1` for the short Qwen3.5-0.8B check, and **Max Tokens**
explicitly (for example, `1024`). Small total output budgets can expire before the answer finishes. Native
buffered and streamed responses carry the same reasoning and answer, and native
output items can be replayed unchanged. The server may force a reasoning closure
to respect an explicit thinking budget or keep the answer reserve. Per-segment
metadata reports the effective mode and threshold; a segment switched to
nonthinking emits ordinary answer text. See
[Responses reasoning](responses.md#thinking-mode) for the full accounting contract.

## Speech transcription boundary

Clumsy's shared [transcription endpoint](audio-transcription.md) accepts mono PCM16/F32 WAV
at 8–48 kHz or one mono/stereo WebM/Opus track, for at most 30 seconds. It decodes
and normalizes audio internally to mono 16 kHz. Its configuration is separate
from the chat model and is process-local: configure the recognizer again after
restarting Clumsy. Source metadata selects Whisper or native HF Qwen3-ASR.
Use the exact configured alias in Open WebUI, for example `whisper` or
`qwen-asr`, with multipart requests.

The pinned
[voice recorder](https://github.com/open-webui/open-webui/blob/v0.13.4/src/lib/components/chat/MessageInput/VoiceRecording.svelte)
prefers WebM/Opus when supported. Keep `USE_SLIM_DOCKER=true` so Open WebUI
forwards the original recording instead of its normal MP3 preprocessing.
A MIME allowlist or a renamed extension does not change encoded bytes. See the
pinned [audio router](https://github.com/open-webui/open-webui/blob/v0.13.4/backend/open_webui/routers/audio/__init__.py)
when changing the client version.

### Connect the microphone

Point **Admin Panel → Settings → Audio → Speech-to-Text** directly at the same
Clumsy base URL used for chat and speech output:

| Setting | Value |
| --- | --- |
| Engine | OpenAI |
| API base URL | `http://127.0.0.1:8000/v1` |
| API key | Clumsy's configured key; empty for a no-key server |
| Model | Exact configured transcription alias, for example `whisper` or `qwen-asr` |
| Request format | Multipart |
| User transcription language | English for Whisper; a supported forced language for ASR, or omitted for ASR detection |

For a fresh data directory, these exports seed the speech settings before
`open-webui serve`:

```sh
export AUDIO_STT_ENGINE=openai
export AUDIO_STT_OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1
export AUDIO_STT_OPENAI_API_KEY="${CLUMSY_INFERENCE_API_KEY:-}"
export AUDIO_STT_OPENAI_API_REQUEST_FORMAT=multipart
export AUDIO_STT_MODEL=whisper
export AUDIO_STT_ALLOWED_EXTENSIONS=wav,webm
```

For a recognizer configured as `qwen-asr`, set `AUDIO_STT_MODEL=qwen-asr`.
This selects the request alias; native architecture selection still follows
the configured source metadata.

For existing data, update the saved settings. The configuration API is
`GET /api/v1/audio/config` followed by `POST /api/v1/audio/config/update` with the
complete current `stt`, `tts` and optional `realtime` forms. Preserve unrelated
fields and credentials. Set `stt.ALLOWED_EXTENSIONS` to `["wav","webm"]` through
that API if desired; the admin form does not expose the extension list.

The native [WebM/Opus contract](audio-transcription.md#webmopus-contract) owns
codec trimming, stereo downmix, the decoded 30-second limit and bounded uploads.
The existing Clumsy Host/Origin checks, upload deadline, FIFO and cancellation
apply to this direct connection. No separate HTTP audio adapter is required.

The pinned Chromium WebM/Opus microphone path has been exercised with Whisper
and Qwen3-ASR in Open WebUI 0.13.4. The ASR check records through Chromium with
a supplied microphone WAV, receives HTTP 200 and verifies the transcript in
the composer. It establishes browser recording, forwarding and insertion;
physical microphones and browser permission UX remain separate checks.
MP4/AAC and Ogg
recordings from other browsers remain unsupported. Keep recordings within
30 seconds: Open WebUI's counter does not stop them at the native limit.
A provider error appears in the app; retry with a shorter valid recording.

### Connect speech playback

Configure the separate [Qwen3-TTS speech endpoint](audio-speech.md) in Clumsy.
The example below uses a CustomVoice preset. A saved Base voice uses the same
connection with its configured model alias and saved voice ID; see
[reusing a designed voice](#reuse-a-designed-voice) below.
Point Open WebUI's TTS connection **directly at Clumsy**, with these settings:

| Setting | Value |
| --- | --- |
| Engine | OpenAI |
| API base URL | `http://127.0.0.1:8000/v1` |
| API key | Clumsy's configured key; empty for a no-key server |
| Model | `qwen3-tts` |
| Voice | `ryan` |
| Additional parameters | `{"response_format":"wav"}` |
| Split on | Punctuation |

For a fresh client, the corresponding launch defaults are:

```sh
export AUDIO_TTS_ENGINE=openai
export AUDIO_TTS_OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1
export AUDIO_TTS_OPENAI_API_KEY="${CLUMSY_INFERENCE_API_KEY:-}"
export AUDIO_TTS_MODEL=qwen3-tts
export AUDIO_TTS_VOICE=ryan
export AUDIO_TTS_OPENAI_PARAMS='{"response_format":"wav"}'
export AUDIO_TTS_SPLIT_ON=punctuation
```

Keep `USE_SLIM_DOCKER=true`. This preserves the native mono 24 kHz F32 WAV bytes
and `audio/wav` response type through Open WebUI's cache and playback. Non-slim
mode normally converts speech responses to MP3. The cache's internal filename
can still end in `.mp3`; inspect its content and MIME sidecar, not the extension.
Browser/device playback may use its own audio hardware rate; the returned file
remains native 24 kHz.

Enter the model and voice manually. Open WebUI's fallback voice suggestions are
OpenAI voices such as `alloy`, which this Qwen model does not accept. Its model
and voice fields allow free text. Saved model or personal voice overrides can
replace the global default; inspect them if the request uses an unexpected voice.
Use personal playback speed 1 for unchanged timing.

Use a short assistant response and its **Read Aloud** control, then reload the
conversation and replay it. The selected native synthesis is bounded offline
audio: the default is at most 10 seconds per request, configurable up to 24
seconds. Punctuation splitting does not guarantee every sentence fits that cap,
and Open WebUI does not display the native finish-reason header. Long-form or
streaming narration remains outside this integration. Read-aloud Stop stops
playback but does not cancel an already submitted provider synthesis request.

Clumsy also offers [PCM16 audio streaming](audio-speech.md#streaming-audio)
for direct clients. Open WebUI 0.13.4's OpenAI speech adapter awaits the
entire provider body before writing its cache and returning a file response.
Keep `response_format: "wav"` here: its current consumer does not decode
standard speech SSE events or play those chunks progressively.

Open WebUI's speech cache key omits the provider URL and additional parameters.
Use fresh input when checking a changed provider or format so an older cached
response cannot mask the new configuration. Verify both a cache miss and replay.
Synthetic microphone capture establishes the application/codec path; a physical
microphone, device permissions, speaker audibility and other browsers need their
own checks. The native models' numerical qualification limits remain those in
their model/API documentation.

#### Reuse a designed voice

Create and save the voice in Clumsy before selecting it in Open WebUI:

1. In Clumsy's **Models → Speech models**, configure an explicit
   `Qwen/Qwen3-TTS-12Hz-0.6B-Base` speech source and
   `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` designer source. Set a served alias
   such as `qwen3-tts-base`, select **Save defaults**, then **Use this profile**.
2. In Clumsy's **Speech** page, generate a short design preview, listen, and
   save it with a stable voice ID such as `calm-guide`.
3. Use **Speak with a voice** to check different text with that saved voice.
   The **Call this voice from a client** panel shows its exact model alias
   and voice ID.
4. In Open WebUI's speech settings, use that alias as **Model** and the saved
   ID as **Voice**. Keep the same Clumsy URL and WAV parameters above.

For example, the two changed launch defaults would be:

```sh
export AUDIO_TTS_MODEL=qwen3-tts-base
export AUDIO_TTS_VOICE=calm-guide
```

These environment defaults apply to a fresh client; existing saved admin or
personal settings can override them. Enter the ID in the free-text voice field
if it is absent from Open WebUI's suggestions. Clumsy's voice list is exposed
through `GET /api/speech/voices` for the active profile.

The normal speech request uses only the configured model alias, new input text
and saved voice ID. Clumsy loads the prepared Base speaker prompt. The designer
produces previews when creating voices. Saved voices remain in Clumsy's profile
directory across restarts; select the same speech profile and use it again
before sending requests. A different Base source/revision makes the embedding
incompatible, and its voice ID cannot be substituted for a CustomVoice preset.

This first saved-voice mode is **x-vector-only**. Compare the designed preview
with the saved voice reading new text; exact timing, accent and delivery are not
guaranteed. The retained reference WAV permits future preparation for another
Base model. See [voice storage and compatibility](audio-speech.md#design-preview-and-save-a-voice)
and the [numerical qualification boundary](../models/qwen3-tts.md#qualification-boundary).
Saved-voice playback uses the same bounded WAV response and cache behavior
described above.

## Diagnose a connection failure

| Symptom | Check |
| --- | --- |
| 404 for `/chat/completions` | Check the base URL and running Clumsy build. This guide uses the Responses API type for its supported reasoning/tool flow. |
| Rejected function/tool request | Check the current Clumsy build and loaded template capability. Use standard client function declarations with `strict:false`, supported `tool_choice` controls and text results. Hosted tool types and strict schemas are unsupported. The server image tool uses its separate Custom Params below. |
| Newly registered model missing | Use provider `llama.cpp` with Responses, remove fixed chat `model_ids`, and refresh discovery. Preserve separate explicit image-model settings. |
| `model_not_found` or `model_not_loaded` for chat | Explicitly load the intended registered text ID, wait for readiness, and use that exact ID. A normal request never switches models. |
| Download looks finished immediately | Stock 0.13.4 can report acceptance as completion. Check Clumsy's Downloads view or retained attempt; `/models/sse` exposes native events. |
| Acquisition is `interrupted` after restart | Repeat `POST /models` with the same ID. The registry retains the latest phase and persisted revision; the old native worker and job handle are not restored. |
| Remove is unavailable or returns `model_removal_unsupported` | Local paths, explicit external caches, existing external registrations and no-profile acquisitions are protected. For an owned allocation, stop downloads and unload references, then send `DELETE /models?model=ID` with the ID URL-encoded and no body. A pending removal needs an explicit retry after its reported error is resolved. |
| Attachment unavailable or model reported as text-only | Check the selected model's saved Vision capability and Clumsy's `configuration.capabilities.image_input.supported`. Reload Clumsy with `--images --kv-format bf16` when needed. |
| `detail` rejected | Open WebUI 0.13.4 sends `"detail":"auto"`; use a Clumsy build with this compatibility support. Explicit `low`/`high` presets remain unsupported. |
| Second/later image rejected | Start a new chat with one image in its first user message; keep later turns text-only. |
| Image URL/file reference rejected | Inspect the provider payload. Open WebUI must resolve the upload into a PNG/JPEG/WebP base64 data URL before calling Clumsy. |
| Follow-ups reprocess an uploaded image | Expected for full-history stateless Responses. Stored uploads do not imply retained visual features or numerical KV state. Completed image-generation items are replayed as operation records and do not rerun generation. |
| Stored chat image missing after reload | Check that the same Open WebUI `DATA_DIR`, conversation and file storage are in use; inspect upload/file-access failures. |
| Server tool image missing from a completed reply | Keep Stream Response enabled; the pinned non-streaming Responses converter drops image-generation items. Inspect the image-call error metadata and Clumsy's image status for provider failures. |
| Native client function appears but does not execute | Keep Stream Response enabled; stock 0.13.4 executes native client tools only on its streaming path. |
| Playground image grid empty after reload | Expected in 0.13.4: the grid is temporary component state. Download results before leaving; stored files do not restore the grid. |
| Size/step rejection | Match client values to Clumsy's limits. Generation can forward steps through additional parameters; editing uses the server's checkpoint default. Remove a saved `steps: 40` when switching to Turbo. |
| `image_edit_not_configured` | Configure `vision_encoder_weights` and a complete BF16 VAE source before enabling editing. A chat model's Vision switch is separate. |
| No edit model available | Enable the global Image Editing switch and the connection's Edit capability; select its explicit default edit model and save both forms. |
| Edit uses an unexpected size | Set Advanced → Edit Image Size (`config.edit_size`), not just Image Size. The playground uses the saved default edit connection. |
| Edit prefix budget exceeded | Sum all reference latent rows in `max_prefix_cache_bytes`; two 512×512 references need 1 GiB before text for the original DiT. A saved 768 MiB single-reference profile needs a larger explicit cap. |
| Reference-count or mask rejection | Submit at most four references and no mask. Match the prompt/prefix/phase budgets to the combined workload; multiple inputs still produce one output. |
| New exports have no effect | Inspect persisted admin settings. Do not erase the database to change one connection. |
| Host rejected | Use `localhost` or a literal IP. Clumsy does not accept arbitrary Docker hostnames. |
| Image succeeds but text claims otherwise | Check the image/status, adjust the chat model's system prompt, or use Images playground. |

For a new release, inspect its actual outbound JSON and streaming/cancellation
path before extending Clumsy's accepted fields. See upstream
[Open Responses](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-open-responses/),
[image connections](https://docs.openwebui.com/features/chat-conversations/image-generation-and-editing/)
and [environment configuration](https://docs.openwebui.com/reference/env-configuration/).
