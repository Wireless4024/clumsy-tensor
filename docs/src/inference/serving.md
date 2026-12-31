# Server and configuration reference

For an installed executable, Docker and the first dashboard workflow, use
[Start here](index.md). This page brings together server options, saved profiles,
configuration precedence, memory policies and model management. Read the section
for the setting you need; it is not a prerequisite for starting the application.

Source-build examples below run from the workspace root with the repository's
nightly toolchain. Model and backend capabilities remain separate; see
[current limitations](limitations.md).

## Start a server

For a first conversation, use
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) on CPU with a short
context. Run from the workspace root, then chat in the dashboard at
`http://127.0.0.1:8000/` or call the [Responses API](responses.md).

```sh
cargo run --locked --release -p clumsy-inference -- \
  serve Qwen/Qwen3.5-0.8B --device cpu \
  --max-seq-len 1024 --prefill-chunk-size 32
```

This selects the text tower with resident checkpoint weights on one device,
eager generation and the [model/build KV default](limitations.md#paged-attention-and-cache-formats). Weight storage dtypes are preserved,
including F32 recurrent-attention parameters. Start with a short prompt; CPU
computation remains unoptimized and can occupy the execution thread. The
1024-token limit includes the rendered input and generated output. It cannot fit
the default 1024-token handover allowance plus template overhead. For a setup check without a model download, use the
[paged-KV example](../tensors/paged-attention.md#run-a-complete-example).

Qwen's hybrid convolution/DeltaNet state and Gemma's sliding-window state disable
global token-only prefix reuse. [Named text and image sessions](sessions.md#conversations-and-runtime-metrics)
can reuse complete numerical state for compatible continuations. Both Auto serving paths default
to [resident weights on one device](limitations.md#weight-loading-and-placement).
Both can use [native replay for eligible text decode steps](../models/decoding.md#native-decode-replay).
For [still-image chat](images.md), add the `image-io` build feature and explicitly
load with `serve MODEL --images`; ordinary loads acquire only the text component.
Audio and video inputs to Responses remain unsupported. The separate
[transcription command and API](audio-transcription.md) and
[speech output](audio-speech.md) have their own source and input/output settings.
Both use the same inference FIFO
and suspend/restore the selected text model.
Full-checkpoint quality and backend qualification are recorded separately in
[current limitations](limitations.md).

Cargo compiles the executable and its dependencies before launching it, creating
the build outputs when needed. No existing `target/` binary is required. Cargo
options go before `--`; server options go after it. Repeat the features shown in
each command so a previous build's backend or tracing selection is not assumed.

This binds `127.0.0.1:8000` before loading, serves Clumsy Studio at `/`, and
submits an optional preload on the resolved device: saved or explicit settings win;
new profiles prefer discovered CUDA, then HIP, then CPU. `GET /health` returns `200` only when the
model and its KV cache are ready; idle, loading and failed states return `503`.
`GET /api/status` remains available through model changes. This server
is intended for local use and does not implement TLS.
Browser requests must use the same origin, and HTTP Host names must be
`localhost` or a literal IP address. POST bodies use `application/json`, except
the multipart [image-edit](image-generation.md#edit-reference-images) and
[audio-transcription](audio-transcription.md#multipart-transcription-api) routes.

Open the dashboard after `http_listening`; wait for `server_ready` before sending
generation requests. Startup reports each asset, download byte progress about
every five seconds, and model materialization separately. A transferred file is reported
ready only after the Hub call returns successfully. Qwen3.5-0.8B downloads one
approximately 1.75 GB weight file plus tokenizer/template assets. The weight-file
size is separate from process memory for resident tensors, KV/recurrent state,
activations and temporary loading allocations.

### Optional HTTP bearer key

Leave `CLUMSY_INFERENCE_API_KEY` **unset** for the default trusted loopback
setup, including the built-in browser dashboard. To require a key, supply an
operator-generated secret in the server environment before starting `serve`:

```sh
# Generate once; share it only with trusted backend clients via a secret channel.
export CLUMSY_INFERENCE_API_KEY="$(openssl rand -hex 32)"
clumsy-inference serve
```

Every HTTP request then needs `Authorization: Bearer <key>`, including model
discovery, management, `/health` and the dashboard. Missing or wrong credentials
get `401` before any handler runs. An empty key or one containing whitespace
is a startup error, not a way to disable auth. Local stdin is unchanged.
From a client shell with the same secret in its environment:

```sh
printf 'Authorization: Bearer %s\n' "$CLUMSY_INFERENCE_API_KEY" |
  curl -fsS --header @- http://127.0.0.1:8000/v1/models
```

The built-in dashboard has no login flow; use an authenticated API client in
keyed mode rather than putting the key in browser storage or a URL. This is
one shared key with full inference **and management** access, not a WebUI login,
Hub token or OpenAI account key. Keep the listener on loopback and use an SSH
tunnel between hosts: a bearer key does not encrypt HTTP. To rotate it, replace
it on the server and its clients and restart the server.

### Start idle and manage models

Omit MODEL to start the HTTP/dashboard service without acquiring model assets
or opening a numerical device:

```sh
cargo run --locked --release -p clumsy-inference -- serve
```

Load a model through the same configuration resolver and loader used by
`serve MODEL`:

```sh
curl --fail http://127.0.0.1:8000/api/models/load \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-0.8B","overrides":{"device":"cpu","max_seq_len":1024,"prefill_chunk_size":32}}'

curl http://127.0.0.1:8000/api/status

curl --fail http://127.0.0.1:8000/api/models/unload \
  -H 'Content-Type: application/json' -d '{}'
```

`POST /api/models/load` accepts the [configuration-preview request](#inspect-model-configuration)
and returns `202` with a fresh `instance_id` and a loading status. Poll status
until `state` becomes `ready`, `error` or `cancelled`; acceptance does not promise that source,
device or model admission will succeed. The same route performs first load,
replacement and retry. Even the same path, alias or shared profile creates a
new instance. `POST /api/models/unload` returns `200` after retirement finishes;
unloading an idle service succeeds too. Its body is `{}`.

To enable the supported paired visual component, include top-level
`"images": true` beside `"model"` in the load request. It is a top-level
option, separate from `overrides` and saved deployment preferences, and requires an
`image-io` build. Follow the [dashboard image-input steps](using-models.md#chat-about-an-image)
to select **Enable image attachments**. See [image loading](images.md#load-a-model) for
complete API examples and runtime capability reporting.

One model may be loaded at a time. Changes return `409 model_busy` while a model
is loading or has admitted work: partial request bodies, preprocessing, terminal
pending turns, queued/running generation, publication or cancellation/eviction
cleanup. Cancel an operation through its existing transport or session endpoint,
then wait for cleanup before retrying the change. There is no force-unload.

To stop an accepted load, send `{}` to `POST /api/models/load/{id}/cancel`
using the `load.cancel_id` from the load response or `/api/status`. This opaque
ID is available only during that initial load, not for a suspended worker's
automatic restoration. A stale ID returns `409 load_not_active`, even when
the same model is loading again. `202` reports `cancelling`; wait for
`cancelled` (or `error` if cleanup fails) before starting another load.
Cancellation does not remove downloaded files or bring back a retired model.
Download and generation cancellation are separate operations.

Split GGUF loads check the complete source before returning `202`. During this
check the current model can still serve inference, while other model changes
return `409 model_busy`. A received management request can continue after its HTTP
observer disconnects; use status to determine its outcome.

Malformed requests and invalid merged preferences return `400` without replacing
the current model. After a replacement is accepted, the previous worker and its
model owners retire before replacement materialization begins. A later source or
device failure leaves an error state; the previous model is already unloaded.
Submit another load request to recover. A failed CLI preload, including malformed
saved preferences, leaves the HTTP management service available for the same
recovery path.

| `state` | Meaning |
| --- | --- |
| `idle` | No selected model, device or effective configuration |
| `loading` | One identified attempt is retiring its predecessor or loading |
| `cancelling` | The attempt no longer accepts work; wait for retirement and cleanup |
| `cancelled` | Cleanup finished without a loaded model; another load can start |
| `ready` | The selected instance accepts inference |
| `error` | The attempted instance failed; `load.error` carries the diagnostic |
| `unloading` | Retirement is in progress; further changes are rejected |
| `releasing` | A tool, media or embedding phase is releasing the text numerical worker |
| `released` | Text numerical resources are absent; the next text request restores the captured model on demand |
| `reloading` | The FIFO head or an internal tool response is restoring the captured model variant |

Status `model` names the attempted model even after cancellation or failure.
Check `ready` before using it. OpenAI `/v1/models` includes registered text IDs and the selected
alias while loading or suspended, plus configured media aliases marked
with `capabilities.chat: false`. Listing an ID does not load it: ordinary Responses
requests must still name the exact selected text ID. Every explicit load has fresh
progress, assets and metrics. Logical sessions and source images survive
unloading and are rendered/tokenized again by the next model. Old model-specific
token, KV, recurrent and encoded-image state
retire; an image history needs a compatible image-enabled load to continue.

### FIFO model residency

Choose different GPUs for resident chat and direct image generation or editing
to let them run together. For example, `cuda(0)` and `hip(0)` are different
devices. The image job leaves the other GPU's text worker, KV cache and recurrent
state in place. No switch or manual unload is needed.

Requests sharing a GPU run in arrival order through cleanup. This includes
plain text Responses, Chat Completions, session/stdin turns and compaction.
The server still runs one text request at a time, even with multiple decoder lanes.
CPU, split or nonresident text, tools, visual chat, audio and embeddings use
exclusive admission. Tool phases keep their parent's slot.

`--max-pending-requests` bounds active and waiting requests **together** across
devices; exhaustion returns `429 server_busy`. Reading a body already occupies
a slot. Until the server knows which resources a request needs, later requests
cannot pass it. Host and pinned memory limits still apply across both GPUs.

On a shared device, an image request waits for text cleanup and releases the
text worker. Audio also releases text. Auto-retained embeddings can coexist
with admitted text; combined-memory pressure can trigger suspension.
The default `--cache-mode host` exports the last completed ordinary-text context
before release. `--cache-mode resident` discards completed numerical KV;
the next text turn evaluates its full rendered prompt. Configured
`--cache-mode disk` preserves numerical state in its managed disk tier. After
suspension, the text instance and immutable reload recipe remain selected.
The server reloads the worker only when the next text request takes its turn.

In Host and Disk modes, the detached checkpoint contains committed tokens, exact encoded
attention history (BF16, Q8_0, FP8 or TurboQuant) and all initialized recurrent
components. Copies preserve scales, padding and shared codec parameters without
requantization. Import is bound to the same captured immutable `ModelLoadPlan`.
The next rendered prompt must extend the committed token prefix or the optional
earlier checkpoint from a named text session. Otherwise the server evaluates
the supplied full prompt normally.
This is one bounded performance cache for the most recent text context, not
conversation persistence. The FIFO currently re-creates visual contexts from
their source images after suspension. The generation engine supports live Host/Disk
parking when several requests are admitted; the HTTP FIFO still serializes
text turns. There is no mid-generation server preemption.

Host capture checks the existing phase memory policy before copying, including live
model backing, the configured host-copy capacity, registered transfer staging
and bounded recurrent copy workspace. History copies use exact encoded ranges
without a temporary device gather. Suspended numerical state also
counts during image execution and text reload. A capture denial leaves text
ready. A failed/cancelled reload keeps the last valid checkpoint and
`released` state for a later retry. Allocation
checks are snapshots; other GPU processes can still consume memory afterward.
Exceeding the configured host KV payload limit returns
`503 backing_capacity_exceeded` before teardown, leaving the text worker ready.
Phase memory admission failures remain `503 memory_admission_failed`.

`GET /api/status` reports `scheduler` (`policy`, `active`, `waiting`, `capacity`),
`host_cache_bytes` (retained and reserved host backing), `host_cache` (capacity,
retained/reserved/peak bytes and copy counters), `instance_id` and
`worker_generation`. In Disk mode, `disk_cache` reports payload capacity,
retention, pending bytes, optional records, prefix matches/restores, rejection
and publication failures, plus actual fixed/ordinary/worker/standard I/O routes.
Logical token/schema metadata and ordinary Rust object
bookkeeping are outside this tensor account. The generation counter advances on
reload; the logical instance does not change. Disconnects remove waiting HTTP
work, and session cancellation also covers the queue wait.
An active transaction retains its slot until all native cleanup completes.

### Shared KV budget and bounded generation

`--max-cache-bytes` sizes one shared physical state pool independently of
`--lanes` and `--max-seq-len`. The lane count limits executing slots; context
limits each request. The budget includes encoded history, codec parameters and
fixed recurrent state. Page rounding can leave unused bytes. Omit it for the
automatic lane/context allocation. Weights, temporary model workspaces, prepared
image features and allocator-retained memory remain separate accounts.

For example, add `--max-cache-bytes 2147483648 --lanes 4` to a compatible load
to request a 2 GiB shared state pool. This does not promise any particular token
capacity: model geometry, KV format and fixed recurrent state determine it.
Use the existing phase-memory headroom setting for model/workspace admission.

Resident mode reserves each admitted request's bounded growth. Host mode can
oversubscribe device pages when complete continuation promises fit its bounded
CPU store, with external checkpoint consumers included. It backs up and parks
live state at committed boundaries, then restores a selected request with enough
capacity for useful work. Both modes share compatible resident prefixes and
rotate fitting work quanta.
`--max-batch-tokens` limits aggregate tokens per step (default 512), while
`--prefill-chunk-size` limits each request's prefill chunk. Queued prompt tokens
are bounded by `--max-queued-tokens` (default 1,048,576). A smaller pool can
serialize requests; vacant lanes reserve no history capacity. Impossible
requests fail locally with `400 kv_capacity_exceeded`; queue exhaustion uses
`429 server_busy`. Normal temporary pool pressure is handled by scheduling.

`--spec-type` selects what proposes tokens ahead of the model for a lone
temperature-zero text request. `auto`, the default, uses the checkpoint's own
MTP head when the load can use it, or the draft model when one is named; `none`
loads no drafter; `draft-mtp` fails the load without a usable head and
`draft-dspark` without a DSpark draft model. Drafting requires resident weights
and non-FP8 KV without off-device backing. With `--weight-budget-mib`, `--kv-format fp8`,
`--cache-mode disk` or `host` with a nonzero host budget, `auto` skips the checkpoint's head and
explicit drafters and draft models are rejected. The default Host backing
therefore loads no drafter. Use `--cache-mode resident` or `--max-host-bytes 0`
with Host when requesting drafting.
`--spec-draft-n-max` is the most proposals per
round, at most 16; left unset, the caps are 4 for DSpark and 2 for a Qwen3.5
MTP head or a Gemma 4 assistant. A SmolLM3 MTP head proposes one whatever the
cap. The model checks every proposal, so a drafter proposes
and never decides; [drafted rounds](../models/decoding.md#drafted-rounds) lists
when a request drafts and the one way its tokens can differ.
`--spec-draft-model` names a local draft model. A
[DSpark draft model](../models/decoding.md#dspark-draft-scoring) directory, with
its `config.json` beside the weights, attaches whole; its trained block (8 for
`Qwen3.5-2B-DSpark-v2`) bounds the cap. Any other dense Qwen3.5
checkpoint (a safetensors file, index or directory) gives its MTP head to a
model that carries none, such as a GGUF file. For resident SmolLM3, use an
external [MTP file or DSpark directory](../models/decoding.md#drafted-rounds).
Either head accepts `--kv-format turboquant:6:4` for the target. An explicit
donor must load; `--spec-type none` also rejects it. Only the head's tensors
are read, but a directory or index needs every
shard present; naming the one shard that holds `mtp.*` avoids that. The load
overrides are `spec_type`, `spec_draft_n_max` and `spec_draft_model`, and a
saved profile keeps all three; `--spec-draft-model ""` or a `null` override
removes a saved draft model.

`--host-backup-policy early` is the host-mode default: completed retained contexts
can be copied during idle progress, using at most one optional job and half the
host budget. `pressure` starts preservation on demand. Both join pending copies
and reuse valid backing after restoration. Omitted `--max-host-bytes` resolves
to the larger of 64 MiB and twice the decoder allocation for text loads; image
loads retain their 256 MiB default. The phase memory policy includes this complete
declared capacity. Set an explicit smaller cap when the managed host budget
cannot admit that envelope.

`runtime.cache.generation` in `/api/status` reports queued requests/tokens, running
requests, runnable/parked/restoring counts, reserved service blocks, pressure
waits, retained evictions, backup/restore/park operations, promotions and reused
backups. Host-store metrics distinguish unique retained bytes, pending backing,
job payload and staging; these are not interchangeable measures of allocation.
`runtime.cache.allocated_bytes` is the total decoder state, including recurrent
slabs. `kv_bytes_by_device` in the same object counts physical KV pages and
codec tables by device, not occupied tokens. `capacity_blocks` is the actual
page capacity; requested settings remain in the configuration snapshot. See the
[decoder contract](../models/decoding.md#continuous-generation-and-service-sessions).

### Hardware activity

Call `GET /api/hardware` for current readings, with or without a loaded model.
`devices` is keyed by the same selectors as `/api/discovery` (for example,
`cpu` and `cuda(0)`). Each entry has `utilization_percent`, `used_bytes` and
`total_bytes`. Missing measurements are `null`, independently. Studio can
also show the primary GPU's driver memory reading from `/api/status` and
the static capacity from discovery. Memory use never stands in for activity.

On Linux, CPU utilization is the percentage of non-idle, non-I/O-wait ticks
between server samples of `/proc/stat`. The first sample or an invalid
interval has no percentage. RAM in use is `MemTotal` minus `MemAvailable`.
GPU readings use NVML for CUDA and AMDGPU sysfs for HIP, matched by PCI
address. These system-wide numbers include other processes and can differ
from what a compute driver makes available to an allocator.

For the model itself, `runtime.weight_memory.resident_weight_bytes` in
`/api/status` is keyed by placement owner; use
`configuration.effective.placement.owner_devices` to group owners by device.
`load.allocated_weight_bytes` reports progress during loading. An aggregate
without a device mapping is not a measurement on the primary device.

### Disk KV cache

Mode 3 requires both a managed directory and a positive payload byte cap:

```sh
clumsy-inference serve /absolute/path/to/model --device 'cuda(0)' \
  --cache-mode disk --disk-cache-dir ./kv-cache/text \
  --max-disk-bytes 17179869184 --max-host-bytes 0 \
  --max-cache-bytes 2147483648 --lanes 4
```

The same fields are accepted in model-load overrides and saved profiles.
The directory has one active owner and one payload cap across model generations;
use separate directories for simultaneous independent servers. The server uses
immutable source file-generation metadata, model configuration, codec and
placement to identify compatible records. It does not hash the full model.
Replacing or copying source files can conservatively cause a cache miss.

`early` and `pressure` retain their existing meaning. Disk writes and restores
reuse two 4 MiB host slots per execution owner; the complete KV snapshot need
not fit RAM staging. Text-only Disk defaults to zero retained host payload;
prepared image inputs needed for full suspension use the separate host cap
(image loads default to 256 MiB). Those capacities and bounded transfer workspace
remain part of phase memory admission. A zero retained-host cap does not disable
the fixed staging allocation. Worker fallback may add bounded syscall staging.

Only completed file payload authorizes release of resident pages. The full
destination and service reserve must fit before restoration starts. Live
admission also reserves file fragmentation from partial tails, sliding windows
and inherited prefixes. Disk expands preserved context capacity; it does not
make an oversized full-attention working set executable by reading disk on each
token. See [managed disk backing](../models/decoding.md#managed-disk-backing).

Valid complete plain-text prefixes can survive unload or process restart.
Incomplete, checksum-mismatched or incompatible optional records are discarded.
At most 64 indexes of 1 MiB each are retained separately from the payload cap.
This is an optional performance cache, with no active-request or delivered-output
recovery and no power-loss durability guarantee. Prepared multimodal state is
not restart-persistent. `prefix_matches` counts lookup matches;
`prefix_restores` counts successful imports. Check actual I/O counters to see
whether registered native, ordinary native or worker operations ran.

Model replacement/unload and image configuration changes reject while the FIFO
is occupied. There is one selected text model and one configured image pipeline.
The [model registry](#explicit-provider-model-management) records selectable
sources. The [embedding task](embeddings.md#lifecycle-and-observability) can
retain its numerical model alongside supported resident text while combined
admission permits. Audio retires idle embeddings; a direct GPU image job
retires them only on its own GPU. The server does not automatically route
between multiple resident chat models.
The explicit [tool release/replay policy](responses.md#release-and-replay) keeps
the selected service identity while increasing `worker_generation` on each
successful restoration. It preserves logical request metrics and artifacts;
the worker's numerical cache is recreated. Health reflects numerical readiness;
model listing keeps the selected alias visible while it is suspended or loading.

`--profiles-dir`, `--no-profile`, listener settings, request capacity and stdin
options belong to the persistent server. CLI model settings apply to its optional
preload; later HTTP loads supply their own request overrides and read the shared
profile root. Successful API loads initialize missing preferences and preserve
existing files. `save_profile` is not an API request field; explicit HTTP profile
editing uses [`/api/models/defaults`](#save-defaults-without-reloading). Device, context, KV,
lane, packing, placement and generation-default edits take effect on the next
load. Read-only previews remain available in every lifecycle state.

Stdio-only `--no-http` requires MODEL and `--stdin-json`. Dynamic
model management uses HTTP, including the embedded
[dashboard controls](sessions.md#manage-models-in-the-browser).

### Discover and prepare models

The dashboard's shared [model library](model-library.md) adds alias registration,
repository file inspection and generic acquisition for text, image, speech and
adapter assets. `GET /api/discovery` publishes the build's family/role catalog and
startup device inventory. `GET /api/library` lists named sources;
`GET /api/sources/complete` completes aliases, server paths and Hub paths.
The text-specific routes below continue to prepare and inspect chat assets.

Image pipeline recipes use the same job lifecycle and profile root. See
[image recipes and saved profiles](image-generation.md#download-a-hub-recipe)
for composite GGUF acquisition and its separate runtime-readiness status.

Catalog discovery and source preparation work while the server is idle or another
model serves. They do not change the selected instance, reserve a model lane or
open a numerical device. Start with the recorded sources, then inspect an explicit
path or Hub ID against existing local/cache files:

```sh
curl http://127.0.0.1:8000/api/models/catalog

curl --fail http://127.0.0.1:8000/api/models/inspect \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-0.8B"}'

curl --fail http://127.0.0.1:8000/api/downloads \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-0.8B"}'
```

With the `hf-hub` feature, `GET /api/hub/models/search` provides repository-only
search. The dashboard uses `/api/sources/complete` to combine repository, folder,
file, alias and server-path completion. Both use the server's existing Hub
endpoint and credentials; the browser calls only its own Clumsy server. The Hub
client captures this configuration before the server starts accepting requests,
so search never rereads credential files on the serving thread. Restart the server
after changing its Hub configuration. An initialization failure leaves local
serving available and returns a sanitized `hub_search_unavailable` search error.
For example:

```sh
curl --fail --get http://127.0.0.1:8000/api/hub/models/search \
  --data-urlencode 'q=Qwen/Qwen3.5' --data-urlencode 'limit=8'
```

The trimmed query must contain 2–200 characters. Obvious paths and URLs, control
characters, duplicate parameters and unknown parameters are rejected. Optional
`limit` is 1–8, defaulting to 8. The response contains `query`, `cached` and a
`models` list; each suggestion contains `id` and nullable `pipeline_tag`,
`library_name`, `gated` and `downloads` metadata. Search does not fetch individual
model files, validate architecture support, download weights or change the loaded
model. **Server path** accepts local paths separately.

The browser waits for a 300 ms typing pause, cancels obsolete requests and ignores
late results. Each server caches up to 32 queries for 120 seconds, allows one
upstream search at a time with at least 300 ms between starts, and applies an
8-second deadline. Cached results remain available during a search cooldown.
There are no automatic retries. An upstream HTTP 429 starts a conservative
60-second cooldown because the current Hub list client does not expose its reset
headers. Clumsy returns `Retry-After` and `error.retry_after_seconds` for its own
429 responses.

Search errors use the ordinary API error envelope: `invalid_parameter` (400),
`hub_search_busy` or `hub_search_rate_limited` (429), `hub_search_failed` (502),
`hub_search_unavailable` (503), or `hub_search_timeout` (504). Without `hf-hub`, the
endpoint returns unavailable before validating the query. An exact source can
still be entered when autocomplete fails; ordinary source support and loading
checks continue to apply. The [search owner](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/server/hub_search.rs)
defines the query, cache and request limits.

Inspection always uses cache-only acquisition. A valid request returns `200` with
`availability: "available"` or `"unavailable"`, a result or diagnostic, and progress
for the assets actually inspected. An unavailable result can mean missing files,
invalid metadata, unsupported source format or unreadable files; it does not prove
that a remote file is absent. It is not an exhaustive missing-file inventory.
Uncached config/index metadata can prevent discovering later files. Offline index
selection follows the ordinary loader: an absent cached index permits an available
monolith, while a found index requires all its referenced shards.

Inspection also reports owner-derived `capabilities` once source configuration
resolves, even if later chat or weight preparation fails. They are architecture
and build facts; no device is opened and no GPU inventory or memory admission is
implied. If source configuration cannot be resolved, capabilities are `null`.

`POST /api/downloads` returns `202` with a fresh attempt `id`. It acquires the
selected chat assets, inference generation metadata and complete selected weight
files through the shared Transformer source loader. It validates headers without
constructing a model, Tensor, generator or KV cache. Native embedded chat assets,
explicit local chat overrides, HF-directory precedence and pinned Hub revisions
follow the same rules as loading. Local sources are validated in place; they are
not copied into another cache. Hub preparation supports HF Safetensors repositories
and named GGUF selectors such as `owner/repository/path/model.gguf`, through the
same architecture-dispatched loader. A named GGUF selector cannot also specify a
subfolder. Arbitrary remote native archive filenames are not accepted.

#### Split GGUF files

To acquire a complete standard GGUF split, select any numbered part. For example:

```sh
curl --fail http://127.0.0.1:8000/api/downloads \
  -H 'Content-Type: application/json' \
  -d '{"model":"/models/tiny-Q8_0-00002-of-00003.gguf"}'
```

The server checks all three parts in `/models`, leaving them in place.
You can also supply a local directory as `model` and a numbered member's relative
filename as `subfolder`; both forms perform the same raw file-set validation.
For Hub acquisition, use `owner/repo/path/to/tiny-Q8_0-00002-of-00003.gguf`;
siblings are downloaded from the same commit, directory, stem and part count.
The completed job's `result.files` lists paths starting with part 1. A missing
part, inconsistent split metadata, or duplicate tensor name fails the job.
A neighboring monolith or a different quantization is never a substitute.

To make such files locally, use a GGUF-aware tool, for example
`llama-gguf-split --split-max-tensors 20 input.gguf /models/tiny-Q8_0`.
Plain byte splitting does not give each part a GGUF header. Inspection and
download check file headers, tensor byte ranges, and the joint inventory, not
tensor values or chat assets. An unknown on-disk layout cannot be checked and
is rejected; a known layout does not need an inference decoder. These paths
report no numerical model capabilities.

Supported GGUF architectures and weight formats can load the complete set through
the ordinary model-loading API, selecting any numbered member or a local
directory whose subfolder names that member. The loader keeps each file's tensor
offsets and uses the first part's model metadata with the combined tensor
inventory. Explicit server loads validate the complete source before replacing a
healthy selected model; a missing or malformed member leaves that model available.
Acquisition success alone does not establish architecture, decoder, chat-asset or
device support. After loading, wait for readiness before requesting inference.

The preparation request has acquisition fields only:

| Field | Meaning |
| --- | --- |
| `model` | Required explicit server-side path, Hub repository ID or named Hub GGUF selector |
| `revision`, `subfolder` | Override saved source preferences; defaults are `main` and empty. Empty subfolder clears an inherited subfolder. |
| `chat_assets` | Optional explicit local tokenizer/template directory, captured for the registered ID |
| `adapter`, `adapter_revision` | Optional [LoRA adapter](#serve-a-lora-adapter) acquired with the model, and its Hub revision (default `main`); the request then registers as `<model>+<adapter>` |
| `cache_dir` | Optional externally managed Hub cache directory, captured for the registered ID. A new Hub ID with profiles enabled and no cache override receives a private Clumsy-owned allocation. |
| `offline` | Download operation uses existing files only; inspection always enforces this |

Device, context, placement, KV, sampling, served alias and `save_profile` are not
accepted. Source preference resolution does not validate numerical settings or
read placement/sampling files. A retry keeps its original resolved source options,
including cache and chat-asset paths, even if saved preferences subsequently change.
Invalid deployment-only values do not block acquisition; malformed settings JSON,
an unsupported settings format or invalid source metadata still fails resolution.

| Route | Result |
| --- | --- |
| `GET /api/models/catalog` | Saved profiles and recorded source hints, current selection, and download attempts |
| `POST /api/models/inspect` | Read-only local/cache availability check |
| `GET /api/downloads` | Active and retained attempts plus limits |
| `POST /api/downloads` | Start a fresh preparation attempt |
| `GET /api/downloads/{id}` | One attempt's state, source, progress and result/error |
| `POST /api/downloads/{id}/cancel` with `{}` | Request cancellation; terminal attempts remain unchanged |
| `POST /api/downloads/{id}/retry` with `{}` | Start a fresh attempt from a retained terminal attempt's source options; removal or rebinding of that source returns `409 download_source_changed` |

Poll until `state` becomes `succeeded`, `failed` or `cancelled`. Cancellation first
reports `cancelling`; the owner finishes it independently of the HTTP caller.
Terminal progress is frozen. Retry has a new ID and fresh progress. The server
admits one download at a time and retains at most 32 attempts; a second active
attempt returns `409 download_busy`, and an evicted/unknown ID returns `404`.
Native job records are process-local. The model registry separately retains the
latest acquisition phase, resolved revision and error, including interrupted
acquisition after restart. See [recovery](#recover-an-interrupted-acquisition) for
explicit retry and its revision boundary. Completed cached files are reused;
an incomplete file is downloaded again from byte zero. Underlying Hub cache-lock
work can outlive cancellation as described in the [execution guide](execution.md).

With profiles enabled, accepting a download records a source hint in a separate
`catalog.json` beside that source's preferences. This remembers downloaded-only
and failed sources across restart without creating or replacing deployment
settings. A profile retains up to 64 distinct source/revision/subfolder hints.
A new hint replaces the oldest at capacity without removing any registered model
or preferences. Local paths with the same basename share preferences. Hints omit
chat overrides and cache paths; the separate [model registry](#explicit-provider-model-management)
captures those acquisition options for registered IDs. Neither record guarantees
current availability. `--no-profile` keeps registration in memory and disables
source-hint writes. Read-only discovery/inspection creates no files.

Discovery scans local-basename, Hub-repository and named-GGUF profile keys,
up to 32 path components, skipping directory symlinks. It reports malformed entries
without hiding healthy ones and does not enumerate the entire Hub cache.
Recorded locations remain hints:
every action supplies an explicit source. `location_available` only checks a
recorded local path's existence; `availability: "unchecked"` requires inspection.
No previously completed job certifies that its files still exist.

A successful preparation result reports architecture, resolved Hub revision,
the commit of a Hub [adapter](#serve-a-lora-adapter) the source names,
weight-file/tensor counts and stored tensor payload bytes. These bytes exclude
headers and chat files and are not GPU demand. Preparation does not validate
numerical payload contents or establish device/model/generator admission. Load the
source through `/api/models/load` or explicitly load its registered ID to apply
[resource preflight](../models/resource-preflight.md) and establish readiness.
Downloads add discoverable IDs but do not change the selected instance or `/health`.

### Explicit provider model management

The llama.cpp-compatible management routes expose the same download and lifecycle
owners to [Open WebUI](openwebui.md). They are explicit controls: a normal
Responses or Chat Completions request never selects another registered model.
Use Clumsy's configuration editor or `/api/models/defaults` to set a source's
device, context and memory policy before loading it through this smaller API.

| Route | Contract |
| --- | --- |
| `GET /models` | Registered sources, current logical selection, load/removal capabilities and latest download status; `/v1/models` exposes the same registered IDs |
| `POST /models` | Start preparation from the acquisition fields above; returns `200` with `{"success":true}` before completion; native attempt IDs remain available through `/api/downloads` |
| `POST /models/load` | Load a registered `{"model":"ID"}` using its captured source and saved deployment preferences; returns the new `instance_id` |
| `POST /models/unload` | For `{"model":"ID"}`, cancel that ID's active download; otherwise retire that selected model and await cleanup |
| `GET /models/sse` | Live status and acquisition events as an SSE observation stream |
| `DELETE /models?model=ID` | URL-encode the model ID in the query and send no JSON body. Remove an eligible Clumsy-owned allocation or its alias registration; externally managed sources return `409 model_removal_unsupported` |

For example, acquire a repository, observe its progress, then explicitly load it:

```sh
curl --fail-with-body http://127.0.0.1:8000/models \
  -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen3.5-0.8B"}'
curl http://127.0.0.1:8000/models
# Keep this observer in a separate terminal; closing it does not cancel the job.
curl -N http://127.0.0.1:8000/models/sse
```

After preparation succeeds:

```sh
curl --fail-with-body http://127.0.0.1:8000/models/load \
  -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen3.5-0.8B"}'
curl http://127.0.0.1:8000/api/status
```

Wait for `state: "ready"`, then use the exact selected ID for inference. After
the requests finish, unload it explicitly:

```sh
curl --fail-with-body http://127.0.0.1:8000/models/unload \
  -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen3.5-0.8B"}'
```

Loading while that ID is downloading returns `409 download_busy`; ordinary
lifecycle admission still rejects changes with `409 model_busy`. Retirement
validates the model ID and, when supplied, the `instance_id`; it cannot retire
a different selected model. Download cancellation targets its named ID. The
download action can be repeated after cancellation, failure or process
interruption to start a new attempt with retained source options. No download
worker is resumed automatically.

The SSE data envelope is `{"model":"ID","event":"...","data":{...}}`.
Events include `model_status`, `status_change`, `download_progress`,
`download_finished`, `download_failed`, `model_remove` and `models_reload`. Successful
removal emits `model_remove` for the removed registration. Download progress is
per asset; acceptance is not completion. Reconnecting obtains current status;
the stream is not a durable event log. Use the catalogue's `download` record to
reconcile the latest attempt after reconnecting or restarting. Live byte progress
and native attempt history do not survive a process restart.

`<profiles-root>/models.json` durably maps explicit IDs to source selectors,
revision, subfolder, cache directory, chat assets, offline intent and any
[adapter](#serve-a-lora-adapter) with its revision.
Local model, adapter and explicit chat/cache paths are captured against the registration
directory without resolving symlinks; a different restart directory cannot
redirect that source. Public model IDs and Hub selectors are unchanged.
New source downloads use the explicit source string as their ID, `<model>+<adapter>`
when the request names an adapter, and register at acquisition
start, so failed or cancelled attempts remain discoverable. Native loads register
their source ID or `served_model_name` alias only after numerical admission and
profile saving succeed. IDs must be nonblank, contain no control characters and
fit within 4096 bytes; native load validates this before replacing the selected
instance. A first-load source or admission failure creates neither
a registry record nor profile files; an in-process loading/error row is not proof
of durable registration. The record also retains its requested image-input mode.
Successful Hub preparation pins the resolved commit and records preparation metadata.
If a native load rebinds an ID while an older download is pending, that attempt
cannot overwrite the new source or its metadata. The older attempt remains in
`/api/downloads`; its progress and cancellation no longer target the rebound ID.
Retrying that old native job returns `409 download_source_changed`; it cannot
recreate removed storage or overwrite the new binding. An owned allocation cannot
be rebound to a different source or cache through these operations.
Deployment settings remain in their existing per-source profiles.
`--no-profile` uses an ephemeral registry. Restart rediscovers IDs without
restoring a worker or automatically loading a model.

Automatic media suspension remains separate: the selected text instance and
reload recipe survive in `released`, shown as `sleeping` by the provider catalogue,
and the next text request restores them through the existing FIFO. Explicit
unload retires that logical instance and its retained numerical state; later
inference cannot undo it. Acquisition does not change the selected model.

#### Recover an interrupted acquisition

The registry stores only the latest attempt's identity, phase, observed Hub
revision and error. When reopened, a record left `running` becomes `interrupted`;
`GET /models` reports `download.state: "interrupted"` and an `incomplete` status.
The old native job ID is not a resumable handle after restart. Explicitly repeat
`POST /models` with the same model ID to acquire it again, or remove its owned
allocation when it is no longer needed.

While acquisition runs, Clumsy checks for a changed resolved revision every
250 ms and persists it when changed. Terminal success, failure and cancellation
also save the observed revision. A retry uses that captured commit, so a later
change to a Hub branch does not mix revisions. If the process dies before the
anchor revision is resolved and persisted, no pinned-revision guarantee applies.
The catalogue's `download.resolved_revision` is the persisted checkpoint; a live
native job's `progress.revision` may observe it earlier.

Retry reuses complete cached files, including completed GGUF siblings. It starts
an incomplete file again at byte zero; byte-range continuation is not supported.
For a split GGUF, preparation validates the complete sibling set before it can
succeed. Successful file acquisition does not guarantee architecture, decoder,
chat-asset or device admission.

#### Remove an owned acquisition

A **new Hub ID**, with profiles enabled and no explicit or saved cache override,
receives a private cache at
`<profiles-root>/model-cache/<generated-key>/hub`. The allocation belongs to the
logical source, including all shards, chat assets downloaded into that cache and
partial files. `can_remove: true` means Clumsy has recorded that ownership; it
does not override runtime admission guards.

Existing externally managed registry records are never adopted. Local sources,
explicit external caches and `--no-profile` acquisitions have `can_remove: false`
and return `409 model_removal_unsupported`. Their files remain in place.
Local checkpoint roots and selected subfolders cannot point into private model
allocations, including through symlinks. Use the registered model ID to load an
owned acquisition.

After cancelling any acquisition and unloading the selected model, remove an
owned source using the URL-encoded `model` query parameter and an empty body:

```sh
curl --fail-with-body -G -X DELETE http://127.0.0.1:8000/models \
  --data-urlencode 'model=Qwen/Qwen3.5-0.8B'
```

The query follows the [llama.cpp deletion contract](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#delete-models-delete-a-model-from-cache).
Clumsy requires active work to finish or be cancelled before removal.

Removal is refused with `409` while any raw download is active, or while the
allocation is referenced by a selected, loading or automatically released text
model or a configured media pipeline. Busy inference and cleanup also block
removal. An automatic `sleeping` state retains the allocation; use explicit unload
to retire that text instance, and clear media configurations that reference the
allocation. A removed or rebound source cannot be restored by retrying an old
retained native job.

If another registered alias references the same owned allocation, deletion
removes only the requested registration and retains the files. For the final
reference, Clumsy first persists a removal marker, deletes the entire allocation
and removes the registry row last. Other allocations, external cache files and
per-source deployment preferences remain untouched. The accepted operation owns
cleanup even if its HTTP observer disconnects.

A filesystem error or process interruption can leave `removal_pending: true`
and status `removing`. Correct the reported filesystem problem and repeat the
same `DELETE /models?model=ID`; restart does not automatically finish deletion.
There is no background garbage collection or automatic acquisition restart.

Registry updates use an atomic rename, but do not claim durability across power
loss. A stale fixed `models.json.tmp` is a visible write error. Investigate it
and explicitly clean up a confirmed stale temporary file before retrying; the
server does not silently discard it.

### Switch models without rebuilding

Build for the desired backend once, then change only the local checkpoint path
or Hugging Face ID passed to `serve`. The config selects the architecture; there
is no model-family flag or model-specific server. For example, after the HIP
build below:

```sh
MODEL=/models/Qwen3.5-0.8B
# Or: MODEL=/models/gemma-4-E2B-it
# Or: MODEL=/models/SmolLM3-3B
target/release/clumsy-inference serve "$MODEL" --device 'hip(0)' \
  --max-seq-len 1024 --prefill-chunk-size 32 --lanes 2
```

Use `/api/models/load` to replace the checkpoint in the running server, or pass
another source to a new `serve MODEL` invocation. There is one selected text
model, which can remain loaded alongside [embeddings](embeddings.md). The same executable can
also select `--device cpu`; native devices require their compiled backend/images.
Hub IDs require the default `hf-hub` feature and any checkpoint access permission.
Image input additionally needs `image-io` in that binary and an explicit `--images`
or management-load option for each supported Qwen3.5/Gemma4 E2B load. See
[still-image chat](images.md); changing only the checkpoint does not opt into
visual weights or qualify a new backend/image workload.

Chat uses the checkpoint's `tokenizer.json`, `chat_template.jinja` and optional
`tokenizer_config.json` special-token values, including BOS. Rendered chat is
encoded without adding special tokens again. Local/Hub inference loads honor a
scalar or list `eos_token_id` in optional `generation_config.json`; absent/null
uses the model config EOS. These are stop tokens; the request selects
[greedy decoding or sampling](responses.md). See [loading details](../models/transformers.md#hub-resolution).

### Serve a LoRA adapter

Name a saved [PEFT LoRA adapter](../training/lora.md#load-a-peft-adapter) beside
the model, and the load applies it to that model:

```sh
clumsy-inference serve Qwen/Qwen3.5-0.8B --adapter someone/qwen3.5-lora \
  --served-model-name qwen3.5-tuned --device cpu
```

`--adapter` takes what a model source takes: an adapter directory, an
`adapter_model.safetensors` file with its `adapter_config.json` beside it, a Hub
repository ID, or a repository ID followed by the path of the factor file, as in
`someone/qwen3.5-lora/checkpoint-500/adapter_model.safetensors`. A Hub adapter
shares the model's `--cache-dir` and `--offline`, and `--adapter-revision`
selects its branch, tag or commit (`main` when omitted). A management load
carries the same values as top-level `adapter` and `adapter_revision`.

The receiving model owns what an adapter means for it. The transformer library
defines [what is read, what is refused and which projections receive the factors](../training/lora.md#load-a-peft-adapter);
the server only passes the source along. The factors stay separate from the
base weights and apply as a residual on each adapted projection; nothing is
merged, and [merging](../training/lora.md#merge-an-adapter-into-its-base-weights)
remains a separate export. An adapter that cannot be applied in full fails the
load with the option, tensor or projection named, before base weights are read,
and applies nothing. `configuration.capabilities.adapters` reports whether the
resolved architecture accepts saved factors on an inference load.
The factors need resident base weights, so a streamed load fails with an
adapter, whether streaming was requested or comes from the base model's saved
preferences. The adapter is checked before this load resolves its model; a
[split GGUF set](#split-gguf-files) is opened first.

An adapted model is not its base. Without `--served-model-name` it is served and
registered as `<model>+<adapter>`, so the base and each of its adapters keep
their own [registry](#explicit-provider-model-management) entry and
`POST /models/load` with one of those IDs reloads that source. `/models` rows
name the adapter as `source_adapter`. The `+` is a reserved query character:
`DELETE /models?model=` takes it URL-encoded as `%2B`, which
`curl --data-urlencode` writes. A successful download or load records a Hub
adapter at the commit its revision resolved to, as it does the model, so
reloading the ID reads the same factors after the adapter's branch moves. A
download's result names that commit as `adapter_resolved_revision`. Naming the
source with a branch again follows that branch.
`configuration.effective.adapter` in the status reports the source, resolved
commit, rank, alpha and number of adapted projections, and is `null` without an
adapter. The alpha is the one whose ratio to the rank is the applied scale; for
an rsLoRA adapter that is not the configured `lora_alpha`.

The adapter is a per-load option like `--chat-assets`. Saved preferences belong
to the base model and never hold or supply it, and `--save-profile` does not
write it. A download or inspection request that names an adapter acquires or
checks the adapter's files with the model's. When the base has a registered
[Clumsy-owned cache](#remove-an-owned-acquisition), an adapted load or download
under a new ID that names no cache joins that cache instead of fetching the base
again. The registration decides, not the files: an allocation whose download has
not finished is joined as well. An ID that is already registered keeps the cache
captured for it. Each joined ID is a reference to the cache, and the files go
with the last one removed. A base that is registered again after its own ID was
removed does not rejoin. The dashboard load form offers both fields, and a draft
of the live model starts with its adapter, so reloading it does not swap in the
base; leaving the adapter field unset selects the base.

[Workload history](#workload-observation-and-preparation) counts the adapter as
part of the workload. One model preferences directory holds one history, so the
same base under another adapter, or under none, starts it again.

### GPU builds

The native recipes below use SmolLM3, whose first download contains two weight
shards totaling approximately 6.15 GB plus chat assets. Substitute a supported
Qwen or Gemma text checkpoint without changing the backend build.

A GPU build selects its backend and embedded images explicitly. Complete the
[native build prerequisites](../getting-started/scientific-examples.md#native-build-prerequisites),
including the NVPTX Rust target, LLVM host tools and CUDA toolkit. Select the
installed NVIDIA GPU's compilation target with the repository helper, which
needs the builder once:

```sh
cargo build --release --locked -p xtask --target-dir target
source tools/cuda-env.sh --gpu 0
cargo run --locked --release -p clumsy-inference --features cuda,built-in -- \
  serve "HuggingFaceTB/SmolLM3-3B" \
  --device 'cuda(0)' --max-seq-len 32768 --lanes 2
```

The CUDA artifact dependencies generate PTX from the kernel crates and embed it
in this executable. No prior `target/kernels` image or separate `cargo build` is
needed. At runtime, CUDA assembles or reuses cached device code for the selected
GPU. The first build and first assembly can take time; subsequent runs reuse
unchanged outputs. See [CUDA images and tools](../backends/cuda.md#toolchain-and-images)
and [first load of a PTX image](../backends/cuda.md#first-load-of-a-ptx-image),
which also shows the build that embeds cubins for your card.

A successful build is not a GPU execution qualification. Choose a context and
lane count that fit the selected device. With no saved preference, this build
uses BF16 weights and a Q8_0 KV cache because `ggml` is enabled by default.
Pass `--kv-format bf16` to use BF16 for the cache as well.

#### HIP image generation

HIP currently needs an explicit image-generation step before the host build.
After installing the [HIP toolchain](../backends/hip.md), this pair of commands
builds the code objects, embeds them, and starts the server. The processor and
wave width below are for gfx1201 / wave32; select the values for your GPU.

```sh
cargo xtask amdgpu --gfx gfx1201 --wave 32 --all-families --ggml --clean

cargo run --locked --release -p clumsy-inference --features hip,built-in -- \
  serve HuggingFaceTB/SmolLM3-3B --device 'hip(0)'
```

The first command creates `target/kernels/images/<family>.gfx1201.hsaco`
from source. `--clean` removes the shared intermediate Cargo directory after
publishing all requested images. `--ggml` matches the inference defaults.
The second command builds the executable and embeds those images. For OCML
instead of built-in math, pass `--vendor-math` to `xtask amdgpu` **and** add
`vendor-math` to the host Cargo features; those images live in
`target/kernels/vendor-math/images/`. `hip,built-in` alone does not generate missing HIP images;
repeat the preparation step after changing the kernel sources or GPU target.
See [backend qualification limits](limitations.md#backend-and-execution).

#### Fastest build for your own machine

A build for one machine can take more from the vendor's SDK than the recipes
above do:

- the kernels are assembled for exactly your card during the build, so an NVIDIA
  card compiles nothing on its [first load](../backends/cuda.md#first-load-of-a-ptx-image);
- dense matrix products go to the vendor's BLAS, [cuBLASLt](../backends/cuda.md#optional-cublaslt-gemm)
  or [hipBLASLt](../backends/hip.md#optional-hipblaslt-gemm), where it supports them;
- device math functions come from the [vendor's math library](../backends/vendor-math.md).

Beyond the
[native build prerequisites](../getting-started/scientific-examples.md#native-build-prerequisites),
that takes the CUDA toolkit's assembler, device math library and `cublasLt.h`
for NVIDIA, from CUDA 12.9 or later so that the assembler reads PTX 8.8, or
ROCm's device bitcode and the hipBLASLt library for AMD. For these BLAS
commands, choose [`Dockerfile.full`](../getting-started/devcontainers.md#choose-a-variant-in-the-editor).
The single-vendor images build Clumsy kernels but omit the vendor BLAS packages.

On NVIDIA, where the environment helper needs the builder once:

```sh
cargo build --release --locked -p xtask --target-dir target
source tools/cuda-env.sh --gpu 0
export CLUMSY_BUNDLE_SMS=$(nvidia-smi --id=0 --query-gpu=compute_cap --format=csv,noheader | tr -d .)
cargo build --locked --release -p clumsy-inference \
  --features cuda,bundle,vendor-math,clumsy-transformer/cublaslt
target/release/clumsy-inference serve "HuggingFaceTB/SmolLM3-3B" --device 'cuda(0)'
```

On AMD, name the processor `rocminfo` reports for your card, `gfx1201` for an
RX 9070 XT:

```sh
cargo xtask amdgpu --gfx gfx1201 --wave 32 --all-families --ggml --vendor-math --clean
cargo build --locked --release -p clumsy-inference \
  --features hip,built-in,vendor-math,clumsy-transformer/hipblaslt
target/release/clumsy-inference serve "HuggingFaceTB/SmolLM3-3B" --device 'hip(0)'
```

The release selects the Fast
[numerical policy](../kernels/build-configuration.md#numerical-algorithm-policy),
which takes an operation's dedicated fast path where it has one; a build from
source keeps PyTorch's operation order unless you ask for the same. Export it
before the first command of either recipe, so that the kernels and the host
agree:

```sh
export CLUMSY_CONFIG_SET=clumsy.numerical.policy=Fast
```

The result is an executable for this machine. It is built for this CPU, holds
kernels for this card only, and loads the vendor's BLAS when it starts work, so
run it where the SDK's libraries are installed. It also contains output of that
SDK: read
[distributing one binary for NVIDIA and AMD](../development/distribution.md#distributing-one-binary-for-nvidia-and-amd)
before passing it on.

### Packed resident weights

Serving normally packs immutable weights into compact blocks of up to 256 MiB.
The `unpacked-weights` build feature changes the CLI default to individual
allocations; an explicit `--weight-block-mib` overrides that default.
Only populated bytes and alignment gaps are allocated; larger tensors, including
SmolLM3's embedding, keep dedicated allocations. `--weight-block-mib 0` keeps
individual allocations, and another positive value selects a different limit.
On CUDA/HIP, both layouts use the default concurrent loader
for portable checkpoint files, with two reusable 16 MiB registered host slots per
execution owner. It schedules file reads and uploads through the same bounded
pipeline in both GPU completion modes; actual overlap depends on waiting behavior
and available work. The whole checkpoint is not retained in pinned host memory.
`weight_layout` logs the physical block count, logical payload and allocation
bytes; `/api/status` reports actual staging and resident weight memory.

The block limit is an allocation policy, not an upload chunk size: a large block
can use multiple transfers through the bounded slots. CPU and memory-backed
archives retain their ordinary import paths. Packing
preserves checkpoint representations and tied weights; it does not quantize
weights or change KV-cache policy.

### Workload observation and preparation

Serving uses `Heuristic` throughout the nested executor, including spawned
workers. Compatible exact winners and eligible sparse predictions can be reused;
ordinary requests never initiate a timing search. `CLUMSY_KERNEL_AUTOTUNE_EFFORT`
does not change that serving policy. Standalone transcription, synthesis and
other non-serving commands retain the environment-selected effort.

Opt into bounded workload history with `--tuning` JSON, or the same object at
`overrides.tuning` in a model load/configuration request:

```sh
cargo run --locked --release -p clumsy-inference -- \
  serve /path/to/model --tuning '{"mode":"observe"}'
```

After collecting traffic and unloading or stopping normally, explicitly prepare
that history on a later load:

```json
{
  "model": "/path/to/model",
  "overrides": {
    "tuning": {
      "mode": "prepare",
      "effort": "plans",
      "max_cases": 8,
      "max_tokens": 8192,
      "max_lanes": 8
    }
  }
}
```

| Mode | Behavior |
| --- | --- |
| `off` (default) | Normal heuristic serving without workload collection or a model profile |
| `observe` | Collect workload geometry and selection coverage, without measured preparation |
| `prepare` | Restore history and explicitly prepare a bounded selection before readiness, then observe serving |
| `bypass` | Collect geometry while bypassing tuning records, predictions and measurement |

Effort is `plans` (default) or `parameters`. The default limits are 8 cases,
8,192 prompt-plus-feedback tokens and 8 lanes per case, further limited by the
loaded decoder. These are work limits, not wall-time or temporary-memory
guarantees. Live decoder/resource limits still apply. No history means no
preparation; collection starts with normal serving. Unsupported conditioned,
continuation, mixed or all-logits cases remain visible in omitted-case counts.
Preparation constructs fresh valid token inputs; it does not replay user prompts.
The existing one-feedback planner does not establish steady graph replay coverage.

Omitting the setting inherits the saved preference. An explicit object replaces
the whole setting, using defaults for its omitted fields; JSON `null` resets it
to `off`. The usual `--save-profile` and initialization rules govern preference
changes. A new explicit `prepare` load creates fresh sparse profile state;
compatible exact recipes may still be reused, so this does not force every
operation family to benchmark again. A temporary residency reload preserves the
profile and observer and does not repeat preparation while a request is waiting.

The separate `workload.json` sidecar contains bounded shapes/counts, never prompt
content. Compatibility includes the resolved source/revision, configuration and
weight headers/encoding metadata, KV format, actual placement, decoder dimensions
and budgets, prefill chunk size and the per-step `max_batch_tokens` limit, and
for a load with a [LoRA adapter](#serve-a-lora-adapter) its source, resolved
revision, rank and adapted modules.
The key hashes metadata once at load time, not tensor payloads. Local
sources remain subject to their immutable-source contract; this is not a content
certificate. History only proposes workloads, while backend/artifact-specific
kernel recipes retain their own compatibility checks.

One sidecar per model preferences directory replaces older incompatible history.
Missing history starts empty; invalid, oversized or mismatched history is ignored
with a diagnostic. `--no-profile` keeps observations in memory only. Temporary
worker release, model retirement and normal shutdown snapshot outside token
execution and await atomic replacement on the runtime's existing blocking-work
pool. Save failure is logged/reported without preventing numerical cleanup.
Atomic replacement does not imply fsync durability; a crash or unwind can lose
observations since the last save.

`GET /api/status` exposes `tuning.history`, bounded observation totals,
`tuning.preparation`, retention diagnostics and separate cumulative/serving
selection counts. Measured, exact-cache, predicted, heuristic and unenrolled
operations are distinct. Executed preparation cases alone do not establish that
every family was tuned or that a model became faster. See the
[library preparation contract](../models/decoding.md#prepare-inference-before-serving)
and [tuning cache](../kernels/autotune.md#compatibility-and-persistence) for numerical and replay limits.

### GPU completion

`CLUMSY_GPU_COMPLETION=cooperative|blocking` selects the default completion mode
once when each CUDA/HIP owner is created. Cooperative mode is the default; CPU
ignores the setting. Both modes retain loading, transfers and prefetch, and
`unpacked-weights` independently selects the packing default. The server uses
Clumsy's owned local runtime in either mode. Default files use native io_uring
reads and writes when available; the regular-file fallback
uses bounded blocking workers with `Send` staging buffers. Original buffer
owners, permits and fallback copies remain on the local thread. Opening and
metadata use worker jobs too. Explicit StdFile reads can still block when polled.

### Budgeted text weights

Use a hard weight budget to keep only a rolling window on the GPU. For Qwen3.5
text, set `--weight-budget-mib` and choose disk or pinned backing as below.
Keep placement resident on the single `model` owner. The embedding, output head
and final norm stay there; the remaining budget must fit at least one whole
layer per slot. Qwen tries [period-aligned windows](../models/streaming.md#whole-layer-rolling-and-selective-residency)
of four, two or one layers. Images, adapters and explicit drafting require
resident weights.

SmolLM3 can place the tied embedding/output head on CPU. For a 1 GiB GPU
weight ceiling:

```sh
CLUMSY_PLACEMENT='model.embed_tokens=cpu' \
cargo run --locked --release -p clumsy-inference --features cuda,built-in -- \
  serve HuggingFaceTB/SmolLM3-3B \
  --device 'cuda(0)' --weight-budget-mib 1024 --weight-slots 2 \
  --disk-weights --max-seq-len 4096
```

`--placement` overrides `CLUMSY_PLACEMENT`, including an explicitly empty value.
The two reusable GPU slots each receive as many consecutive whole layers as fit
after subtracting resident GPU weights. SmolLM3's BF16 layers are 156,246,016 bytes
each: three layers occupy about 447 MiB per slot. Both slots plus the final norm
require 937,480,192 bytes (about 894 MiB), below the 1 GiB weight ceiling. The
501 MiB tied matrix is resident on CPU and serves both embedding and output
projection. CPU output projection can reduce decode throughput.

Both device slots use the largest selected cluster's capacity, so a shorter
final cluster or a smaller layer kind can reuse the same allocation. Unused tails
are initialized on the device; they are outside the readable logical weight
extent and add no source reads, host retention or upload bytes. The full device
capacity counts against the budget. Canonically shared backings remain separate.

An oversized SmolLM3 layer descends into its declared attention and MLP groups. The
shared planner can descend recursively through declared sequences, but never
invents a tensor slice or execution boundary. Smol's attention and MLP are the
current indivisible leaves. An oversized leaf fails preflight with its path,
required bytes, available slot allowance and minimum weight budget.

Disk mode retains no persistent source-weight cache; it uses two reusable 16 MiB
host transfer slots per used execution owner. Ordinary file reads can still use
the OS page cache. A streaming budget requires exactly one source choice. For retained pinned weights, replace `--disk-weights` with
`--host-weight-budget-mib 6144`; the complete compact source must fit that explicit
host limit. There is no silent fallback between source modes.

The weight ceiling excludes KV, activations, workspace, driver allocations and
host staging. It is not a total GPU or process RAM limit. Streaming uses eager
execution and currently requires all decoder groups to share one execution
owner; only SmolLM3 can place the resident embedding/head and final norm separately. The
streaming planner chooses compact cluster sizes, independently of the resident
`--weight-block-mib` setting. `weight_streaming` logs the resolved slot allowance,
cluster count and resident base; `/api/status` retains live weight/cache counters.

The 4096-token budget example is paired with a default 1024-token compaction
allowance. The actual tokenizer and template determine compaction support,
reported by `/api/status`. Increasing context needs separate KV headroom.

### Saved model profiles

`serve MODEL` automatically reads editable preferences from
`$XDG_CONFIG_HOME/clumsy-inference/profiles/`, or
`~/.config/clumsy-inference/profiles/` when `XDG_CONFIG_HOME` is unset.
Use `--profiles-dir DIR` to select a different profile root.

- Hub IDs keep both components: `Qwen/Qwen3.5-0.8B/settings.json`.
- Named Hub GGUF selectors keep the full relative path, for example
  `owner/repository/nested/model.gguf/settings.json`, so file variants have
  distinct preferences.
- Local directories and files use their basename: `/models/Qwen3.5-0.8B` selects
  `Qwen3.5-0.8B/settings.json`; `/models/trained.safetensors` selects
  `trained.safetensors/settings.json`. Moving the model reuses its preferences.
  Existing paths with the same basename intentionally share a profile;
  rename the model path if it needs independent defaults.
- The explicit model argument always selects the source. A recorded old path
  never redirects loading or prevents reuse.
- Keep the resolved profile directory outside the local checkpoint. For example,
  serve `/srv/models/tiny` with `--profiles-dir /srv/profiles`, not `/srv/models`.

Each profile has three deployment-preference files: `settings.json` for launch settings, `placement.json`
for placement, and `generation_config.json` for request defaults. The first
successful model/generator load initializes missing files. Ordinary launches
and request overrides leave existing files unchanged. `--save-profile` replaces
launch and placement settings, **not** generation defaults. The explicit
[Save defaults action](#save-defaults-without-reloading) replaces all three files
with validated edited intent without loading the model.
`--no-profile` disables reading and writing profiles for disposable runs and CI.
Invalid settings, incompatible placement or failed loading do not reset the files.
Writes publish each file atomically, not the whole profile as one transaction.
The optional `catalog.json` stores only [source discovery hints](#discover-and-prepare-models)
and does not initialize deployment preferences. The root-level
[`models.json` registry](#explicit-provider-model-management) separately retains
explicit IDs and their acquisition options.

To change the sampling policy for requests that omit sampling fields, use Save
defaults in the dashboard or edit the profile's `generation_config.json`, then
load the model again. For example:

```json
{ "temperature": 0.8, "top_p": 0.95 }
```

Both fields are required. A request overrides only the fields it sends; a `seed`
belongs to the request. New profiles start from the shipped template (currently
`temperature: 0`, `top_p: 1`) and import sampling hints from the HF generation
file or native checkpoint **once**. An explicit checkpoint `do_sample: false`
selects greedy; `true` without a temperature uses `1`. When `do_sample` is absent,
only the supplied `temperature` and `top_p` replace the template values. The checkpoint
is never edited. A profile whose generation file is missing is initialized the same
way, whatever launch or placement settings it holds. Subsequent launches read the
saved values, not the installed template.
`--no-profile` uses fresh initialization values in memory without saving them.

For example, after the first successful command:

```sh
clumsy-inference serve Qwen/Qwen3.5-0.8B --device cpu \
  --max-seq-len 1024 --prefill-chunk-size 32
# Reuse the saved model settings.
clumsy-inference serve Qwen/Qwen3.5-0.8B
# A one-run override unless --save-profile is also supplied.
clumsy-inference serve Qwen/Qwen3.5-0.8B --max-seq-len 2048
```

A minimal hand-edited settings file is:

```json
{
  "format": "clumsy.inference.settings.v1",
  "device": "cpu",
  "max_seq_len": 1024,
  "kv_format": "bf16",
  "prefill_chunk_size": 32
}
```

Other saved fields are `tuning`, `phase_memory`, `lanes`, `max_cache_bytes`, `max_host_bytes`, `disk_cache_dir`,
`max_disk_bytes`, `max_disk_files`, `cache_mode`, `host_backup_policy`,
`max_batch_tokens`, `max_queued_tokens`, `compaction_max_tokens`, `spec_type`,
`spec_draft_n_max`, `spec_draft_model`, source metadata
(`source.kind`, `source.id`, `source.revision`, `source.subfolder`), and
`weight_streaming`. Set it to `null` to disable budgeted rolling without changing
placement. Full residency requires every weight group to be marked resident.
To enable budgeted rolling, use `{"source":"disk","budget_mib":1024,"slots":2}` or
`{"source":"pinned","budget_mib":1024,"slots":2,"host_budget_mib":6144}`.
Packing, compute routing and placement caps belong only in
[`placement.json`](../models/placement.md). Use `weight_blocks` to select fixed
or compact packing.
Omitting `default_compute` keeps the supplied primary device. Smol's compute
aliases use device selectors such as `cpu` and `cuda(0)`; Qwen/Gemma retain only
their `model` owner without multi-device routing. Qwen3.5 rolling needs a
resident base profile; the loader streams its decoder layers.

Unknown fields and unsupported format versions are errors. Missing settings use
the ordinary defaults below. `max_seq_len: null` retains the automatic
`min(4096, model limit)` policy, not the context resolved on the last run.
`kv_format: null` keeps the model/build default for text-only loads and selects
BF16 for image-enabled loads; explicit formats use the same
parser as `--kv-format`. A saved explicit BF16 preference stays BF16. Text-only
loads use the shared paged-cache codecs. Image-enabled serving rejects explicit
non-BF16 formats. See [format support](limitations.md#paged-attention-and-cache-formats).

Precedence is **built-in defaults < saved preferences < supported environment
overrides < explicit CLI/API request overrides**. `CLUMSY_PLACEMENT` replaces the entire
saved placement policy; `--placement` wins even when explicitly empty.
Inline placement uses the ordinary packing default unless `--weight-block-mib`
overrides it. That flag also overrides saved fixed/compact block sizing.
Streaming relationships are validated after merging, so `--weight-slots 4`
can use a saved weight budget; an explicit source choice replaces the saved one.
Transport, logging, served API name, cache directory, offline mode, request
capacity, image loading, chat-asset overrides and one-run chat dates are not
persisted. Changes to model settings require a new load; they do not mutate an
already loaded instance.

### Phase memory policy

Fully resident inference can apply a saved policy to declared model, decoder,
loading and tool backing. Configure it in the dashboard's **Phase memory
admission** editor, the load request's `overrides.phase_memory`, or the CLI:

```sh
clumsy-inference serve /srv/models/model --device cuda \
  --phase-memory '{"host_bytes":4294967296,"pinned_bytes":268435456,"device_headroom_bytes":268435456}'
```

All values are bytes. `host_bytes` and `pinned_bytes` default to `null` (no
configured cap); pinned backing is also included in the host total. Zero is a
real zero cap. `device_headroom_bytes` defaults to zero and reserves additional
raw capacity on every used native device. Invalid fields, non-integer extents
and unaddressable sizes reject the configuration.

Omitting `phase_memory` inherits saved preferences. Sending `null`, `{}`, or CLI
`--phase-memory '{}'` resets the policy. A nonempty object replaces it completely;
omitted members use policy defaults. The selected policy stays frozen for that
loaded instance and its return-to-text recipe. This is independent of the
streaming-only `host_weight_budget_mib`; nondefault phase policies currently
require fully resident inference.

The latest decision is shown under **Runtime → Memory admission**. Status exposes
`load.resource_bundle`, `load.memory_admission`, `runtime.memory_admission` and
per-request `memory_admissions`. Shortfalls identify the phase and required
device/host bytes. CPU device capacity remains explicitly unmeasured when no
capacity provider is available.

These limits cover [declared managed backing](../models/resource-preflight.md),
including retained artifact strings across request completion and model unload.
They do not measure total RSS or fully predict execution peaks. Model activations,
attention workspace, runtime I/O buffers and process/driver overhead remain
outside the declarations unless separately supplied; reserve headroom as needed.
Other GPU clients can change capacity after any check, so allocation failures and
rollback remain part of the serving contract.

### Inspect model configuration

`POST /api/models/resolve` previews the same profile merge used by CLI startup.
It reads the selected server's profile root and supported environment overrides,
then applies the supplied request overrides. It does not download assets, open
a model device, save preferences or change the running model.

`POST /api/models/preview` accepts the same body but opens the selected device
and uses only local or cached files. It declares the target and attached heads,
reads selected LoRA factors and checks their projection names and shapes. It
does not materialize base weights, allocate decoder lanes or replace the active
model. A mismatch returns a configuration error. `draft.kind` is `none`, `mtp`
or `dspark`; a head also reports `capacity` after applying the target and block
limits. `adapter` is null or gives the source, resolved revision, rank, alpha
and module count. On successful load, compare `configuration.requested` with
`configuration.effective.draft` and `.adapter` in `/api/status`. The settings
in the profile retain selection policy, including `auto` and unset limits.

The declaration also returns `layer_count`, `tied_embeddings`, the resolved
policy `profile`, and `placement` with the actual group IDs, owners and weight
bytes. `placement.owner_devices` maps each owner ID to its device name; retain
the ID in rules and budgets even when its spelling differs from the device.
`visual` allows independent resident group assignment on the listed
`eligible_devices`. Otherwise the selector names the primary device; `model`
is a single-owner alias. Routing and weight-budget errors return 400. For
resident loads `memory_admission` checks declared weights, staging and lane
state. A phase shortfall returns the plan with `accepted: false` and a
`memory_error` so the user can redistribute work. The snapshot does not reserve
memory, predict the effect of unloading, or include undeclared workspace.
Streaming does not preview a resident placement or admission. Compare the
actual `configuration.effective.placement` in `/api/status` after loading.

```sh
curl --fail http://127.0.0.1:8000/api/models/resolve \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-0.8B","overrides":{"device":"cpu","max_seq_len":null,"kv_format":"bf16"}}'
```

The request requires `model`. Optional top-level fields are `chat_assets`,
`adapter`, `adapter_revision`, `cache_dir`, `offline`, `served_model_name` and
`images` (default `false`). `adapter` names a [LoRA adapter](#serve-a-lora-adapter). The
top-level `images` flag explicitly requests the supported paired processor and
visual weights; it is not an `overrides` field or a saved profile preference.
A native load captures these source options and image-input mode in the
[model registry](#explicit-provider-model-management) after numerical admission
and profile saving succeed; acceptance or a preview does not register the source.
Optional `generation` supplies
complete temporary sampling defaults: `{"temperature":0.7,"top_p":0.9}`. Omission
or `null` inherits the saved/source policy; per-turn sampling still overrides the
loaded defaults. Both values are required when the object is supplied, and the
existing generation file is preserved on an ordinary load. Automatic profile
initialization uses the inherited initialization policy even when this load supplies
temporary sampling. The `overrides` object accepts
`device`, `revision`, `subfolder`, `max_seq_len`, `kv_format`, `lanes`,
`prefill_chunk_size`, `compaction_max_tokens`, `weight_block_mib`, `placement`,
`weight_streaming`, `phase_memory`, `max_cache_bytes`, `max_host_bytes`, `disk_cache_dir`, `max_disk_bytes`, `max_disk_files`,
`cache_mode`, `host_backup_policy`, `max_batch_tokens`, `max_queued_tokens`, `spec_type`,
`spec_draft_n_max` and `spec_draft_model`. Unknown fields are rejected.

| Override | Meaning |
| --- | --- |
| Field omitted | Inherit the saved preference, then the built-in default |
| `max_seq_len: null` or `kv_format: null` | Restore automatic context or KV selection; image-enabled loads select BF16 |
| `max_cache_bytes: null` | Restore automatic lane/context pool sizing |
| `max_host_bytes: null` | Restore the mode default: Host uses 256 MiB for images or max(64 MiB, twice decoder allocation) for text; Disk uses 256 MiB for images or zero for text |
| `cache_mode: "resident"` | Forbid extra host KV preservation regardless of host budget |
| `cache_mode: "host"` | Enable bounded host backing and live parking; zero uses resident growth admission and skips optional capture |
| `cache_mode: "disk"` | Enable managed disk backing; requires nonempty `disk_cache_dir` and positive `max_disk_bytes` |
| `disk_cache_dir: null` or `max_disk_bytes: null` | Remove the configured disk location or cap; the resulting mode must be Resident or Host |
| `max_disk_files` | Positive managed payload-file limit; defaults to 1024. Reservations and in-flight owners count, shared files count once, and Unix admission may use a smaller effective cap to leave process headroom |
| `host_backup_policy: "early"` or `"pressure"` | Select bounded idle backup (default) or on-demand preservation |
| `weight_streaming: null` | Disable budgeted rolling; leave placement unchanged |
| `weight_streaming: {...}` | Replace streaming with the complete tagged disk/pinned policy described above |
| `phase_memory: null` or `phase_memory: {}` | Reset managed host/pinned caps and device headroom to defaults |
| `phase_memory: {...}` | Replace the complete memory policy; omitted members use policy defaults |
| `placement: null` | Restore the ordinary default placement and packing policy |
| `placement: ""` | Clear routing, using the ordinary packing default; overrides `CLUMSY_PLACEMENT` |
| `placement: {...}` | Replace placement with a complete `clumsy.placement.v1` policy |
| `weight_block_mib: 0` | Disable fixed and compact weight packing |
| `subfolder: ""` | Clear a saved subfolder |

Other scalar overrides reject `null`; explicit zero/empty values are accepted
only where their setting allows them. A complete placement object uses individual
allocations if `weight_blocks` is omitted or `null`. An explicit `weight_block_mib`
overrides the object's packing policy. The form shows zero for disabled packing
and the size in MiB for whole-MiB compact blocks. For fixed or fractional-MiB
blocks, the scalar is unset; see `placement.weight_blocks` for the exact policy.

The preview validates settings, streaming relationships and lane/request capacity.
Model geometry, source assets, placement owners and device execution still need
load-time admission. Its `effective` and `capabilities` fields remain `null`
because it does not acquire the source. With `--no-profile`, previews use defaults
and explicit overrides without reading or initializing a profile.

### Configuration schemas

`GET /api/configuration/schema` returns versioned JSON Schemas for the text load
request (`text`) and image profile request (`image`), plus `image_enabled` and
`hub_enabled` build facts. Builds with `audio-io` also include the speech profile
request (`speech`). Schemars derives these from the Rust request types;
custom wire representations and static bounds are annotated beside their owners.
Studio's text, image and speech forms share a schema renderer. The server
determines which fields are available. Studio groups the text settings by
purpose, with **Advanced settings** in each section. The image and speech
forms each have one **Advanced settings** group below the common fields.

The form distinguishes inheritance, explicit values and supported resets. A checked
**Use inherited value** box omits a property; clearing it copies the current
inherited value into the editor. Inspected automatic context and KV values can
also seed the editor. An automatic value that is not yet known, such as a memory
budget, remains explicit **Automatic**; **Set a value** opens manual entry.
Owner-provided `x-null` schema metadata describes what an accepted `null`
actually means. Sampling defaults treat null as inheritance and have no reset
action. Request-only options offer **Leave unset**. Settings that support a reset
offer **Use automatic**, **Use default** or **Clear value**, with **Set a value**
to return to an editable value. Blank input does not mean automatic.
Inherited display values come from `form_values` in a resolution without request
overrides, separately from the latest edited preview. They are not silently
submitted as overrides. An explicit empty subfolder clears
a saved subfolder. Byte budgets use exact integer bytes, including values that
are not whole MiB. Browser numeric input is limited to JavaScript's exact integer
range; the API retains the Rust types' bounds.

Schemas describe request shape and static constraints. **Check settings** still
validates relationships; loading checks source files and device admission. The existing
inspection response supplies dynamic backend and KV capabilities; a schema does
not establish that a model fits memory or that its loader is available. Image
profiles and recipe acquisition are described in
[direct image generation](image-generation.md#shared-saved-profiles).

### Save defaults without reloading

`POST /api/models/defaults` accepts the same typed load request and requires an
explicit complete `generation` object. It validates the merged settings, sampling
and server request capacity, then replaces settings, placement and sampling
defaults for that source-derived profile. It requires profiles to be enabled.

```sh
curl --fail http://127.0.0.1:8000/api/models/defaults \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-0.8B","overrides":{"device":"cpu","max_seq_len":1024},"generation":{"temperature":0.7,"top_p":0.9}}'
```

The `200` response is a configuration snapshot with refreshed `saved` preferences
and `effective: null`. This action acquires no source files, creates no device and
does not reload or modify a serving instance. It saves intent, so source geometry,
placement, device and memory admission remain load-time checks. A running model's
status retains the snapshot captured by its load; use a new preview to read current
disk preferences, then reload to apply them. Omitted load fields are merged through
the same resolver, including supported environment overrides.

Each file is replaced atomically; the three-file save is not a transaction.
Invocation-only cache/chat paths, offline mode, image loading and served name are
never persisted.
Explicit saves and other profile writers use last-writer behavior; coordinate
edits with any in-progress CLI `--save-profile` load or external editor.

### Read admitted configuration

`GET /api/status` exposes a `configuration` snapshot for the selected attempt
(`null` while idle):

| Field | Contents |
| --- | --- |
| `profile_directory` | Selected profile directory, or `null` when profiles are disabled |
| `saved` | Read-time `settings`, `placement` and `generation` snapshots; missing files are `null` |
| `requested` | Merged launch intent and source options; automatic context/KV remain `null` |
| `effective` | Settings with resolved context/KV, the admitted placement report, active sampling defaults, observed Hub revision and the applied [adapter](#serve-a-lora-adapter) after a successful load |
| `capabilities` | Resolved architecture/build facts, model context limit, adapter support and KV choices with admission reasons |

The saved snapshot is refreshed after successful initialization/save. Status
polling does not reread hand-edited files; a configuration preview does, without
changing the active model. `requested.placement` is the editable placement policy;
`effective.placement` is the loader's `clumsy.resolved-placement.v1` report of
group owners, residency, weight budgets and allocation blocks. This reflects
streaming admission and its applied layout.

`load.weights` records startup work, not live cache contents. With budgeted
weights, `load.completed_groups` and `load.total_groups` count only the resident
base. Once the model is ready, a `pending` group marked `streamed` in
`configuration.effective.placement` is deliberately deferred to execution.
Use `runtime.weight_memory` for current residency and cache activity.

Capability `allowed` flags describe architecture and
compiled-codec admission. Device availability, native images and hardware limits
still apply; for example, an attention tile must fit the device's shared memory.
Previewing does not change the model; use `/api/models/load` to apply the
requested configuration.
For a ready instance, `configuration.capabilities.image_input` reports whether
image attachments are enabled. Build support (`image_io`) is separate from
loading that instance's visual component; a text-only load rejects attachments.

The shared [request and validation types](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/server/configuration.rs)
and [profile resolver](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/server/profiles.rs)
own these contracts.

### Export a portable model

Package a supported text/chat model into one self-contained native Safetensors
file, then copy only that file to a compatible Clumsy installation:

```sh
cargo run --locked --release -p clumsy-inference -- \
  export ./models/qwen3.5-0.8b ./qwen3.5-0.8b.safetensors --offline

clumsy-inference serve ./qwen3.5-0.8b.safetensors --offline --device cpu \
  --max-seq-len 1024 --prefill-chunk-size 32
```

The file contains the loaded immutable weights, architecture/configuration, effective EOS,
tokenizer JSON, optional tokenizer special-token configuration and the exact
chat template. It needs no source folder, index or sidecars. Construction uses
the existing architecture registry; this is not GGUF and does not capture a
model graph, executable code, runtime settings or conversations.

`export MODEL OUTPUT` accepts the same local/Hub sources as serving, including
an existing native bundle. Use `--revision`, `--subfolder`, `--cache-dir` and
`--offline` for acquisition, or `--chat-assets DIR` to choose matching local
assets. Without the override, native embedded assets win over adjacent files.
No chat format is synthesized. The output must not exist; export does not read
or save serving profiles.

With `ggml`, the CLI and server can copy a complete GGUF inventory into a
native bundle without re-encoding. The model must declare every weight and
have compatible chat assets. Omit `--quantize-weight` on the CLI. In the
[Library](model-library.md#export-to-a-new-alias), choose **Copy unchanged**
and use a source with embedded chat assets. Partial GGUF copies and
re-encoding are rejected, including when progress reporting is enabled.

For a complete Qwen3.5 or causal Gemma4 E2B image bundle, pass `export --images`.
This loads and includes its declared visual weights, immutable constants and
exact processor assets through the same model/export owners. Load the result
with `serve --images` in an `image-io` build. Embedded processor assets are
authoritative. A default text export does not include an unloaded visual
component. See [portable image bundles](images.md#portable-image-bundles).

By default, export copies source representations unchanged. To quantize weights
during export:

```sh
cargo run --locked --release -p clumsy-inference --features ggml -- \
  export ./models/qwen3.5-0.8b ./qwen3.5-0.8b-q8_0.safetensors \
  --offline --quantize-weight q8_0
```

`--quantize-weight` selects a registered direct encoder. For example, `q8_0`
and `q4_k` require `ggml`, enabled by default.
The saved weight remains packed when loaded. The model-aware policy selects supported BF16
attention/MLP projection matrices in SmolLM3, Qwen3.5 text and Gemma4 text,
including Qwen recurrent linear projections. Embeddings, output heads, norms,
biases, convolution and Gemma per-layer embedding weights remain unchanged.
An image bundle's visual weights and immutable constants also remain unchanged;
this option does not quantize the vision tower.
An alias to a protected consumer keeps the shared canonical weight unchanged.
Selected weights must be unencoded BF16 matrices whose rows fit whole blocks
(32 values for Q8_0, 256 for Q4_K). Unsupported shapes, dtypes or saved gradient declarations, already-encoded
selections and an empty selection fail rather than silently changing or skipping
weights. The report counts newly quantized and retained canonical tensors, not aliases.

#### Uniform and balanced encoding

The base format and layer policy are independent. `--encoding-preset uniform`
(the default) uses the chosen format for every selected projection.
`--encoding-preset balanced` uses three successive model-layer bands:

| Base format | First band | Middle band | Last band |
| --- | --- | --- | --- |
| IQ4_XS | IQ4_XS | Q5_K | Q6_K |
| Q4_K | Q4_K | Q5_K | Q6_K |
| Q5_K | Q5_K | Q6_K | Q8_0 |
| Q6_K | Q6_K | Q8_0 | Q8_0 |
| Q8_0 | Uniform only | — | — |

The band is `floor(layer_index * 3 / total_layers)` using zero-based original
model indices. A 40-layer Q4_K balanced export therefore uses Q4_K for layers
0–13, Q5_K for 14–26 and Q6_K for 27–39. Every eligible projection in a layer
uses the same band; protected weights remain unchanged. The plan does not remove
layers or change model geometry.

```sh
clumsy-inference export ./models/base ./base-balanced.safetensors --offline \
  --quantize-weight iq4_xs --encoding-preset balanced

clumsy-inference export ./models/base ./base-selected.safetensors --offline \
  --quantize-weight iq4_xs --encoding-preset balanced \
  --encoding-tiers iq4_xs,q4_k,q6_k --quantize-layers 14,15,27
```

Explicit `--encoding-tiers` must contain exactly three available direct formats,
start with the base format, and have nondecreasing nominal bits per weight.
`--quantize-layers` keeps unselected layers unchanged and retains each selected
layer's original band. An alias needed by a protected or unselected consumer
keeps its canonical weight unchanged. Selected aliases requesting conflicting
codecs are rejected by name because they share one physical weight.

The versioned policy is `clumsy.projection.balanced.v1`; uniform encoding is
`clumsy.projection.uniform.v1`. The bundle records the policy, base format,
resolved tier formats and layer selection in `clumsy.encoding.recipe.v1`.
These are Clumsy progressive-layer recipes, not llama.cpp mixed-role presets.
They do not introduce a GGUF writer, a new numerical codec, calibration,
requantization or automatic shape fallback.

Q8_0 is lossy weight storage, not calibration or a guarantee of unchanged
answers. Chat assets, effective EOS and configuration retain their original
values. The exported weight encoding does not change the `--kv-format` choice.
Evaluate representative inputs for the model
and backend you intend to use. See [quantized checkpoints](../models/quantized-models.md).
Mixed text-weight/image inference needs its own quality qualification; packaging
and tiny fixture checks do not establish trained image understanding.

The export CLI uses the existing CPU model loader and needs model-sized RAM.
`--buffer-mib` (default 1) bounds the extra weight-copy buffer, not model residency
or asset/header memory. Quantization additionally holds one selected tensor's
CPU input/output and encoder scratch; the copy-buffer setting does not bound it.
No generation is run during export and no full-weight snapshot is added.
The [native format limits](../models/transformers.md#portable-single-file-chat-bundles)
apply: imported tensorwide HF FP8 is rejected rather than losing activation
policy, and encoded-weight/backend qualification is not expanded by packaging.

### Local checkpoints and options

For a checkpoint you have already acquired, replace `./models/qwen3.5-0.8b`
below with its local directory:

```sh
cargo run --locked --release -p clumsy-inference -- \
  serve ./models/qwen3.5-0.8b --device cpu \
  --served-model-name qwen3.5-0.8b --listen 127.0.0.1:8001 \
  --max-seq-len 1024 --prefill-chunk-size 32
```

An HF directory needs `config.json` and either `model.safetensors` or
`model.safetensors.index.json` plus all its shards. Chat also needs
`tokenizer.json`, `chat_template.jinja` and any optional `tokenizer_config.json`.
Model-only loading through the transformer library does not need chat assets.

Self-describing [native checkpoints](../models/transformers.md#self-describing-native-checkpoints)
can be served directly as a single file, an index, or a configless directory:

```sh
clumsy-inference serve ./checkpoints/trained.safetensors \
  --chat-assets ./models/original-model --device cpu \
  --max-seq-len 1024
```

The native archive supplies architecture, configuration, and any saved EOS override
and sampling hints.
Portable bundles also contain chat assets; weights-only archives still need
sidecars. By default, embedded chat assets are authoritative when present;
otherwise assets come from the model directory or the parent of a native file/index.
`--chat-assets DIR` selects a separate **local** directory, including for HF
models, without acquiring that source's default chat assets. Supply matching
assets from the original model; no chat format is synthesized. This override
is not written to deployment preferences by `--save-profile`. The registered ID
retains it for explicit provider reloads.

A directory containing `config.json` still selects HF loading. Pass a native
file/index explicitly to use embedded configuration and generation metadata independently of
neighboring `config.json` or `generation_config.json`. Keep an index with all
its shards. Plain weight files without transformer metadata cannot be served
directly. `--subfolder` applies to directories/Hub repositories, not native files.

Model preferences in this table show the built-in defaults, before profile merging.

| Option | Default | Purpose |
|---|---|---|
| `--listen` | `127.0.0.1:8000` | One socket address |
| `--device` | Saved device, otherwise discovered CUDA → HIP → CPU for `serve` | Explicit device selector takes precedence; other commands retain their own defaults |
| `--chat-assets` | Embedded assets, otherwise model directory or native file/index parent | Local tokenizer/template override; captured by the registered ID |
| `--images` | Off | Load the supported paired visual component for image input; requires `image-io`, captured by the registered ID |
| `--adapter` | Unset | [PEFT LoRA adapter](#serve-a-lora-adapter) applied to the model: local directory or factor file, or Hub repository ID; captured by the registered ID |
| `--adapter-revision` | `main` | Hub branch, tag or commit of the adapter; requires `--adapter` |
| `--profiles-dir` | XDG config root described above | Root containing model preferences and the registered source mapping |
| `--no-profile` | Off | Do not read or write profiles; keep model registration only in memory |
| `--save-profile` | Off | Replace saved preferences after successful loading |
| `--placement` | `CLUMSY_PLACEMENT`, then saved policy, otherwise empty | Replace group-prefix compute routing |
| `--weight-block-mib` | `256`, or `0` with `unpacked-weights` | Resident packing cap; `0` keeps individual allocations |
| `--phase-memory` | Saved policy, otherwise uncapped host/pinned and zero headroom | JSON byte limits on declared managed phase backing; resident inference only |
| `--tuning` | Saved settings, otherwise `{"mode":"off"}` | Workload tuning JSON (`mode`, `effort`, `max_cases`, `max_tokens`, `max_lanes`); see [workload observation and preparation](#workload-observation-and-preparation) |
| `--weight-budget-mib` | Unset: resident loading | SmolLM3 or Qwen3.5 text default-device weight ceiling; enables streaming |
| `--weight-slots` | `2` | Reusable streaming slots, at least two |
| `--host-weight-budget-mib` | Unset | Explicit compact pinned-source limit for streaming |
| `--disk-weights` | Off | Bounded file-backed streaming instead of retained pinned sources |
| `--served-model-name` | Positional model identifier, `<model>+<adapter>` with an adapter | Name accepted in API requests |
| `--max-seq-len` | Smaller of `4096` and model limit | Logical request context ceiling; controls physical sizing only without an explicit byte budget |
| `--max-cache-bytes` | Automatic lane/context sizing | Shared persistent state pool byte budget |
| `--cache-mode` | `host` | `resident`, `host` or configured `disk` preservation; saved explicit modes take precedence |
| `--max-host-bytes` | Host: 256 MiB for image loads, otherwise max(64 MiB, twice decoder allocation); Disk: 256 MiB for images, zero for text | Retained CPU backing plus pending-copy budget; staging is separate |
| `--disk-cache-dir` | Unset | Exclusive managed directory for Disk KV; separate from weight streaming |
| `--max-disk-bytes` | Unset | Positive managed file-payload cap required in Disk mode |
| `--max-disk-files` | `1024` | Positive payload-file count cap, clamped below the Unix soft descriptor limit; see [managed disk backing](../models/decoding.md#managed-disk-backing) |
| `--host-backup-policy` | `early` | `early` also backs up eligible idle contexts; `pressure` preserves on demand |
| `--max-batch-tokens` | `512` | Aggregate prefill/decode work per model step |
| `--max-queued-tokens` | `1048576` | Waiting prompt-token occupancy |
| `--kv-format` | Saved preference, otherwise the [model/build default](limitations.md#paged-attention-and-cache-formats) | `bf16`, `fp8`, `q8_0` or `turboquant:K:V`; select `bf16` for dense history or reference comparisons. On CUDA, `fp8` needs an SM89+ image |
| `--compaction-max-tokens` | `1024` | Reserved handover output allowance, paired with the automatic 4096-token context; terminal instruction/template overhead is additional |
| `--lanes` | `1` | Decoder lanes; also bounds evictable retained image contexts |
| `--prefill-chunk-size` | `512` | Maximum prefill tokens per lane per tick |
| `--spec-type` | `auto` | Drafter of a lone greedy text request: `auto`, `none`, `draft-mtp` or `draft-dspark` |
| `--spec-draft-n-max` | Unset | Most proposals per drafted round, 1 to 16; unset is 4 for a DSpark draft model and 2 for a Qwen3.5 MTP head or a Gemma 4 assistant; a SmolLM3 MTP head proposes 1 |
| `--spec-draft-model` | Unset | Local draft model: a DSpark draft model directory, or a dense checkpoint whose MTP head drafts for a model that carries none |
| `--max-pending-requests` | `16` | Total accepted requests, including body readers, active and queued work |
| `--revision` | `main` | Hub branch, tag or commit |
| `--subfolder` | Empty | Model directory inside the repository |
| `--cache-dir` | Hub client default | Hub cache root |
| `--offline` | Off | Resolve Hub files only from the existing cache |
| `--chat-date` | UTC date at prompt preparation or session creation | Fixed [template date](../models/transformers.md#chat-templates) in English, e.g. `--chat-date "03 May 2024"` |
| `--stdin-json` | Off | NDJSON commands and events on stdin/stdout |
| `--no-http` | Off | Stdio-only operation; requires `--stdin-json` |

## Next steps

Return to the [user guide](index.md), choose a [model task](using-models.md), or
find another topic in the [reference index](reference.md).
