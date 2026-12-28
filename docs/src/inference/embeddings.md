# Embedding API

The separate Qwen3 embedding task serves `POST /v1/embeddings`,
`POST /api/openai/v1/embeddings` and `POST /api/openai/embeddings`.
It can run with a bare server or alongside the selected chat model. OpenWebUI
owns document parsing, chunking, vector storage, retrieval and citation display;
Clumsy supplies numeric embeddings and answer generation.

## Configure the Q8 preset

The Q8 preset is configured through the management API of a running
`clumsy-inference serve` process.

For a standalone CUDA executable, include the GPU images and the existing
cuBLASLt projection backend in the build:

```sh
cargo build --locked --release -p clumsy-inference \
  --features built-in,cuda,clumsy-transformer/cublaslt
```

Follow the [CUDA library setup](../backends/cuda.md) for the cuBLASLt shared
library. A library path alone does not enable its Cargo feature. The `built-in`
feature supplies the kernel images; an external-image build must supply those
images through the documented backend configuration instead.

Configure the running server:

```sh
curl http://127.0.0.1:8000/api/embeddings/configuration \
  -H 'Content-Type: application/json' \
  -d '{"profile":"qwen3-embedding","overrides":{"device":"cuda(0)"}}'
```

Use `cpu` when the executable has no native backend. The default source is the
official Qwen3-Embedding-0.6B tokenizer/config with its official Q8_0 GGUF;
both repository revisions are pinned in the
[preset](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/server/presets/qwen3-embedding-0.6b-q8.json).
`GET /api/embeddings/presets` returns its full settings. Configuration resolves
and acquires those files, then captures metadata; numerical weights load on the
first embedding request. The default `retention: "auto"` keeps healthy numerical
weights and their execution owner for subsequent batches.

For existing local sources, override `source` with the tokenizer/config directory
and `weights` with the GGUF path. Set `weights` to `null` to use BF16 safetensors
from `source`. An explicit Hub weight override is an object containing
`repository`, `filename` and `revision`. `cache_dir` and `offline` apply to both
the original checkpoint metadata and weight override.

A profile can attach a local PEFT directory containing `adapter_config.json` and
`adapter_model.safetensors`. For example, with the BF16 `Qwen/Qwen3-Embedding-0.6B`
checkpoint and the `adapter/` subdirectory of
`Isaac74/qwen3-0.6b-lightweight-semantic-mathlib-search-adapter` downloaded locally:

```sh
curl http://127.0.0.1:8000/api/embeddings/configuration \
  -H 'Content-Type: application/json' \
  -d '{"profile":"mathlib","overrides":{"source":"/models/Qwen3-Embedding-0.6B","weights":null,"adapter":"/models/mathlib/adapter","model":"mathlib"}}'
```

Send `"model":"mathlib"` to `/v1/embeddings`. Saved factors are applied without
merging them into the base. The loader checks every query/value projection
(`layers.N.self_attn.q_proj` or `v_proj`) and its widths before replacing the
active configuration. To restore the base, post the same profile with
`"overrides":{"adapter":null}`. Use the same adapter for both indexed documents
and queries; switching the adapter changes the embedding space.

Successful configuration saves `embeddings/<profile>/embedding.json` under
the selected profiles root. Omitted overrides retain saved settings, including
an explicit BF16 selection. After restart, post the same profile to configure
it again; files and source intent are reused, without automatically selecting
a chat model. `--no-profile` disables persistence. DELETE on the configuration
route clears the active embedding configuration and retains its saved settings.

## Request contract

```sh
curl http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding-0.6b","input":["A document passage.","Another passage."],"encoding_format":"float"}'
```

The response has `object: "list"`, the configured `model`, ordered
`data[{object:"embedding",index,embedding}]`, and `usage.prompt_tokens` /
`usage.total_tokens`. Usage includes checkpoint special tokens. Every input
is encoded independently. `X-Request-Id` identifies the native job.

| Field | Supported behavior |
| --- | --- |
| `model` | Exact configured embedding alias; no implicit model substitution |
| `input` | Nonempty string or nonempty list of nonempty strings |
| `dimensions` | Optional integer from 32 through checkpoint hidden width |
| `encoding_format` | Omitted or `float`; base64 and token-ID inputs are unsupported |
| `user` | Optional opaque metadata, at most 1024 UTF-8 bytes |

The JSON body limit is 8 MiB, with bounded string-list parsing. The default batch budget is 32 inputs;
`max_batch` is configurable from 1 through 2048. `max_input_tokens: null` uses
the checkpoint position capacity; an explicit positive value can lower the
request budget. Oversized sequences are rejected before text suspension.
`weight_budget`, `workspace_bytes` and `phase_memory` control resource admission.
They do not redefine the model's context capacity.

## Lifecycle and observability

`GET /api/status` includes `embeddings.configuration`, `capabilities`, `load`,
`residency` and the latest `job`. Residency reports whether numerical weights
are resident, completed loads, cache hits, evictions and the last eviction reason.
OpenAI model discovery lists the configured alias with
`chat:false` and embedding dimensions/context capabilities. The alias belongs
to this task and is not loaded through the text-model management endpoint.

Embedding requests use the shared FIFO. A queued request preserves its captured
configuration. If text is loading, the request waits for that transition before
deciding whether the models can share memory. With `retention: "auto"`, it checks the
combined text, embedding and request backing. A supported resident text plan
stays loaded when both models fit; its worker generation and committed context
remain unchanged. A retained embedding model still admits each batch's actual
input length and output dimensions. Inputs do not share a numerical KV cache.

Memory admission combines the active policies using the smaller host/pinned
limits and larger device headroom. Existing device allocations are marked live,
so they consume capacity without being charged as a second allocation. Host
staging stays charged while its owner remains alive. If retiring text can
relieve a shortage, the embedding request drains its attempted owner, suspends
text and retries once. A shortage in an unrelated memory domain returns an
error without suspension. For example, retiring a CPU model won't help a
GPU-only shortage unless that model requires extra GPU headroom.

Pressure suspension follows the selected text cache mode. Resident mode evaluates
the full next prompt again. Host and Disk preserve compatible completed text state
within their backing limits. Saved host payload remains part of subsequent memory
admission. A failed or cancelled text reload keeps the last valid checkpoint for a
later retry; successful restoration consumes it only after the replacement worker
is ready.

Loading, replacing or restoring a resident text model also checks the idle
embedding model before loading text weights. For example, with 12 GiB of
usable space, switching between 8 GiB and 6 GiB text models can keep a 4 GiB
embedding model loaded if those figures include all backing and workspace.
The old text worker retires first. Admission includes space for queued HTTP
requests even while loading. If retiring the embedding model can ease a
shortage, the server drains the attempt, retires that model and rechecks the
text load.
Unmeasured capacity isn't a verified fit. Only a reported shortage or a typed
recoverable allocation failure triggers a retry, not a validation error,
shader failure or lost device.

Each text request rechecks the pair and, if needed, checks again after
embedding retirement. Configured text KV pages
are already in the persistent plan; prefill temporaries are not a universal
model-derived bound. Set `phase_memory.device_headroom_bytes` to reserve device
space beyond declared backing. The default headroom is zero; the embedding
preset's `workspace_bytes` reserve applies to embedding work, not later chat
prefill. Admission remains a snapshot and cannot prevent another process
consuming memory afterward.

Streaming or lazy text loads, visual-input preparation, audio, CPU image work,
embedding reconfiguration/clear and shutdown retire the idle embedding model.
A direct GPU image request retires embeddings only on the image GPU.
Embedding requests suspend text if they lack a complete text resource and
device plan. Retention does not enable parallel requests or automatically
select another registered chat model.

Set `"overrides":{"retention":"release"}` when configuring the profile to
release embedding weights after every batch and suspend text for embedding
work. Both policies drain file/device work before releasing the FIFO permit.
The next text request restores a suspended instance on demand.
Serialized vectors retain their output-budget charge until the final response
bytes are released, including slow clients that outlive numerical execution.

Disconnecting the caller cancels its request. To cancel an observed active job,
send `{}` to `POST /api/embeddings/<job-id>/cancel`. Wait for `busy:false` before
reconfiguration or removal. Configuration and referenced model storage are
protected while embedding work owns them. If owned model removal is in progress,
starting an embedding job returns HTTP 409 with `model_removal_busy`.
A resource denial returns HTTP 503
with `memory_admission_failed`; invalid model, input, dimension or format fields
return HTTP 400.

See [document retrieval in OpenWebUI](openwebui.md#document-retrieval) for the
query-prefix settings. Clumsy does not add that instruction a second time.
