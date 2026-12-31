# Current inference limitations

This page records the implemented boundary. Follow-up integrations remain here
until implementation and relevant execution checks are complete. A compile, a
small fixture, full checkpoint loading and full-model numerical qualification
establish different things.

## Model entry points

| Capability | SmolLM3 | Qwen3.5 | Gemma 4 |
| --- | --- | --- | --- |
| Local Auto loading and inference lanes | Supported | Supported | Supported |
| Routing from config architectures | Supported | Text tower and opt-in visual component | Text tower and opt-in causal E2B visual component |
| Pretrained/Hub model loading | Supported | Text tower and opt-in visual component | Text tower and opt-in causal E2B visual component |
| Continuous generation | Supported | Eager or [native decode replay](../models/decoding.md#native-decode-replay) | Eager or [native decode replay](../models/decoding.md#native-decode-replay) |
| YaRN rotary scaling | HF `rope_parameters` or `rope_scaling`, applied only on rotating layers; GGUF stays unscaled | `rope_parameters` or a GGUF's `rope.scaling` fields; the longest sequence stays `max_position_embeddings` | HF `rope_parameters` per attention kind, whole-head rotation only; GGUF has no explicit scaling |
| Projected-image library input | Unsupported | Still-image features with MRoPE | Causal E2B features with PAD/PLE |
| Native RGB8 patch preparation | Unsupported | Shared library/service processor | Shared library/service processor |
| Native still-image tower and projector | Unsupported | Dense BF16 encoder | Dense BF16 causal E2B encoder |
| Service image attachments | Unsupported | Opt-in, one initial image | Opt-in causal E2B, one initial image |
| First-order training | Supported | Supported text tower | Supported text decoder |
| CLI, dashboard and Responses serving | Supported | Text and opt-in still-image input on one device | Text and opt-in causal E2B still-image input on one device |
| [Served PEFT LoRA adapter](serving.md#serve-a-lora-adapter) | Plain LoRA factors, applied unmerged | Plain LoRA factors, applied unmerged | Text decoder only, applied unmerged |
| [Auto and server weight streaming](serving.md#budgeted-text-weights) | Whole layers or attention/MLP stages | Whole layers, text only | Not supported; placement groups can load on demand |
| Separate CPU embedding/head placement | Supported | Not supported | Not supported |

The same backend-enabled binary and `serve <MODEL>` command select any of these
architectures from checkpoint metadata. Switching models changes the path/Hub
ID, not source code. The persistent server can load, unload and replace models
through the [management API](serving.md#start-idle-and-manage-models), with one
selected logical text model. Configured image, Whisper/Qwen3-ASR transcription,
Qwen3-TTS synthesis and Qwen3 embedding tasks use the same
bounded inference queue. Only plain chat and direct image requests on
[separate GPUs](serving.md#fifo-model-residency) can run together. The embedding
task can retain weights alongside supported resident text but still takes an
exclusive turn. General multi-model chat routing is not implemented.
Conditional-generation names select the implemented decoder tower. An explicit
`ModelLoadOptions::images` / `serve --images` request additionally loads its
supported visual component and processor assets through the same resident
placement/preflight path. The
[prepared-image library boundary](../models/transformers.md#projected-image-input)
accepts features from a matching encoder for Qwen3.5 and causal Gemma4 E2B.
[Native RGB8 processors](../models/transformers.md#native-image-processing)
prepare patches, and [vision encoders](../models/transformers.md#native-vision-encoders)
produce projected features. Optional `image-io` decoding supplies RGB8 from PNG,
JPEG and WebP. Seeded tiny CPU/native CUDA reference checks cover the resident
processor, encoder, image-conditioned prefill and cached continuation. These
checks do not establish trained visual quality or real-checkpoint service image
qualification. Visual-weight quantization and native HIP image execution remain
unqualified. Audio/video input to these chat models remains unimplemented.
Qwen3.5 can draft with its own MTP head, an external MTP head or an attached
DSpark model. Resident SmolLM3 can draft with a one-step MTP head, external or
kept by a native export, or with an attached DSpark model. A resident Gemma 4
safetensors target can draft with an attached
[Gemma assistant](../models/decoding.md#gemma-4-assisted-decoding), such as
`google/gemma-4-E2B-it-assistant` through `--spec-draft-model`, except with FP8 KV.
Draft heads do not select the target KV codec.
Generation drafts only for
[a lone greedy text request](../models/decoding.md#drafted-rounds) that is not
under reasoning control; rolling loads have no head, and no request drafts
while KV is backed by the host or disk. By default a checkpoint
that carries one loads it where a request can draft, which reserves its
draft state in every cache and lowers the token capacity of a
byte-bounded cache, and a temperature-zero request may then differ from
single-step decoding where the model scores two tokens within rounding.
The server defaults to Host KV; select `--cache-mode resident` for drafting with
ordinary device KV. `--spec-type none` loads no head. A DSpark draft model uses a dense BF16 attention history of its own in
every cache and at most its trained block of proposals per round. Separate speech transcription and synthesis
boundaries are described below.
See [still-image chat](images.md) for API/dashboard inputs, explicit load options,
retained context behavior and bounds.
See [transformer loading](../models/transformers.md).

[Catalog and download management](serving.md#discover-and-prepare-models) prepare
source files while another model serves. Availability is a local/cache snapshot,
not numerical readiness or a memory reservation. Discovery covers saved profiles
and recorded sources, not the entire Hub cache. One preparation runs at a time;
job history is bounded and process-local. The
[dashboard](sessions.md#manage-models-in-the-browser) exposes these controls,
configuration editing and explicit default saving. One text model is selected at a time;
catalog entries and downloads do not create additional resident instances.

The [explicit llama.cpp-compatible model loop](serving.md#explicit-provider-model-management)
supports list, download, load, unload and live status events. Registered text IDs
are discoverable through `/v1/models`; ordinary Responses and Chat Completions
still require the exact selected ID and never autoload another model. Media
aliases carry `capabilities.chat: false`. Automatic FIFO suspension retains the
selected logical model in `released` and restores it on demand. Explicit unload
retires it; for an active acquisition, unload instead cancels the named download.

With profiles enabled, `models.json` retains ID-to-source mappings and captured
acquisition options across restart. Explicit downloads register at acquisition
start; native loads register after numerical admission and profile saving succeed.
First-load source/admission failures create no registry record or profile files.
The registry does not restore active jobs, prove that
cached files still exist or provide byte-range recovery. Named remote GGUF
selectors are accepted, but their architecture, tokenizer and weight layout must
be supported by the shared loader. A selected split-GGUF shard resolves its numbered siblings; see [file selection](model-library.md#select-repository-files). Clumsy-owned download allocations report `can_remove: true` and `DELETE /models` deletes them; externally managed files report `can_remove: false` and return `409 model_removal_unsupported` without deleting anything. The Library offers Hub repository search and a file chooser; see [model library](model-library.md).

The [stock Open WebUI 0.13.4 connection](openwebui.md#install-an-isolated-client)
uses provider `llama.cpp` with API type Responses and dynamic discovery. Its
[progress, cancellation, picker-delete and chat-media quirks](openwebui.md#stock-0134-management-quirks)
remain upstream behavior; native job/status results establish what Clumsy did.
API checks alone do not qualify the actual browser workflow.

Serving also accepts self-describing native archives through the same source
resolver. Portable single-file bundles contain chat assets; weights-only archives
need them alongside the archive or through `--chat-assets DIR`. Plain weight files
are not self-describing. `export MODEL OUTPUT` packages supported models through
the existing CPU loader and bounded writer; it still needs model-sized RAM.
Packaging does not extend architecture, backend or encoded-weight qualification,
capture a model graph, or provide GGUF compatibility. Imported tensorwide HF FP8
is rejected because native export cannot retain its dynamic activation policy.
`export --images` includes the declared visual weights, constants and exact
processor assets for a supported image-enabled load. A default text export does
not create that complete visual bundle; see [portable image bundles](images.md#portable-image-bundles).

The [command-line start recipe](serving.md#start-a-server) uses Qwen3.5-0.8B on CPU with a 1024-token context and 32-token prefill chunks. Its serving path keeps checkpoint weights resident on
one device, preserves per-weight storage dtypes, and executes eagerly.
Qwen's hybrid
convolution/DeltaNet state and Gemma's sliding-window state disable global
token-only prefix reuse. [Named text and image sessions](sessions.md#conversations-and-runtime-metrics)
can instead reuse a complete decoder state at an exact token boundary.
These retained contexts are evictable within the lane count; feature-only replay
after a miss reports zero KV reuse. The short context cannot fit the default
1024-token compaction allowance plus template overhead, and image histories do
not support compaction.

Native HIP ragged lane/state checks and bounded full-checkpoint PPL probes have
passed for Qwen3.5-0.8B and Gemma-4-E2B-it. The probes cover 4,096 targets with
64-token cached chunks and 256 targets with single-token decode, using two lanes
and BF16 weights/KV. Packed PPL stayed within 1.5% of independent execution;
matching HF references were checked separately. See the
[ragged quality recipe](../models/decoding.md#ragged-quality-check).

Separately, one HIP serving binary has completed streamed two-turn conversations
with SmolLM3-3B, Qwen3.5-0.8B and Gemma-4-E2B-it on gfx1201, changing only the
checkpoint path. This bounded check uses a 512-token context, 32-token prefill
chunks, two allocated lanes, BF16 KV and eager execution; all responses stop at
checkpoint EOS. Real chat text/token IDs also match the HF tokenizer/template
path for single-turn and system/multi-turn prompts, with thinking off/on.
This does not qualify native CUDA serving for Qwen/Gemma, larger checkpoints,
long contexts, full-corpus quality, model-specific dashboard interaction or throughput.
Those trained-checkpoint conversations used text inputs; they do not qualify the
new image attachment and retained image-session route.
Strict elementwise HF comparisons are diagnostic, not a full-model quality gate;
PPL acceptance does not establish exact numerical or answer-quality equivalence.

## Text embeddings and document retrieval

The dedicated [Qwen3 embedding task](embeddings.md) accepts strings or ordered
string batches through the OpenAI embedding route. The default 0.6B preset uses
the official Q8_0 GGUF with original tokenizer/config metadata; BF16 safetensors
are available as an explicit source choice. It returns F32 unit vectors with
32–1024 selectable dimensions for this checkpoint. Its 32768-token capacity
comes from model metadata, independently of request memory and batch budgets.
Inputs are not silently truncated. Token-ID input and base64 output are not
implemented.

The default `retention: "auto"` reuses embedding weights across batches and
preserves supported resident text when both fit. `retention: "release"` uses
per-batch loading and text suspension. Warm batches still check their actual
working set. Text prefill workspace uses explicit device headroom; the retained
persistent plan is not a universal activation bound. Direct GPU image jobs
retire only embeddings on their device. Resident text replacements keep them when the pair fits. See the
[residency contract](embeddings.md#lifecycle-and-observability).

Bounded trained CUDA checks cover the 0.6B BF16 model with cuBLASLt, Q8 vector
direction and English/Thai passage ranking; a seeded tiny model also runs on
CPU. This does not qualify native-only BF16 GEMM, maximum-context execution,
larger embedding models or HIP inference.

[Stock OpenWebUI](openwebui.md#document-retrieval) owns document parsing,
chunking, vector storage and citations. Retrieval requires its non-slim vector
store setup, an external OpenAI embedding configuration and the model's query
instruction. Keep the chat connection's exposed model IDs restricted to chat
models; select the embedding alias separately under Documents. Reranking and
multimodal document extraction are outside this integration's qualification.

## Qwen3-TTS synthesis

The separate [speech CLI and API](audio-speech.md) support dense BF16 12 Hz
CustomVoice and Base generators at 0.6B or 1.7B, 1.7B VoiceDesign previews and
the paired F32 decoder. The `synthesize` CLI uses stock CustomVoice presets. Output stays mono 24 kHz
IEEE F32 WAV by default; explicit PCM requests use signed PCM16 audio or
standard speech SSE. Stock voice/language selection, separate stage sampling
controls, native seed replay and greedy generation are exposed. Both completed
and streamed requests are bounded to 300 complete frames / 24 seconds, also
constrained by model context. Saved voices use x-vector-only Base speaker prompts. Longer speech, full ICL
reference-code cloning, per-request style instructions, compressed formats,
speed conversion and Responses audio input are not supported. Open WebUI read-aloud uses completed WAV;
progressive playback remains separate integration work.

Seeded CPU/CUDA waveform and service lifecycle checks pass, and short stock CUDA
speech transcribes successfully through Whisper. Stock BF16 predictor/CPU
perplexity differences, trained codec intermediates and an adversarial top-p
boundary still fail unchanged strict gates. See the
[numerical qualification boundary](../models/qwen3-tts.md#qualification-boundary).

## Whisper transcription

The Whisper backend of the shared [transcription CLI and multipart API](audio-transcription.md) accepts one
English mono PCM16/F32 WAV at 8–48 kHz or one mono/stereo WebM/Opus track,
nonempty and at most 30 seconds after codec trimming.
The adapter resamples to at most 480,000 mono 16 kHz samples internally. The
initial checkpoint target is dense F32 `openai/whisper-tiny.en`, with matching
English tokenizer/generation metadata and the standard 80-mel frontend. Local
HF checkpoints and normal Hub/cache/offline resolution are supported. The
`audio-io` adapter is enabled in the default inference build.

Greedy generation evaluates the full decoder prefix on every step, with a
default bound of 128 new tokens, a maximum of 446 subject to model context, and
an explicit `stop` or `length` result. It
uses F32 eager attention and retains no decoder KV cache or cross-request audio
state. There is no streaming, translation, language detection, timestamp output,
general-purpose media decoder, quantized Whisper loading or native decode
replay. Transcription configuration is process-local, without a saved profile or dashboard page. These entry points do not extend Responses content types.

Audio captures metadata before execution, waits for the shared FIFO head,
suspends text, and retains admission through native cleanup on completion,
error or cancellation. The next text request restores compatible suspended state
on demand. The implemented interface and resource checks are separate from
full-checkpoint numerical/backend qualification and throughput claims.

Whisper's overall strict F32 qualification remains incomplete. The selected real
CUDA speech case passes feature, encoder, teacher-logit and exact greedy-output
checks. Synthetic pure-tone frontend cases still fail low-energy log-mel parity
on CPU/CUDA, and the real CPU case fails some near-zero teacher logits. The
unchanged gates remain failing; transcript agreement alone does not waive them.
Manual HIP runs pass the seeded model and a selected trained English transcript,
but fail the low-energy frontend and trained teacher-logit comparisons. See [Whisper qualification limits](../models/whisper.md#numerical-qualification-limits).

## Qwen3-ASR transcription

The shared transcription CLI and multipart API select Qwen3-ASR from checkpoint
metadata. The selected source is `Qwen/Qwen3-ASR-0.6B-hf`, with native HF
configuration, 128-mel preprocessing and dense BF16 weights. Original
`thinker.*` exports, forced alignment, GGUF and quantized sources are unsupported.

The processor accepts its 30-language set through case-insensitive codes or
full names. Omit `language` for detection, or supply a forced language. Optional
`prompt` context/hotwords is bounded to 4,096 UTF-8 bytes. These controls do not
qualify recognition accuracy across all accepted languages.

Input uses shared WAV/WebM/Opus decoding, mono conversion, 16 kHz resampling
and a 30-second bound. Greedy decoding defaults to 128 tokens and permits
1–512, subject to actual prompt/output context. BF16 KV is request-owned and
sized for that request. Language/format headers are separated from transcript
text. Live audio, partial-transcript streaming, longer recordings, batching,
translation and timestamps are unsupported.

ASR uses the existing FIFO, admission, text suspend/restore and cancellation
cleanup. Selected native CUDA English and synthesized Mandarin cases reproduce
reference IDs, transcript, language and EOS, including forced Chinese/context.
Strict trained encoder/logit comparisons still fail, including decoder logits
with reference audio features. Existing stock-shaped convolution differences
also remain open. Transcript agreement does not waive these numerical gates.
Trained CPU, broader language quality and HIP are unqualified. See
[ASR qualification limits](../models/qwen3-asr.md#numerical-qualification-limits).

## Weight loading and placement

Packing, rolling residency and weight quantization are separate choices. A
weight budget counts physical weight capacity on its selected owner, including
protected, loading and reusable idle allocations. It excludes KV, activations,
workspace, driver memory, CPU-placed weights, source cache, staging and OS page cache.

Resident loading separately [preflights weights plus configured decoder state](../models/resource-preflight.md)
against allocator-aware GPU availability. This rejects a known persistent shortfall
early; it does not reserve memory or estimate full execution peaks. CPU availability
is unmeasured unless supplied by a caller. Fully resident inference additionally
supports declared component phases, managed host/pinned limits and device headroom.
The text-artifact child and return-to-text path recheck at transition boundaries;
this is still not a total execution-memory guarantee. Streaming working sets
retain their existing weight-budget checks.

Smol's streamed decoder groups currently share one execution owner. Its
attention/MLP boundaries permit an oversized layer to split; an oversized
indivisible stage fails. The planner does not invent executable tensor slices.
Streaming is inference-only and eager.

Qwen and Gemma Auto loads default to resident weights on one device. An explicit
single-device placement profile can load groups on demand. This is not Auto
budgeted rolling, and nonresident groups rule out native decode replay.

Qwen3.5 rolling through Auto, the server or the typed loader keeps embedding,
output head and final norm on the same device. The budget must cover that base
plus a whole decoder layer per slot. Use a resident base profile, without a
visual tower, adapter or drafter. There is no separate CPU placement.
Gemma's large per-layer embedding needs explicit placement or valid executable
subdivision; the same overlapped rolling integration is not available yet.

Disk mode retains no persistent checkpoint payload cache, but needs transfer
buffers and can use the OS page cache. Pinned mode requires the complete compact
source to fit its explicit host limit. Modes do not silently fall back.
Read/upload concurrency does not establish useful compute overlap or faster
end-to-end inference. See [weight budgets](../models/streaming.md) and
[concurrent loading](../models/concurrent-loading.md).

## Paged attention and cache formats

Decoder construction allocates a fixed cache slab. Reset, eviction and compaction
release page references for reuse; they do not shrink the allocation. Live lanes,
protected session prefixes and cached descendants can retain shared pages.

On CUDA, the FP8 cache format needs an SM89 or later card. The image for an
older processor has [no FP8 attention](../tensors/paged-attention.md#scaled-fp8-attention),
so a model loaded there with `--kv-format fp8` fails at its first attention;
choose `bf16` or `q8_0` instead.

Resident mode forbids additional lower-tier KV preservation. The server defaults to Host;
Host and configured Disk modes permit exact BF16, Q8_0, FP8 and TurboQuant checkpoints, offload, restore
and checkpoint-based fork. Encoded transfers preserve the complete codec bytes
and parameters without decoding or requantization; encoded caches still have no
dense history interchange. Exact restored lanes keep their pages private until
reset because token-identical cached pages can have different FP8 scales.
Manual live checkpoints preserve a caller-acknowledged request boundary. Host and Disk modes
also park live generation requests with bounded async backups and restores;
the HTTP FIFO still serializes text turns. Native copies use persistent copy
streams, with ordinary kernels used while shared-slab range leases are held.
The first early-backup policy considers completed retained contexts.

| Capability | Resident | Host | Disk |
| --- | --- | --- | --- |
| Numerical backing below resident pages | None | Bounded CPU payload | Managed immutable file payload |
| Live generation parking | Full growth must fit the resident pool | Complete exact backup before parking | Complete published file payload before parking |
| FIFO text suspension | Re-evaluate the full next prompt | Restore compatible completed text state | Restore compatible completed text state |
| Prefix reuse after process restart | No | No | Optional complete plain-text boundaries |
| Additional configuration | None | Host payload limit | Directory and positive disk payload limit; separate host limit for prepared inputs |
| Running attention | Resident pages | Resident pages | Resident pages |

Storage mode changes where history can be preserved, not which codec runs
attention. Both backing modes admit the complete resident destination and useful service before a restore.
Whole-worker retirement can release allocator backing for another model; logical
page eviction alone only makes slots reusable within the existing slab.

[Managed Disk backing](../models/decoding.md#managed-disk-backing) uses bounded
transfer staging, even for checkpoints larger than that staging arena. Optional
restart indexes are bounded and compatibility-checked. They do not recover active
requests, emitted output or prepared multimodal input, and provide no power-loss
durability guarantee. Production remote storage, attention directly over host
pages and execution before a complete restore remain unimplemented.
Configured backing-capacity pressure is request-local. A required transfer's I/O
or device failure can still retire the generation worker; lower-layer source
retention does not establish universal request-local recovery from those faults.

Q8_0/TurboQuant attention has no training VJP. Tensor FP8 attention supports
first-order logical Q/K/V gradients with saved page versions and non-trainable
scales; model encoded-cache admission remains inference-only. Tracked BF16
attention has its separate graph-preserving path.

FP8 partial tails need private provisional pages because scale growth rewrites
valid values. Automatic decoder capacity includes one extra page per lane when
page size exceeds one. Explicit byte budgets include provisional pages within
the pool; generation can run fitting subsets using one shared spare. CUDA FP8 attention
needs [an image built for SM89 or later](../tensors/paged-attention.md#scaled-fp8-attention),
which runs it on matrix instructions or software atoms by its PTX level. The HIP shared F32 matrix adapter selects native FP8
WMMA for gfx1200/gfx1201 wave32 code objects with WMMA enabled; other HIP
targets/waves retain software execution. This matrix capability does not establish
wider model/training or performance qualification. See the
[HIP matrix adapter](../backends/hip.md#fp8-matrix-adapter).

TurboQuant implements the MSE variant. A bit width or passing codec fixture does
not establish full-model quality or speed. The CLI accepts `--kv-format` and saved
`kv_format` preferences, but does not read `CLUMSY_KV_CACHE_TYPE`. Text decoders
share the paged-cache codecs: BF16, FP8, Q8_0 (requires `ggml`) and TurboQuant.
FP8 generation uses ordinary steps: a rejected proposal can change an earlier
row's page scale or the block's shared query scale, even with one token per page.
Omitted formats in text-only serving, Auto
and direct inference follow the model/build policy: SmolLM3 and Qwen3.5 use Q8_0 with `ggml` (the default CLI build)
and BF16 without it. Image-enabled serving resolves automatic KV to BF16 and
rejects explicit non-BF16 choices under its current image-serving contract.
Gemma4 defaults to BF16; Auto training requires BF16 KV. Qwen's convolution
and DeltaNet state are not KV and keep their original dtypes. Explicit unsupported
formats fail rather than substituting BF16. Select `--kv-format bf16` for dense
history or BF16 reference runs. [Q8 bundle export](serving.md#export-a-portable-model) provides a
model-aware weight-only path, not a general quality or performance guarantee.
Library quantized-weight/KV support does not qualify every format/model/backend
combination.
See [paged attention](../tensors/paged-attention.md),
[decoder lifecycle](../models/decoding.md), and
[TurboQuant/KV formats](../tensors/turboquant.md).

## Backend and execution

CUDA is the primary native inference target. HIP requires matching images and
has focused model coverage; a full-checkpoint loading check does not establish
full-checkpoint numerical parity. Retain each comparison's model, backend,
dtype, input and tolerance. CPU is useful for correctness and small examples,
but a long CPU operation can occupy the server thread.

The text-serving owner is opened from `--device` without reading `CLUMSY_DEVICE`
or `CLUMSY_KERNEL_IMAGES`. Serving builds need matching embedded images.
External directories work in applications/examples explicitly calling
`Device::from_env()` or `DeviceSelector::open_with_env_images()`; text-serving
integration remains open. The image, speech, transcription and embedding HTTP workers explicitly use
`open_with_env_images()` for their configured devices.

Auto native decode replay requires resident weights on a single CUDA or HIP
device. See [eligible decode steps and weight formats](../models/decoding.md#native-decode-replay)
for SmolLM3, Qwen3.5 and Gemma 4. Rolling weights, multiple execution owners and backward capture are
not qualified by this path. Model/tensor state remains thread-local.

Native FP8 encoder/cache replay does not qualify encoded-weight model replay,
symbolic forward-recipe capture or whole-model FP8 training. The separate
[conversion/evaluation examples](../models/quantized-models.md) use eager
quantized-weight comparisons and do not supply a serving quality guarantee.

## HTTP and local operation

The [optional shared bearer key](serving.md#optional-http-bearer-key) grants access to every
HTTP route. There are no per-user permissions, TLS, durable request jobs or
distributed scheduling. Browser requests must use the same origin; Host names
must be `localhost` or a literal IP address. Body and media limits are described
under [image request bounds](images.md#request-bounds) and
[audio request bounds](audio-transcription.md#wav-contract); enabling those
adapters does not raise text or management limits.

The [Responses subset](responses.md) generates text and is stateless; requests
inherit the deployment's sampling defaults. A supported image-enabled model
accepts one initial still image, with later text turns. Unsupported fields fail.
An opt-in [text-artifact tool](responses.md#text-artifact-tools)
supports the Qwen3 XML template contract with cumulative budgets and structured
history. Its explicit release/replay policy replaces the numerical worker under
one logical response, using the same opened checkpoint and canonical transcript.
It requires one lane, text-only loading and resident weights on one owner.
Stateless [client function calling](responses.md#client-function-calling) uses
the same detected Qwen XML protocol and returns bounded parallel calls for the
client to execute. Strict schemas, image-bearing tool conversations, automatic
multi-model placement and exact detached decoder/RNG restoration are unsupported.
The [Chat Completions subset](responses.md#chat-completions) shares Responses
execution and supports text/initial-image conversations, answer streaming and
usage and client function calls. Unsupported Chat controls are rejected. Responses audio/video
input, `previous_response_id`, encrypted compaction items and hosted response
storage are not implemented.

The separate [image API](image-generation.md) runs one Qwen-Image 2.1 generation
or reference edit at a time. On a shared GPU the controller releases text
for the image and reloads it on the next text request. Both image routes
return one base64 RGBA PNG and share bounded seeds,
steps, phase progress and cancellation through native cleanup. The Images
workspace generates from text and edits references. Studio, multipart `POST /v1/images/edits` and
[Open WebUI's Images playground](openwebui.md#edit-reference-images) accept
one through four ordered uploaded references, subject to combined resource limits.

Editing requires optional `vision_encoder_weights` pointing to matching dense
BF16 visual weights and a complete BF16 VAE containing its encoder and decoder.
It adds visual features, reference latents and expanded prefix K/V to admission;
each rounded reference area must also fit `max_pixels`. Masks, batched outputs
and reference/edit inputs through model-selected tools remain unsupported.
The [Responses image tool](responses.md#image-generation-tool) supports prompt-only generation. The transport
and component contracts do not establish full-checkpoint quality, performance
or strict reference parity; the numerical diagnostics remain applicable.

HTTP/1 supports sequential keep-alive requests; pipelining is rejected. SSE
connections close after completion. Cancellation is observed at execution
boundaries and does not preempt a running CPU operation or GPU kernel.
Slow output consumers can be cancelled to preserve bounded queues.

Named sessions are in-memory, capped at 32 sessions, 64 completed turns and
1 MiB retained text per session. One operation can modify a session at a time.
They are lost when the process exits.
Source media remains with the session across model changes, while instance-owned
features and numerical contexts retire. Failed turns preserve committed logical
history/media but may invalidate destructively checked-out numerical state.

## Compaction

Compaction is a lossy text handover. The capacity check establishes whether the
template, output allowance and future work fit; it does not prove factual
accuracy. Keep durable rules in `instructions` and retain authoritative facts
separately when an application needs guarantees.
Image-bearing and structured-tool histories do not compact. Automatic compaction is inactive for
those sessions without changing their saved preference; manual/stateless image
compaction is rejected. No image, tool result or prior turn is silently removed to make room.

The default allowance is 1024 output tokens plus instruction/template overhead.
A smaller context can support chat while compaction is unsupported. Short
histories may have nothing useful to compress. Stateless Responses calls do not
reserve this buffer or auto-compact; call compaction while enough context remains.

Rejected, failed or cancelled candidates preserve the previous committed session.
Successful compaction preserves shared live pages and recycles unused pages in
the existing slab. See [sessions and compaction](sessions.md).
