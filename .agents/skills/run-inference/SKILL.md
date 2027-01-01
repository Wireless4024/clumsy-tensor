---
name: run-inference
description: >-
  Run and diagnose Clumsy's local inference CLI, Clumsy Studio dashboard, streaming
  Responses API and stdin sessions. Use for a first chat setup, model-loading
  readiness, backend selection, still-image chat, bounded speech transcription,
  session compaction or inference
  feature questions.
---

# Run the local inference stack

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Identify whether the task concerns setup, loading, serving,
sessions or feature support. Use the
[inference quickstart](../../../clumsy-inference/README.md) for setup, the
[serving guide](../../../docs/src/inference/serving.md) for server/API behavior,
the [still-image guide](../../../docs/src/inference/images.md) for image loading,
attachments and retained continuation, or [current limits](../../../docs/src/inference/limitations.md) for capability
questions. Choose a numerical smoke test or real chat checkpoint when execution
is part of the task.
Use the [audio transcription guide](../../../docs/src/inference/audio-transcription.md)
for the separate Whisper CLI, WAV input and multipart audio API.
Use the [speech output guide](../../../docs/src/inference/audio-speech.md) for
Qwen3-TTS CustomVoice synthesis, native 24 kHz F32 WAV and the speech HTTP API.

When HTTP returns `401`, check whether the server was started with an
[HTTP bearer key](../../../docs/src/inference/serving.md#optional-http-bearer-key).
Use the matching key in a trusted client, not the browser dashboard or diagnostic logs.
For an Open WebUI conversation client, use
[connect-openwebui](../connect-openwebui/SKILL.md) and its pinned setup guide.
For image configuration and preset downloads, use the
[image management guide](../../../docs/src/inference/image-generation.md).
Text and image preferences share the profile root. The built-in Q8 GGUF recipe
downloads pinned Hub files and loads the encoder, denoiser and BF16 VAE directly,
one component at a time. Use an executable with `image-io`, `ggml` and `hf-hub`;
check cached availability separately from loader support. Configure resolves
cached files offline and preserves the recipe and explicit overrides in the
profile. Use `cache_dir` for a nondefault Hub cache. Start a bounded trial with
a small size within `max_pixels`. Two steps suffice for a base-model smoke test.
For `qwen-image-2.1-turbo-q4-k-m` use the fixed eight-step checkpoint schedule;
omit `steps` or send `8`. Loading support does not establish image quality.
For concurrent plain chat and direct Images requests, select different GPUs
for resident text and the image preset. Check streamed tokens during image
work and unchanged `worker_generation`; compare cache hits with a no-image
control. On one GPU verify [FIFO handoff](../../../docs/src/inference/serving.md#fifo-model-residency) instead.

For image editing, select the separate `qwen-image-2.1-q8-gguf-edit` preset.
It adds the pinned BF16 visual source and editing resource defaults while
reusing the generation preset's other cached files. Saved recipes remain frozen;
explicitly select the editing preset when upgrading a generation profile. See
the image management guide for source, override and capacity details.
For multiple references, preserve upload order and admit their combined visual
features, VAE latents and expanded K/V prefix. The HTTP route accepts 1–4 files
and returns one image; an older saved single-reference budget may be insufficient.
Use the Open WebUI guide's sequential attachment flow when verifying that client.

## Start small when checking the setup

Select a [reference Python environment](../../../docs/src/development/testing.md#generated-binary-fixtures),
then prepare reusable tiny models. Stop if prerequisites
are missing; do not install packages implicitly. No Hub download or GPU is needed.
The example prints numerical decode results and timings, not useful chat:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py
CLUMSY_DEVICE=cpu CLUMSY_KV_CACHE_TYPE=bf16 \
cargo run --locked --release -p clumsy-transformer --no-default-features \
  --example smollm3_decode -- \
  clumsy-transformer/tests/fixtures/generated/smollm3 eager 1 2 1 4
```

To exercise the real HTTP/session/stdio server without a checkpoint download,
use the generated-model suite with the same environment; it supplies its own
tokenizer/template. See
[generated and manual tests](../../../clumsy-inference/MANUAL_TESTS.md) for
fixture setup and the focused Cargo invocation.

## Run bounded English speech transcription

Use an explicitly supplied local F32 tiny.en checkpoint or the pinned Hub source
documented in the [Whisper reference recipes](../../../clumsy-transformer/manual-tests/whisper.md#whisper-f32).
The dedicated CLI accepts one mono 8–48 kHz PCM16 or F32 WAV, nonempty and at most
30 seconds, with finite normalized samples. It resamples to 16 kHz internally;
the library `transcription::Recognizer` requires mono 16 kHz. The inference crate enables `audio-io` by default; add it
explicitly when default features are disabled.

```sh
cargo run --locked --release -p clumsy-inference -- \
  transcribe --model /path/to/whisper-tiny.en --audio ./speech.wav \
  --offline --device cpu --max-new-tokens 64 --output json
```

The [audio guide](../../../docs/src/inference/audio-transcription.md) owns the
complete options, `POST /api/audio/configuration` setup and multipart
`POST /v1/audio/transcriptions` contract. Audio has process-local configuration
and a task-specific `Recognizer`. Its requests share the text/image FIFO and
hold admission through numerical cleanup and device drain. Configuration success
establishes asset resolution; check the audio status separately from text
`/health` readiness. Short recordings still use the fixed 30-second encoder
window. There is no audio decoder cache or cross-request numerical reuse.

Preserve English/no-timestamps controls and ordinary checkpoint suppression.
`finish_reason="stop"` means EOS; `"length"` is an explicit bounded partial
result. Generated IDs exclude the two-token prefix and include emitted EOS.
The synthetic serving fixture deliberately produces two tokens and stops by
length; it checks transport/admission/cleanup without claiming speech quality.
Keep seeded model parity, frontend strict parity and trained speech evidence
separate for each backend; consult the current qualification limits before
reporting readiness. Reference recipes do not implicitly acquire real weights.

## Start real chat on the selected backend

For a first CPU conversation, use Qwen3.5-0.8B with a short context:

```sh
cargo run --locked --release -p clumsy-inference -- \
  serve Qwen/Qwen3.5-0.8B --device cpu \
  --max-seq-len 1024 --prefill-chunk-size 32
```

This downloads approximately 1.75 GB of weights plus chat assets. A supplied
local checkpoint can be used instead. Make the download and workload clear.
This command loads only the text component and uses eager execution with resident
checkpoint weights on one device.
Omit `--kv-format` for the model/build default; select BF16 for dense history.
Qwen's hybrid convolution/DeltaNet state disables global token-only prefix reuse.
Use short
prompts; CPU execution remains unoptimized. This context cannot fit the default 8192-token
compaction allowance. Use the same backend-enabled binary and `serve <MODEL>`
command for SmolLM3, Qwen3.5 text or Gemma4 text; change only the checkpoint
directory/Hub ID. Gemma text defaults to BF16 KV and has no global token-only prefix reuse.
For native GPUs, check [decode replay eligibility](../../../docs/src/models/decoding.md#native-decode-replay)
before choosing a checkpoint. For [named text and image sessions](../../../docs/src/inference/sessions.md#conversations-and-runtime-metrics),
check `cached_tokens` for actual whole-lane or stable-prefix reuse, not just
host memory occupancy. See the [switching recipe](../../../docs/src/inference/serving.md#switch-models-without-rebuilding)
and [qualification limits](../../../docs/src/inference/limitations.md); loading
availability does not establish all backends, checkpoint sizes or quality.

### Enable still-image chat explicitly

For Qwen3.5 or causal Gemma4 E2B, add the `image-io` build feature and load with
`serve MODEL --images`. Management requests use top-level `"images": true`,
beside `model`, not inside `overrides`. In Clumsy Studio, review the model and choose
**Load settings → Enable image attachments**. This option is per-load and is never saved in profiles;
ordinary text loads do not acquire visual weights or processor assets. Check the
ready instance's `configuration.capabilities.image_input.supported` flag.
Image loads require BF16 KV: select `--kv-format bf16`, or use **Use automatic** or
an explicit BF16 value under **Advanced configuration → Hardware & memory**.
Automatic chooses BF16, but a saved explicit non-BF16 preference
must be overridden before loading.

Use the [canonical image guide](../../../docs/src/inference/images.md) for complete
commands, ordered content shapes and current bounds. The supported workflow is
one image in the initial user turn, then text follow-ups. Accept only supported
base64 data URLs; do not fetch remote URLs or add file-reference behavior.
Named sessions retain source media and instance-owned encoded features. Stateless
Responses clients must resend their complete image-bearing history.

On a named follow-up, positive `cached_tokens` must mean the generator skipped
actual committed positions in a compatible retained lane. Qwen recurrence,
Gemma windowed state and image positions stay with that lane. These contexts are
evictable within `--lanes`; a missing or incompatible context can reuse immutable
encoded features while fully prefilling the prompt, but must report zero KV
reuse. Check `vision_passes` separately to establish whether visual encoding ran.
Do not call a full replay a cached continuation.

Image histories do not compact; effective auto-compaction is disabled without
changing the saved preference. Failed/cancelled turns preserve committed logical
history and source media, but a successfully checked-out numerical context is
destructive and may require rebuilding on retry. Model retirement removes
instance-owned features/contexts; a later compatible load re-encodes the source.
Keep provisional context cleanup and session deletion under admission even after
generation has emitted its terminal result.

Tiny processor/encoder/decoder fixtures establish bounded implementation and
numerical behavior. They do not establish trained image understanding, actual
checkpoint service qualification or a backend/precision combination that has
not been exercised. Keep those results separate when reporting readiness.

### Use the existing SmolLM3 native route

For CUDA, complete the documented native setup.
The following example selects GPU 0; change both selections for another device:

```sh
source tools/cuda-env.sh --gpu 0
cargo run --locked --release -p clumsy-inference --features cuda,built-in -- \
  serve HuggingFaceTB/SmolLM3-3B --device 'cuda(0)'
```

This can download roughly 6.15 GB of weights plus chat assets. The same SmolLM3
command without CUDA features and with `--device cpu` runs on CPU, where full
3B prefill can take minutes. For HIP, follow the
[image-build recipe](../../../docs/src/inference/serving.md) with the actual
`gfx` target/wave before building the `hip,built-in` host application.
Use the checkout's [GPU admission rule](../../../AGENTS.md#numerical-parity-and-available-hardware)
for native execution. Keep first chat resident. For [budgeted text weights](../../../docs/src/inference/serving.md#budgeted-text-weights),
SmolLM3 permits separate CPU embedding/head placement; Qwen3.5 rolls whole layers
on a single owner. Use neither image input, adapters nor drafting with streaming.

The inference crate enables `hf-hub`, `logforth` and `ggml` by default; transformer Hub
support is optional. Enable `fastrace` and use `--trace-summary` for bounded
shutdown aggregates, `--trace` for raw console records, or
`CLUMSY_TRACE_FILE=./trace.jsonl` for streamed JSON Lines. Outputs compose;
the environment variable alone enables tracing in an inference binary built
with `fastrace`, without console span output.
The CLI uses `--device` and embedded images. It does not inherit
`CLUMSY_DEVICE`, `CLUMSY_KERNEL_IMAGES` or `CLUMSY_KV_CACHE_TYPE` from example
runners. Use `--kv-format` or the saved `kv_format` preference when supported by
the model/build/backend. Consult the [environment guide](../../../docs/src/getting-started/environment.md)
before setting a variable.

Ordinary `serve MODEL` reads saved settings and placement, initializing missing
files after successful loading. See [saved profiles](../../../docs/src/inference/serving.md#saved-model-profiles)
for identity and precedence. Use `--no-profile` or a temporary `--profiles-dir`
for fixture/disposable runs. Keep ordinary overrides temporary; pass
`--save-profile` only when intentionally replacing the saved preferences.

For a portable single-file model, use `export MODEL OUTPUT.safetensors`, then
the same `serve` command on that file. Export uses CPU model-sized RAM plus a
bounded copy buffer. With `ggml` enabled, `--quantize-weight q8_0` encodes
eligible BF16 projections using per-tensor CPU scratch and retains protected
weights and metadata. Keep this lossy conversion separate
from the model's KV default and model-quality evaluation. Export does not
capture a graph or change model/backend support.
Read [export options](../../../docs/src/inference/serving.md#export-a-portable-model)
before conversion. Use a new output path; do not overwrite a source.

Use `export --images` for a complete supported visual bundle, including declared
visual weights/projector, immutable constants and exact processor assets. Reload
with `serve --images` in an `image-io` build. Default text export contains only
its declared text component. Text projection quantization leaves visual weights
and constants unchanged; it does not qualify mixed-precision image quality.
Embedded processor assets are authoritative. See
[portable image bundles](../../../docs/src/inference/images.md#portable-image-bundles).

For self-describing native files/indexes or configless directories, prefer embedded
chat assets when present. Weights-only archives need matching assets beside the
archive or with `--chat-assets DIR`. This explicit local override takes precedence
and is not persisted. Read
[local checkpoints](../../../docs/src/inference/serving.md#local-checkpoints-and-options)
for source precedence; do not substitute plain weight files or synthesize a template.

In Studio, **Drafters** lists donors identified from acquired weights. Choose
**Attach** and **Check compatibility** with a target. `POST /api/models/preview`
takes a load request and checks local/cached components without replacing the
active model. Use resident weights, non-FP8 KV and no host/disk KV backing to
draft. Check `configuration.effective.draft` and `.adapter` in `/api/status`, not
the requested settings, to see the loaded head, proposal cap and LoRA details.

Use **Check placement** on a local model before editing routes. Resident
SmolLM3 accepts layer ranges and indivisible groups on discovered devices;
Qwen3.5 and Gemma 4 keep one owner. Inspect `memory_error` in the preview,
then compare `configuration.effective.placement` after load. The preview
does not free the running model or reserve memory for the next one.

A saved PEFT LoRA adapter is a per-load option: `serve MODEL --adapter SOURCE`, or
`adapter` in a management load. It is applied unmerged, registers as
`<model>+<adapter>` unless named, and is refused by name when it cannot be applied
in full. Read [serve a LoRA adapter](../../../docs/src/inference/serving.md#serve-a-lora-adapter)
before diagnosing a refused or seemingly ignored adapter.

Keep loading, GPU completion and packing independent. Retain the bounded loader,
transfers and prefetch in both completion modes. Use
`CLUMSY_GPU_COMPLETION=cooperative|blocking` before CUDA/HIP owner construction;
cooperative mode is the default, and CPU ignores the setting. Treat the policy as
immutable per owner, with explicit `DeviceOptions` bypassing that lookup. Keep
file operations on the owned runtime in either mode; blocking completion does
not promise overlap or change native context scheduling/allocation flags.
`unpacked-weights` changes the packing default, and `--weight-block-mib` overrides
it (`0` means individual allocations).
Library FP8 weight/KV APIs and their evaluation examples do not by themselves
qualify an encoded-weight serving workflow.

## Inspect host and native GPU time

Use the [execution guide](../../../docs/src/inference/execution.md#logging-and-optional-tracing)
for inference tracing and the
[Tensor trace client](../../../clumsy-tensor/examples/trace_probe.rs) for a
model-free collector smoke. Keep host span lifetimes separate from native
`gpu.elapsed_ns` intervals; a `gpu.completion` host span includes delayed
observation and is not the device duration. CUDA/HIP cover typed kernels,
vendor GEMM, graph replay and native H2D/D2H copies. CPU has host spans
only in this collector. Read `storage.*` spans as logical caller waits, including
admission/staging/observation. Do not label them physical disk or worker time.
Use `io.status` for caller outcome: cancelled file/transfer waits can coexist with
later successful physical I/O. Preserve the existing retained-owner/drain contract.
Inspect raw console or JSON Lines records for these properties; host summaries
group by name. JSON's top-level `duration_ns` is the host lifetime;
`gpu.elapsed_ns` remains a string-valued device-duration property.

For a recording with an optional shutdown summary, choose a new filename:

```sh
CLUMSY_TRACE_FILE=./trace.jsonl \
  cargo run --locked --release -p clumsy-inference --features fastrace -- \
  --trace-summary serve Qwen/Qwen3.5-0.8B --device cpu \
  --max-seq-len 1024 --prefill-chunk-size 32

jq -c 'select(.name | startswith("storage.")) |
  {name, duration_ns, properties}' ./trace.jsonl
```

Remove `--trace-summary` when only file records and ordinary logs are wanted.
The directory must exist; empty paths or existing files fail startup rather
than overwriting evidence. A build without `fastrace` rejects the variable.
There is no file-output CLI flag. The file preserves all delivered SpanRecord
fields, including hexadecimal IDs, events, links and ordered property pairs
with duplicate keys. It is independent of summary capacity, but cannot recover
records lost to sampling, the fastrace collector or native event limits.
For a timeline and duration-weighted flame graph, [convert the finished JSONL
file to Perfetto](../../../docs/src/development/profiling.md#open-a-trace-in-perfetto).
`CLUMSY_TRACE_PERFETTO` belongs to the Tensor `trace_probe` example, not inference.

For [kernel and copy timelines](../../../docs/src/development/profiling.md#record-gpu-activity)
the driver must also be built with `profiling`. Set `CLUMSY_TRACE_GPU=activity`
or `counters` before device discovery. Check `gpu.coverage` and `gpu.loss`;
use `gpu.activity`'s mapped endpoints, not its host duration. `gpu.counter`
is device context, not a kernel measurement. Keep any `.jsonl.gpu` attachment
beside the JSONL file. Leave the switch off for timing or external profiling.

Check native pending/dropped/error/capture-skip counters and reporter group-drop
accounting before treating a summary as complete. The CLI retains at most 1024
host/GPU groups; each native stream retains at most 256 event pairs. Prefer
`--trace-summary` when individual records would overwhelm the diagnostic log.
Use the optional file for later per-record analysis. It flushes each batch on
the collector thread, without fsync or another async queue. A slow destination
can delay collection; a crash can lose records or leave a partial final line.
The first write error disables file output and emits one stderr diagnostic;
aggregation continues. Inspect written/affected/skipped counters in a requested
shutdown summary, or `TraceProbe::file_status()` in an application. Arbitrary
application properties and log events are exported without redaction, so inspect
a trace before sharing it. Do not add a listener or dependency merely to inspect
these records or aggregates.

For a library workload, run `probe_gpu()` on the owner thread for ready-only
collection, or await `drain_gpu()` before a final fastrace flush and probe
snapshot. Close timing guards and finish native capture before draining. Keep
native handles and Tensor/Rc state off the reporter thread. Use async-aware
span wrappers; never hold a thread-local parent or suppression guard across an
await. Keep explicit prepared timing and autotuner measurement suppression so
profiling events do not enter their measured batches. Read the
[profiling guide](../../../docs/src/development/profiling.md#fastrace-host-spans-and-gpu-durations)
for the full event, JSON Lines and bounded-summary contract. Library applications
must opt into `TraceProbe::from_env` or `with_json_file`; `TraceProbe::new` remains
free of environment lookup and file I/O.

For a finite synchronous Tensor client, use `clumsy_tensor::block_on` to supply
the poll-scoped child/root span and final ready-only probe/flush. It accepts
borrowed, non-`Send` futures and returns their output without adding a result
wrapper. The application still installs its own reporter; this helper does not
read `CLUMSY_TRACE_FILE` or override the global reporter. Existing parents,
including unsampled parents, are preserved. A live outer root must close and be
flushed by its caller. Normal runtime teardown precedes final tracing cleanup;
unwind cleanup preserves the original panic.

Keep a complete-recording `drain_gpu().await` explicit inside the async block,
after retaining the workload result if error returns should drain too. This
drain sees all thread-local streams, can wait on capture or unrelated work, and
keeps detached runtime tasks alive until it finishes. The helper's default
ready-only probe avoids that change. The Tensor trace client and `tensor_api`
both retain an explicit drain. Spawned task context propagation is unchanged.
For inference and other live async apps, preserve `clumsy_runtime::nested` plus
bounded application spans; synchronous Tensor `block_on` would occupy the outer
executor's thread. There is no Tensor-specific nested wrapper.

## Confirm readiness and one streamed response

Clumsy Studio opens **Chat**. Choose **Use a local model** or **Download a model**,
review the source, then load it. Type `/` for local directory suggestions. Under
**Advanced configuration → Generation**, distinguish the inspected model limit
from the automatic capacity and the running model's `max_seq_len`. Context and
sampling controls retain exact number inputs alongside sliders. For a custom
file set, open **Model library → Advanced source**. Use explicit `@alias`
references in text, image, speech or adapter settings.
Repository inspection lets users choose GGUF variants or component files before
acquisition; exact GGUF paths skip the chooser. The
[model library guide](../../../docs/src/inference/model-library.md) owns the
source/alias, cache and supported-family workflow. New server profiles prefer
discovered CUDA, then HIP, then CPU; saved and explicit device settings win.
The Chat composer places Attach image beside Send and opens per-reply controls
in Reply settings. These controls do not replace readiness or memory admission.

Open `http://127.0.0.1:8000/` for the dashboard. In another terminal:

```sh
curl -i http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/api/status
curl http://127.0.0.1:8000/api/hardware
```

Sample `/api/hardware` again after a second for CPU utilization. Studio's
**Runtime → Device activity** uses system-wide measurements, not allocation
percentages. Compare them with `runtime.weight_memory` and
`runtime.cache.kv_bytes_by_device` in `/api/status`. A missing measurement is
unknown, not zero. Total decoder allocation also includes recurrent state.

The listener starts before loading. `/health` reports 503 while loading and
200 when ready; a completed download or `/models` response is not readiness.
Inspect startup progress and the `server_ready` log event.
To stop an accepted load, choose **Cancel load** in Studio or post `{}` to
`/api/models/load/{id}/cancel` with that attempt's `load.cancel_id`. Wait for
cleanup before retrying. Downloaded files remain, but a retired model is not restored.

After readiness, use the configured model identifier. This request assumes the
Qwen CPU recipe above:

```sh
curl -N http://127.0.0.1:8000/api/openai/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-0.8B","input":"Say hello briefly.","max_output_tokens":32,"temperature":0,"store":false,"stream":true}'
```

The SDK base URL is `http://127.0.0.1:8000/api/openai/v1`.
This Responses subset generates text and inherits the model profile's sampling
defaults; the explicit zero temperature above requests greedy decoding.
Compatible loaded templates can opt into the bounded
[text-artifact tool](../../../docs/src/inference/responses.md#text-artifact-tools);
check `configuration.capabilities.tools.supported`. Caller-defined functions,
parallel calls, tools with image histories, audio/video content
inside Responses and hosted response storage are unsupported. Bounded speech
uses the separate audio API above. Still-image input needs the
explicit image-enabled workflow above. See the
[wire contract](../../../docs/src/inference/responses.md), including its shared
Chat Completions subset, and [stock client examples](../../../docs/src/inference/openai-clients.md).
Keep the server on loopback. The optional bearer key authenticates HTTP requests
but does not encrypt them; use an SSH tunnel for remote access.

## Sessions and code owners

Use [sessions](../../../docs/src/inference/sessions.md) for named conversations
or `--stdin-json --no-http`. Records use stdout; diagnostics use
stderr. Unavailable stdin must not prevent HTTP startup. Compaction is
capability/context-dependent, accepts plain text histories without tool call or
result items, and commits only a useful successful handover.
For **Regenerate reply**, check `regeneration` on the saved session. Post its
`revision` as `regenerate_revision` instead of `input` to the session's `responses`
route. A stale revision requires reviewing the current reply, not blindly retrying.
Shared-prefix page references remain valid; releasing a session does not promise
a smaller fixed KV allocation.

For changes, start with [main.rs](../../../clumsy-inference/src/main.rs),
[server.rs](../../../clumsy-inference/src/server.rs),
[routes.rs](../../../clumsy-inference/src/server/routes.rs),
[engine.rs](../../../clumsy-inference/src/server/engine.rs),
[sessions.rs](../../../clumsy-inference/src/server/sessions.rs) or
[terminal.rs](../../../clumsy-inference/src/server/terminal.rs).
Image transport/budgets belong to [media.rs](../../../clumsy-inference/src/server/media.rs),
paired preparation belongs to the [image owner](../../../clumsy-transformer/src/image/model.rs),
and retained numerical state belongs to [generation.rs](../../../clumsy-transformer/src/decoder/generation.rs).
Whisper WAV/CLI handling belongs to [transcribe.rs](../../../clumsy-inference/src/transcribe.rs),
HTTP/FIFO cleanup to [audio_transcription.rs](../../../clumsy-inference/src/server/audio_transcription.rs),
and bounded model execution to [whisper/transcription.rs](../../../clumsy-transformer/src/whisper/transcription.rs).
TTS CLI/WAV output belongs to [synthesize.rs](../../../clumsy-inference/src/synthesize.rs),
HTTP/FIFO ownership to [audio_speech.rs](../../../clumsy-inference/src/server/audio_speech.rs),
retained HTTP bytes to [output.rs](../../../clumsy-inference/src/server/output.rs),
and phased model execution to [qwen3_tts/synthesis.rs](../../../clumsy-transformer/src/qwen/qwen3_tts/synthesis.rs).
Preserve native synthesis/F32 WAV samples; Whisper ingress owns resampling.
Explicit HTTP PCM uses signed PCM16, raw or standard speech SSE, through
[audio_speech/stream.rs](../../../clumsy-inference/src/server/audio_speech/stream.rs).
Follow the speech guide's bounded output and qualification contracts; cloning,
style instructions and Responses audio input remain unsupported.
Run the CLI on an outer current-thread Tokio runtime with awaitable
`clumsy_runtime::nested`; keep model work and local `Rc` state inside Clumsy. Keep its
`HyperStream`/`HyperTimer` bridges and HTTP/1 limits together. Spawn handles detach
on drop: retain task owners and use `cancel().await` for explicit shutdown.
Keep submitted I/O buffers, descriptors and permits owned until target completion;
future cancellation and ring closure alone do not establish that lifetime boundary.
Use Tokio's runtime-independent `sync` channels and notifications; cloned MPSC
senders share one fixed capacity. Keep Clumsy timers and explicit cooperative
yields for local model/server work. Tokio timers and `_timeout` methods require
the actively driven outer Tokio runtime; entering a handle alone is insufficient.
Keep default file operations inside the owned runtime. Its regular-file fallback
uses bounded blocking workers with `Send` staging storage; original `!Send`
buffers, permits, copies and destructors remain local. Opening and metadata use
`Send`-only jobs too. Explicit `StdFile`, directory probing, GPU registration and
CPU work can still block. Do not infer direct archive or network transfers
from the runtime's [Linux DMA-BUF reads](../../../docs/src/runtime/file-io.md#linux-dma-buf-reads).
Keep channel receivers alive across selection loops and terminal replies separate
from bounded event queues.
Inference explicitly selects `HubRuntime::CurrentTokio`, awaiting Hub downloads
on the owner thread without a Clumsy request/reply channel. Keep the library
default `HubRuntime::Owned` for callers without a driven Tokio runtime. Preserve
the vendored HF progress-task cancellation fix and its notices; direct mode must
not detach a progress poller when its download is dropped. HF cache writes can
block this thread, and underlying transfer/cache-lock jobs may outlive a cancelled
download. Shut down the outer Tokio runtime with `shutdown_background` after
Clumsy has drained, including on unwind. A root Cargo patch does not propagate to
downstream workspaces; keep this limit documented.
Read the [execution guide](../../../docs/src/inference/execution.md) before
changing scheduling or moving work across threads.
