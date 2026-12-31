# Execution, logging and observability

The [dashboard/status API](sessions.md) exposes weight, KV and device memory as
separate accounts, plus queue, first-token latency and decode-throughput metrics.
Metrics work without fastrace. See [environment variables](../getting-started/environment.md)
for startup readers and filter precedence.

## Execution ownership

The server declares paths through `matchit` in `server/routes.rs`, with method
groups and equivalent OpenAI mounts. Unknown paths return `404`; unsupported
methods on known paths return `405` with `Allow`. Route values identify endpoints,
while local/OpenAI handlers retain concrete local futures and service state.

`PretrainedSource` resolves the files and the Auto model loader materializes
the selected supported architecture. `AutoTransformerModel::into_generator`
consumes that model and transfers its existing decoder into `ContinuousBatcher`.
The allocated cache survives the handoff, along with any prefixes the model can
reuse. SmolLM3, Qwen3.5 and Gemma4 share this generator path. Qwen uses the
[shared attention KV policy](limitations.md#paged-attention-and-cache-formats)
and preserves checkpoint weight dtypes. Qwen recurrence and Gemma windowed state
prevent global token-only prefix reuse. Retained contexts preserve the whole
lane for compatible ordinary or image-conditioned text continuation.
Qwen and Gemma can replay [eligible generated text tokens](../models/decoding.md#native-decode-replay)
when all weight groups are resident on one native device.

The executable creates a current-thread Tokio runtime and drives its async entry
point through `clumsy_runtime::nested`. A persistent controller owns lifecycle
transitions; one Clumsy task owns each model instance's generator. The current
admission policy selects one logical text instance, with default selection kept
separate from the instance's loading and generation owners. A bounded process
FIFO keeps each GPU in arrival order through final cleanup. Plain chat and a
direct image job can run together on separate GPUs.
A media transaction can release the text numerical worker; the selected cache
mode controls whether compatible completed text state is preserved. The next text
transaction reloads the worker on demand. See
[FIFO model residency](serving.md#fifo-model-residency) for cache,
memory-admission and cancellation limits.
Opt-in [workload history and preparation](serving.md#workload-observation-and-preparation)
belong to that service instance, surviving temporary numerical worker replacement.
Initial preparation runs before generator conversion and suspended-context import.
Normal release/retirement awaits a bounded history snapshot on the existing file
worker pool; model and observer owners remain on the local execution thread.
HTTP/1 connections use the application's `HyperStream` and `HyperTimer` bridges
with Hyper's protocol builder. Nonblocking TCP readiness, timers, connections
and handlers remain Clumsy-owned; all application futures run on the same thread
with local `Rc` state. No cross-thread model handoff or `Send`/`Sync` bounds are
needed. The [runtime guide](../runtime/index.md) explains the bounded scheduler
and its notification-only readiness helper.

| Persistent server state | Per-instance state |
| --- | --- |
| Listener, routes, profile root, process/request IDs | Fresh instance ID, source, configuration and progress |
| Shared transport capacity, inference FIFO, logical sessions and source-media reservations | Model activity count, tokenizer/readiness, queue, worker and optional suspended checkpoint |
| Default selection, lifecycle driver and shutdown | Device, generator, KV/recurrent state, image owner/features, compaction capability and metrics |

Source-preparation jobs have a separate process owner and do not enter the model
transition queue. Each retains its task, cancellation sender, admitted source
options and fresh progress. Cancellation is driven by that owner, then freezes a
terminal snapshot after the acquisition future drops; late transfer callbacks
cannot alter a completed attempt. Shutdown signals and awaits these workers.
Their limits and persistence are in [catalog and downloads](serving.md#discover-and-prepare-models).

Connections and the stdin reader retain the controller. Inference admission
selects an instance before reading the request body; all subsequent tokenization,
sampling, generation, eviction and publication use that captured instance.
An old callback cannot publish progress or metrics into its replacement. Session
cache histories are keyed by instance; commits merge only their own instance's
histories into the live session map, independently of textual revisions. Source
images belong to logical sessions; encoded features and retained contexts belong
to that instance.

An image-enabled Auto load declares its visual weights and immutable constants
in the same placement registry as the language model and preflights the combined
resident requirement. Image decoding and geometry/output-limit validation precede
visual execution. The generator worker serializes vision encoding with language
generation on the local owner. Limits and the extra activation-memory boundary
are described in [still-image chat](images.md#request-bounds).

For a named image session, completion may leave the whole numerical lane and its
prepared context retained. The next turn supplies its fully rendered tokens;
an exact extension of the committed prefix resumes that lane. If the template
rewrites the assistant tail, host mode can restore an exact earlier stable checkpoint of the
whole numerical state before appending the new suffix. The last
sampled token, including EOS, has not been committed, so the new template boundary
determines what to append. Retained contexts are bounded by lane count and are
evicted when ordinary scheduling needs their lanes or shared physical capacity.
Resident mode creates no host KV copy. The server defaults to Host mode, which permits optional
checkpoints under `max_host_bytes`, defaulting to 256 MiB for image loads. Global token-only prefix
lookup/publication never includes image histories.

A missing or incompatible context rebuilds the prompt from the session's
immutable encoded features, without another vision pass on the same instance.
That full prefill reports zero `cached_tokens`; positive cached counts are actual
numerical positions skipped. `vision_passes` reports visual encoding separately.
Context checkout is destructive: a later failed/cancelled turn preserves the
committed logical history/media, but retry may require rebuilding numerical
state. The operation owns a provisional context until the session commits or
cleanup releases it, including failures after the generator's terminal result.

Lifecycle transitions check instance activity and close admission without an
intervening await. The driver owns accepted load/unload transitions even if the
HTTP caller disconnects. Before materializing a replacement it removes old
readiness, cancels and awaits the old worker, removes the stored device and clears
that instance's histories, features and retained contexts. Models cannot be
changed during loading or while any admitted model work remains. Request/profile
configuration validation failures reject an API request before retirement; source, model or device admission
failures after acceptance leave a retryable error state after the old model retires.

An explicitly selected [tool release/replay policy](responses.md#release-and-replay)
reserves the existing logical admission exclusively before generation. The lifecycle
driver can then release and restore only that service's numerical worker between
segments. A retained model load plan owns configuration, opened source handles and
loading policy; the logical operation owns transcript, budgets, accepted results
and cancellation. Temporary worker replacement clears both live session numerical
references and the current candidate's old-worker histories. Cleanup retains the
admission if its transport stops waiting. Public model replacement remains blocked
throughout; no second HTTP admission is acquired for restoration.

After source metadata and placement resolution, the loader combines resident
weight and configured decoder-state requirements for [resource preflight](../models/resource-preflight.md).
A shortfall fails before weight payload reads/materialization. This happens after
replacement retirement; it does not restore the previous model or change placement
or context automatically. Cache allocation repeats the capacity check at its own boundary.

Task handles detach on drop. Normal model retirement and terminal shutdown
explicitly cancel and await retained tasks. Unexpected driver destruction also
requests worker cancellation; detached connection and operation tasks
end with the nested runtime. On ordinary completion, accepted Clumsy I/O drains
asynchronously before outer Tokio shutdown. Dropping or unwinding a pending
nested session performs a synchronous safety drain.

Awaiting worker cancellation is a task-future destruction boundary, not a
universal file-I/O completion barrier. A failed parallel load may leave an
abandoned source read retaining bounded staging or native context owners until
that read completes. Native GPU synchronization does not replace file-I/O
retirement. [Cancel load](serving.md) closes admission for that instance and
wakes queued requests. The driver drops the pending load and drains transfers
and device work before reporting `cancelled`. A replacement cannot start during
this cleanup.

Inference selects `HubRuntime::CurrentTokio`: Hub client construction, repository
operations and download futures run directly on the owner thread. Each source
retains its client across files, preserving cache, endpoint and authentication
configuration. Resolution and later assets must use the same actively driven
Tokio runtime with I/O and time enabled; an entered handle alone does not drive
it. Dropping a download future abandons that request and leaves the source usable
for retry. Local checkpoint directories ignore this Hub policy.

Library callers default to `HubRuntime::Owned`, which keeps a dedicated download
thread and Tokio runtime. A bounded request channel and one-shot replies carry
owned filenames, revisions, progress metadata, paths and errors. This mode needs
no caller Tokio runtime and remains independent of any ambient entered handle.
Dropping its source closes the worker queue.

The Hub client can use additional transfer workers internally. Its progress
observer owns only a filename, timer, atomic reporting counter and coalesced
metadata snapshot; it never captures a model, placement owner or tensor.
The workspace's [HF backport](https://github.com/Wireless4024/clumsy-tensor/blob/main/vendor/hf-hub/THIRD_PARTY_NOTICES.md)
ties Xet progress tasks to their download futures, so cancellation aborts those
pollers. Cancellation does not forcibly stop an already running cache-lock
operation or all Xet transfer tasks. The executable calls `shutdown_background`
after nested cleanup, including unwind, so Tokio does not wait for such
blocking jobs on exit. HF also writes ordinary HTTP downloads through synchronous
filesystem calls; a slow cache write can pause the owner thread. Applications
outside this workspace must carry the equivalent HF cancellation fix because
Cargo workspace patches do not propagate to consumers.
Weight-group observers publish snapshots outside placement borrows and yield
between materialization groups.

The binary retains Clumsy's owned runtime and default file backend. Linux uses
io_uring when available; the regular-file fallback uses bounded blocking workers
with `Send` staging storage. Buffer owners, permits and destination copies stay
on the local thread. Opening and metadata also use worker jobs.

Hyper remains the protocol engine. The application uses Tokio's runtime-independent
`sync` channels and notifications, while HTTP socket readiness and timeouts come
from Clumsy. The executable keeps the same outer Tokio runtime with or without
`hf-hub`; local checkpoint loading creates no Hub client or download worker.
Explicit cooperative yields allow other local tasks to make progress; CPU work
and GPU kernels are not preempted by the scheduler.

A bounded transport admission count covers body readers, preprocessing, active
**and** queued requests. Model-bound permits additionally count activity on their
captured instance; management-body readers consume transport capacity without
making their own requested model transition busy. Keeping only
the submission channel bounded would allow the batcher's internal queue to grow
after that channel was drained. An admission slot remains owned by its generation
request until completion/cancellation cleanup. Pending stdin turns and queued
history eviction retain the same instance activity. Deleting a session acquires
admission before removing it; detached cleanup owns context release and prefix
eviction before the first queue await, keeping the permit even if the caller
disappears. Provisional image-context cleanup retains admission until the worker
releases queued, running or completed state. Non-streaming handlers retain a lease
through final response construction. Active lane counts alone cannot establish
safe retirement.
Validation errors release their permit.
Failed instances revoke queued stdin admissions independently of stdin
output backpressure. Activation removes that revocable registration before a
permit is transferred to generation, so real owner cleanup remains protected.
During generation, the HTTP task also peeks the underlying socket so EOF can
close the reply receiver even when Hyper has buffered another request. The
generation owner observes that before its next tick and cancels the matching
queued request or active lane. Cancellation does not preempt a running CPU
operation or GPU kernel.

Non-streaming HTTP/1 connections support sequential keep-alive requests. SSE
connections close at the end of their stream. Request pipelining is
not supported: additional socket data while a response is generating is rejected
with a closing `400` response. A retained one-byte readiness-based socket peek observes the
socket during each generation response. Hyper's half-close setting keeps its
extra response-time read from competing with this monitor. The monitor is
dropped on completion, so a later sequential request starts with a fresh one.
Bytes already prefetched before monitoring starts may escape pipelining
detection; clients must send requests sequentially. Socket observation and
Hyper I/O share the connection task and socket; no reader thread is introduced.
Closing after rejected, unread pipeline bytes can also produce a TCP reset.
On Unix, one pinned Ctrl-C subscription and one pending accept survive
accept-loop iterations. Graceful Ctrl-C subscription is not implemented on other
platforms; the operating system's default signal behavior remains in effect.

Read streaming responses as they arrive. Each operation has bounded token and
event queues. If a send would overflow either queue, the server stops that
operation with `slow_consumer` rather than making other requests wait. Queued
events drain before the terminal result, so a full event queue does not hide
the error.

Streaming bodies are concrete local `Body` values, so boxing does not impose a
hidden `Send` requirement. The command queue holds at most the
configured request capacity plus one command. Sender clones share that same
bound without adding slots or needing an external mutex. Borrowed receive waits
may be cancelled in selection loops while their persistent receiver keeps queued
data. Cancelling a pending send drops its unsent command and releases its owners;
accepted commands retain admission until the generation owner cleans them up.
Token delivery drains before its generation result. Dropping an HTTP body or
the stdin transport's response handle cancels that operation; admission remains held until its
queued or active work is cleaned up.

The owner yields after every tick so ready CPU futures cannot starve HTTP
handling. Prefill, decode, prefix reuse, EOS and lane cleanup remain owned by the
existing batcher. The library exposes separate quantized-weight and encoded-KV APIs.
The CLI selects supported KV formats with `--kv-format` or saved preferences;
this does not establish end-to-end quantized model quality or performance.
See [KV formats](../tensors/turboquant.md) and [limitations](limitations.md).

## Logging and optional tracing

The CLI enables `logforth` by default and initializes the `log` facade before
command execution. `clumsy-transformer` emits facade records without installing
a global logger, so library consumers retain control over their backend.

The filter order is `--log-filter`, then `RUST_LOG`, then
`warn,clumsy_inference=info,clumsy_transformer=info,clumsy_kernels::cuda=info`. Diagnostics go to stderr;
`devices` and `self-test` retain their command output on stdout.

```sh
RUST_LOG=warn,clumsy_transformer=debug,clumsy_inference=debug \
  cargo run --locked --release -p clumsy-inference -- \
  serve Qwen/Qwen3.5-0.8B --device cpu \
  --max-seq-len 1024 --prefill-chunk-size 32

cargo run --locked --release -p clumsy-inference -- \
  --log-filter clumsy_inference=info \
  serve Qwen/Qwen3.5-0.8B --device cpu \
  --max-seq-len 1024 --prefill-chunk-size 32
```

Info records cover command/model/server startup, the first load of a
[PTX kernel module](../backends/cuda.md#first-load-of-a-ptx-image) and
completed requests.
Debug adds file resolution, decoder/cache allocation, queue admission,
cancellation, prefix reuse, snapshot operations and generation finishes.
Trace adds tokenizer sizes and per-batch counts. Records contain IDs, counts,
timings and configuration metadata, not prompt text, generated text or tensors.

Fastrace is a separate optional build feature. Choose or combine the runtime
outputs:

| Setting | Output |
| --- | --- |
| `--trace` | Individual records through the local console reporter |
| `--trace-summary` | Bounded host/GPU aggregates at shutdown, without raw span output |
| `CLUMSY_TRACE_FILE=./trace.jsonl` | Every reported record streamed to a fresh JSON Lines file; enables tracing without console span output |

```sh
mkdir -p target
cargo run --locked --release -p clumsy-inference --features fastrace -- \
  --trace-summary \
  --log-filter warn,clumsy_transformer=debug,clumsy_inference=debug \
  serve Qwen/Qwen3.5-0.8B --device cpu \
  --max-seq-len 1024 --prefill-chunk-size 32 2>target/qwen3.5-observability.log
```

No tracing daemon, network exporter or extra endpoint is needed. Logforth adds
trace/span IDs and attaches accepted log records as fastrace events. Log filtering
controls those events independently of span recording. A tracing-capable build
with neither switch nor `CLUMSY_TRACE_FILE` does not install a reporter.

To keep raw records for later inspection, use a new filename in an existing
directory. The environment variable alone is sufficient; this command also
requests the final summary:

```sh
CLUMSY_TRACE_FILE=./trace.jsonl \
  cargo run --locked --release -p clumsy-inference --features fastrace -- \
  --trace-summary serve Qwen/Qwen3.5-0.8B --device cpu \
  --max-seq-len 1024 --prefill-chunk-size 32

jq -c 'select(.name | startswith("storage.")) |
  {name, duration_ns, properties}' ./trace.jsonl
```

Remove `--trace-summary` for file output with ordinary logging only, or add
`--trace` for console span records as well. An existing file, an empty variable
or a missing parent directory fails startup; the exporter never overwrites an
earlier trace. The variable is rejected when the binary lacks the `fastrace`
feature. There is no additional file-output CLI flag.

Each line preserves all reported span fields, including hexadecimal string IDs,
events, links and an ordered list of property pairs that retains duplicate keys.
The file is independent of summary capacity: records rejected from a full
aggregate table are still exported. This covers records delivered by fastrace,
not work excluded by sampling, collector limits, native event-pool drops or
timing suppression. Writes flush after each batch on the collector thread;
there is no fsync or additional async queue. On the first write failure, file
output stops with one stderr diagnostic while aggregates continue. With
`--trace-summary`, shutdown also reports written, affected and skipped record
counts. Crashes can lose undelivered records or leave an incomplete final line.
The [raw-record guide](../development/profiling.md#stream-raw-records-to-json-lines)
describes the schema, file status and application-owned exporter API. The file
retains arbitrary application/log properties, so review it before sharing.

The application-owned `TraceProbe` keeps at most **1024 host and GPU groups
combined**, with bounded identity fields and no retained raw trace history.
Shutdown prints the 20 largest totals per table, with count, total, mean and
maximum duration plus dropped/error accounting. Existing groups continue
accumulating when capacity is full; new groups are counted as drops. The CLI
source is [observability.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/observability.rs).
For a model-free working client, see
[trace_probe.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/trace_probe.rs).

Host rows describe inclusive span lifetimes. CUDA/HIP GPU rows read only the
native `gpu.elapsed_ns` property and group by backend, physical device, execution
owner, stream, operation kind and name. Those intervals cover typed kernels,
supported vendor GEMM calls, graph replay and native H2D/D2H copies. They can
include device scheduling gaps/contention and are not calibrated onto the host
wall-clock timeline.
`gpu.completion` itself has a host enqueue-to-observation lifetime, which may be
longer than its device interval. Nested host spans and parallel GPU streams
can overlap; do not sum the tables as elapsed request time. CPU produces host
summaries only. File-I/O host rows use `io.scope=caller_wait` and include
admission, queueing, staging and completion observation. They do not claim
physical disk or worker execution time. Exact reads stay one logical span across
short-transfer retries; archive and placement spans provide model-loading context.

`io.status=cancelled` means a caller stopped awaiting a started operation. A file
worker or DMA can still complete under the existing owner-retention contract.
Owned `gpu.transfer.wait` spans report waiter outcome and cleanup separately from
`gpu.completion` device durations. Host aggregate rows combine
outcomes by operation name; use `--trace` or the JSON Lines file to inspect
per-operation properties.
See [storage tracing](../runtime/file-io.md#storage-tracing).

Startup, HTTP requests and generation ticks each have bounded trace lifetimes.
Load-time saved-profile resolution has its own `inference.profile.resolve` root;
`inference.profile.save` runs only after model/generator admission and
compaction configuration succeed. Both include the existing synchronous
filesystem/JSON work. Resolution errors are flushed at command exit, and failed
admission never enters the save phase. Profile spans add no model paths, source
identifiers or saved JSON to their properties.
The explicit HTTP default editor instead saves validated future intent inside its
HTTP request; it does not enter model loading or its automatic-save span.

Request spans travel through the submission queue. A batch can serve several
requests, so shared decoder work gets its own batch trace. Async instrumentation
sets/restores context at each poll and accepts ordinary non-`Send` futures.
The collector's background thread receives owned span records only; model,
Tensor and native event ownership stay on the server thread. Completed GPU child
records can arrive after their request/batch root closes and are still aggregated.

Each native stream retains at most **256 event pairs**. New sampled submissions,
bounded inference scopes and stream teardown reap ready samples; full pools drop samples instead of waiting for
room. Per-launch event injection is skipped during native graph capture.
Explicit prepared timing and autotuner measurement batches suppress extra GPU
trace events, while ordinary winner execution remains traceable. These policies
do not add completion waits to ordinary launches or change buffer ownership.

Ctrl-C while serving cancels local work, tears down its owners and flushes
collected records before printing the summary. The final ready-only probe reports
pending intervals and cumulative completed/dropped/error/capture-skip counts.
For a library-owned finite workload, close submission guards, finish capture and
await `profiling::drain_gpu()` on the owner thread before the final
`fastrace::flush()` and `TraceProbe::snapshot()`. For periodic inspection use
`probe_gpu()`, which queries only ready intervals; a snapshot alone does not
poll GPU events or flush records. See the
[profiling contract](../development/profiling.md#fastrace-host-spans-and-gpu-durations)
for event lifetime, suppression and native profiler recipes.

For finite synchronous Tensor clients, `clumsy_tensor::block_on` supplies a
poll-scoped child/root span and a final ready-only probe/flush after runtime
teardown. Install the application reporter first; request a complete device
report with an explicit drain inside its async block. The standalone trace
client demonstrates this path. The inference server continues using
`clumsy_runtime::nested` inside Tokio and managing its bounded request/batch
roots; synchronous `block_on` would occupy the outer executor's thread.

Feature combinations:

| Crate | Default | Optional |
|---|---|---|
| `clumsy-inference` | `hf-hub`, `logforth`, `ggml`, `audio-io` | `image-io`, `fastrace`, `openai-client` plus backend features |
| `clumsy-transformer` | `built-in,ggml`; `log` facade available | `image-io`, `hf-hub`, `fastrace` instrumentation |

The inference `fastrace` feature activates the collector and forwards
instrumentation through Transformer, NN, Tensor, Kernels, the GPU driver and
the file runtime.
Those libraries do not force `fastrace/enable` or install a reporter. Inference
conditionally adds Logforth's fastrace append/diagnostic features only when
Logforth is enabled. A `--no-default-features` binary can
still serve local checkpoints; its logger and tracing backend are absent unless
the corresponding features are selected explicitly.
