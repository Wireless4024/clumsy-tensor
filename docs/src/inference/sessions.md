# Dashboard, sessions and stdin control

The dashboard is embedded in the binary; it needs no frontend build, external
assets or CDN. It shows asset/download state, individual weight groups,
[hardware activity](serving.md#hardware-activity), weight backing, KV reservation/live
blocks, queue/lane occupancy and request timings. System RAM and GPU memory
include other processes and driver allocations.
Weights and KV counters are separate accounting views, not a breakdown that is
guaranteed to sum to the device's used-memory value.

## Manage models in the browser

Start with `clumsy-inference serve`, then open the announced dashboard address.
Clumsy Studio opens in **Chat**. [Start with a local file or download a model](index.md#2-add-a-model).
The connection indicator describes the server, not whether a model is ready.
Changing workspaces keeps unsent messages, editor drafts and generated previews
in this tab. If you switch conversations before sending a first message, return
to the **Draft** in **Chat history**. On refresh, Studio reopens the selected
server conversation if it still exists; unsent drafts and local previews do not
survive a reload.

- **Model library** registers sources and prepares files separately from loading.
  Use [Advanced source](model-library.md#add-a-source) for revisions, file groups,
  collections and register-only aliases. **Build support** reports what this
  executable can use. **Downloads** shows attempts and file progress. Retry
  creates a new attempt with the original options. The catalog does not scan
  the entire Hub cache.
  **Drafters** identifies candidates from downloaded or local weights. Choose
  **Attach**, select a target and use **Check compatibility** before loading.
- **Images** and **Speech** each have a **Configure** panel above their workspace.
  [Image recipes and local components](image-generation.md) and [speech profiles
  and voices](audio-speech.md) have separate active configurations.
- **Runtime** shows the active configuration, queue, timing and cache counters,
  loading and memory admission. Under **Device activity**, compare system CPU
  and GPU utilization with RAM and VRAM in use. Expand **Model memory** to
  see resident weights and allocated KV separately. Those are not device totals.
  A dash means unavailable, not zero. **Pause** freezes the device cards.
  Disconnecting clears readings, even when paused, because the server may
  discover different devices on reconnect. Use **Unload model** to release
  the chat model without deleting conversations.
- **Fine-tune** is disabled because the inference server cannot run training jobs.
  You can still load existing fine-tuned checkpoints from **Models** and attach
  registered LoRA adapters from **Model library → Fine-tuned**.

Review a model to change how it loads. **Load settings** offers the device and
image input. **Advanced configuration** groups the server's settings into
**Model & loading**, **Generation** and **Hardware & memory**. Open **Advanced
settings** in a section for more options, or search across sections.

Under **Generation**, clear **Use inherited value** to edit context capacity
or sampling defaults. When inspection reports a model limit, the context slider
runs from two tokens to that limit. **Automatic** can be smaller. Without a
known limit, enter a token count directly. Temperature and top p also have
sliders, both here and in **Reply settings**. Use the number boxes for exact
values, including temperatures above 2 or top p below 0.001.

Use the drafter controls for built-in MTP or a separate draft checkpoint, and
**LoRA adapter** for an acquired adapter. For drafting select **Resident** KV
or Host with a zero host budget, non-FP8 KV and resident weights. **Check
compatibility** shows the selected head's proposal capacity and adapter details
for available files. **Runtime** reports what actually loaded; a loaded head
does not mean every request drafts. See [drafted rounds](../models/decoding.md#drafted-rounds).

Open **Device placement** and choose **Check placement** with the checkpoint
available locally. For resident SmolLM3, enable **Assign layers and groups to
devices**. Split the numbered ranges and move the embedding and output head
together. Check again to see routing or budget errors before loading. Single-owner
models use the selected device; streamed weights have no visual split. You can
check a custom JSON profile first and switch to visual placement without losing
its budgets, block layout or kind/prefix rules. **Runtime** shows the admitted
groups after loading. **Edit placement** starts from the running model's
request, including temporary settings that differ from the saved defaults.

- **Use inherited value** omits a field. Uncheck it to override a value. Available
  resets follow the [configuration schema](serving.md#start-idle-and-manage-models).
  Zero, false and empty strings are values where allowed, not instructions to inherit.
- **Check settings** resolves a preview. Compare saved, requested and effective
  settings. Device names and total memory are not proof of fit: the load runs the
  [resource preflight](../models/resource-preflight.md).
- **Save defaults** [persists preferences](serving.md#save-defaults-without-reloading)
  without replacing the running model. Supply both temperature and top p to set
  sampling defaults. Load or reload to apply changes.
- Choose **Cancel load** on the progress card to stop an accepted load. Wait for
  cleanup before loading again. Downloaded files remain on disk. Cancelling a
  replacement does not restore the previous model.

In Chat, use **Reply settings** for next-turn sampling, seed, output limits and
artifact tools. A blank sampling value inherits the model default. Choose **New
chat** for instructions and automatic compaction; **Conversation settings** shows
the handover and **Compact now** when supported. **Chat history** selects and
deletes sessions, including ones created through stdin. Stop requests cannot undo
a committed turn. After an interrupted stream, Studio checks the saved revision
before restoring an uncommitted message.

**Regenerate reply** uses the last saved user message and current reply settings.
Your draft stays in the composer. The original answer remains visible until a
replacement is saved. Stopping or failing before that point keeps the original.
Regeneration requires a saved answer in a text conversation without images or
tool calls. Turn off artifact tools first. The same settings can give the same answer.

Press `?` for shortcuts and licenses, `/` to focus the composer and `Esc` to
close a dialog or stop a reply. **Settings** switches between English and Thai;
**Appearance** changes colors and artwork. Studio uses system fonts and embeds
Alpine CSP, icons and media in the executable. Scripts and styles stay self-hosted;
there is no CDN or frontend build step.

## Conversations and runtime metrics

Decode throughput is `(sampled tokens - 1) / (last token time - first token
time)`. Request timing begins at admission, before body reading and validation.
Time to first token includes FIFO waiting, on-demand model restoration, visual
encoding and prefill (and automatic compaction when needed for text sessions).
`queue_ms` combines the admission-to-FIFO-head interval with decoder queueing;
internal tool segments count their shared FIFO wait once. Sampled tokens can
include EOS or tokens that do not produce visible text. Metrics work without fastrace.

Browser and stdin address the same in-memory sessions by ID. A session retains
instructions, its frozen template date, committed messages, a revision, and any
handover summary. Sessions do not own permanent decoder lanes. There is one
operation at a time per session; another operation returns `409 session_busy`.
Successful EOS and normal output-limit finishes commit the turn. Failed or
cancelled operations leave previously committed history intact. Cancellation
cannot undo an operation that already committed before the cancel arrived.
Unloading or replacing a model preserves this logical state, including settings,
instructions, summary, date and source images. Token histories, image features
and retained decoder contexts belong to a loaded instance and retire with it.
A new model renders/tokenizes the history again; an image history needs another
compatible image-enabled load, which re-encodes the retained source image.

Each loaded instance can retain its last ordinary text context. The server
first tries to reuse the full committed turn. In Host and Disk
modes, named text chats without tools can also save one earlier checkpoint:
the conversation rendered without the assistant generation suffix, provided
its tokens exactly prefix the actual prompt. If a template rewrites the
assistant preamble on the next turn, the decoder can resume there instead.
These [retained contexts](../models/decoding.md#retained-generation-contexts)
are evictable. A miss falls back to normal prefill. `cached_tokens` counts
positions actually skipped, not the size of a saved copy.

An image session can likewise reuse its complete state or an earlier exact
checkpoint. A missing/incompatible context rebuilds from saved
image features and reports zero KV reuse, without rerunning the vision tower
while those features belong to the current instance. `vision_passes` reports
visual encoding separately from `cached_tokens`. Cancellation preserves the
committed transcript and source media, but successful context checkout is
destructive: a failed follow-up may require re-prefill on retry. See
[retained image continuation](images.md) for ownership and eviction behavior.

```sh
cargo run --locked --release -p clumsy-inference --features cuda,built-in -- \
  serve "HuggingFaceTB/SmolLM3-3B" \
  --device 'cuda(0)' --max-seq-len 32768 --stdin-json

# The same service without an HTTP listener:
cargo run --locked --release -p clumsy-inference --features cuda,built-in -- \
  serve "HuggingFaceTB/SmolLM3-3B" \
  --device 'cuda(0)' --stdin-json --no-http
```

`--stdin-json` adds a local control channel on the process's stdin and stdout,
one JSON record per line, as the [NDJSON protocol](#ndjson-protocol) describes.

Stdin remains readable while an answer streams. Lines are limited to
1 MiB; at most 16 stdin operations wait behind the active one, also bounded
by the shared admission capacity. A turn accepted during preload binds to that
attempt, and pending turns count as model activity before generation starts.
Unload/replacement rejects while this work remains. A failed or cancelled load
discards queued turns instead of replaying them against a retry. Idle, failed
or cancelled models reject new turns. With HTTP enabled, the reader remains
available for a model loaded later through the API. Status, session
creation/selection and cancellation remain usable without a loaded model.

EOF drains already queued stdin work
and closes the transport; an enabled HTTP server continues. Stdio-only
mode exits after that drain and requires MODEL at startup. A failed stdio-only
load exits unsuccessfully. Ctrl-C does not require another input line.

Stdin is opt-in and best-effort. If its input/output handles cannot be opened,
the transport logs `stdin_disabled`; HTTP and ordinary logs continue. Docker's
closed or `/dev/null` stdin is ordinary EOF, not a startup failure. In stdio-only
mode, unavailable input exits cleanly; a real read/write or UTF-8 protocol error
after initialization returns a failure status.

The stdin transport currently supports Linux files, pipes and TTYs. Pollable
descriptors use independent nonblocking handles through `/proc/self/fd`; it does
not change inherited stdin/stdout/stderr flags or terminal modes. Regular files
use bounded ordinary reads/writes and can still block on one filesystem I/O;
the command loop yields between lines to keep loading, HTTP and shutdown live.

### NDJSON protocol

With `--stdin-json`, each input line is one JSON object. Omit `session_id` to use
the selected session (created lazily on the first message).

```json
{"type":"session.create","instructions":"Answer briefly.","max_output_tokens":128,"auto_compact":true}
{"type":"message","input":"What is a KV cache?"}
{"type":"message","input":"What is 17 multiplied by 23?","reasoning":{"effort":"medium"},"thinking_budget":32,"answer_reserve_tokens":32,"max_output_tokens":128}
{"type":"session.select","session_id":"session_ID"}
{"type":"message","session_id":"session_ID","input":"Continue.","max_output_tokens":64}
{"type":"compact","session_id":"session_ID"}
{"type":"cancel","session_id":"session_ID"}
{"type":"session.auto","enabled":false}
{"type":"sessions"}
{"type":"status"}
{"type":"quit"}
```

| Input `type` | Action |
|---|---|
| `session.create` | Create and select a session |
| `session.select` | Select a browser or stdin session |
| `sessions` | List shared sessions |
| `message` | Run one user turn in the given or selected session |
| `compact` | Append a handover request and compact the given or selected session |
| `session.auto` | Change automatic compaction for an idle selected session |
| `cancel` | Cancel the given session, else the session of the active or starting stdin operation, else the selected one, and clear that session's pending stdin turns |
| `status` | Read the same status shown by the dashboard |
| `quit` | Stop the server |

Output is NDJSON too: `session.selected`, `response.created`, `phase`,
`response.reasoning_text.delta`, `response.output_text.delta`, and `response.done`
carry their relevant IDs/data.
`response.done` includes the final response and metrics. `error` carries an error
envelope. Status and session-list commands emit matching typed records. Logs
remain on stderr. This is a local control protocol, not an HTTP proxy.

### Local session API

| Method and path | Request / result |
|---|---|
| `GET /api/status` | Lifecycle state, instance identity, loading, configuration, memory, lane/queue and recent request snapshots |
| `GET /api/hardware` | [Live system and device readings](serving.md#hardware-activity), including when no model is loaded |
| `POST /api/models/resolve` | Read-only [configuration preview](serving.md#inspect-model-configuration) using the CLI's profile merge |
| `POST /api/models/preview` | Offline [model declaration](serving.md#inspect-model-configuration) with the selected drafter and adapter |
| `POST /api/models/load` | Load/replace/retry with the same typed request; `202` identifies the attempt |
| `POST /api/models/load/{id}/cancel` | `{}` with `load.cancel_id` in the path; `202` during cleanup, `409` for a stale attempt |
| `POST /api/models/unload` | `{}`; `200` after retirement, or `409 model_busy` while work remains |
| `GET /api/sessions` | Session IDs, titles, revisions and busy state |
| `POST /api/sessions` | Optional `instructions`, `max_output_tokens`, `auto_compact`; returns the session |
| `GET /api/sessions/{id}` | Committed messages, settings, handover summary, tool-history flag and independently published artifact metadata |
| `POST /api/sessions/{id}/responses` | Text or ordered image/text `input` **or** `regenerate_revision`, optional `max_output_tokens`, `stream`, `reasoning`/`reasoning_effort`, `thinking_budget`, `answer_reserve_tokens`, and text-only `tools`/`max_tool_calls` for new turns |
| `POST /api/sessions/{id}/compact` | Empty body or `{}`; returns a validated handover and token/cache counts |
| `POST /api/sessions/{id}/cancel` | Cancel the active operation, if any |
| `DELETE /api/sessions/{id}` | Delete an idle session; release source media, retained image contexts and unused cached prefixes |
| `GET /api/artifacts` | Metadata for the bounded process artifact store |
| `GET /api/artifacts/{id}` | Published artifact descriptor and exact text, including after model unload |
| `DELETE /api/artifacts/{id}` | Remove that process-store entry; existing transcript copies remain |

To replace the last answer, read `regeneration.supported` and `regeneration.reason`
from `GET /api/sessions/{id}`. Send `{"regenerate_revision":3}` to the session's
`responses` route, substituting its current `revision`. Omit input and tools.
The server reuses the preceding conversation without a new handover. It replaces
the answer and its reasoning together, advancing the revision once. A stale revision
returns `409 session_changed`, an unsafe replay `409 regeneration_unavailable`,
and a result without answer text `422 empty_reply` (or a stream error).

Session streaming uses Responses SSE plus local `clumsy.phase` and
`clumsy.metrics` events. Non-streaming local responses include a `clumsy` metrics
field. The stateless `/v1/responses` endpoint does not add those local fields or
events. Sessions are bounded to 32, with 1 MiB of retained text and 64 completed
turns per session; they survive model changes and are lost when the process exits.
Image data has separate shared bounds described in [request bounds](images.md#request-bounds).
Session responses and NDJSON messages accept the same per-turn
[thinking controls and budgets](responses.md#thinking-mode) as Responses.
Omitting the controls keeps that turn nonthinking, even after a thinking turn.
Effort follows the checkpoint template, while the optional thinking budget and
answer reserve are independent. The capacity decision uses the prepared prompt
after any automatic handover, retaining the separate handover reserve. Each tool
continuation rechecks its remaining output/context room; a segment that cannot
leave the answer reserve runs nonthinking. Streams, usage and history reflect
that effective mode, and the response reports the per-segment decision.
Committed reasoning is stored separately from the answer and counts toward the
retained-text bound. Previous-turn reasoning is omitted from later prompts and
from handover summaries. A cancelled turn leaves the committed transcript and
conversation revision unchanged. Handover generation itself remains nonthinking.
The shared dashboard labels saved reasoning separately, including incomplete
reasoning; its reply controls continue to use the default nonthinking mode.
The [text-artifact tool](responses.md#text-artifact-tools) uses one
session transaction across all model/tool segments. Its calls and results count
toward retained text bytes, while the 64-turn limit counts user turns. Completed
artifacts remain separately retrievable after a later failed/cancelled turn;
`artifacts_revision` changes independently of the conversation revision.
An explicit `tool_residency: "release_replay"` turn keeps that same transaction
while replacing the numerical worker. Restoration replays canonical history;
only cache histories from the final worker can be retained after commit.
See the [model lifecycle contract](serving.md#start-idle-and-manage-models) for
transition errors and health/model-list behavior.

### Terminal handover compaction and shared KV pages

Compaction supports ordinary text histories. An image or structured-tool session disables effective
automatic compaction without rewriting its saved preference, and rejects manual
compaction. A larger supported context can address a token-context limit. At the
fixed 64-turn or 1 MiB retained-text limit, start a new session. No image or prior
turn is silently dropped. Tool-history continuation requires a compatible loaded
template even when the next request does not permit new calls.

Compaction appends a final user instruction asking for a concise handover to the
unchanged conversation. It uses the checkpoint's real chat template, original
instructions and frozen session date. A later `system` message is not inserted:
SmolLM3's template accepts the leading system instructions, and changes there
would invalidate the cached prefix. The decoder reports actual reused tokens;
template canonicalization and partial block boundaries can limit reuse.

The handover generation sees the existing prefix once, using cached complete
blocks where available. The candidate context becomes the original instructions
plus a clearly labelled assistant handover. Its actual rendered token count must
be smaller and leave room for a subsequent answer. Only then is it committed.
The next turn prefills this shorter summary context. This summary is lossy; it
does not implement OpenAI's opaque compaction-item protocol.
The handover asks for only the state needed to continue the work, using three
labelled lines: `Session summary`, `Known evidence`, and `Next step`. The
[instruction and placeholder example](#handover-instruction) explain how to keep
the current phase, immediate action, active constraints and exact recovery
anchors already present in the conversation. Names and values retain their
relationships: for example, a release codename must remain identified as the
release codename. Planned checks must not become passed tests, and unknowns or
unresolved conflicts must stay explicit. Its word limit is bounded
by the selected attempt budget and never exceeds 1024 words. This is a prompt,
not a constrained-decoding schema or a guarantee of factual completeness.
If generation still reaches its token limit, `summary_truncated` is set in the
session and compaction report, and the dashboard labels the incomplete summary.

A worked example for writing these notes: suppose a conversation says that
`EXAMPLE-7` is still in diagnosis, the public API must remain unchanged, the
timeout was corrected to `400 ms`, `case_a` failed with `E4`, and `example.rs`
was inspected. The proposed next action is to inspect `parse_row` in that file;
no patch or verification run has occurred. A suitable handover is:

```text
Session summary: Diagnose EXAMPLE-7; preserve public API. Phase: diagnosis; no patch.
Known evidence: Timeout = 400 ms; case_a failed with E4; example.rs inspected; verification not run.
Next step: Inspect parse_row in example.rs before selecting a fix.
```

The runtime instruction uses placeholders instead of this example's fictional
facts: SmolLM3 copied a fully written fictional example during the quality
probe. Recovery anchors supplement essential facts; the next response may not
be able to open a referenced file. A generated handover still needs factual
review when omitted constraints or mistaken evidence would affect the work.
Keep durable rules in session `instructions` when possible: named-session
compaction retains those verbatim. Stateless clients must resend their original
`instructions` alongside compacted output, as shown in [stateless compaction](responses.md#stateless-compaction-through-the-openai-client). This protects those
rules even when the generated summary omits them.

Automatic compaction defaults on when supported. The default reserves **1024
output tokens** plus the actual terminal instruction and template boundaries;
this is headroom, not a request to fill all 1024 tokens. A particular summary's
cap also accounts for the replacement wrapper, strict reduction in context,
the pending input and future reply/handover space. Short histories therefore
receive smaller attempt budgets. The compaction report exposes this separate
`summary_token_budget`, actual summary tokens and before/after counts. The final
rendered handover is checked again before committing an answer. An automatic
handover and its following answer share one admission slot, including when the
capacity is one. A failed handover, insufficient compression, failed answer or
cancellation leaves the old conversation unchanged. An already full session
with auto-compaction disabled may have no room to summarize; the endpoint then
returns `compaction_context_full` rather than silently dropping history.

`GET /api/status` reports `compaction.supported`, the configured allowance,
measured minimum context, model context limit and an unsupported reason.
Support is resolved after loading the tokenizer, using the real template and
a minimal exchange. If the effective context cannot fit the allowance and
overhead, chat still works, automatic compaction is inactive for that instance, and manual
compaction or attempts to enable it return `compaction_unsupported`. The dashboard
disables its compaction controls and explains the limitation. A small context
does not silently reduce the configured allowance or rewrite the session's
`auto_compact` preference. That preference becomes effective only when the selected
instance supports compaction; loading a different model recomputes the capability.
An explicitly configured allowance too small for even the tokenizer's minimum
handover is also reported as unsupported (`allowance_too_small`).

Very short histories can return `compaction_not_useful` before generating a
summary. If automatic compaction encounters that case but the original context
still fits a clamped reply, it continues the original session. Other rejected
summaries report the reason and actual token counts; no transcript is replaced
unless the actual rendered result is smaller and leaves the required headroom.

Automatic context is the smaller of 4096 tokens and the model limit. The
1024-token default allowance leaves room for the template and ordinary turns;
the actual tokenizer still decides whether compaction is supported. Saved or
explicit context and compaction allowances remain unchanged. A larger
`--max-seq-len` requires additional KV memory unless a byte budget already bounds
the allocation.

On successful compaction, obsolete unused leaf-prefix entries are retired.
Live lanes keep their reference-counted blocks, and other committed or completed
but uncommitted sessions protect shared prefixes. Ancestors of other cached
branches also remain intact. The existing KV slab stays allocated for immediate
lane/page reuse, so compaction does not promise a decrease in the device's used
VRAM. Cached blocks are already evictable under pool pressure; cancellation or
orphaned prefix branches can leave reusable cache entries until ordinary reuse.

## Pipe one complete turn

After the CUDA toolchain setup in the [serving guide](serving.md#gpu-builds),
Cargo builds the server and its embedded PTX before starting this turn:

```sh
cargo run --locked --release -p clumsy-inference --features cuda,built-in -- \
  serve HuggingFaceTB/SmolLM3-3B \
  --device 'cuda(0)' --stdin-json --no-http <<'EOF'
{"type":"session.create","instructions":"Answer briefly.","max_output_tokens":128}
{"type":"message","input":"Explain what a KV cache does."}
EOF
```

The new session becomes selected. EOF drains queued work. A `quit` record would
cancel pending work, so this one-turn example ends at EOF instead.

## Handover instruction

This is the instruction included by the implementation. Placeholders keep the
format example from introducing fictional facts into a real summary.

```text
{{#include ../../../clumsy-inference/src/server/handover.txt}}
```

See [decoder state](../models/decoding.md) for page ownership and
[current limitations](limitations.md#compaction) for the support boundary.
