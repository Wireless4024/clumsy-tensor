# Dashboard, sessions and stdin control

The dashboard is embedded in the binary; it needs no frontend build, external
assets or CDN. It shows asset/download state, individual weight groups, actual
device free/total memory where supported, weight backing, KV reservation/live
blocks, queue/lane occupancy and request timings. Device memory includes other
processes and driver allocations. CPU reports device memory as unavailable.
Weights and KV counters are separate accounting views, not a breakdown that is
guaranteed to sum to the device's used-memory value.

## Manage models in the browser

Start with `clumsy-inference serve`, then open the announced dashboard address.
The dashboard opens on **Models** and uses a dark theme by default. The sidebar
keeps **Chat**, **Images**, **Speech**, **Models**, **Downloads** and **Runtime**
available throughout the workspace. **Models** opens the shared **Library**, with
**Text models**, **Image models**, **Speech models** and **Supported families** tabs.
The header shows server connection
separately from the current chat model, its state and device. Switching pages
preserves drafts, conversations, running requests and the generated image. A page
reload starts in Models; unsaved browser drafts and the image preview are not persisted.

In **Models → Library**, choose **Add model**, give the source an alias and choose
**Hugging Face** or **Server path**. Repository search expands into folder and file
completion after `org/repo/`; server paths complete against the server filesystem.
Suggestions wait for a 300 ms typing pause and obsolete requests are cancelled.
**Download now** starts a tracked acquisition when adding a Hub source. Registering
a server path uses existing files. A source can then be selected as `@alias` in
text, image, speech or adapter fields. See [the model library guide](model-library.md)
for repository file selection, cache status, component aliases and supported families.

In **Models → Text models**, choose a library alias or enter a source directly.
Source selection reads saved preferences and inspects existing files. The running
model changes when you choose **Load model**. Same-basename raw local sources still
share preferences, while each picker choice retains its explicit source.

For a first conversation, select a source, review the compact **Load settings**
summary, then choose **Load model**. Progress stays beside that action. When the
model is ready, **Open chat →** takes you to the composer; sending the first
message creates a conversation automatically.

| Control | Behavior |
| --- | --- |
| Load model / Apply and reload / Reload model / Retry load | Submit the current draft through the common loader; replacement retires the previous instance |
| Open chat → | Open Chat for the selected ready model, or a suspended model that can resume on a request |
| Unload current model | Release the current model while preserving conversation history, source images and cached files |
| Download files | Prepare files independently while another model can serve |
| Check files | Recheck local/cache availability without network acquisition or profile writes |
| Check settings | Resolve the current draft without loading or saving it |
| Save defaults | Persist load, placement and complete sampling preferences without changing the running model |

The **Text models** section owns the editable draft and shows saved preferences separately
from the last resolved preview. Status polling preserves edits, and successful
loads refresh saved preferences, catalog entries and cached availability without
replacing the draft. Loading temporary settings keeps them marked unsaved; Save
defaults can then persist that active draft without another reload. The **Runtime**
page reports the admitted configuration, loading progress and metrics for the
actual selected instance. Saving or editing does not change that instance;
**Reload to apply** marks the distinction. Ordinary loads preserve existing
preferences; the first successful load initializes missing files.

**Customize** opens the schema-generated configuration form. Device, context
length and image input are available first; **Advanced settings** contains source,
sampling, placement, memory and streaming options. A checked **Use inherited
value** box omits that setting from the request and displays its inherited value.
Clear the box to enter an explicit value. Settings that support a reset offer
**Use automatic**, **Use default** or **Clear value**; **Set a value** returns to an
editable value. Sampling defaults inherit when omitted or null, so they have no
reset action. Request-only options can be left unset. An empty input is not an
automatic reset. Explicit zero, false and empty strings remain
values where the setting permits them. Saving sampling defaults requires both
temperature and top p, either explicitly entered or inherited from the resolved
profile. Byte fields preserve exact integers. Backend/KV
suggestions and submission checks use facts from the matching cached inspection
or loaded source; an uninspected source has unknown capabilities. New profiles
prefer a discovered CUDA device, then HIP, then CPU. Saved and explicit device
settings take precedence. Device suggestions show the discovered name and total
memory where available; this is not a free-memory or model-fit estimate. Loading performs the
[resource preflight](../models/resource-preflight.md).

Load failures remain visible beside recovery actions: review settings, retry the
selected model or choose another source. Status updates do not open an error
dialog or move keyboard focus. A rejected action or invalid request still opens
the action-error dialog; invalid form fields are revealed and focused.

For Qwen3.5 or causal Gemma4 E2B still-image chat, enable **Load image input** in
the configuration form before loading, using an `image-io` build. This is an explicit
per-load option and is not saved in profiles. A new conversation in **Chat** then offers
**Attach image** beside **Send**; the first turn can contain an image alone or ordered image/text
parts. Later turns are text. The committed image remains visible when reopening
the session. See [still-image chat](images.md) for the request shape and bounds.

**Downloads** shows independent attempt progress and errors. Cancel requests wait
for the job's terminal state; retry creates a fresh attempt using its original
source options. Download completion establishes file availability, not a loaded
or GPU-admitted model. The catalog does not scan the entire Hub cache. See the
[management API](serving.md#start-idle-and-manage-models) and
[profile-save contract](serving.md#save-defaults-without-reloading).

In **Chat**, open the **Advanced settings** popup beside the composer for
temperature, top p, seed, output limits and tool choices. New dashboard chats
start with a limit of 1,024 output tokens per reply. Reopening a chat uses its own
limit. While you wait for the first output, **Stop** cancels the request.
The waiting message is not saved in the conversation. **Done** checks the fields
and returns to the composer; Escape closes the popup. Invalid hidden settings are
revealed and focused before a message can be sent. Blank sampling values inherit loaded defaults; zero temperature
requests greedy decoding. These per-reply values are not saved. The browser seed control accepts
nonnegative integers through JavaScript's exact integer limit, `9007199254740991`.
**Conversation tools** contains the explicit context-compaction action.

The dashboard embeds pinned Alpine CSP 3.17.5 and uses the existing self-only
script/style policy. Components render source names, diagnostics and generated text
as text, with no external assets or runtime CDN. The licenses link serves the full
notices included in the binary. There is no frontend build step.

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
Unload/replacement rejects while this work remains. Idle or failed models reject
new turns; failed loads discard their queued turns instead of replaying them
against a retry. With HTTP enabled, the reader remains available after a load
failure, so a model loaded later through the API serves stdin turns again. Status, session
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
| `POST /api/models/resolve` | Read-only [configuration preview](serving.md#inspect-model-configuration) using the CLI's profile merge |
| `POST /api/models/load` | Load/replace/retry with the same typed request; `202` identifies the attempt |
| `POST /api/models/unload` | `{}`; `200` after retirement, or `409 model_busy` while work remains |
| `GET /api/sessions` | Session IDs, titles, revisions and busy state |
| `POST /api/sessions` | Optional `instructions`, `max_output_tokens`, `auto_compact`; returns the session |
| `GET /api/sessions/{id}` | Committed messages, settings, handover summary, tool-history flag and independently published artifact metadata |
| `POST /api/sessions/{id}/responses` | Text or ordered image/text `input`, optional `max_output_tokens`, `stream`, `reasoning`/`reasoning_effort`, `thinking_budget`, `answer_reserve_tokens`, and text-only `tools`/`max_tool_calls` |
| `POST /api/sessions/{id}/compact` | Empty body or `{}`; returns a validated handover and token/cache counts |
| `POST /api/sessions/{id}/cancel` | Cancel the active operation, if any |
| `DELETE /api/sessions/{id}` | Delete an idle session; release source media, retained image contexts and unused cached prefixes |
| `GET /api/artifacts` | Metadata for the bounded process artifact store |
| `GET /api/artifacts/{id}` | Published artifact descriptor and exact text, including after model unload |
| `DELETE /api/artifacts/{id}` | Remove that process-store entry; existing transcript copies remain |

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
