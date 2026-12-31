# Local Responses API

The recommended OpenAI SDK base URL is `http://127.0.0.1:8000/api/openai/v1`.
`http://127.0.0.1:8000/api/openai` is also a complete base URL; the original
`http://127.0.0.1:8000/v1` remains available. SDKs append resource paths to the
base URL. All three mounts serve the same handlers, without redirects:

| Method | Relative path | Result |
|---|---|---|
| `GET` | `/models` | Ready model identifier; empty `data` while no model is servable |
| `POST` | `/responses` | Text response or Responses SSE |
| `POST` | `/chat/completions` | Chat JSON or Chat SSE through the same execution path |
| `POST` | `/responses/compact` | Stateless, lossy text handover |

Start the [Qwen3.5-0.8B CPU server](serving.md#start-a-server) before these first
requests. Use the identifier returned by `/models` if you serve another model or
set `--served-model-name`.

The persistent service can also [start idle and load through HTTP](serving.md#start-idle-and-manage-models).
All three model-listing mounts reflect the same current readiness. Requests bind
to that model instance before reading their body and keep its tokenizer, sampling
and response identity through completion. Sequential keep-alive requests can use
a replacement instance after the previous operation finishes.

```sh
curl http://127.0.0.1:8000/api/openai/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3.5-0.8B",
    "input": "Explain what a KV cache does.",
    "instructions": "Answer briefly.",
    "max_output_tokens": 128,
    "temperature": 0,
    "store": false,
    "stream": false
  }'
```

Responses streaming uses Responses events without a [DONE] sentinel. The
[Chat Completions view](#chat-completions) uses ordinary Chat chunks and `[DONE]`.
The following Python example requires the openai package
in the client environment. `local` is a placeholder for the default no-auth
server; for a [protected server](serving.md#optional-http-bearer-key), supply
the configured key instead.

With the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/api/openai/v1", api_key="local")
response = client.responses.create(
    model="Qwen/Qwen3.5-0.8B",
    input="Explain what a KV cache does.",
    max_output_tokens=128,
    temperature=0,
    store=False,
)
print(response.output_text)
```

This is a supported subset of the Responses wire format, with text output and
optional [still-image input](images.md):

- `input` is a string or an array of `user`/`assistant` messages ending in a user
  message. Content is a string or ordered `input_text`/`output_text` parts. An
  image-enabled model also accepts one `input_image` part in the initial user
  message. Optional `instructions` becomes the leading system message.
- Image parts accept optional `detail: "auto"`, using the checkpoint's ordinary
  image processor. Omitted or null detail has the same behavior. Explicit
  `low`/`high` presets, other values and non-null detail on text parts are rejected.
- The server's own output messages can be passed back unchanged: message `id`,
  `type: "message"`, `status: "completed"`/`"incomplete"`, and empty text
  `annotations`/`logprobs` are accepted. Nonempty unsupported metadata is rejected.
- Thinking defaults to off. Explicit [thinking controls](#thinking-mode) use the
  checkpoint's actual chat-template switch.
- Omitted `temperature` and `top_p` use the [model profile's generation defaults](serving.md#saved-model-profiles).
  Explicit zero temperature selects greedy decoding, even on a sampling server.
  A positive, finite temperature enables sampling. `top_p` must be in `(0, 1]`:
  keep the smallest set of highest-probability tokens reaching that mass,
  then draw from it. `top_p` and `seed` do not affect greedy decoding.
- `seed` is an optional unsigned 64-bit integer. For example, add
  `"temperature": 0.8, "top_p": 0.9, "seed": 42` to a request. Each request
  has its own random stream; identical logits and settings replay with the
  same seed. Different backends or checkpoints need not produce identical logits.
  Session turns and stdin JSONL `message` accept the same per-turn options;
  internal compaction stays greedy.
- Requests are stateless. Omitted `store` means `false`; `true` is rejected.
  These local defaults differ from the hosted API's temperature/storage defaults.
  Resend the complete image-bearing history on each stateless call. Named
  [sessions](sessions.md#local-session-api) retain the image and eligible numerical
  state for later text turns.
- `max_output_tokens` defaults to `128` and must be at least `16`.
  Output is also bounded by the remaining configured context. The rendered input
  must leave at least one output position; there is no silent input truncation.
- `stream=true` emits Responses SSE events: response/item/content creation,
  incremental output-text deltas, final text/content/item and completed/incomplete
  response events. UTF-8 token boundaries use the tokenizer's incremental decoder;
  final decoding is reconciled before completion. Post-header failures emit an
  error/failed response when the connection remains writable.
- Strict function schemas, response-history references, audio/video input, unsupported reasoning controls and
  other unsupported fields return a JSON error.

Still images require an `image-io` build and a Qwen3.5 or causal Gemma4 E2B model
loaded with `--images` (or top-level `"images": true` in a management load).
Image parts use PNG/JPEG/WebP base64 data URLs; remote URLs, file references and
later image attachments are unsupported. See [still-image chat](images.md) for
the ordered request shape, dashboard workflow, capability checks and bounds.

Ordinary responses contain an assistant message with `output_text` content, stable
response/message IDs, final status and usage. Natural EOS returns `completed`.
Output/context exhaustion returns `incomplete` with reason `max_output_tokens`.
Input usage includes the complete rendered prompt. Output usage counts sampled
tokens, including a terminating EOS even when decoding removes it.
`input_tokens_details.cached_tokens` reports the prefix actually reused by the
decoder, rather than an estimate from aggregate cache state. Qwen3.5 recurrence
and Gemma4 windowed state disable global token-only prefix reuse. Repeating
text alone does not guarantee a hit. [Named text and image sessions](sessions.md#conversations-and-runtime-metrics)
can report positive reuse by retaining the complete decoder state.
Rebuilding a missing or incompatible context from saved image features reports
zero KV reuse; avoiding a second vision pass is a separate saving.
`cache_write_tokens` counts the remaining input positions evaluated into local
KV (`input_tokens - cached_tokens`). It includes input replay needed to recover
logits, excludes generated tokens, and does not promise that partial blocks will
be retained after completion. No timed cache retention or hosted cache billing
is implemented.

### Stock client controls

Stock SDKs can send native `seed`, `thinking_budget` and `answer_reserve_tokens`
in one `X-Clumsy-Options` JSON header of at most 4096 bytes. Unknown fields and
duplicate headers are rejected. A value supplied in both the body and header
must agree. The header does not change model selection or admission. For example,
Python accepts `extra_headers={"X-Clumsy-Options": '{"thinking_budget":128}'}`;
Rust's stock `async-openai` supports per-request `.header(...)`. See the
[working client examples](openai-clients.md).

### Chat Completions

`POST /chat/completions` on each OpenAI mount converts a bounded request into the
same Responses rendering, admission and generation path. It accepts leading
`system`/`developer` instructions, then `user`/`assistant` history or paired
assistant `tool_calls` and `tool` results. History ends in a user message or
completed function results. Calling assistants may use `content:null`; results
require `tool_call_id`. Content can be text or standard `text`/`image_url` parts; images
retain the same initial-user, one-image and data-URL limits described above.

Supported controls are `max_completion_tokens` (or `max_tokens`, with matching
values when both appear), `temperature`, `top_p`, `seed`, `reasoning_effort`,
`store=false`, `n=1`, `response_format: {"type":"text"}` and `stream`.
The standard nested `tools[].function` declarations, `tool_choice` and
`parallel_tool_calls` share the [client function owner](#client-function-calling).
Unknown fields, hosted tool types, stop sequences, non-text output formats and
other unsupported controls fail explicitly. Model aliases remain exact.

Buffered output is `chat.completion`. SSE emits `chat.completion.chunk` objects
with assistant role, incremental answer content, a finish reason and `[DONE]`.
`stream_options: {"include_usage":true}` adds the standard final usage-only chunk
with `choices: []`; ordinary chunks carry null usage. EOS maps to `stop`, and
output/context exhaustion maps to `length`. Returned client calls use
`finish_reason:"tool_calls"` and `message.tool_calls`; streamed calls use dense
call indices and argument deltas. Other incomplete generations return an error.
If a stream fails after the headers, the last event before `[DONE]` carries
the same `error.type` as a buffered request: `invalid_request_error` for a
client error (4xx) or `server_error` for a server failure (5xx).
Thinking text stays separate in `reasoning_content`, including during streamed
tool rounds; its token count remains in usage. Use Responses for server-owned tools.

### Thinking mode

To enable the supported Qwen-style thinking mode, send:

```json
{
  "model": "Qwen/Qwen3.5-0.8B",
  "input": "What is 17 multiplied by 23?",
  "reasoning": {"effort": "medium"},
  "temperature": 1.0,
  "max_output_tokens": 1024,
  "store": false
}
```

The flat `reasoning_effort` field is also accepted for clients such as Open
WebUI 0.13.4. `none` disables thinking; `disable`, `disabled` and `off` are aliases.
Positive levels are `minimal`, `low`, `medium`, `high` and `xhigh`; `extra` is an
alias for `xhigh`. The server passes the canonical level as `reasoning_effort`
alongside `enable_thinking: true` to the checkpoint's template. A template that
only supports Boolean thinking naturally ignores the named level. A template
with native effort levels applies its own meaning and may reject a level it does
not support. The server does not remap rejected levels or derive a token budget
from effort. Conflicting flat and nested efforts, unknown values and unsupported
nested fields are errors.

`thinking_budget` is an independent, optional positive integer token threshold,
no greater than `max_output_tokens`. The existing nested
`reasoning.budget_tokens` form accepts the same value; specifying different
values in both fields is an error. Omitted/null budgets add no explicit thinking
cap. A budget alone enables thinking while leaving native effort unspecified,
so the template can use its own default. Combining a budget with an explicitly
disabled effort is an error. Omitting both effort and budget keeps thinking off.

For example, this request enables the template's default thinking effort with
an explicit budget and answer reserve:

```json
{
  "model": "Qwen/Qwen3.5-0.8B",
  "input": "What is 17 multiplied by 23?",
  "thinking_budget": 512,
  "answer_reserve_tokens": 128,
  "max_output_tokens": 2048,
  "store": false
}
```

`answer_reserve_tokens` is a separate, nonnegative integer. Omission/null selects
`clamp(floor(max_output_tokens / 4), 32, 256)` using the requested output limit:

| Requested output limit | Automatic answer reserve |
|---|---|
| 128 (the server default) | 32 |
| 512 | 128 |
| 1,024 | 256 |
| 8,192 | 256 |

The reserve stays fixed throughout one response. Before each model segment, the
server measures the actual prompt and uses the smaller of remaining output
allowance and remaining context capacity. Sessions also retain their existing
handover reserve. Thinking must leave room for the answer reserve, the closing
sequence and bounded marker-resolution grace. Its effective threshold is the
smaller of that capacity and the remaining explicit thinking budget, if supplied.
If no thinking room remains, the server rerenders that segment with thinking off.
An 8,192-token request with only 250 context tokens left therefore starts
nonthinking, while a 128-token request normally reserves 32 for its answer.

Set `answer_reserve_tokens: 0` to disable the answer reserve. With an explicit
thinking budget, capacity planning still leaves room for its closing sequence
and marker-resolution grace. With no explicit budget and a zero reserve, the
server does not force a thinking closure; ordinary end-of-sequence, output and
context limits still apply. Reserving output space does not enable thinking by
itself.

When thinking is requested, the response's `reasoning` object contains the
canonical requested `effort`, nullable explicit `budget_tokens`, and resolved
`answer_reserve_tokens`. Its `segments` array reports `enabled`,
`effective_budget_tokens`, `available_output_tokens` and `disabled_reason` for
each model segment. An uncapped segment has `effective_budget_tokens: null`.
Disabled segments report `thinking_budget_exhausted`, `answer_reserve`, or
`output_limit` as the reason; an enabled segment has `disabled_reason: null`.
The available output allowance reflects the final prompt, including a rerender
with thinking off. If thinking was omitted or explicitly disabled, `reasoning`
is null, including when an answer reserve was supplied alone.

The actual loaded template must change when `enable_thinking` is set, prefill
`<think>`, and preserve its closing marker through tokenization. Other reasoning
formats are rejected explicitly. The same controls work on local session turns
and stdin NDJSON messages. They apply to each turn independently; internal
handover compaction remains nonthinking and summarizes the ordinary conversation.

When a segment uses thinking, output contains a `reasoning` item with an empty
`summary` and `content: [{"type": "reasoning_text", "text": "..."}]`, then an
ordinary assistant message for the final answer. The first structural thinking
boundary is removed; any later literal markers emitted by the model remain
answer text. Streaming uses `response.reasoning_text.delta`/`done` for the
reasoning body and the existing `response.output_text` events for the answer;
buffered output carries
the same items. Generated reasoning is not relabeled as a summary. Tool-enabled
responses emit a separate reasoning item for each thinking segment. A tool-call
opening marker also ends reasoning in the supported tool grammar, so budget
enforcement cannot insert a closing marker into tool arguments.

The complete output array can be replayed in `input`. Same-turn reasoning is
preserved for tool continuation and release/replay through the template's
`reasoning_content` field. Once a new user turn begins, earlier reasoning is
omitted from the rendered prompt, leaving the answers and tool history. Local
sessions retain reasoning as separate canonical items and count it toward their
text limit. Summary-only and encrypted reasoning history are unsupported.

An explicit thinking budget is cumulative across model segments of one tool
response. Its threshold triggers the closing sequence; the closure stays within
the same decoder request, preserving model state and the sampling stream. A
possible structural-marker prefix gets a bounded grace period to resolve first;
a fresh prefix cannot restart that grace. Closing tokens and this grace count
toward usage, so reported reasoning tokens can exceed the explicit threshold
slightly. Capacity planning includes space for both before the answer reserve.
Tool-call output also consumes the shared output allowance, so a per-segment
reserve cannot promise that many final visible answer tokens after arbitrary
tool continuations. The reserve protects output headroom; it does not ensure the
semantic quality or concision of the continuation. An early closure can still be
followed by analysis or repetition. The [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B#thinking-mode)
also documents that checkpoint's tendency to enter thinking loops. Keep a finite
total output limit and use cancellation when needed.

`max_output_tokens` is the strict total limit for reasoning, forced protocol
tokens, answers and generated tool calls across all model segments. It does not
guarantee enough space to finish an answer. If generation ends before a reasoning
boundary, output contains an incomplete reasoning item and no answer message.
The incomplete reason is `max_output_tokens` at the output limit, or
`reasoning_end_missing` for EOS without a boundary.
`output_tokens_details.reasoning_tokens` counts generated tokens through each
segment's first explicit or implicit boundary, including forced tokens, or all
tokens if no boundary appeared. The opening `<think>` is prompt input and is not
a generated token.

### Client function calling

Stateless Responses and Chat Completions support caller-defined functions on
loaded tokenizers/templates that pass the Qwen3 XML declaration/call/result
probe. Check `configuration.capabilities.tools.client_functions` in
`/api/status`. This capability does not require the resident component plan used
by server-owned artifact tools.

For Responses, declare functions in the standard flat form:

```json
{
  "model": "local-model",
  "input": [{"role": "user", "content": "Look up order 007."}],
  "tools": [{
    "type": "function",
    "name": "lookup_order",
    "description": "Look up an order by its exact code.",
    "parameters": {
      "type": "object",
      "properties": {"code": {"type": "string"}},
      "required": ["code"],
      "additionalProperties": false
    },
    "strict": false
  }],
  "tool_choice": "auto",
  "parallel_tool_calls": false,
  "temperature": 0,
  "max_output_tokens": 512
}
```

The response can contain an assistant message and completed `function_call`
items, each with a unique `call_id`, function `name` and JSON-string `arguments`.
Clumsy ends the request and releases its admission slot. The caller executes
its own function, appends the returned output items to the original input, and
adds a result for every call:

```json
{"type":"function_call_output","call_id":"<the returned call_id>","output":"Order 007 is ready."}
```

Send that complete history in a new request. Results may be plain strings or
arrays of `input_text` parts; multiple parts are joined with newlines. Results
are opaque text, including error messages, and need no server-specific JSON
wrapper. Calls in a parallel group precede their results; results may return in
any order, but each call needs exactly one result before another message/group.
Replaying history never executes a function. Functions may be omitted or disabled
on the continuation while their history remains usable.

Chat Completions uses nested `{"type":"function","function":{...}}` declarations,
assistant `tool_calls`, and `{"role":"tool","tool_call_id":"...","content":"..."}`
results. Both wire views share the same execution, template and validation.
Their formats follow the [OpenAI function-calling contract](https://developers.openai.com/api/docs/guides/function-calling).

Supported selection is `auto`, `none`, `required` or a named function
(Responses: `{"type":"function","name":"lookup_order"}`; Chat: the name is
inside `function`). Required/named selection adds a template instruction and
rejects a completed answer that does not satisfy it; it is not constrained
decoding. `none` supplies no new function definitions. Parallel client calls are
enabled by default and can be disabled with `parallel_tool_calls:false`.
Client-only requests default to eight calls and accept `max_tool_calls` from
1–8 on Responses. The parser publishes no calls from an incomplete or malformed
group. One model turn returns client calls or runs one server tool; it cannot
mix both in that turn. A request may offer both kinds, subject to the selected
server tool's bounds (the image tool retains its one-call limit).

At most 128 definitions are accepted. Names use 1–64 ASCII letters, digits,
underscores or hyphens; `text_artifact` and `image_generation` are reserved.
Definitions describe the expected arguments but do not enforce JSON Schema.
`strict:true` and JSON/schema output modes are rejected.
Explicit string parameters preserve literal text such as `007` and `false`.
Other parameters use JSON spellings, including objects and arrays; local
parameter references and nullable-string unions are supported. Ambiguous unions
or untyped parameters require JSON spellings, with strings quoted. This XML
decoding rule is separate from schema validation. Argument/result payloads are
bounded by the existing tool and request limits.

Tool generations are buffered to a complete model turn before publishing calls.
Responses emits item-added with empty arguments, one complete argument delta,
arguments-done and item-done. Chat projects those same events into `tool_calls`
deltas without duplicating arguments. Image-valued function results, tools in
image-bearing conversations, and caller functions in named sessions are
unsupported; named sessions have no client-result input channel.

### Text-artifact tools

The local `tools: [{"type": "text_artifact"}]` extension enables one bounded
server-owned function. It requires a fully resident component plan, and the loaded
tokenizer and actual chat template must pass the Qwen3 XML declaration/call/result
contract probe. Streamed or lazy placements reject enabled tools before generation.
Existing call/result history can still be replayed without enabling new tools when
the tokenizer supports the protocol. Inspect
`configuration.capabilities.tools` in `/api/status`; a model name alone does not
establish support. The local Qwen3.5 template uses this protocol. Other templates,
image-bearing conversations and parallel server-tool execution are unsupported
in this path. Caller functions use the separate stateless contract above.

```json
{
  "model": "local-model",
  "input": "Create a text artifact titled Packing list containing three short items, then summarize it.",
  "temperature": 0,
  "tools": [{"type": "text_artifact"}],
  "max_tool_calls": 2,
  "max_output_tokens": 512,
  "stream": true
}
```

The model receives the fixed `text_artifact(title: string, text: string)` schema.
The title must be nonempty and at most 120 UTF-8 bytes; the exact body is bounded
to 16 KiB. Content is always `text/plain;charset=utf-8`. The function has no path,
URL, shell or executable argument. Parser framing removes one leading and one
trailing newline from a parameter, preserving the remaining whitespace and
string values such as `007` and `null`. Missing delimiters, unknown functions,
duplicate/missing/extra parameters and oversized values fail before execution.
Strings containing reserved call or parameter delimiters are rejected as
ambiguous in this XML protocol.
Only one complete call at a normal assistant-turn end is accepted per model
segment. Prose JSON and a call truncated by a token/context limit never execute.

One outer response owns every model segment, tool result, admission slot and
cancellation signal. By default the loaded model remains resident. The next segment renders
the canonical call/result history and rechecks context capacity. Each accepted
call receives a stable `call_id`; replaying supplied history does not execute it.
This is not cross-request idempotency or process-restart recovery.

`max_output_tokens` covers **all** sampled model tokens, including tool syntax and
EOS. `max_tool_calls` defaults to 2 and accepts 1–8; accepted calls that return a
tool failure also count. Exhaustion returns an incomplete response with reason
`max_output_tokens` or `max_tool_calls`. Context overflow on a continuation fails
the operation. Usage sums all submitted model prompts and sampled outputs;
`input_tokens_details.replayed_tokens` counts prompts after the first segment.
`cached_tokens` sums actual reported reuse. `usage.model_segments` and
`usage.tool_calls` expose the extra work. `usage.model_reloads` counts completed
worker restorations. Failed/cancelled request metrics retain
work already observed; a queued prompt's input count is submitted input, not a
claim that prefill completed.

Output is ordered and may contain `message`, `function_call`, and
`function_call_output` items. Calls carry a JSON argument string; results carry a
JSON output string with either `{"ok":true,"artifact":{...}}` or a typed
`{"ok":false,"error":{...}}` result. The latter can be consumed by a model
continuation. The call/result items are local Responses extensions and may need
raw JSON handling in clients with a closed output-item union. Text is not
necessarily the first output item. These exact complete items can be sent back
with the next user message; calls/results must be paired and call IDs unique.
Omitting `tools` on that follow-up preserves structured rendering but grants no
new tool execution.

Each model segment uses the requested sampling settings and starts from the
request's seed. Random-generator state is not carried between segments. Greedy
sampling (`temperature: 0`) is useful when qualifying a tool's exact arguments.

Tool-enabled model segments are buffered until their normal turn boundary so
recognized partial call markup never becomes output-text deltas. SSE then emits the
ordered item events and final assistant text, with one response ID, one sequence
counter and one terminal event. Plain text requests retain incremental streaming.

Published artifacts have a separate bounded process store: at most 128 artifacts,
each within the limits above. A full store returns `artifact_capacity` as a tool
result. `GET /api/artifacts` lists metadata, `GET /api/artifacts/{id}` retrieves the
text, and `DELETE /api/artifacts/{id}` frees that store entry. These routes work
after model unload. Publication has no intervening await: cancellation or a later
continuation failure rolls back the session candidate while leaving completed
artifacts retrievable. Session deletion and model changes do not delete them.
Deleting a store entry does not rewrite copies in a previously committed tool
transcript. All of this state is lost on server restart.

In Studio, **Reply settings → Advanced tools** offers **Allow text artifact creation**
and **Maximum tool calls** for
the next reply. It displays ordered calls/results, literal text, downloads and
separately retained artifacts. Tool histories do not compact. Vision attachments
in tool conversations remain unsupported. Caller-defined functions use stateless
Responses or Chat Completions; this dashboard control enables the built-in only. The separate
image-generation tool below produces an image without a vision attachment.

### Image-generation tool

An `image-io` build also accepts `tools: [{"type": "image_generation"}]`.
First configure an image pipeline through [image management](image-generation.md).
The operator chooses its components, weights, device and memory policy; the text
model supplies only `image_generation(prompt: string)`. The prompt must be
nonempty and at most 4000 UTF-8 bytes. This first tool supports one prompt-only
512×512 PNG per response, using 40 steps and a fresh seed. The configured image
limits must allow that geometry and step count. Editing, reference inputs and
model-authored paths, URLs, sizes, steps and devices are not supported.

```json
{
  "model": "local-text-model",
  "input": "Generate an image of a red wooden toy boat on a blue table.",
  "tools": [{"type": "image_generation"}],
  "tool_residency": "release_replay",
  "max_tool_calls": 1,
  "max_output_tokens": 1024,
  "stream": true
}
```

Select one built-in tool per request. For image generation, `max_tool_calls`
defaults to 1 and other values are rejected. `release_replay` is required, with
the same single-lane resident text-model restrictions described below. Image
configuration binds before the first text segment. A complete accepted tool call
validates and captures the image source metadata, releases the text worker,
runs the existing image pipeline under the parent's FIFO admission, drains and
drops the image device, then restores the original text recipe and continues
from compact call/result history. The child never queues behind its own parent.
The total output-token budget still covers every text segment and tool call.

The response contains a compact `function_call`/`function_call_output` pair and
an `image_generation_call` item with a stable `id`,
`status`, `output_format: "png"`, `size: "512x512"`, `revised_prompt`, base64
`result`, and a `clumsy` descriptor containing `call_id` and artifact metadata.
The image tool's function result uses a single `input_text` content part holding
its JSON descriptor, for clients that retain structured tool history separately
from generated images. The descriptor records the actual seed, steps, dimensions, encoded byte count
and content URL. An image execution failure after safe cleanup produces a failed
item with `error` and no PNG, allowing the restored text model to explain it.
Cancellation stops continuation. A cleanup failure fails the parent without
attempting immediate text restoration.

Send the completed output items back unchanged with later history and the next
user message. The server bounds and validates the PNG record, then discards its
base64 from the canonical transcript. The text model receives the original
prompt and small result descriptor. When both the compact pair and its adjacent
image item are replayed, they become one canonical call/result; conflicting
copies are rejected. Adapter-normalized tool records may omit presentation IDs
and completed statuses, and results accept either their JSON string or one
`input_text` part. Call IDs and pairing remain required.
Replaying it never runs image generation and
does not make the generated pixels a vision input. `tools` may be omitted to
allow ordinary conversation without authorizing another image.

Generated-image replay uses an 8 MiB HTTP body limit, while canonical text
history retains its separate 1 MiB limit. Individual PNG backing is limited to
2 MiB. The process artifact store shares the 128-entry limit with text artifacts
and caps retained PNG backing at 32 MiB. `GET /api/artifacts/{id}` returns image
metadata; `GET /api/artifacts/{id}/content` returns `image/png`.
Deletion frees the entry immediately; outstanding download bytes retain their
memory charge until their last owner finishes. JSON/SSE image response backing
has a separate bounded reservation that likewise survives numerical cleanup and
HTTP-body completion. A committed artifact survives text restoration or
continuation failure, but process artifacts are lost on server restart.

`/api/status` reports image phases, denoising steps and cancellation while the
parent is active. Local session streams also report those phases. The image
pipeline keeps its actual component memory checks after text release; the
pre-release tool plan covers retained host output and return-to-text feasibility,
not an invented aggregate image-model memory estimate.

[OpenWebUI](openwebui.md#generate-through-the-chat-model) can display and persist the
native item in a streamed conversation. Its follow-up adapter replays the compact
function pair and retains the PNG in the saved chat for display. Its saved base64 image survives a Clumsy
restart; that does not restore the process-local artifact URL. Use streamed
Responses for that client because its non-streaming adapter does not preserve
image output items.

#### Release and replay

Set `"tool_residency":"release_replay"` alongside an enabled tool, or select
**Release model during tools** in the dashboard. The default is `"resident"`.
`configuration.capabilities.tools.residency.release_replay` advertises support:
one lane, text-only loading, and all weights resident on the same execution
owner. Split placement, streaming and a loaded visual component are unsupported.

This request takes exclusive access when its existing logical admission reaches
the [FIFO head](serving.md#fifo-model-residency). Later requests can join the
bounded queue, but cannot execute until the response and transition cleanup
finish. Management replacement remains blocked while that queue is occupied.
A reply without a validated executable call does not release the worker.

At each validated tool boundary, the lifecycle driver drops the numerical worker,
invalidates its retained cache references and waits for stream-ordered frees.
Only the release acknowledgement permits tool execution. Restoration creates a
fresh worker from retained configuration, loading options, EOS, tokenizer/template
and the same opened checkpoint files. It does not reread saved profiles or resolve
a mutable Hub branch. The source generation must stay immutable; existing file
length/mtime checks detect common in-place mutations. Path replacement cannot
select a different checkpoint through these retained handles.

The service first checks a detached component plan for both the child and the
return to text. It rechecks after completed teardown, before call acceptance and
artifact publication, then checks restoration inside the lifecycle driver before
payload loading. A changing-capacity rejection returns `memory_admission_failed`.
If the child has not published, the service attempts a freshly checked rollback
to the original model. A return denial after publication keeps the artifact and
leaves an error state for an explicit model-load retry. It never reruns an accepted
tool as recovery. Both residency policies retain the process-local tool phase
lease through cleanup; the next FIFO transaction waits for its release.

The service `instance_id` stays stable; `worker_generation` increases on successful
restoration. Continuation is **transcript replay**: canonical calls/results are
rendered again and context capacity is rechecked. Numerical decoder state and RNG
state are not restored. Old-worker KV histories cannot be republished. All segments
share the original token/call limits, sampling settings, response ID and cancellation.
Even when a completed call uses the final output token, a successful response
restores readiness before returning its incomplete result.

Local-session phase events expose `unloading_model`, `running_tool`,
`reloading_model` and `continuing`. Status metrics include bounded `releases`
observations with the resident weight/cache estimate and device/pool counters
before and after teardown. Idle native pool backing can be reusable even when
raw device free bytes are unchanged. These observations are neither a reservation
against other GPU clients nor a general execution-peak memory plan.

The latest declared-capacity report is `runtime.memory_admission`, and per-request
metrics retain `memory_admissions` for the checked phases. Initial load geometry
and its report are exposed through `load.resource_bundle` and
`load.memory_admission`. The dashboard shows the latest decision and shortfalls
under **Memory admission**. [Phase policy](serving.md#phase-memory-policy) covers
declared backing, including retained artifacts, rather than total process memory.
Checks reached during a cancelled load remain in the retained runtime metrics
after cleanup. A response already sent before cleanup cannot acquire those later
observations.

Cancellation during release completes cleanup without starting the tool. Once an
artifact is published, cancellation or restoration failure leaves it retrievable
and rolls back the session candidate. Cancellation during loading drops the
partial replacement and finishes cleanup. A released worker stays in `released`
until an explicit model load; a restoration failure reports `model_restore_failed`
and an error state. Cancellation after restoration has completed can leave the
worker ready. Logical admission remains held through cleanup in all cases.

Malformed/unsupported input returns `400`; a ready server rejects an unknown
model name with `404`. Unavailable inference returns `503`: `model_not_loaded`
while idle, `model_loading` during a load, `load_cancelled` after cancellation,
or `model_failed` after a failed attempt. Load cleanup and internal release/reload
report `model_transition`. A suspended worker can report `model_released`;
the next ordinary text request restores it on demand.
Retirement can report `model_unavailable`,
and a full admission limit returns `429`. Body limits depend on the endpoint and
loaded image capability; see [request bounds](images.md#request-bounds). This
does not implement the complete hosted API, response persistence or background
jobs. The response envelope and errors follow the
[Responses API reference](https://developers.openai.com/api/reference/resources/responses/methods/create).

### Stateless compaction through the OpenAI client

This example uses SmolLM3 with enough context for the handover allowance; see
the [native serving recipe](serving.md#gpu-builds). The Qwen CPU quickstart's
1024-token context cannot fit the default 1024-token compaction allowance plus
template overhead.

The workflow below needs real completed history long enough to shrink. Replace
the placeholder history with that conversation; a one-turn placeholder can
legitimately return `compaction_not_useful` instead of a handover.

`responses.compact` accepts `model`, `input` and optional `instructions`. It uses
the same terminal handover, compaction allowance, admission limit, cancellation
and shared-prefix cleanup as named sessions. It does not create or modify a
dashboard/stdin session. Its response has `object: "response.compaction"`,
`id`, `created_at`, `output` and actual generation `usage`.
Image-bearing histories are rejected by compaction; they remain available for
ordinary generation within the configured context.

```python
instructions = "Answer briefly and preserve exact project identifiers."
history = [{"role": "user", "content": "...a substantial existing conversation..."}]
response = client.responses.create(
    model="HuggingFaceTB/SmolLM3-3B",
    instructions=instructions,
    input=history,
    store=False,
)
history.extend(response.output)

compacted = client.responses.compact(
    model="HuggingFaceTB/SmolLM3-3B",
    instructions=instructions,
    input=history,
)
history = list(compacted.output)
history.append({"role": "user", "content": "Continue with the next step."})
response = client.responses.create(
    model="HuggingFaceTB/SmolLM3-3B",
    instructions=instructions,
    input=history,
    store=False,
)
print(response.output_text)
```

This follows the explicit compact-and-replay workflow described in the
[OpenAI compaction guide](https://developers.openai.com/api/docs/guides/compaction),
with a local text-only representation. `output` contains an ordinary assistant
message labelled as a lossy handover, not an encrypted compaction item. It is the
replacement history for the next local request; keep sending the original
`instructions` separately. A token-limited summary is marked `incomplete`.
When the supplied history ends in an unanswered user message, that final message
is preserved verbatim after the handover and can be submitted directly as the
next response input. It is not included in the summary-generation prompt.
Every returned message has its own ID and completed/incomplete status.

The Python OpenAI SDK 3.51.0 types compacted output messages more narrowly than
the published compact-response schema. Serializing a preserved `user` /
`input_text` message can therefore emit Pydantic type warnings, although its
wire representation is valid and can be replayed. Compacting after an assistant
response and then appending the next user message, as above, avoids this client
typing mismatch.

Stateless clients choose when to compact. Ordinary `/responses` calls do not
reserve the named-session automatic handover buffer or trigger compaction.
Call the compact endpoint while the existing history still leaves room for the
terminal instruction and summary; sending an already full context cannot make
that summarization pass fit.

The input must contain enough completed history to shrink. An input containing
only a new user turn returns `nothing_to_compact`; short histories can return
`compaction_not_useful`. Model/configuration limitations return
`compaction_unsupported`. The returned usage counts actual handover generation,
including the appended terminal instruction and any EOS; it does not substitute
the smaller replacement-context size for the input count.

Hosted encrypted compaction items, `context_management`, and `previous_response_id`
are not implemented. Compaction accepts ordinary text histories only; structured
tool histories are rejected. Local text
handovers are not OpenAI's private compaction format. Structural/token-budget validation cannot
establish factual fidelity: SmolLM3 can omit identifiers or give incorrect
follow-up answers even after a mechanically successful compaction. Preserve
critical facts outside a lossy summary when the application needs guarantees.

## Request body ownership

Admission is acquired before reading the body, so partial body readers and
preprocessing also count against the configured request capacity. The endpoint's
body limit and read timeout apply before parsing. Image-enabled generation has a
separate body allowance; text, instruction and management limits remain bounded
as described under [request bounds](images.md#request-bounds). Collected HTTP
frames become immutable `Bytes`; uniquely owned storage is recovered as mutable
bytes without copying, with a copying fallback when Hyper still shares it.
Fragmented frames may need a contiguous allocation.

`simd_json` parses the mutable body into borrowed `model`, `input` and
`instructions` string slices, including strings unescaped in place. A reusable
parser scratch buffer is borrowed only during synchronous parsing and released
before awaiting generation. Ordinary Responses requests render and tokenize
before a streaming body escapes the HTTP handler, passing owned token IDs and
response metadata to generation. Image content is decoded into bounded owned RGB
storage and rendered as ordered checkpoint-template markers; encoded URL bytes
are not inserted into the prompt. The model worker owns visual encoding and
prepared generation. Compaction copies its normalized history into
owned messages because planning and candidate validation retain that history
across asynchronous generation. Persistent named sessions own ordered content
and share source-media reservations across pending and committed history.

Borrowed chat messages avoid cloning request text into owned `Message` strings.
This removes allocations for those deserialized strings; it does not make the
whole request allocation-free. Body collection, parser tape, template rendering,
tokenization and response serialization still have their own storage needs.

For shared named history and automatic compaction, use the
[local session API](sessions.md#local-session-api).
See [limitations](limitations.md#http-and-local-operation) for deployment boundaries.
