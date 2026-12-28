//! Bounded server/client calls and canonical transcript replay.
use super::*;
use clumsy_transformer::chat::{
    ContentRef,
    StructuredMessageRef,
    tools::{
        FunctionRef,
        ToolCallRef,
        ToolMessageRef,
        parse_qwen3_tool_calls,
        qwen3_visible_prefix,
    },
};
use std::collections::{
    BTreeMap,
    BTreeSet,
};

pub(super) mod client;
pub(super) mod image;

pub(super) const DEFAULT_CALLS: u32 = 2;
pub(super) const MAX_CALLS: u32 = 8;
pub(super) const MAX_TITLE_BYTES: usize = 120;
pub(super) const MAX_TEXT_BYTES: usize = 16 * 1024;
const MAX_ARTIFACTS: usize = 128;
const MAX_TOOL_JSON_BYTES: usize = MAX_TEXT_BYTES * 6 + 4096;
// Two bounded JSON serializations, each allowed geometric String growth up to
// twice its final extent. Conversation/event retention is accounted separately
// by its existing bounds; this declaration covers current serialization work.
const SERIALIZATION_WORKSPACE_BYTES: u64 = (4 * MAX_TOOL_JSON_BYTES) as u64;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Selection {
    TextArtifact,
    ImageGeneration,
    Function(client::Function),
}
impl Selection {
    fn name(&self) -> &str {
        match self {
            Self::TextArtifact => "text_artifact",
            Self::ImageGeneration => "image_generation",
            Self::Function(function) => &function.name,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Policy {
    pub tools: Vec<Selection>,
    pub max_calls: u32,
    pub residency: residency::Policy,
    pub choice: client::Choice,
    pub parallel: bool,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            tools: Vec::new(),
            max_calls: DEFAULT_CALLS,
            residency: residency::Policy::Resident,
            choice: client::Choice::default(),
            parallel: true,
        }
    }
}
impl Policy {
    pub fn new(
        tools: &[Selection],
        max_calls: Option<u32>,
        residency: residency::Policy,
        choice: Option<client::Choice>,
        parallel: Option<bool>,
    ) -> Result<Self, ApiError> {
        let choice = choice.unwrap_or_default();
        client::validate(tools, &choice)?;
        if tools.is_empty() && residency != residency::Policy::Resident {
            return Err(ApiError::invalid(
                "tool_residency",
                "release_replay requires an enabled tool",
            ));
        }
        if tools
            .iter()
            .filter(|tool| !matches!(tool, Selection::Function(_)))
            .count()
            > 1
        {
            return Err(ApiError::invalid(
                "tools",
                "select at most one server built-in per request",
            ));
        }
        if residency != residency::Policy::Resident && tools.iter().all(|tool| matches!(tool, Selection::Function(_))) {
            return Err(ApiError::invalid(
                "tool_residency",
                "client functions execute outside the server and require resident policy",
            ));
        }
        let image = tools.iter().any(|tool| matches!(tool, Selection::ImageGeneration));
        if image && !cfg!(feature = "image-io") {
            return Err(ApiError::invalid(
                "tools",
                "image_generation requires an image-io build",
            ));
        }
        if image && residency != residency::Policy::ReleaseReplay {
            return Err(ApiError::invalid(
                "tool_residency",
                "image_generation requires release_replay",
            ));
        }
        let max_calls = max_calls.unwrap_or(if image {
            image::MAX_CALLS
        } else if tools.iter().any(|tool| matches!(tool, Selection::Function(_))) {
            MAX_CALLS
        } else {
            DEFAULT_CALLS
        });
        if !(1..=MAX_CALLS).contains(&max_calls) {
            return Err(ApiError::invalid(
                "max_tool_calls",
                "max_tool_calls must be between 1 and 8",
            ));
        }
        if image && max_calls != image::MAX_CALLS {
            return Err(ApiError::invalid(
                "max_tool_calls",
                "image_generation supports one image per response",
            ));
        }
        Ok(Self {
            tools: tools.to_vec(),
            max_calls,
            residency,
            choice,
            parallel: parallel.unwrap_or(true),
        })
    }
    pub fn enabled(&self) -> bool {
        !self.tools.is_empty() && !self.choice.disabled()
    }
    pub fn image_enabled(&self) -> bool {
        self.permits("image_generation")
    }
    fn permits(&self, name: &str) -> bool {
        self.choice.permits(name) && self.tools.iter().any(|tool| tool.name() == name)
    }
    fn function(&self, name: &str) -> Option<&client::Function> {
        self.tools.iter().find_map(|tool| match tool {
            Selection::Function(function) if function.name == name => Some(function),
            _ => None,
        })
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Arguments {
    pub title: String,
    pub text: String,
}
impl Arguments {
    fn validate(&self) -> Result<(), ApiError> {
        if self.title.trim().is_empty() || self.title.len() > MAX_TITLE_BYTES || self.text.len() > MAX_TEXT_BYTES {
            return Err(ApiError::invalid(
                "arguments",
                "text_artifact needs a nonempty title of at most 120 UTF-8 bytes and text of at most 16 KiB",
            ));
        }
        Ok(())
    }
}
fn definition() -> Value {
    json!({"type":"function","function":{
        "name":"text_artifact","description":"Create a plain-text artifact for the user. Supply its title and exact text. This tool does not write a filesystem path.",
        "parameters":{"type":"object","properties":{
            "title":{"type":"string","description":"Nonempty title, at most 120 UTF-8 bytes"},
            "text":{"type":"string","description":"Exact artifact body, at most 16384 UTF-8 bytes"}},
            "required":["title","text"],"additionalProperties":false}
    }})
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum ToolItem {
    FunctionCall {
        #[serde(default)]
        id: String,
        call_id: String,
        name: String,
        arguments: String,
        #[serde(default = "completed_status")]
        status: String,
    },
    FunctionCallOutput {
        #[serde(default)]
        id: String,
        call_id: String,
        #[serde(deserialize_with = "deserialize_output")]
        output: String,
        #[serde(default = "completed_status")]
        status: String,
    },
}
fn completed_status() -> String {
    "completed".into()
}
fn deserialize_output<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    #[derive(Deserialize)]
    #[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
    enum Part {
        InputText { text: String },
    }
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Input {
        Text(String),
        Parts(Vec<Part>),
    }
    match Input::deserialize(deserializer)? {
        Input::Text(text) => Ok(text),
        Input::Parts(parts) => Ok(parts
            .into_iter()
            .map(|Part::InputText { text }| text)
            .collect::<Vec<_>>()
            .join("\n")),
    }
}
impl ToolItem {
    pub fn same_payload(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::FunctionCall {
                    call_id: a,
                    name: an,
                    arguments: aa,
                    status: ast,
                    ..
                },
                Self::FunctionCall {
                    call_id: b,
                    name: bn,
                    arguments: ba,
                    status: bst,
                    ..
                },
            ) => {
                a == b
                    && an == bn
                    && ast == bst
                    && serde_json::from_str::<Value>(aa).ok() == serde_json::from_str::<Value>(ba).ok()
            }
            (
                Self::FunctionCallOutput {
                    call_id: a,
                    output: ao,
                    status: ast,
                    ..
                },
                Self::FunctionCallOutput {
                    call_id: b,
                    output: bo,
                    status: bst,
                    ..
                },
            ) => {
                a == b
                    && ast == bst
                    && (ao == bo
                        || matches!(
                            (serde_json::from_str::<Value>(ao), serde_json::from_str::<Value>(bo)),
                            (Ok(a), Ok(b)) if a == b
                        ))
            }
            _ => false,
        }
    }
    /// Responses adapters may omit presentation IDs and completed statuses.
    /// Call identity and pairing remain mandatory and validated separately.
    pub fn normalized(&self) -> Self {
        let mut item = self.clone();
        match &mut item {
            Self::FunctionCall { id, call_id, .. } if id.is_empty() => *id = format!("fc_{call_id}"),
            Self::FunctionCallOutput { id, call_id, .. } if id.is_empty() => *id = format!("fco_{call_id}"),
            _ => {}
        }
        item
    }
}
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(super) enum HistoryItem {
    Message(media::Message),
    Reasoning(reasoning::History),
    Tool(ToolItem),
}
impl From<media::Message> for HistoryItem {
    fn from(value: media::Message) -> Self {
        Self::Message(value)
    }
}
impl HistoryItem {
    pub fn message(&self) -> Option<&media::Message> {
        if let Self::Message(message) = self {
            Some(message)
        } else {
            None
        }
    }
    pub fn is_user(&self) -> bool {
        self.message().is_some_and(|message| message.role == Role::User)
    }
    pub fn bytes(&self) -> usize {
        match self {
            Self::Reasoning(reasoning) => reasoning.bytes(),
            Self::Message(message) => message.content.text_bytes(),
            Self::Tool(ToolItem::FunctionCall {
                id,
                call_id,
                name,
                arguments,
                status,
            }) => id.len() + call_id.len() + name.len() + arguments.len() + status.len(),
            Self::Tool(ToolItem::FunctionCallOutput {
                id,
                call_id,
                output,
                status,
            }) => id.len() + call_id.len() + output.len() + status.len(),
        }
    }
}
pub(super) fn plain_messages(history: &[HistoryItem]) -> Result<Vec<StructuredMessageRef<'_>>, ApiError> {
    history
        .iter()
        .filter(|item| !matches!(item, HistoryItem::Reasoning(_)))
        .map(|item| {
            item.message()
                .map(media::Message::as_ref)
                .ok_or_else(|| ApiError::invalid("input", "structured tool history requires tool-aware rendering"))
        })
        .collect()
}

/// Replay validates complete call/result groups and built-in payloads, but never
/// executes historical calls. Caller results are opaque text.
pub(super) fn validate_history(history: &[HistoryItem]) -> Result<(), ApiError> {
    let mut pending = BTreeMap::new();
    let mut returning_results = false;
    let mut ids = BTreeSet::new();
    if history.iter().map(HistoryItem::bytes).sum::<usize>() > BODY_LIMIT {
        return Err(ApiError::invalid(
            "input",
            "tool conversation exceeds the text history limit",
        ));
    }
    for item in history {
        match item {
            HistoryItem::Reasoning(_) => {
                if !pending.is_empty() {
                    return Err(ApiError::invalid("input", "a tool call must be followed by its result"));
                }
            }
            HistoryItem::Message(message) => {
                if !pending.is_empty() {
                    return Err(ApiError::invalid("input", "a tool call must be followed by its result"));
                }
                if !message.content.images().is_empty() {
                    return Err(ApiError::invalid(
                        "input",
                        "tools with image conversations are not supported",
                    ));
                }
            }
            HistoryItem::Tool(ToolItem::FunctionCall {
                id,
                call_id,
                name,
                arguments,
                status,
            }) => {
                if (!pending.is_empty() && returning_results)
                    || pending.len() >= MAX_CALLS as usize
                    || !valid_id(id)
                    || !valid_id(call_id)
                    || !ids.insert(call_id.as_str())
                    || status != "completed"
                    || !client::valid_name(name)
                    || arguments.len() > MAX_TOOL_JSON_BYTES
                {
                    return Err(ApiError::invalid(
                        "input",
                        "invalid, duplicate or unpaired function call",
                    ));
                }
                if name == "image_generation" {
                    image::Arguments::parse(arguments)?;
                } else if name == "text_artifact" {
                    parse_arguments(arguments)?;
                } else if !serde_json::from_str::<Value>(arguments).is_ok_and(|value| value.is_object()) {
                    return Err(ApiError::invalid("input", "function arguments must be a JSON object"));
                }
                pending.insert(call_id.as_str(), name.as_str());
                returning_results = false;
            }
            HistoryItem::Tool(ToolItem::FunctionCallOutput {
                id,
                call_id,
                output,
                status,
            }) => {
                if !valid_id(id)
                    || status != "completed"
                    || !pending.contains_key(call_id.as_str())
                    || output.len() > MAX_TOOL_JSON_BYTES
                {
                    return Err(ApiError::invalid("input", "invalid or unpaired function result"));
                }
                let name = pending.remove(call_id.as_str()).unwrap();
                if matches!(name, "text_artifact" | "image_generation") {
                    let value: Value = serde_json::from_str(output)
                        .map_err(|_| ApiError::invalid("input", "built-in output must be a JSON tool result"))?;
                    if !value["ok"].is_boolean() {
                        return Err(ApiError::invalid("input", "built-in output needs an ok boolean"));
                    }
                    if name == "image_generation" {
                        image::validate_result(call_id, &value)?;
                    }
                }
                returning_results = true;
            }
        }
    }
    if !pending.is_empty() {
        return Err(ApiError::invalid("input", "missing tool result"));
    }
    Ok(())
}

// Call only after validate_history has established complete call/result groups.
// Qwen templates can omit result IDs, so present results in the original call
// order even when the caller returned parallel results in a different order.
fn history_in_call_order(mut history: &[HistoryItem]) -> Vec<&HistoryItem> {
    let mut ordered = Vec::with_capacity(history.len());
    while !history.is_empty() {
        let call_count = history
            .iter()
            .take_while(|item| matches!(item, HistoryItem::Tool(ToolItem::FunctionCall { .. })))
            .count();
        if call_count == 0 {
            ordered.push(&history[0]);
            history = &history[1..];
            continue;
        }
        let (calls, rest) = history.split_at(call_count);
        let (results, rest) = rest.split_at(call_count);
        ordered.extend(calls);
        for call in calls {
            if let HistoryItem::Tool(ToolItem::FunctionCall { call_id, .. }) = call {
                ordered.push(
                    results
                        .iter()
                        .find(|item| {
                            matches!(item, HistoryItem::Tool(ToolItem::FunctionCallOutput { call_id: result_id, .. })
                                if result_id == call_id)
                        })
                        .expect("validated call has a result"),
                );
            }
        }
        history = rest;
    }
    ordered
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 128 && id.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-.".contains(&c))
}
fn parse_arguments(arguments: &str) -> Result<Arguments, ApiError> {
    if arguments.len() > MAX_TOOL_JSON_BYTES {
        return Err(ApiError::invalid("arguments", "tool arguments are too large"));
    }
    let value: Arguments = serde_json::from_str(arguments).map_err(|_| {
        ApiError::invalid(
            "arguments",
            "text_artifact requires exactly the string fields title and text",
        )
    })?;
    value.validate()?;
    Ok(value)
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct Artifact {
    pub id: String,
    pub response_id: String,
    pub session_id: Option<String>,
    pub call_id: String,
    pub title: String,
    pub media_type: &'static str,
    pub text: String,
}
#[derive(Default)]
pub(super) struct ArtifactStore {
    entries: BTreeMap<String, Artifact>,
    images: BTreeMap<String, image::Artifact>,
    image_budget: std::sync::Arc<image::Budget>,
    pub revision: u64,
}
impl ArtifactStore {
    /// Owned string backing; tree nodes and serializer/transcript overhead are
    /// outside this managed payload counter. Publication transfers ownership to
    /// the store, so its charge survives a request lease and model unload.
    pub fn managed_bytes(&self) -> u64 {
        self.entries
            .iter()
            .map(|(key, a)| {
                (key.capacity()
                    + a.id.capacity()
                    + a.response_id.capacity()
                    + a.session_id.as_ref().map_or(0, String::capacity)
                    + a.call_id.capacity()
                    + a.title.capacity()
                    + a.text.capacity()) as u64
            })
            .sum::<u64>()
            + self
                .images
                .iter()
                .map(|(key, artifact)| key.capacity() as u64 + artifact.managed_bytes())
                .sum::<u64>()
            + self.image_budget.managed_bytes()
    }
    pub fn publication_bytes(&self, meta: &engine::ResponseMeta, call_id: &str, arguments: &Arguments) -> u64 {
        let id = format!("artifact_{call_id}");
        if self.entries.contains_key(&id) || self.entries.len() + self.images.len() >= MAX_ARTIFACTS {
            return 0;
        }
        (id.capacity()
            + id.len()
            + meta.id.len()
            + meta.session_id.as_ref().map_or(0, String::len)
            + call_id.len()
            + arguments.title.capacity()
            + arguments.text.capacity()) as u64
    }
    pub fn list(&self, session_id: Option<&str>) -> Vec<Value> {
        let mut values = self.entries.values().filter(|artifact| session_id.is_none() || artifact.session_id.as_deref() == session_id)
            .map(|artifact| json!({"id":artifact.id,"response_id":artifact.response_id,"session_id":artifact.session_id,"call_id":artifact.call_id,
                "title":artifact.title,"media_type":artifact.media_type,"bytes":artifact.text.len()})).collect::<Vec<_>>();
        values.extend(
            self.images
                .values()
                .filter(|artifact| session_id.is_none() || artifact.session_id.as_deref() == session_id)
                .map(image::Artifact::value),
        );
        values
    }
    pub fn get(&self, id: &str) -> Result<Value, ApiError> {
        if let Some(artifact) = self.images.get(id) {
            return Ok(artifact.value());
        }
        self.entries
            .get(id)
            .map(|artifact| json!(artifact))
            .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "artifact_not_found", "artifact not found"))
    }
    pub fn remove(&mut self, id: &str) -> Result<(), ApiError> {
        if self.entries.remove(id).is_none() && self.images.remove(id).is_none() {
            return Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "artifact_not_found",
                "artifact not found",
            ));
        }
        self.revision += 1;
        Ok(())
    }
    pub(super) fn publish(&mut self, meta: &engine::ResponseMeta, call_id: &str, arguments: Arguments) -> Value {
        let id = format!("artifact_{call_id}");
        if let Some(artifact) = self.entries.get(&id) {
            return json!({"ok":true,"artifact":artifact});
        }
        if self.entries.len() + self.images.len() >= MAX_ARTIFACTS {
            return json!({"ok":false,"error":{"code":"artifact_capacity","message":"The 128-artifact process store is full. Delete an artifact before creating another."}});
        }
        let artifact = Artifact {
            id: id.clone(),
            response_id: meta.id.clone(),
            session_id: meta.session_id.clone(),
            call_id: call_id.into(),
            title: arguments.title,
            media_type: "text/plain;charset=utf-8",
            text: arguments.text,
        };
        let result = json!({"ok":true,"artifact":artifact});
        // Publication and accepted-call completion have no intervening await.
        // Session rollback never removes an already published artifact.
        self.entries.insert(id, artifact);
        self.revision += 1;
        result
    }
}

#[derive(Default)]
pub(super) struct Accounting {
    pub reasoning_plans: Vec<reasoning::Plan>,
    pub reasoning_tokens: usize,
    pub input_tokens: usize,
    pub replayed_input_tokens: usize,
    pub cached_tokens: u32,
    pub output_tokens: usize,
    pub model_segments: usize,
    pub tool_calls: u32,
    pub model_reloads: usize,
    pub releases: Vec<residency::Release>,
    pub memory_admissions: Vec<clumsy_nn::resource::Report>,
    pub fifo_wait_ms: f64,
    segment: SegmentAccounting,
    queue_ms: f64,
    first: Option<Instant>,
    decode_tokens: usize,
    decode_seconds: f64,
}
#[derive(Default)]
struct SegmentAccounting {
    reasoning_tokens: usize,
    cached_tokens: u32,
    output_tokens: usize,
    queue_ms: f64,
    decode_tokens: usize,
    decode_seconds: f64,
}
impl Accounting {
    pub fn observe_reasoning(&mut self, tokens: usize) {
        let tokens = tokens.max(self.segment.reasoning_tokens);
        self.reasoning_tokens += tokens - self.segment.reasoning_tokens;
        self.segment.reasoning_tokens = tokens;
    }
    pub fn begin(&mut self, input_tokens: usize) {
        self.segment = SegmentAccounting::default();
        if self.model_segments > 0 {
            self.replayed_input_tokens += input_tokens;
        }
        self.input_tokens += input_tokens;
        self.model_segments += 1;
    }
    pub fn finish(&mut self, generated: &engine::Generated) {
        self.observe(
            generated.queued,
            generated.admitted,
            generated.first,
            generated.last,
            generated.cached_tokens,
            generated.tokens.len(),
        );
    }
    pub fn observe(
        &mut self,
        queued: Instant,
        admitted: Option<Instant>,
        first: Option<Instant>,
        last: Option<Instant>,
        cached_tokens: u32,
        output_tokens: usize,
    ) {
        let mut segment = SegmentAccounting {
            reasoning_tokens: self.segment.reasoning_tokens,
            cached_tokens,
            output_tokens,
            queue_ms: admitted.map_or(0.0, |time| time.duration_since(queued).as_secs_f64() * 1000.0),
            ..Default::default()
        };
        if self.first.is_none() {
            self.first = first;
        }
        if let Some((first, last)) = first.zip(last) {
            segment.decode_tokens = output_tokens.saturating_sub(1);
            segment.decode_seconds = last.duration_since(first).as_secs_f64();
        }
        // Replace the current segment snapshot. Interrupted work is already
        // counted, and a terminal report reconciles without adding it twice.
        self.output_tokens = self.output_tokens - self.segment.output_tokens + segment.output_tokens;
        self.cached_tokens = self.cached_tokens - self.segment.cached_tokens + segment.cached_tokens;
        self.queue_ms += segment.queue_ms - self.segment.queue_ms;
        self.decode_tokens = self.decode_tokens - self.segment.decode_tokens + segment.decode_tokens;
        self.decode_seconds += segment.decode_seconds - self.segment.decode_seconds;
        self.segment = segment;
    }
    pub fn metrics(&self, operation: &engine::Operation) -> engine::Metrics {
        self.status(&operation.meta, operation.started, operation.vision_passes.get())
    }
    pub fn usage(&self) -> Value {
        let mut value = openai::usage(self.input_tokens, self.output_tokens, self.cached_tokens);
        value["output_tokens_details"]["reasoning_tokens"] = self.reasoning_tokens.into();
        value["input_tokens_details"]["replayed_tokens"] = self.replayed_input_tokens.into();
        value["tool_calls"] = self.tool_calls.into();
        value["model_segments"] = self.model_segments.into();
        value["model_reloads"] = self.model_reloads.into();
        value
    }
    pub fn status(&self, meta: &engine::ResponseMeta, started: Instant, vision_passes: u32) -> engine::Metrics {
        engine::Metrics {
            request_id: meta.id.clone(),
            session_id: meta.session_id.clone(),
            phase: "completed".into(),
            input_tokens: self.input_tokens,
            cached_tokens: self.cached_tokens,
            output_tokens: self.output_tokens,
            replayed_input_tokens: self.replayed_input_tokens,
            model_segments: self.model_segments,
            tool_calls: self.tool_calls,
            model_reloads: self.model_reloads,
            releases: self.releases.clone(),
            memory_admissions: self.memory_admissions.clone(),
            queue_ms: Some(self.fifo_wait_ms + self.queue_ms),
            ttft_ms: self
                .first
                .map(|time| time.duration_since(started).as_secs_f64() * 1000.0),
            decode_tokens_per_second: (self.decode_seconds > 0.0)
                .then_some(self.decode_tokens as f64 / self.decode_seconds),
            vision_passes,
            total_ms: started.elapsed().as_secs_f64() * 1000.0,
            ..Default::default()
        }
    }
}

pub(super) struct Run {
    pub completed: engine::Completed,
    pub appended: Vec<HistoryItem>,
    pub histories: Vec<Vec<U24>>,
}
impl Service {
    fn require_tool_protocol(&self) -> Result<(), ApiError> {
        if !self.ready()?.tools {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "tools_unsupported",
                "the loaded chat template does not support the Qwen3 XML function-call contract",
            ));
        }
        Ok(())
    }
    pub fn require_tools(&self) -> Result<(), ApiError> {
        self.require_tool_protocol()?;
        if self.resources.bundle.borrow().is_none() {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "tools_unsupported",
                "artifact tools require fully resident weights and a captured component plan",
            ));
        }
        Ok(())
    }
    pub fn tool_prompt(
        &self,
        history: &[HistoryItem],
        policy: &Policy,
        date: ChatDate,
        reasoning: Option<&reasoning::State>,
    ) -> Result<Vec<U24>, ApiError> {
        if policy
            .tools
            .iter()
            .any(|tool| !matches!(tool, Selection::Function(_)) && policy.permits(tool.name()))
        {
            self.require_tools()?;
        } else {
            self.require_tool_protocol()?;
        }
        validate_history(history)?;
        let history = history_in_call_order(history);
        let arguments = history
            .iter()
            .map(|item| match item {
                HistoryItem::Tool(ToolItem::FunctionCall { arguments, .. }) => {
                    serde_json::from_str(arguments).unwrap_or(Value::Null)
                }
                _ => Value::Null,
            })
            .collect::<Vec<_>>();
        let call_ref = |index: usize| match &history[index] {
            HistoryItem::Tool(ToolItem::FunctionCall { call_id, name, .. }) => Some(ToolCallRef {
                id: call_id,
                kind: "function",
                function: FunctionRef {
                    name,
                    arguments: &arguments[index],
                },
            }),
            _ => None,
        };
        let mut messages = Vec::new();
        let mut index = 0;
        let last_user = history.iter().rposition(|item| item.is_user()).unwrap_or(0);
        let mut thought = None;
        while index < history.len() {
            if let HistoryItem::Reasoning(item) = &history[index] {
                if index > last_user {
                    thought = Some(item.text.as_str());
                }
                index += 1;
                continue;
            }
            let mut message = match &history[index] {
                HistoryItem::Message(message) => ToolMessageRef {
                    reasoning_content: if message.role == Role::Assistant {
                        thought.take()
                    } else {
                        None
                    },
                    message: message.as_ref(),
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                HistoryItem::Tool(ToolItem::FunctionCall { .. }) => ToolMessageRef {
                    reasoning_content: thought.take(),
                    message: StructuredMessageRef {
                        role: Role::Assistant,
                        content: ContentRef::Text(""),
                    },
                    tool_calls: vec![call_ref(index).unwrap()],
                    tool_call_id: None,
                },
                HistoryItem::Tool(ToolItem::FunctionCallOutput { call_id, output, .. }) => ToolMessageRef {
                    reasoning_content: None,
                    message: StructuredMessageRef {
                        role: Role::Tool,
                        content: ContentRef::Text(output),
                    },
                    tool_calls: vec![],
                    tool_call_id: Some(call_id),
                },
                HistoryItem::Reasoning(_) => unreachable!("handled before message folding"),
            };
            while message.message.role == Role::Assistant
                && index + 1 < history.len()
                && let Some(call) = call_ref(index + 1)
            {
                message.tool_calls.push(call);
                index += 1;
            }
            messages.push(message);
            index += 1;
        }
        let definitions = policy
            .tools
            .iter()
            .filter(|tool| policy.permits(tool.name()))
            .map(|tool| match tool {
                Selection::TextArtifact => definition(),
                Selection::ImageGeneration => image::definition(),
                Selection::Function(function) => function.definition(),
            })
            .collect::<Vec<_>>();
        let instruction = policy.choice.instruction().map(|instruction| {
            if let Some(HistoryItem::Message(message)) = history.first()
                && message.role == Role::System
            {
                format!("{}\n\n{instruction}", message.content.text())
            } else {
                instruction
            }
        });
        if let Some(instruction) = &instruction {
            // The template contract permits one leading system message.
            // Extend its content rather than introducing a second system role.
            if let Some(message) = messages
                .first_mut()
                .filter(|message| message.message.role == Role::System)
            {
                message.message.content = ContentRef::Text(instruction);
            } else {
                messages.insert(
                    0,
                    ToolMessageRef {
                        message: StructuredMessageRef {
                            role: Role::System,
                            content: ContentRef::Text(instruction),
                        },
                        reasoning_content: None,
                        tool_calls: vec![],
                        tool_call_id: None,
                    },
                );
            }
        }
        let tokenizer = self.ready()?.tokenizer;
        let options = reasoning::options(reasoning);
        let rendered = tokenizer
            .render_with_tools(&messages, &definitions, options, date)
            .map_err(|error| reasoning::render_error(error, reasoning))?;
        if reasoning.is_some() {
            let mut disabled_options = options;
            disabled_options.enable_thinking = false;
            let disabled = tokenizer
                .render_with_tools(&messages, &definitions, disabled_options, date)
                .map_err(|error| reasoning::render_error(error, reasoning))?;
            reasoning::validate_render(&tokenizer, &rendered, &disabled)?;
            const PROBE: &str = "clumsy_same_turn_reasoning_probe";
            let mut probe = [
                ToolMessageRef {
                    message: StructuredMessageRef {
                        role: Role::User,
                        content: ContentRef::Text("clumsy_user_probe"),
                    },
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                ToolMessageRef {
                    message: StructuredMessageRef {
                        role: Role::Assistant,
                        content: ContentRef::Text("clumsy_answer_probe"),
                    },
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
            ];
            let without = tokenizer
                .render_with_tools(&probe, &definitions, options, date)
                .map_err(|error| reasoning::render_error(error, reasoning))?;
            probe[1].reasoning_content = Some(PROBE);
            let with = tokenizer
                .render_with_tools(&probe, &definitions, options, date)
                .map_err(|error| reasoning::render_error(error, reasoning))?;
            if with.matches(PROBE).count() <= without.matches(PROBE).count() {
                return Err(ApiError::invalid(
                    "reasoning",
                    "the loaded template does not retain same-turn reasoning_content",
                ));
            }
        }
        self.tokenize(&rendered)
    }
    pub fn start_tool_response(
        self: &Rc<Self>,
        history: Vec<HistoryItem>,
        policy: Policy,
        instructions: Option<String>,
        requested: u32,
        sampling: Sampling,
        permit: Rc<Admission>,
        reasoning: Option<reasoning::State>,
    ) -> Result<Output, ApiError> {
        let date = self.today();
        reasoning::prepare(self, reasoning.as_ref(), requested, 0, |state| {
            Ok(reasoning::Prompt::text(
                self.tool_prompt(&history, &policy, date, state)?,
            ))
        })?;
        self.claim_residency(policy.residency, &permit)?;
        let (operation, output, done) = self.operation_with_options(
            instructions,
            requested,
            sampling,
            None,
            permit,
            engine::ResponseOptions {
                tools: policy,
                reasoning,
            },
        );
        let service = self.clone();
        clumsy_runtime::spawn(observability::trace("inference.tool_operation", async move {
            let result = futures_util::select_biased! {
                error=operation.cancel.wait().fuse()=>Err(error),
                result=service.tool_loop(&operation, history, date).fuse()=>result.map(|run|run.completed),
            };
            service.finish_operation(&operation, &result);
            let _ = done.send(result);
        }))
        .detach();
        Ok(output)
    }
    pub async fn tool_loop(
        &self,
        operation: &engine::Operation,
        mut history: Vec<HistoryItem>,
        date: ChatDate,
    ) -> Result<Run, ApiError> {
        // Configuration cannot change while this parent owns the FIFO. Bind it
        // once before the first text segment, never from a model-generated call.
        let image_tool = operation
            .meta
            .tools
            .image_enabled()
            .then(|| self.images.bind_tool())
            .transpose()?;
        let mut appended = Vec::new();
        let mut histories = Vec::new();
        let mut items = Vec::new();
        let mut results = BTreeMap::<String, String>::new();
        let incomplete = loop {
            let remaining = operation
                .meta
                .max_output_tokens
                .saturating_sub(operation.accounting.borrow().output_tokens as u32);
            if remaining == 0 {
                break Some("max_output_tokens");
            }
            let spent = operation.accounting.borrow().reasoning_tokens;
            let input = reasoning::prepare(self, operation.meta.reasoning.as_ref(), remaining, spent, |state| {
                Ok(reasoning::Prompt::text(self.tool_prompt(
                    &history,
                    &operation.meta.tools,
                    date,
                    state,
                )?))
            })?;
            self.tool_phase(
                operation,
                if operation.accounting.borrow().model_segments == 0 {
                    "generating"
                } else {
                    "continuing"
                },
            )?;
            // Tool segments are buffered to their normal EOS. A partial call is
            // never executed or streamed as ordinary assistant text.
            let result = self.generate_input_mode(operation, input, false, false).await?;
            histories.push(result.history);
            let answer = if let Some(state) = operation
                .meta
                .reasoning
                .as_ref()
                .filter(|_| result.reasoning.as_ref().is_some_and(|plan| plan.enabled))
            {
                let (thought, answer) = reasoning::split_mode(&result.text, state.tool_boundary);
                let thought = reasoning::History {
                    id: Some(format!("rs_{}_{}", operation.meta.id, items.len())),
                    text: thought.into(),
                    status: if answer.is_some() { "completed" } else { "incomplete" },
                };
                let value = thought.value();
                operation.emit(Event::Item(value.clone()))?;
                items.push(value);
                let thought = HistoryItem::Reasoning(thought);
                history.push(thought.clone());
                appended.push(thought);
                if answer.is_none() {
                    break Some(if result.generated.finish == FinishReason::Eos {
                        "reasoning_end_missing"
                    } else {
                        "max_output_tokens"
                    });
                }
                reasoning::tool_answer(&result.text)
            } else {
                &result.text
            };
            if result.generated.finish != FinishReason::Eos {
                append_text(
                    operation,
                    qwen3_visible_prefix(answer),
                    &mut history,
                    &mut appended,
                    &mut items,
                    "incomplete",
                )?;
                break Some("max_output_tokens");
            }
            let parsed = parse_qwen3_tool_calls(answer, MAX_CALLS as usize)
                .map_err(|error| ApiError::new(StatusCode::BAD_REQUEST, "invalid_tool_call", error.to_string()))?;
            let Some(calls) = parsed else {
                if operation.meta.tools.choice.required() && operation.accounting.borrow().tool_calls == 0 {
                    return Err(ApiError::new(
                        StatusCode::BAD_REQUEST,
                        "tool_choice_not_satisfied",
                        "the model did not produce the required function call",
                    ));
                }
                append_text(operation, answer, &mut history, &mut appended, &mut items, "completed")?;
                break None;
            };
            append_text(
                operation,
                &calls.content,
                &mut history,
                &mut appended,
                &mut items,
                "completed",
            )?;
            if !operation.meta.tools.enabled() {
                return Err(ApiError::new(
                    StatusCode::BAD_REQUEST,
                    "tool_not_allowed",
                    "this request did not enable tools",
                ));
            }
            if operation.accounting.borrow().tool_calls + calls.calls.len() as u32 > operation.meta.tools.max_calls {
                break Some("max_tool_calls");
            }
            if calls.calls.iter().any(|call| !operation.meta.tools.permits(&call.name)) {
                return Err(ApiError::new(
                    StatusCode::BAD_REQUEST,
                    "unknown_tool",
                    "the model called a tool that this request did not select",
                ));
            }
            let client_calls = calls
                .calls
                .iter()
                .filter(|call| operation.meta.tools.function(&call.name).is_some())
                .count();
            if client_calls > 0 {
                if client_calls != calls.calls.len() || (!operation.meta.tools.parallel && client_calls > 1) {
                    return Err(ApiError::new(
                        StatusCode::BAD_REQUEST,
                        "invalid_tool_call",
                        "return client functions together only when parallel_tool_calls is enabled; do not mix them with a server tool in one model turn",
                    ));
                }
                let prepared = calls
                    .calls
                    .iter()
                    .map(|call| {
                        let function = operation.meta.tools.function(&call.name).unwrap();
                        function
                            .arguments(&call.arguments)
                            .map(|arguments| (&call.name, arguments))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                for (name, arguments) in prepared {
                    let ordinal = operation.accounting.borrow().tool_calls;
                    let call_id = format!("call_{}_{}", operation.meta.id, ordinal);
                    let call = ToolItem::FunctionCall {
                        id: format!("fc_{call_id}"),
                        call_id,
                        name: name.clone(),
                        arguments,
                        status: "completed".into(),
                    };
                    append_tool(operation, call, &mut history, &mut appended, &mut items)?;
                    operation.accounting.borrow_mut().tool_calls += 1;
                }
                // The caller owns execution. Release this request's admission;
                // a later request supplies all results and resumes the model.
                break None;
            }
            if calls.calls.len() != 1 {
                return Err(ApiError::new(
                    StatusCode::BAD_REQUEST,
                    "invalid_tool_call",
                    "a model turn may select only one server-owned tool",
                ));
            }
            let call = calls.calls.into_iter().next().unwrap();
            let arguments = serde_json::to_string(&call.arguments).map_err(ApiError::internal)?;
            let ordinal = operation.accounting.borrow().tool_calls;
            let call_id = format!("call_{}_{}", operation.meta.id, ordinal);
            if call.name == "image_generation" {
                let arguments = image::Arguments::parse(&arguments)?;
                let binding = image_tool
                    .as_ref()
                    .ok_or_else(|| ApiError::internal("missing image tool binding"))?;
                let prepared = binding.prepare(arguments.prompt.clone()).await?;
                self.artifacts.borrow().check_image_capacity()?;
                operation.retention.reserve_image(&self.output_budget)?;
                self.embeddings
                    .evict(Some(operation.permit.clone()), "image_tool")
                    .await?;
                let resources = self.prepare_tool_resources(
                    operation,
                    image_generation::TOOL_PNG_LIMIT as u64 + 4096,
                    image_generation::TOOL_WORKSPACE_BYTES,
                )?;
                self.release_for_tool(operation).await?;
                histories.clear();
                if operation.cancel.is_cancelled() {
                    return Err(ApiError::cancelled());
                }
                if let Err(error) = resources.check(self, &operation.accounting, false) {
                    self.restore_after_tool(operation).await?;
                    return Err(error);
                }
                operation.accounting.borrow_mut().tool_calls += 1;
                self.tool_phase(operation, "generating_image")?;
                let events = operation.events.clone();
                let cancel = operation.cancel.clone();
                let progress = Rc::new(move |phase: &str| {
                    if events.try_send(Event::Phase(format!("image/{phase}"))).is_err() {
                        cancel.cancel(ApiError::slow());
                    }
                });
                let retained = image::retained_host_bytes(self)?;
                let generated = self
                    .images
                    .run_tool(
                        prepared,
                        operation.permit.clone(),
                        operation.cancel.clone(),
                        retained,
                        progress,
                    )
                    .await;
                if operation.cancel.is_cancelled() {
                    return Err(ApiError::cancelled());
                }
                if let Err(error) = &generated
                    && error.code == "image_cleanup_failed"
                {
                    return Err(error.clone());
                }
                // A committed image survives restoration/continuation failure.
                // Only compact call/result records enter canonical history.
                let (item, canonical) = image::complete(self, operation, &call_id, &arguments, generated)?;
                // Clients retain these compact paired records for replay even
                // when their adapters omit the image-only presentation item.
                for record in &canonical {
                    let mut value = serde_json::to_value(record).map_err(ApiError::internal)?;
                    if value["type"] == "function_call_output" {
                        let text = value["output"].take();
                        value["output"] = json!([{"type":"input_text","text":text}]);
                    }
                    operation.emit(Event::Item(value.clone()))?;
                    items.push(value);
                }
                operation.emit(Event::Item(item.clone()))?;
                items.push(item);
                history.extend(canonical.iter().cloned());
                appended.extend(canonical);
                self.changed.notify_waiters();
                self.restore_after_tool(operation).await?;
                continue;
            }
            let parsed_arguments = parse_arguments(&arguments)?;
            let output_bytes = self
                .artifacts
                .borrow()
                .publication_bytes(&operation.meta, &call_id, &parsed_arguments);
            let resources = self.prepare_tool_resources(operation, output_bytes, SERIALIZATION_WORKSPACE_BYTES)?;
            if operation.meta.tools.residency == residency::Policy::ReleaseReplay {
                self.release_for_tool(operation).await?;
                histories.clear();
            }
            if operation.cancel.is_cancelled() {
                return Err(ApiError::cancelled());
            }
            if let Err(error) = resources.check(
                self,
                &operation.accounting,
                operation.meta.tools.residency == residency::Policy::Resident,
            ) {
                if operation.meta.tools.residency == residency::Policy::ReleaseReplay
                    && let Err(rollback) = self.restore_after_tool(operation).await
                {
                    return Err(ApiError::new(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "memory_admission_failed",
                        format!("{}; rollback failed: {}", error.message, rollback.message),
                    ));
                }
                return Err(error);
            }
            let call = ToolItem::FunctionCall {
                id: format!("fc_{}_{}", operation.meta.id, ordinal),
                call_id: call_id.clone(),
                name: call.name,
                arguments,
                status: "completed".into(),
            };
            // One accepted ID is completed synchronously, before any continuation.
            // A repeated delivery reuses the result, even when it is a failure.
            operation.accounting.borrow_mut().tool_calls += 1;
            let output = results
                .entry(call_id.clone())
                .or_insert_with(|| {
                    self.artifacts
                        .borrow_mut()
                        .publish(&operation.meta, &call_id, parsed_arguments)
                        .to_string()
                })
                .clone();
            self.changed.notify_waiters();
            append_tool(operation, call, &mut history, &mut appended, &mut items)?;
            self.tool_phase(operation, "running_tool")?;
            append_tool(
                operation,
                ToolItem::FunctionCallOutput {
                    id: format!("fco_{}_{}", operation.meta.id, ordinal),
                    call_id,
                    output,
                    status: "completed".into(),
                },
                &mut history,
                &mut appended,
                &mut items,
            )?;
            if operation.meta.tools.residency == residency::Policy::ReleaseReplay {
                self.restore_after_tool(operation).await?;
            }
        };
        let metrics = operation.accounting.borrow().metrics(operation);
        let mut response = operation.meta.initial();
        response["status"] = if incomplete.is_some() {
            "incomplete"
        } else {
            "completed"
        }
        .into();
        response["incomplete_details"] = incomplete.map_or(Value::Null, |reason| json!({"reason":reason}));
        response["output"] = items.into();
        response["usage"] = operation.accounting.borrow().usage();
        if operation.meta.reasoning.is_some() {
            response["reasoning"]["segments"] = json!(operation.accounting.borrow().reasoning_plans);
        }
        Ok(Run {
            completed: engine::Completed {
                response,
                metrics,
                retention: operation.retention.clone(),
            },
            appended,
            histories,
        })
    }
}

fn append_tool(
    operation: &engine::Operation,
    item: ToolItem,
    history: &mut Vec<HistoryItem>,
    appended: &mut Vec<HistoryItem>,
    items: &mut Vec<Value>,
) -> Result<(), ApiError> {
    let value = json!(item);
    operation.emit(Event::Item(value.clone()))?;
    items.push(value);
    let item = HistoryItem::Tool(item);
    history.push(item.clone());
    appended.push(item);
    Ok(())
}
fn append_text(
    operation: &engine::Operation,
    text: &str,
    history: &mut Vec<HistoryItem>,
    appended: &mut Vec<HistoryItem>,
    items: &mut Vec<Value>,
    status: &str,
) -> Result<(), ApiError> {
    if text.is_empty() {
        return Ok(());
    }
    let item = json!({"id":format!("msg_{}_{}",operation.meta.id,items.len()),"type":"message","role":"assistant","status":status,
        "content":[{"type":"output_text","text":text,"annotations":[],"logprobs":[]}]});
    operation.emit(Event::Item(item.clone()))?;
    items.push(item);
    let message = HistoryItem::from(media::Message {
        role: Role::Assistant,
        content: text.into(),
    });
    history.push(message.clone());
    appended.push(message);
    Ok(())
}
