//! Generated output is the source for both API views and transcript replay.
use super::*;
use engine::{
    GenerationResult,
    ResponseMeta,
};
use tools::{
    HistoryItem,
    ToolItem,
};

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Status {
    Completed,
    Incomplete,
}
impl Status {
    pub fn end(complete: bool) -> Self {
        if complete { Self::Completed } else { Self::Incomplete }
    }
    pub fn bytes(self) -> usize {
        match self {
            Self::Completed => "completed".len(),
            Self::Incomplete => "incomplete".len(),
        }
    }
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Incomplete {
    MaxOutputTokens,
    ReasoningEndMissing,
    MaxToolCalls,
}

#[derive(Clone)]
pub(super) enum Item {
    Reasoning(reasoning::History),
    Message { id: Rc<str>, text: Rc<str>, status: Status },
    Tool(ToolItem),
    // Image results use input_text parts on the wire, plain text on replay.
    ImageResult(ToolItem),
    // Only the presentation item carries the bounded base64 payload.
    Image(Rc<Value>),
}

pub(super) fn output_text(text: &str) -> Value {
    json!({"type":"output_text","text":text,"annotations":[],"logprobs":[]})
}

fn message(id: &str, text: Option<&str>, status: impl Serialize) -> Value {
    let content = text.map(output_text).into_iter().collect::<Vec<_>>();
    json!({"id":id,"type":"message","role":"assistant","status":status,"content":content})
}

impl Serialize for Item {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Reasoning(thought) => thought.serialize(serializer),
            Self::Message { id, text, status } => message(id, Some(text), status).serialize(serializer),
            Self::Tool(record) => record.serialize(serializer),
            Self::ImageResult(record) => {
                let mut value = json!(record);
                let text = value["output"].take();
                value["output"] = json!([{"type":"input_text","text":text}]);
                value.serialize(serializer)
            }
            Self::Image(item) => item.serialize(serializer),
        }
    }
}

impl Item {
    pub fn message(id: impl Into<Rc<str>>, text: impl Into<Rc<str>>, status: Status) -> Self {
        Self::Message {
            id: id.into(),
            text: text.into(),
            status,
        }
    }
    pub fn start_message(id: &str) -> Value {
        message(id, None, "in_progress")
    }
    pub fn thought(id: String, text: impl Into<Rc<str>>, status: Status) -> Self {
        Self::Reasoning(reasoning::History {
            id: Some(id.into()),
            text: text.into(),
            status,
        })
    }
    pub fn history(&self) -> Option<HistoryItem> {
        match self {
            Self::Reasoning(thought) => Some(HistoryItem::Reasoning(thought.clone())),
            Self::Message { text, .. } => Some(
                media::Message {
                    role: Role::Assistant,
                    content: media::Content::Text(text.clone()),
                }
                .into(),
            ),
            Self::Tool(record) | Self::ImageResult(record) => Some(HistoryItem::Tool(record.clone())),
            Self::Image(_) => None,
        }
    }
}

impl GenerationResult {
    pub fn thought(&self, id: impl FnOnce() -> String) -> Option<Item> {
        self.text
            .thought()
            .map(|text| Item::thought(id(), text, Status::end(self.text.answer().is_some())))
    }
    pub fn incomplete(&self) -> Option<Incomplete> {
        if self.generated.finish != FinishReason::Eos {
            Some(Incomplete::MaxOutputTokens)
        } else if self.text.answer().is_none() {
            Some(Incomplete::ReasoningEndMissing)
        } else {
            None
        }
    }
}

#[derive(Default)]
pub(super) struct Usage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub cached_tokens: u32,
    pub reasoning_tokens: usize,
    pub tools: Option<ToolUsage>,
}
pub(super) struct ToolUsage {
    pub replayed_input_tokens: usize,
    pub tool_calls: u32,
    pub model_segments: usize,
    pub model_reloads: usize,
}
impl Usage {
    pub fn value(&self) -> Value {
        // The batcher evaluates every uncached position into local KV, including the logits replay boundary.
        let mut value = json!({"input_tokens":self.input_tokens,"output_tokens":self.output_tokens,
            "total_tokens":self.input_tokens+self.output_tokens,
            "input_tokens_details":{"cached_tokens":self.cached_tokens,"cache_write_tokens":self.input_tokens.saturating_sub(self.cached_tokens as usize)},
            "output_tokens_details":{"reasoning_tokens":self.reasoning_tokens}});
        if let Some(tools) = &self.tools {
            value["input_tokens_details"]["replayed_tokens"] = tools.replayed_input_tokens.into();
            value["tool_calls"] = tools.tool_calls.into();
            value["model_segments"] = tools.model_segments.into();
            value["model_reloads"] = tools.model_reloads.into();
        }
        value
    }
}

pub(super) enum Body {
    Generation(Generation),
    Compaction(Value),
}
impl Body {
    pub fn into_value(self) -> Value {
        match self {
            Self::Generation(result) => result.value(),
            Self::Compaction(value) => value,
        }
    }
}

pub(super) struct Generation {
    pub meta: Rc<ResponseMeta>,
    pub items: Box<[Item]>,
    pub usage: Usage,
    pub incomplete: Option<Incomplete>,
    pub plans: Box<[reasoning::Plan]>,
}
impl Generation {
    pub fn plain(meta: &Rc<ResponseMeta>, input_tokens: usize, result: &GenerationResult) -> Self {
        let incomplete = result.incomplete();
        let thought = result.thought(|| meta.reasoning_id());
        let answer = result
            .text
            .answer()
            .map(|text| Item::message(meta.item_id.as_str(), text, Status::end(incomplete.is_none())));
        Self {
            meta: meta.clone(),
            items: thought.into_iter().chain(answer).collect(),
            usage: Usage {
                input_tokens,
                output_tokens: result.generated.tokens.len(),
                cached_tokens: result.generated.cached_tokens,
                reasoning_tokens: result.reasoning_tokens,
                tools: None,
            },
            incomplete,
            plans: result.reasoning.as_slice().into(),
        }
    }
    pub fn value(&self) -> Value {
        self.meta.response(
            State::Finished(self.incomplete),
            &self.items,
            Some(&self.usage),
            &self.plans,
        )
    }
}

pub(super) enum State<'a> {
    InProgress,
    Finished(Option<Incomplete>),
    Failed(&'a ApiError),
}
impl ResponseMeta {
    pub fn response(
        &self,
        state: State<'_>,
        items: &[Item],
        usage: Option<&Usage>,
        plans: &[reasoning::Plan],
    ) -> Value {
        let (status, incomplete, error) = match state {
            State::InProgress => ("in_progress", None, Value::Null),
            State::Finished(None) => ("completed", None, Value::Null),
            State::Finished(Some(reason)) => ("incomplete", Some(json!({"reason":reason})), Value::Null),
            State::Failed(error) => ("failed", None, json!({"code":error.code,"message":error.message})),
        };
        let reasoning = self.reasoning.as_ref().map(|state| {
            let mut value = state.value();
            value["segments"] = json!(plans);
            value
        });
        json!({"id":self.id,"object":"response","created_at":self.created_at,"model":self.model,
            "status":status,"error":error,"incomplete_details":incomplete,
            "instructions":self.instructions,"max_output_tokens":self.max_output_tokens,
            "output":items,"usage":usage.map(Usage::value),"reasoning":reasoning,
            "store":false,"temperature":self.sampling.temperature(),"top_p":self.sampling.top_p(),"seed":self.sampling.seed(),
            "tools":self.tools.tools,"tool_choice":if self.tools.tools.is_empty(){json!("none")}else{json!(self.tools.choice)},
            "max_tool_calls":self.tools.max_calls,"parallel_tool_calls":self.tools.parallel,
            "tool_residency":self.tools.residency,
            "metadata":{},"text":{"format":{"type":"text"}},"truncation":"disabled","previous_response_id":null})
    }
}
