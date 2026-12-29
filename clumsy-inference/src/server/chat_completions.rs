//! A bounded Chat Completions wire view of the Responses execution owner.
use super::*;
use clumsy_transformer::chat::ContentPartRef;
use openai::{
    Content,
    CreateResponse,
    Input,
    InputItem,
    InputMessage,
    TextPart,
};
use response::{
    Generation,
    Incomplete,
    Item,
    Usage,
};
use std::borrow::Cow;
use tools::ToolItem;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    max_completion_tokens: Option<u32>,
    max_tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    seed: Option<u64>,
    reasoning_effort: Option<reasoning::Effort>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    store: bool,
    n: Option<u32>,
    response_format: Option<TextFormat>,
    #[serde(default)]
    tools: Vec<ChatTool>,
    tool_choice: Option<ChatChoice>,
    parallel_tool_calls: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatMessage {
    #[serde(deserialize_with = "media::message_role")]
    role: Role,
    content: Option<ChatContent>,
    refusal: Option<String>,
    tool_calls: Option<Vec<ChatCall>>,
    tool_call_id: Option<Rc<str>>,
    reasoning_content: Option<String>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum ChatTool {
    Function { function: tools::client::Function },
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum ChatCall {
    Function { id: Rc<str>, function: CallFunction },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CallFunction {
    name: Rc<str>,
    arguments: Rc<str>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FunctionName {
    name: String,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum NamedChoice {
    Function { function: FunctionName },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ChatChoice {
    Mode(tools::client::Mode),
    Named(NamedChoice),
}

impl ChatChoice {
    fn into_response(self) -> tools::client::Choice {
        match self {
            Self::Mode(mode) => tools::client::Choice::Mode(mode),
            Self::Named(NamedChoice::Function { function }) => {
                tools::client::Choice::Named(tools::client::Named::Function { name: function.name })
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ChatContent {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Part {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageUrl {
    url: String,
    detail: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TextFormat {
    #[serde(rename = "type")]
    kind: String,
}

impl ChatContent {
    fn input(&self, role: Role) -> Result<Content<'_>, ApiError> {
        match self {
            Self::Text(text) => Ok(Content::Text(text)),
            Self::Parts(parts) => {
                let mut input = Vec::with_capacity(parts.len());
                for part in parts {
                    input.push(match part {
                        Part::Text { text } => TextPart::text(text),
                        Part::ImageUrl { image_url } => {
                            ContentPartRef::Image
                                .validate(role)
                                .map_err(|error| ApiError::invalid("messages", error.to_string()))?;
                            TextPart::image(&image_url.url, image_url.detail.as_deref())
                        }
                    });
                }
                Ok(Content::Parts(input))
            }
        }
    }
}

impl ChatRequest {
    /// Borrow prompt text and image URLs in place. Move declarations and
    /// calls into their final owners rather than serializing another request.
    pub fn take_response(&mut self) -> Result<(CreateResponse<'_>, transport::View), ApiError> {
        if self.store || self.n.is_some_and(|n| n != 1) {
            return Err(ApiError::invalid("body", "Chat supports store=false and n=1"));
        }
        if self
            .response_format
            .as_ref()
            .is_some_and(|format| format.kind != "text")
        {
            return Err(ApiError::invalid(
                "response_format",
                "only text responses are supported",
            ));
        }
        if self.stream_options.is_some() && !self.stream {
            return Err(ApiError::invalid(
                "stream_options",
                "stream_options requires stream=true",
            ));
        }
        if let (Some(modern), Some(legacy)) = (self.max_completion_tokens, self.max_tokens)
            && modern != legacy
        {
            return Err(ApiError::invalid(
                "max_tokens",
                "max_tokens and max_completion_tokens disagree",
            ));
        }
        let mut instructions: Vec<Cow<'_, str>> = Vec::new();
        let mut input = Vec::new();
        for message in &mut self.messages {
            if message.refusal.is_some() {
                return Err(ApiError::invalid("messages", "refusal history is not supported"));
            }
            // Chat Completions combines leading instructions into one system turn.
            let system = matches!(message.role, Role::System | Role::Developer);
            if system && !input.is_empty() {
                return Err(ApiError::invalid(
                    "messages",
                    "use leading system/developer instructions followed by user, assistant and paired tool messages",
                ));
            }
            let calls = message.tool_calls.take().unwrap_or_default();
            if (message.role != Role::Assistant && (!calls.is_empty() || message.reasoning_content.is_some()))
                || (message.role != Role::Tool && message.tool_call_id.is_some())
                || (message.content.is_none() && (message.role != Role::Assistant || calls.is_empty()))
            {
                return Err(ApiError::invalid(
                    "messages",
                    "tool calls and reasoning require an assistant; tool_call_id requires a tool result; only calling assistants may omit content",
                ));
            }
            let content = message
                .content
                .as_ref()
                .map(|content| content.input(message.role))
                .transpose()?;
            if system {
                instructions.push(match content.expect("leading messages require content") {
                    Content::Text(text) => Cow::Borrowed(text),
                    Content::Parts(parts) => Cow::Owned(parts.into_iter().filter_map(|part| part.text).collect()),
                });
            } else if message.role == Role::Tool {
                let call_id = message
                    .tool_call_id
                    .take()
                    .ok_or_else(|| ApiError::invalid("messages", "tool results require tool_call_id"))?;
                let output = match content.expect("tool results require content") {
                    Content::Text(text) => Rc::from(text),
                    Content::Parts(parts) => tools::join_output(parts.into_iter().filter_map(|part| part.text)),
                };
                input.push(InputItem::Tool(ToolItem::FunctionCallOutput {
                    id: Rc::default(),
                    call_id,
                    output,
                    status: tools::CallStatus::Completed,
                }));
            } else {
                if let Some(thought) = message.reasoning_content.as_deref().filter(|text| !text.is_empty()) {
                    input.push(InputItem::Reasoning(reasoning::InputItem::completed(thought)));
                }
                if let Some(content) = content
                    && (calls.is_empty() || !matches!(content, Content::Text("")))
                {
                    input.push(InputItem::Message(InputMessage::new(message.role, content)));
                }
                for ChatCall::Function { id, function } in calls {
                    input.push(InputItem::Tool(ToolItem::FunctionCall {
                        id: Rc::default(),
                        call_id: id,
                        name: function.name,
                        arguments: function.arguments,
                        status: tools::CallStatus::Completed,
                    }));
                }
            }
        }
        let instructions = match instructions.len() {
            0 | 1 => instructions.pop(),
            _ => Some(instructions.join("\n\n").into()),
        };
        let spec = CreateResponse {
            model: &self.model,
            input: Input::Messages(input),
            instructions,
            stream: self.stream,
            store: false,
            controls: controls::Controls {
                max_output_tokens: self.max_completion_tokens.or(self.max_tokens),
                temperature: self.temperature,
                top_p: self.top_p,
                seed: self.seed,
                reasoning_effort: self.reasoning_effort,
                tools: std::mem::take(&mut self.tools)
                    .into_iter()
                    .map(|ChatTool::Function { function }| tools::Selection::Function(function))
                    .collect(),
                tool_choice: self.tool_choice.take().map(ChatChoice::into_response),
                parallel_tool_calls: self.parallel_tool_calls,
                ..Default::default()
            },
        };
        let include_usage = self
            .stream_options
            .as_ref()
            .is_some_and(|options| options.include_usage);
        Ok((spec, transport::View::Chat { include_usage }))
    }
}

fn finish_reason(incomplete: Option<Incomplete>, has_calls: bool) -> Result<&'static str, ApiError> {
    match incomplete {
        None if has_calls => Ok("tool_calls"),
        None => Ok("stop"),
        Some(Incomplete::MaxOutputTokens) => Ok("length"),
        _ => Err(ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation_incomplete",
            "generation did not produce a completed answer or reach its token limit",
        )),
    }
}

fn usage(usage: &Usage) -> Value {
    json!({"prompt_tokens":usage.input_tokens, "completion_tokens":usage.output_tokens,
        "total_tokens":usage.input_tokens+usage.output_tokens,
        "prompt_tokens_details":{"cached_tokens":usage.cached_tokens},
        "completion_tokens_details":{"reasoning_tokens":usage.reasoning_tokens}})
}

fn call(id: &str, name: &str, arguments: &str) -> Value {
    json!({"id":id,"type":"function","function":{"name":name,"arguments":arguments}})
}

pub(super) fn completion(response: &Generation) -> Result<Value, ApiError> {
    let mut text = String::new();
    let mut thought = String::new();
    let mut calls = Vec::new();
    for item in &response.items {
        match item {
            Item::Message { text: part, .. } => text.push_str(part),
            Item::Reasoning(part) => thought.push_str(&part.text),
            Item::Tool(ToolItem::FunctionCall {
                call_id,
                name,
                arguments,
                ..
            }) => calls.push(call(call_id, name, arguments)),
            _ => {}
        }
    }
    let finish = finish_reason(response.incomplete, !calls.is_empty())?;
    let mut message = json!({"role":"assistant", "content":text, "refusal":null});
    if !calls.is_empty() {
        if text.is_empty() {
            message["content"] = Value::Null;
        }
        message["tool_calls"] = calls.into();
    }
    if !thought.is_empty() {
        message["reasoning_content"] = thought.into();
    }
    Ok(json!({"id":chat_id(&response.meta.id), "object":"chat.completion",
        "created":response.meta.created_at, "model":response.meta.model,
        "choices":[{"index":0, "message":message,
            "finish_reason":finish, "logprobs":null}], "usage":usage(&response.usage)}))
}

fn chat_id(id: &str) -> String {
    format!("chatcmpl-{}", id.strip_prefix("resp_").unwrap_or(id))
}

pub(super) struct Stream {
    pub include_usage: bool,
    pub calls: usize,
}
impl Stream {
    fn chunk(&self, meta: &engine::ResponseMeta, choices: Value, usage: Option<Value>) -> Value {
        let mut event = json!({"id":chat_id(&meta.id),"object":"chat.completion.chunk","created":meta.created_at,
            "model":meta.model,"choices":choices});
        if self.include_usage {
            event["usage"] = usage.unwrap_or(Value::Null);
        }
        event
    }
    fn choice(&self, meta: &engine::ResponseMeta, delta: Value, finish: Option<&str>) -> Value {
        self.chunk(
            meta,
            json!([{"index":0,"delta":delta,"finish_reason":finish,"logprobs":null}]),
            None,
        )
    }
    pub fn start(&self, meta: &engine::ResponseMeta) -> Value {
        self.choice(meta, json!({"role":"assistant","content":""}), None)
    }
    // Plain segments deliver every delta; tool segments deliver complete items.
    // Neither needs a second replay from the terminal response.
    pub fn events(&mut self, meta: &engine::ResponseMeta, event: &Event) -> Vec<Value> {
        let mut events = Vec::new();
        match event {
            Event::Thought { delta, answer } => {
                if !delta.is_empty() {
                    events.push(self.choice(meta, json!({"reasoning_content":delta}), None));
                }
                if let Some(answer) = answer
                    && !answer.is_empty()
                {
                    events.push(self.choice(meta, json!({"content":answer}), None));
                }
            }
            Event::Answer(delta) => events.push(self.choice(meta, json!({"content":delta}), None)),
            Event::Item(item) => match item {
                Item::Reasoning(part) if !part.text.is_empty() => {
                    events.push(self.choice(meta, json!({"reasoning_content":part.text}), None))
                }
                Item::Message { text, .. } if !text.is_empty() => {
                    events.push(self.choice(meta, json!({"content":text}), None))
                }
                Item::Tool(ToolItem::FunctionCall {
                    call_id,
                    name,
                    arguments,
                    ..
                }) => {
                    let index = self.calls;
                    self.calls += 1;
                    let mut start = call(call_id, name, "");
                    start["index"] = index.into();
                    events.push(self.choice(meta, json!({"tool_calls":[start]}), None));
                    events.push(self.choice(
                        meta,
                        json!({"tool_calls":[{"index":index,"function":{"arguments":arguments}}]}),
                        None,
                    ));
                }
                _ => {}
            },
            Event::Finished(done) => {
                let response::Body::Generation(result) = &done.response else {
                    unreachable!("Chat does not compact sessions")
                };
                match finish_reason(result.incomplete, self.calls > 0) {
                    Ok(finish) => {
                        events.push(self.choice(meta, json!({}), Some(finish)));
                        if self.include_usage {
                            events.push(self.chunk(meta, json!([]), Some(usage(&result.usage))));
                        }
                    }
                    Err(error) => events.push(error.value()),
                }
            }
            Event::Phase(_) => {}
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_conversion_preserves_model_and_rejects_unsupported_semantics() {
        let body = json!({"model":"local","messages":[{"role":"developer","content":"rules"},{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}],"max_completion_tokens":32});
        let mut streaming = body.clone();
        streaming["stream"] = json!(true);
        streaming["stream_options"] = json!({"include_usage":true});
        let mut chat: ChatRequest = serde_json::from_value(streaming).unwrap();
        let (spec, view) = chat.take_response().unwrap();
        assert!(matches!(view, transport::View::Chat { include_usage: true }));
        let mut wire = serde_json::to_vec(&json!({"model":"local","instructions":"rules","stream":true,
            "max_output_tokens":32,"input":[{"role":"user","content":[{"type":"input_text","text":"look"},
                {"type":"input_image","image_url":"data:image/png;base64,AA=="}]}]}))
        .unwrap();
        let responses = openai::parse_request(&mut wire, &mut simd_json::Buffers::default()).unwrap();
        let plain = |spec: &CreateResponse<'_>| {
            let messages = openai::messages(&spec.input, spec.instructions.as_deref(), true).unwrap();
            json!([spec.model, spec.stream, spec.controls.max_output_tokens, messages])
        };
        assert_eq!(plain(&spec), plain(&responses));
        let convert = |body| {
            serde_json::from_value::<ChatRequest>(body)
                .unwrap()
                .take_response()
                .map(|_| ())
        };
        let mut invalid = body.clone();
        invalid["messages"][1]["role"] = json!("assistant");
        let error = convert(invalid).unwrap_err();
        assert_eq!((error.status, error.param), (StatusCode::BAD_REQUEST, Some("messages")));
        for invalid in [json!("other"), json!({"user":null})] {
            let mut malformed = body.clone();
            malformed["messages"][1]["role"] = invalid;
            assert!(serde_json::from_value::<ChatRequest>(malformed).is_err());
        }
        for (key, value) in [
            ("n", json!(2)),
            ("store", json!(true)),
            ("max_tokens", json!(33)),
            ("stream_options", json!({"include_usage":true})),
            ("response_format", json!({"type":"json_object"})),
        ] {
            let mut invalid = body.clone();
            invalid[key] = value;
            assert!(convert(invalid).is_err());
        }
        let mut invalid = body.clone();
        invalid["tools"] = json!([{"type":"web_search"}]);
        assert!(serde_json::from_value::<ChatRequest>(invalid).is_err());
        let mut invalid = body;
        invalid["messages"].as_array_mut().unwrap().reverse();
        assert!(convert(invalid).is_err());
    }
    #[test]
    fn chat_and_responses_replay_the_same_call_and_validate_pairing() {
        let mut body = json!({"model":"local","messages":[
            {"role":"system","content":"rules"},
            {"role":"developer","content":[{"type":"text","text":"be "},{"type":"text","text":"brief"}]},
            {"role":"user","content":"check"},
            {"role":"assistant","content":null,"reasoning_content":"verify","tool_calls":[
                {"type":"function","id":"call_1","function":{"name":"lookup","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}
        ]});
        let mut wire = serde_json::to_vec(&json!({"model":"local","instructions":"rules\n\nbe brief","input":[
            {"role":"user","content":"check"},
            {"type":"reasoning","content":[{"type":"reasoning_text","text":"verify"}]},
            {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"},
            {"type":"function_call_output","call_id":"call_1","output":"a\nb"}
        ]}))
        .unwrap();
        let responses = openai::parse_request(&mut wire, &mut simd_json::Buffers::default()).unwrap();
        let history =
            |spec: &CreateResponse<'_>| openai::history(&spec.input, spec.instructions.as_deref().map(Rc::from));
        let replay = |body| {
            let mut chat: ChatRequest = serde_json::from_value(body).unwrap();
            history(&chat.take_response().unwrap().0)
        };
        assert_eq!(
            json!(replay(body.clone()).unwrap()),
            json!(history(&responses).unwrap())
        );
        body["messages"][4]["tool_call_id"] = json!("unknown");
        let error = replay(body).unwrap_err();
        assert_eq!((error.status, error.param), (StatusCode::BAD_REQUEST, Some("input")));
    }
    #[test]
    fn completion_keeps_thoughts_separate_and_reports_truncation() {
        let (service, _queue) = crate::server::tests::service(64, 1, "{{ messages[0].content }}").unwrap();
        let (operation, _, _) = service.operation(None, 16, Sampling::default(), None, service.admit().unwrap());
        let mut response = Generation {
            meta: operation.meta.clone(),
            items: Box::new([
                Item::thought("rs_1".into(), "private thought", response::Status::Completed),
                Item::message("msg_1", "answer", response::Status::Completed),
            ]),
            usage: Usage {
                input_tokens: 5,
                output_tokens: 8,
                ..Default::default()
            },
            incomplete: None,
            plans: Box::new([]),
        };
        let complete = completion(&response).unwrap();
        assert_eq!(complete["choices"][0]["message"]["content"], "answer");
        assert_eq!(complete["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            complete["choices"][0]["message"]["reasoning_content"],
            "private thought"
        );
        response.incomplete = Some(Incomplete::MaxOutputTokens);
        assert_eq!(completion(&response).unwrap()["choices"][0]["finish_reason"], "length");
        response.incomplete = Some(Incomplete::ReasoningEndMissing);
        assert!(completion(&response).is_err());
    }
}
