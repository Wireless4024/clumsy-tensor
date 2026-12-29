//! A bounded Chat Completions wire view of the Responses execution owner.
use super::*;
use response::{
    Generation,
    Incomplete,
    Item,
    Usage,
};
use tools::ToolItem;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatRequest {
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
    tool_call_id: Option<String>,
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
    Function { id: String, function: CallFunction },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CallFunction {
    name: String,
    arguments: String,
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

impl ChatRequest {
    fn into_response(self) -> Result<(Bytes, bool), ApiError> {
        if self.store || self.n.is_some_and(|n| n != 1) {
            return Err(ApiError::invalid("body", "Chat supports store=false and n=1"));
        }
        if self.response_format.is_some_and(|format| format.kind != "text") {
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
        let mut instructions = Vec::new();
        let mut input = Vec::new();
        for message in self.messages {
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
            let calls = message.tool_calls.unwrap_or_default();
            if (message.role != Role::Assistant && (!calls.is_empty() || message.reasoning_content.is_some()))
                || (message.role != Role::Tool && message.tool_call_id.is_some())
                || (message.content.is_none() && (message.role != Role::Assistant || calls.is_empty()))
            {
                return Err(ApiError::invalid(
                    "messages",
                    "tool calls and reasoning require an assistant; tool_call_id requires a tool result; only calling assistants may omit content",
                ));
            }
            let content = match message.content {
                None => Value::Null,
                Some(ChatContent::Text(text)) => Value::String(text),
                Some(ChatContent::Parts(parts)) => {
                    let mut content = Vec::new();
                    for part in parts {
                        content.push(match part {
                            Part::Text { text } => json!({"type":"input_text", "text":text}),
                            Part::ImageUrl { image_url } => {
                                if message.role != Role::User {
                                    return Err(ApiError::invalid("messages", "images require a user message"));
                                }
                                json!({"type":"input_image", "image_url":image_url.url, "detail":image_url.detail})
                            }
                        });
                    }
                    Value::Array(content)
                }
            };
            if system {
                instructions.push(match content {
                    Value::String(text) => text,
                    Value::Array(parts) => parts
                        .iter()
                        .map(|part| part["text"].as_str().unwrap_or_default())
                        .collect(),
                    _ => unreachable!("content was converted above"),
                });
            } else if message.role == Role::Tool {
                let call_id = message
                    .tool_call_id
                    .ok_or_else(|| ApiError::invalid("messages", "tool results require tool_call_id"))?;
                input.push(json!({"type":"function_call_output", "call_id":call_id, "output":content}));
            } else {
                if let Some(thought) = message.reasoning_content.filter(|text| !text.is_empty()) {
                    input.push(json!({"type":"reasoning", "status":"completed", "summary":[],
                        "content":[{"type":"reasoning_text", "text":thought}]}));
                }
                if !content.is_null() && (!content.as_str().is_some_and(str::is_empty) || calls.is_empty()) {
                    input.push(json!({"role":message.role, "content":content}));
                }
                for ChatCall::Function { id, function } in calls {
                    input.push(json!({"type":"function_call", "call_id":id, "name":function.name,
                        "arguments":function.arguments, "status":"completed"}));
                }
            }
        }
        let value = json!({
            "model":self.model, "input":input,
            "instructions":(!instructions.is_empty()).then(|| instructions.join("\n\n")),
            "max_output_tokens":self.max_completion_tokens.or(self.max_tokens),
            "temperature":self.temperature, "top_p":self.top_p, "seed":self.seed,
            "reasoning_effort":self.reasoning_effort, "stream":self.stream, "store":false,
            "tools":self.tools.into_iter().map(|ChatTool::Function { function }| tools::Selection::Function(function)).collect::<Vec<_>>(),
            "tool_choice":self.tool_choice.map(ChatChoice::into_response),
            "parallel_tool_calls":self.parallel_tool_calls,
        });
        let include_usage = self.stream_options.is_some_and(|options| options.include_usage);
        Ok((
            serde_json::to_vec(&value).map_err(ApiError::internal)?.into(),
            include_usage,
        ))
    }
}

pub(super) async fn create(
    request: Request<Incoming>,
    service: &Rc<Service>,
    peer: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    let permit = service.admit()?;
    let options = extensions::read::<extensions::TextOptions>(request.headers())?;
    let limit = if cfg!(feature = "image-io") {
        media::IMAGE_BODY_LIMIT
    } else {
        service.generation_body_limit()
    };
    let bytes = body_limit(request, limit).await?;
    let spec: ChatRequest =
        serde_json::from_slice(&bytes).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    drop(bytes);
    let (bytes, include_usage) = spec.into_response()?;
    openai::execute(
        bytes,
        service,
        peer,
        permit,
        options,
        transport::View::Chat { include_usage },
    )
    .await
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
        let convert = |body: Value| serde_json::from_value::<ChatRequest>(body).unwrap().into_response();
        let (bytes, _) = convert(body.clone()).unwrap();
        let response: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(response["model"], "local");
        assert_eq!(response["instructions"], "rules");
        assert_eq!(response["input"][0]["content"][1]["type"], "input_image");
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
