//! A bounded Chat Completions wire view of the Responses execution owner.
use super::*;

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
    openai::execute(bytes, service, peer, permit, options, Some(include_usage)).await
}

fn finish_reason(response: &Value) -> Result<&'static str, ApiError> {
    match response["status"].as_str() {
        Some("completed")
            if response["output"]
                .as_array()
                .is_some_and(|items| items.iter().any(|item| item["type"] == "function_call")) =>
        {
            Ok("tool_calls")
        }
        Some("completed") => Ok("stop"),
        Some("incomplete") if response["incomplete_details"]["reason"] == "max_output_tokens" => Ok("length"),
        _ => Err(ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation_incomplete",
            "generation did not produce a completed answer or reach its token limit",
        )),
    }
}

fn usage(response: &Value) -> Value {
    let usage = &response["usage"];
    json!({"prompt_tokens":usage["input_tokens"], "completion_tokens":usage["output_tokens"],
        "total_tokens":usage["total_tokens"],
        "prompt_tokens_details":{"cached_tokens":usage["input_tokens_details"]["cached_tokens"]},
        "completion_tokens_details":{"reasoning_tokens":usage["output_tokens_details"]["reasoning_tokens"]}})
}

pub(super) fn completion(response: Value) -> Result<Value, ApiError> {
    let finish = finish_reason(&response)?;
    let text: String = response["output"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| item["type"] == "message" && item["role"] == "assistant")
        .flat_map(|item| item["content"].as_array().into_iter().flatten())
        .filter(|part| part["type"] == "output_text")
        .filter_map(|part| part["text"].as_str())
        .collect();
    let calls = response["output"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| item["type"] == "function_call")
        .map(|item| {
            json!({"id":item["call_id"], "type":"function",
            "function":{"name":item["name"],"arguments":item["arguments"]}})
        })
        .collect::<Vec<_>>();
    let thought: String = response["output"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| item["type"] == "reasoning")
        .flat_map(|item| item["content"].as_array().into_iter().flatten())
        .filter_map(|part| part["text"].as_str())
        .collect();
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
    Ok(
        json!({"id":chat_id(response["id"].as_str().unwrap_or_default()), "object":"chat.completion",
        "created":response["created_at"], "model":response["model"],
        "choices":[{"index":0, "message":message,
            "finish_reason":finish, "logprobs":null}], "usage":usage(&response)}),
    )
}

fn chat_id(id: &str) -> String {
    format!("chatcmpl-{}", id.strip_prefix("resp_").unwrap_or(id))
}

fn error_event(error: ApiError) -> Value {
    json!({"error":{"message":error.message,"type":"server_error","code":error.code,"param":error.param}})
}

/// Map structured events before SSE serialization, sharing cancellation and retention.
pub(super) fn events(
    meta: &engine::ResponseMeta,
    kind: &str,
    value: &Value,
    include_usage: bool,
    calls: &mut std::collections::BTreeMap<u64, usize>,
) -> (Vec<Value>, bool) {
    let chunk = |choices: Value, usage: Option<Value>| {
        let mut event = json!({"id":chat_id(&meta.id),"object":"chat.completion.chunk","created":meta.created_at,
            "model":meta.model,"choices":choices});
        if include_usage {
            event["usage"] = usage.unwrap_or(Value::Null);
        }
        event
    };
    let choice =
        |delta: Value, finish: Option<&str>| json!([{"index":0,"delta":delta,"finish_reason":finish,"logprobs":null}]);
    match kind {
        "response.created" => (
            vec![chunk(choice(json!({"role":"assistant","content":""}), None), None)],
            false,
        ),
        "response.output_text.delta" => (
            vec![chunk(choice(json!({"content":value["delta"]}), None), None)],
            false,
        ),
        "response.reasoning_text.delta" => (
            vec![chunk(choice(json!({"reasoning_content":value["delta"]}), None), None)],
            false,
        ),
        "response.output_item.added" if value["item"]["type"] == "function_call" => {
            let index = calls.len();
            calls.insert(value["output_index"].as_u64().unwrap(), index);
            (
                vec![chunk(
                    choice(
                        json!({"tool_calls":[{
                            "index":index, "id":value["item"]["call_id"], "type":"function",
                            "function":{"name":value["item"]["name"], "arguments":value["item"]["arguments"]}
                        }]}),
                        None,
                    ),
                    None,
                )],
                false,
            )
        }
        "response.function_call_arguments.delta" => {
            let index = calls[&value["output_index"].as_u64().unwrap()];
            (
                vec![chunk(
                    choice(
                        json!({"tool_calls":[{
                            "index":index, "function":{"arguments":value["delta"]}
                        }]}),
                        None,
                    ),
                    None,
                )],
                false,
            )
        }
        "response.completed" | "response.incomplete" => {
            let response = &value["response"];
            match finish_reason(response) {
                Ok(finish) => {
                    let mut events = vec![chunk(choice(json!({}), Some(finish)), None)];
                    if include_usage {
                        events.push(chunk(json!([]), Some(usage(response))));
                    }
                    (events, true)
                }
                Err(error) => (vec![error_event(error)], true),
            }
        }
        "error" => (
            vec![
                json!({"error":{"type":"server_error","message":value["message"],"code":value["code"],"param":value["param"]}}),
            ],
            true,
        ),
        _ => (Vec::new(), false),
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
        let mut response = json!({"id":"resp_1","model":"local","created_at":1,"status":"completed",
            "output":[{"type":"reasoning","content":[{"type":"reasoning_text","text":"private thought"}]},
                {"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}],
            "usage":openai::usage(5,8,0)});
        let complete = completion(response.clone()).unwrap();
        assert_eq!(complete["choices"][0]["message"]["content"], "answer");
        assert_eq!(complete["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            complete["choices"][0]["message"]["reasoning_content"],
            "private thought"
        );
        response["status"] = "incomplete".into();
        response["incomplete_details"] = json!({"reason":"max_output_tokens"});
        assert_eq!(
            completion(response.clone()).unwrap()["choices"][0]["finish_reason"],
            "length"
        );
        response["incomplete_details"]["reason"] = "reasoning_end_missing".into();
        assert!(completion(response).is_err());
    }
}
