//! Stateless Responses and text compaction handlers.
use super::*;
use clumsy_transformer::chat::{
    ContentPartRef,
    ContentRef,
    StructuredMessageRef,
};

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Input<'a> {
    Text(#[serde(borrow)] &'a str),
    Messages(#[serde(borrow)] Vec<InputItem<'a>>),
}
#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum InputItem<'a> {
    Message(#[serde(borrow)] InputMessage<'a>),
    Reasoning(#[serde(borrow)] reasoning::InputItem<'a>),
    ImageGeneration(#[serde(borrow)] tools::image::Input<'a>),
    Tool(tools::ToolItem),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct InputMessage<'a> {
    #[serde(deserialize_with = "media::message_role")]
    role: Role,
    #[serde(borrow)]
    pub content: Content<'a>,
    #[serde(rename = "type")]
    kind: Option<&'a str>,
    #[serde(rename = "id")]
    _id: Option<&'a str>,
    status: Option<&'a str>,
}
#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Content<'a> {
    Text(#[serde(borrow)] &'a str),
    Parts(#[serde(borrow)] Vec<TextPart<'a>>),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TextPart<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
    #[serde(borrow)]
    pub text: Option<&'a str>,
    #[serde(borrow)]
    image_url: Option<&'a str>,
    #[serde(borrow)]
    detail: Option<&'a str>,
    #[serde(default)]
    annotations: Vec<serde::de::IgnoredAny>,
    #[serde(default)]
    logprobs: Vec<serde::de::IgnoredAny>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CreateResponse<'a> {
    #[serde(default)]
    tools: Vec<tools::Selection>,
    tool_choice: Option<tools::client::Choice>,
    parallel_tool_calls: Option<bool>,
    max_tool_calls: Option<u32>,
    #[serde(default)]
    tool_residency: residency::Policy,
    pub model: &'a str,
    #[serde(borrow)]
    pub input: Input<'a>,
    #[serde(borrow)]
    pub instructions: Option<&'a str>,
    max_output_tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    seed: Option<u64>,
    reasoning: Option<reasoning::Request>,
    reasoning_effort: Option<reasoning::Effort>,
    thinking_budget: Option<u32>,
    answer_reserve_tokens: Option<u32>,
    #[serde(default)]
    store: bool,
    #[serde(default)]
    stream: bool,
}
impl CreateResponse<'_> {
    pub(super) fn thinking(&self) -> Result<bool, ApiError> {
        reasoning::enabled(self.reasoning_effort, self.reasoning.as_ref(), self.thinking_budget)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Compact<'a> {
    model: &'a str,
    #[serde(borrow)]
    input: Input<'a>,
    #[serde(borrow)]
    instructions: Option<&'a str>,
}

pub(super) fn parse_request<'a>(
    body: &'a mut [u8],
    buffers: &mut simd_json::Buffers,
) -> std::result::Result<CreateResponse<'a>, ApiError> {
    simd_json::serde::from_slice_with_buffers(body, buffers)
        .map_err(|error| ApiError::invalid("body", error.to_string()))
}
fn validate(spec: &CreateResponse<'_>) -> std::result::Result<(), ApiError> {
    spec.thinking()?;
    if spec.store {
        return Err(ApiError::invalid(
            "store",
            "response storage is not supported; use store=false",
        ));
    }
    if spec.max_output_tokens.is_some_and(|v| v < 16) {
        return Err(ApiError::invalid(
            "max_output_tokens",
            "max_output_tokens must be at least 16",
        ));
    }
    Ok(())
}
fn validate_model(service: &Service, model: &str) -> std::result::Result<(), ApiError> {
    if model != service.model {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "model_not_found",
            "model is not loaded by this server",
        ));
    }
    Ok(())
}
/// Keep request text borrowed through validation, rendering and tokenization.
pub(super) fn messages<'a>(
    input: &Input<'a>,
    instructions: Option<&'a str>,
    require_user: bool,
) -> std::result::Result<Vec<StructuredMessageRef<'a>>, ApiError> {
    let mut messages = Vec::new();
    let mut image_count = 0;
    if let Some(instructions) = instructions {
        messages.push(StructuredMessageRef {
            role: Role::System,
            content: ContentRef::Text(instructions),
        });
    }
    match input {
        Input::Text(text) => messages.push(StructuredMessageRef {
            role: Role::User,
            content: ContentRef::Text(text),
        }),
        Input::Messages(input) => {
            if input.is_empty() {
                return Err(ApiError::invalid("input", "message history must not be empty"));
            }
            for (index, message) in input.iter().enumerate() {
                if let InputItem::Reasoning(item) = message {
                    item.validate()?;
                    continue;
                }
                let InputItem::Message(message) = message else {
                    return Err(ApiError::invalid(
                        "input",
                        "tool history requires structured rendering and cannot be compacted",
                    ));
                };
                messages.push(input_message(message, index, &mut image_count)?);
            }
        }
    }
    if require_user && messages.last().is_none_or(|message| message.role != Role::User) {
        return Err(ApiError::invalid("input", "history must end with a user message"));
    }
    let text_bytes = messages
        .iter()
        .map(|message| match &message.content {
            ContentRef::Text(text) => text.len(),
            ContentRef::Parts(parts) => parts
                .iter()
                .map(|part| match part {
                    ContentPartRef::Text { text } => text.len(),
                    ContentPartRef::Image => 0,
                })
                .sum(),
        })
        .sum::<usize>();
    if text_bytes > BODY_LIMIT {
        return Err(ApiError::invalid("input", "conversation text exceeds the text limit"));
    }
    Ok(messages)
}
fn input_message<'a>(
    message: &InputMessage<'a>,
    index: usize,
    image_count: &mut usize,
) -> Result<StructuredMessageRef<'a>, ApiError> {
    if !matches!(message.role, Role::User | Role::Assistant) {
        return Err(ApiError::invalid(
            "input",
            "message roles must be user or assistant; use instructions for system text",
        ));
    }
    if message.kind.is_some_and(|kind| kind != "message")
        || message
            .status
            .is_some_and(|status| !matches!(status, "completed" | "incomplete"))
    {
        return Err(ApiError::invalid(
            "input",
            "only completed or incomplete message items are supported",
        ));
    }
    let content = match &message.content {
        Content::Text(text) => ContentRef::Text(text),
        Content::Parts(parts) => {
            if parts.is_empty() {
                return Err(ApiError::invalid("input", "content parts must not be empty"));
            }
            let mut content = Vec::with_capacity(parts.len());
            for part in parts {
                if let Some(detail) = part.detail {
                    if part.kind != "input_image" {
                        return Err(ApiError::invalid(
                            "input",
                            "detail is supported only on input_image parts",
                        ));
                    }
                    if detail != "auto" {
                        return Err(ApiError::invalid(
                            "input",
                            "input_image detail supports only auto; the model's image processor selects resolution",
                        ));
                    }
                }
                if !part.annotations.is_empty() || !part.logprobs.is_empty() {
                    return Err(ApiError::invalid(
                        "input",
                        "nonempty annotations and logprobs are not supported",
                    ));
                }
                match (part.kind, part.text, part.image_url) {
                    ("input_text" | "output_text", Some(text), None) => content.push(ContentPartRef::Text { text }),
                    ("input_image", None, Some(url)) if message.role == Role::User && index == 0 => {
                        media::validate_image_url(url)?;
                        *image_count += 1;
                        if *image_count > 1 {
                            return Err(ApiError::invalid(
                                "input",
                                "only one image is supported per conversation",
                            ));
                        }
                        content.push(ContentPartRef::Image);
                    }
                    _ => {
                        return Err(ApiError::invalid(
                            "input",
                            "expected text parts or one image in the initial user message",
                        ));
                    }
                }
            }
            // Preserve the existing single-text-part round trip.
            match content.as_slice() {
                [ContentPartRef::Text { text }] => ContentRef::Text(text),
                _ => ContentRef::Parts(content),
            }
        }
    };
    Ok(StructuredMessageRef {
        role: message.role,
        content,
    })
}

pub(super) fn history(input: &Input<'_>, instructions: Option<&str>) -> Result<Vec<tools::HistoryItem>, ApiError> {
    let mut history = Vec::new();
    if let Some(instructions) = instructions {
        history.push(
            Message {
                role: Role::System,
                content: instructions.into(),
            }
            .into(),
        );
    }
    match input {
        Input::Text(text) => history.push(
            Message {
                role: Role::User,
                content: (*text).into(),
            }
            .into(),
        ),
        Input::Messages(items) => {
            let mut images = 0;
            let mut image_calls = std::collections::BTreeSet::new();
            for (index, item) in items.iter().enumerate() {
                if let InputItem::ImageGeneration(item) = item {
                    let replay = item.history()?;
                    if let Some(tools::HistoryItem::Tool(tools::ToolItem::FunctionCall { call_id, .. })) =
                        replay.first()
                        && !image_calls.insert(call_id.clone())
                    {
                        return Err(ApiError::invalid("input", "duplicate generated-image item"));
                    }
                    // Direct clients may resend both the compact pair and its
                    // presentation image. Consume that adjacent pair once and
                    // reject any conflicting representation of the same call.
                    let paired = history.len().checked_sub(2).map(|start| &history[start..]);
                    let same_call = matches!((paired, replay.first()),
                        (Some([tools::HistoryItem::Tool(tools::ToolItem::FunctionCall {call_id:left,..}), _]),
                        Some(tools::HistoryItem::Tool(tools::ToolItem::FunctionCall {call_id:right,..}))) if left == right);
                    if same_call {
                        if !paired.unwrap().iter().zip(&replay).all(|(a, b)| {
                            matches!((a,b),
                            (tools::HistoryItem::Tool(a),tools::HistoryItem::Tool(b)) if a.same_payload(b))
                        }) {
                            return Err(ApiError::invalid(
                                "input",
                                "generated-image item conflicts with its paired tool record",
                            ));
                        }
                    } else {
                        history.extend(replay);
                    }
                    continue;
                }
                history.push(match item {
                    InputItem::Reasoning(item) => tools::HistoryItem::Reasoning(item.owned()?),
                    InputItem::Tool(item) => tools::HistoryItem::Tool(item.normalized()),
                    InputItem::ImageGeneration(_) => unreachable!("expanded before message conversion"),
                    InputItem::Message(message) => {
                        let message = input_message(message, index, &mut images)?;
                        let content = match message.content {
                            ContentRef::Text(text) => text.into(),
                            ContentRef::Parts(parts) => media::Content::Parts(
                                parts
                                    .into_iter()
                                    .map(|part| match part {
                                        ContentPartRef::Text { text } => Ok(media::Part::Text { text: text.into() }),
                                        ContentPartRef::Image => Err(ApiError::invalid(
                                            "input",
                                            "tools with image conversations are not supported",
                                        )),
                                    })
                                    .collect::<Result<Vec<_>, _>>()?,
                            ),
                        };
                        Message {
                            role: message.role,
                            content,
                        }
                        .into()
                    }
                });
            }
        }
    }
    if history.last().is_none_or(|item| {
        !item.is_user()
            && !matches!(
                item,
                tools::HistoryItem::Tool(tools::ToolItem::FunctionCallOutput { .. })
            )
    }) {
        return Err(ApiError::invalid(
            "input",
            "history must end with a user message or completed function results",
        ));
    }
    tools::validate_history(&history)?;
    Ok(history)
}
fn image_url<'a>(input: &Input<'a>) -> Option<&'a str> {
    match input {
        Input::Text(_) => None,
        Input::Messages(messages) => messages.iter().find_map(|item| match item {
            InputItem::Message(message) => match &message.content {
                Content::Text(_) => None,
                Content::Parts(parts) => parts.iter().find_map(|part| part.image_url),
            },
            InputItem::Tool(_) | InputItem::Reasoning(_) | InputItem::ImageGeneration(_) => None,
        }),
    }
}
pub(super) fn models(controller: &Controller) -> Response<ResponseBody> {
    let mut data = models::entries(controller);
    if let Some(model) = controller.embeddings.model() {
        data.push(json!({"id":model,"object":"model","created":0,"owned_by":"local",
            "capabilities":controller.embeddings.capabilities()}));
    }
    if let Some(model) = controller.images.model() {
        data.push(json!({"id":model,"object":"model","created":0,"owned_by":"local","capabilities":{"chat":false}}));
    }
    if let Some(model) = controller.audio.model() {
        let mut capabilities = controller.audio.capabilities();
        capabilities["chat"] = false.into();
        data.push(json!({"id":model,"object":"model","created":0,"owned_by":"local",
            "capabilities":capabilities}));
    }
    if let Some(model) = controller.speech.model() {
        let mut capabilities = controller.speech.capabilities().unwrap_or_else(|| json!({}));
        capabilities["chat"] = false.into();
        data.push(json!({"id":model,"object":"model","created":0,"owned_by":"local",
            "capabilities":capabilities}));
    }
    json_response(StatusCode::OK, json!({"object":"list","data":data}))
}
pub(super) fn usage(input_tokens: usize, output_tokens: usize, cached_tokens: u32) -> Value {
    // The batcher skips exactly cached_tokens input positions. Every remaining
    // input position is evaluated into local KV, including the logits replay boundary.
    json!({"input_tokens":input_tokens,"output_tokens":output_tokens,"total_tokens":input_tokens+output_tokens,
        "input_tokens_details":{"cached_tokens":cached_tokens,"cache_write_tokens":input_tokens.saturating_sub(cached_tokens as usize)},
        "output_tokens_details":{"reasoning_tokens":0}})
}
pub(super) fn compaction_response(
    meta: &engine::ResponseMeta,
    metrics: &Metrics,
    summary: String,
    truncated: bool,
    pending: Option<String>,
) -> Value {
    let mut output = vec![
        json!({"id":meta.item_id,"type":"message","role":"assistant","status":if truncated {"incomplete"} else {"completed"},
        "content":[{"type":"output_text","text":summary,"annotations":[],"logprobs":[]}]}),
    ];
    if let Some(pending) = pending {
        output.push(
            json!({"id":format!("{}_pending",meta.item_id),"type":"message","role":"user","status":"completed",
        "content":[{"type":"input_text","text":pending}]}),
        );
    }
    json!({"id":meta.id,"object":"response.compaction","created_at":meta.created_at,"output":output,
        "usage":usage(metrics.input_tokens,metrics.output_tokens,metrics.cached_tokens)})
}
pub(super) async fn create_response(
    request: Request<Incoming>,
    service: &Rc<Service>,
    peer: LocalSocket,
) -> std::result::Result<Response<ResponseBody>, ApiError> {
    let permit = service.admit()?;
    // Generated-image output can be replayed even by a text-only parent. Its
    // bounded base64 stays in the HTTP body, never in the canonical transcript.
    let limit = if cfg!(feature = "image-io") {
        media::IMAGE_BODY_LIMIT
    } else {
        service.generation_body_limit()
    };
    let options = extensions::read::<extensions::TextOptions>(request.headers())?;
    let bytes = body_limit(request, limit).await?;
    execute(bytes, service, peer, permit, options, None).await
}

/// Both public request schemas share this rendering, admission and generation path.
pub(super) async fn execute(
    bytes: Bytes,
    service: &Rc<Service>,
    peer: LocalSocket,
    permit: Rc<Admission>,
    options: Option<extensions::TextOptions>,
    chat_usage: Option<bool>,
) -> Result<Response<ResponseBody>, ApiError> {
    let mut bytes = bytes.try_into_mut().unwrap_or_else(|bytes| bytes.as_ref().into());
    let mut spec = parse_request(&mut bytes, &mut service.json_buffers.borrow_mut())?;
    if let Some(options) = options {
        extensions::merge("seed", &mut spec.seed, options.seed)?;
        extensions::merge("thinking_budget", &mut spec.thinking_budget, options.thinking_budget)?;
        extensions::merge(
            "answer_reserve_tokens",
            &mut spec.answer_reserve_tokens,
            options.answer_reserve_tokens,
        )?;
    }
    validate_model(service, spec.model)?;
    validate(&spec)?;
    let mut reasoning = reasoning::State::resolve(
        spec.reasoning_effort,
        spec.reasoning.as_ref(),
        spec.thinking_budget,
        spec.answer_reserve_tokens,
        spec.max_output_tokens.unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS),
    )?;
    let policy = tools::Policy::new(
        &spec.tools,
        spec.max_tool_calls,
        spec.tool_residency,
        spec.tool_choice.clone(),
        spec.parallel_tool_calls,
    )?;
    let tool_history = matches!(&spec.input, Input::Messages(items) if items.iter().any(|item| matches!(item, InputItem::Tool(_) | InputItem::ImageGeneration(_))));
    if let Some(reasoning) = &mut reasoning {
        reasoning.tool_boundary = policy.enabled() || tool_history;
    }
    let image_url = image_url(&spec.input);
    let plain_text = spec.tools.is_empty() && !tool_history && image_url.is_none();
    service.enter_http(&permit, &peer, plain_text).await?;
    let ready = service.ready()?;
    let sampling = ready.request_sampling(spec.temperature, spec.top_p, spec.seed)?;
    if policy.enabled() || tool_history {
        let history = history(&spec.input, spec.instructions)?;
        let stream = spec.stream;
        let requested = spec.max_output_tokens.unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS);
        let instructions = spec.instructions.map(str::to_owned);
        // The saved image is client output, not server inference input. Release
        // its transport body before the response, including nonstreaming waits.
        drop(spec);
        drop(bytes);
        let output =
            service.start_tool_response(history, policy, instructions, requested, sampling, permit, reasoning)?;
        drop(ready);
        return transport::respond(output, stream, peer, false, chat_usage).await;
    }
    let messages = messages(&spec.input, spec.instructions, true)?;
    if image_url.is_some() {
        service.require_images()?;
    }
    let media = image_url.map(|url| service.decode_image(url)).transpose()?;
    // Reasoning may render twice. Keep the same date across both prompts.
    let date = service.today();
    let input = reasoning::prepare(
        service,
        reasoning.as_ref(),
        spec.max_output_tokens.unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS),
        0,
        |state| {
            let (rendered, _) = reasoning::render(&ready.tokenizer, &messages, date, state.cloned())?;
            if let Some(media) = &media {
                let (tokens, image) = service.image_prompt(&rendered, None, media.clone(), None, false)?;
                Ok(reasoning::Prompt {
                    tokens,
                    image: Some(image),
                    context_reserve: 0,
                })
            } else {
                Ok(reasoning::Prompt::text(service.tokenize(&rendered)?))
            }
        },
    )?;
    let prepared = Prepared {
        reasoning,
        sampling,
        input,
        instructions: spec.instructions.map(str::to_owned),
        requested_limit: spec.max_output_tokens.unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS),
    };
    let output = service.start_prepared(prepared, permit.clone())?;
    transport::respond(output, spec.stream, peer, false, chat_usage).await
}
pub(super) async fn compact(
    request: Request<Incoming>,
    service: &Rc<Service>,
    peer: LocalSocket,
) -> std::result::Result<Response<ResponseBody>, ApiError> {
    let permit = service.admit()?;
    let bytes = body(request).await?;
    let mut bytes = bytes.try_into_mut().unwrap_or_else(|bytes| bytes.as_ref().into());
    let spec: Compact<'_> =
        simd_json::serde::from_slice_with_buffers(&mut bytes, &mut service.json_buffers.borrow_mut())
            .map_err(|error| ApiError::invalid("body", error.to_string()))?;
    validate_model(service, spec.model)?;
    if image_url(&spec.input).is_some() {
        return Err(ApiError::invalid(
            "input",
            "image conversation compaction is not supported",
        ));
    }
    service.enter_http(&permit, &peer, true).await?;
    // Instructions stay outside the lossy history; clients resend them next turn.
    let messages = messages(&spec.input, None, false)?
        .into_iter()
        .map(|message| Message {
            role: message.role,
            content: match message.content {
                ContentRef::Text(text) => text.into(),
                ContentRef::Parts(parts) => media::Content::Parts(
                    parts
                        .into_iter()
                        .map(|part| match part {
                            ContentPartRef::Text { text } => media::Part::Text { text: text.into() },
                            ContentPartRef::Image => unreachable!("images rejected before compaction"),
                        })
                        .collect(),
                ),
            },
        })
        .collect();
    let output = service.start_compaction(spec.instructions.map(str::to_owned), messages, permit.clone())?;
    transport::respond(output, false, peer, false, None).await
}
