//! Stateless Responses and text compaction handlers.
use super::*;
use clumsy_transformer::chat::{
    ContentPartRef,
    ContentRef,
    StructuredMessageRef,
};
use std::borrow::Cow;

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
    ImageGeneration(#[serde(borrow)] Box<tools::image::Input<'a>>),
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
impl<'a> InputMessage<'a> {
    pub fn new(role: Role, content: Content<'a>) -> Self {
        Self {
            role,
            content,
            kind: None,
            _id: None,
            status: None,
        }
    }
}
#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Content<'a> {
    Text(#[serde(borrow)] &'a str),
    Parts(#[serde(borrow)] Vec<TextPart<'a>>),
}
#[derive(Default, Deserialize)]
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
impl<'a> TextPart<'a> {
    pub fn text(text: &'a str) -> Self {
        Self {
            kind: "input_text",
            text: Some(text),
            ..Self::default()
        }
    }
    pub fn image(image_url: &'a str, detail: Option<&'a str>) -> Self {
        Self {
            kind: "input_image",
            image_url: Some(image_url),
            detail,
            ..Self::default()
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireRequest<'a> {
    #[serde(default)]
    tools: Vec<tools::Selection>,
    tool_choice: Option<tools::client::Choice>,
    parallel_tool_calls: Option<bool>,
    max_tool_calls: Option<u32>,
    #[serde(default)]
    tool_residency: residency::Policy,
    model: &'a str,
    #[serde(borrow)]
    input: Input<'a>,
    #[serde(borrow)]
    instructions: Option<&'a str>,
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
pub(super) struct CreateResponse<'a> {
    pub model: &'a str,
    pub input: Input<'a>,
    pub instructions: Option<Cow<'a, str>>,
    pub controls: controls::Controls,
    pub stream: bool,
    pub store: bool,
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
    let wire: WireRequest<'_> = simd_json::serde::from_slice_with_buffers(body, buffers)
        .map_err(|error| ApiError::invalid("body", error.to_string()))?;
    Ok(CreateResponse {
        model: wire.model,
        input: wire.input,
        instructions: wire.instructions.map(Cow::Borrowed),
        stream: wire.stream,
        store: wire.store,
        controls: controls::Controls {
            max_output_tokens: wire.max_output_tokens,
            temperature: wire.temperature,
            top_p: wire.top_p,
            seed: wire.seed,
            reasoning: wire.reasoning,
            reasoning_effort: wire.reasoning_effort,
            thinking_budget: wire.thinking_budget,
            answer_reserve_tokens: wire.answer_reserve_tokens,
            tools: wire.tools,
            tool_choice: wire.tool_choice,
            parallel_tool_calls: wire.parallel_tool_calls,
            max_tool_calls: wire.max_tool_calls,
            tool_residency: wire.tool_residency,
        },
    })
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
/// Plain prompts borrow the wire text; replay owns just what survives the request.
enum Transcript<'out, 'a> {
    Plain(&'out mut Vec<StructuredMessageRef<'a>>),
    Replay(&'out mut Vec<tools::HistoryItem>),
}
impl<'a> Transcript<'_, 'a> {
    fn message(&mut self, message: StructuredMessageRef<'a>) -> Result<(), ApiError> {
        match self {
            Self::Plain(messages) => messages.push(message),
            Self::Replay(history) => history.push(Message::retain_text(message)?.into()),
        }
        Ok(())
    }
    fn append(mut self, input: &Input<'a>) -> Result<(), ApiError> {
        let items = match input {
            Input::Text(text) => {
                return self.message(StructuredMessageRef {
                    role: Role::User,
                    content: ContentRef::Text(text),
                });
            }
            Input::Messages(items) => items,
        };
        if items.is_empty() {
            return Err(ApiError::invalid("input", "message history must not be empty"));
        }
        let mut images = 0;
        let mut image_calls = std::collections::BTreeSet::new();
        for (index, item) in items.iter().enumerate() {
            match item {
                InputItem::Message(message) => self.message(input_message(message, index, &mut images)?)?,
                InputItem::Reasoning(item) => match &mut self {
                    Self::Plain(_) => item.validate()?,
                    Self::Replay(history) => history.push(tools::HistoryItem::Reasoning(item.owned()?)),
                },
                InputItem::Tool(item) => self.tool_history()?.push(tools::HistoryItem::Tool(item.normalized())),
                InputItem::ImageGeneration(item) => item.append_history(self.tool_history()?, &mut image_calls)?,
            }
        }
        Ok(())
    }
    fn tool_history(&mut self) -> Result<&mut Vec<tools::HistoryItem>, ApiError> {
        match self {
            Self::Replay(history) => Ok(history),
            Self::Plain(_) => Err(ApiError::invalid(
                "input",
                "tool history requires structured rendering and cannot be compacted",
            )),
        }
    }
}

/// Keep request text borrowed through validation, rendering and tokenization.
pub(super) fn messages<'a>(
    input: &Input<'a>,
    instructions: Option<&'a str>,
    require_user: bool,
) -> std::result::Result<Vec<StructuredMessageRef<'a>>, ApiError> {
    let mut messages = Vec::new();
    if let Some(instructions) = instructions {
        messages.push(StructuredMessageRef {
            role: Role::System,
            content: ContentRef::Text(instructions),
        });
    }
    Transcript::Plain(&mut messages).append(input)?;
    if require_user && messages.last().is_none_or(|message| message.role != Role::User) {
        return Err(ApiError::invalid("input", "history must end with a user message"));
    }
    let text_bytes = messages
        .iter()
        .map(|message| match &message.content {
            ContentRef::Text(text) => text.len(),
            ContentRef::Parts(parts) => media::text_bytes(parts.iter().copied()),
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
                    ("input_image", None, Some(url)) if index == 0 => {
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
    content.validate(message.role)?;
    Ok(StructuredMessageRef {
        role: message.role,
        content,
    })
}

pub(super) fn history(input: &Input<'_>, instructions: Option<Rc<str>>) -> Result<Vec<tools::HistoryItem>, ApiError> {
    let mut history = Vec::new();
    if let Some(instructions) = instructions {
        history.push(
            Message {
                role: Role::System,
                content: media::Content::Text(instructions),
            }
            .into(),
        );
    }
    Transcript::Replay(&mut history).append(input)?;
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
    data.extend(
        controller
            .lanes()
            .into_iter()
            .filter_map(|(_, lane)| lane.model_entry()),
    );
    json_response(StatusCode::OK, json!({"object":"list","data":data}))
}
pub(super) fn compaction_response(
    meta: &engine::ResponseMeta,
    metrics: &Metrics,
    summary: String,
    truncated: bool,
    pending: Option<String>,
) -> Value {
    let mut output = vec![json!(response::Item::message(
        meta.item_id.as_str(),
        summary,
        response::Status::end(!truncated)
    ))];
    if let Some(pending) = pending {
        output.push(
            json!({"id":format!("{}_pending",meta.item_id),"type":"message","role":"user","status":"completed",
        "content":[{"type":"input_text","text":pending}]}),
        );
    }
    let usage = response::Usage {
        input_tokens: metrics.input_tokens,
        output_tokens: metrics.output_tokens,
        cached_tokens: metrics.cached_tokens,
        ..Default::default()
    };
    json!({"id":meta.id,"object":"response.compaction","created_at":meta.created_at,"output":output,
        "usage":usage.value()})
}
pub(super) enum Api {
    Responses,
    Chat,
}

pub(super) async fn create_response(
    request: Request<Incoming>,
    service: &Rc<Service>,
    peer: LocalSocket,
    api: Api,
) -> std::result::Result<Response<ResponseBody>, ApiError> {
    let permit = service.admit()?;
    // Keep the request backing only through admission and prompt preparation,
    // not during a nonstreaming wait for the generated response.
    let (output, stream, view) = {
        // Generated-image output can be replayed even by a text-only parent. Its
        // bounded base64 stays in the HTTP body, never in the canonical transcript.
        let limit = if cfg!(feature = "image-io") {
            media::IMAGE_BODY_LIMIT
        } else {
            service.generation_body_limit()
        };
        let options = extensions::read::<extensions::TextOptions>(request.headers())?;
        let bytes = body_limit(request, limit).await?;
        let mut responses;
        let mut chat;
        let (mut spec, view) = match api {
            Api::Responses => {
                responses = bytes.try_into_mut().unwrap_or_else(|bytes| bytes.as_ref().into());
                (
                    parse_request(&mut responses, &mut service.json_buffers.borrow_mut())?,
                    transport::View::Responses,
                )
            }
            Api::Chat => {
                chat = serde_json::from_slice::<chat_completions::ChatRequest>(&bytes)
                    .map_err(|error| ApiError::invalid("body", error.to_string()))?;
                drop(bytes);
                chat.take_response()?
            }
        };
        if let Some(options) = options {
            spec.controls.merge(options)?;
        }
        validate_model(service, spec.model)?;
        if spec.store {
            return Err(ApiError::invalid(
                "store",
                "response storage is not supported; use store=false",
            ));
        }
        let tool_history = matches!(&spec.input, Input::Messages(items) if items.iter().any(|item| matches!(item, InputItem::Tool(_) | InputItem::ImageGeneration(_))));
        let controls::Resolved {
            limit: requested,
            policy,
            reasoning,
            sampling,
            tool_prompt,
        } = spec.controls.resolve(controls::Target::Stateless, tool_history)?;
        let image_url = image_url(&spec.input);
        let plain_text = policy.tools.is_empty() && !tool_history && image_url.is_none();
        service.enter_http(&permit, &peer, plain_text).await?;
        let ready = service.ready()?;
        let sampling = sampling.resolve(&ready)?;
        let stream = spec.stream;
        let output = if tool_prompt {
            let instructions = spec.instructions.as_deref().map(Rc::from);
            let history = history(&spec.input, instructions.clone())?;
            drop(spec.input);
            service.start_tool_response(history, policy, instructions, requested, sampling, permit, reasoning)?
        } else {
            let messages = messages(&spec.input, spec.instructions.as_deref(), true)?;
            if image_url.is_some() {
                service.require_images()?;
            }
            let media = image_url.map(|url| service.decode_image(url)).transpose()?;
            // Reasoning may render twice. Keep the same date across both prompts.
            let date = service.today();
            let input = reasoning::prepare(service, reasoning.as_ref(), requested, 0, |state| {
                let rendered = reasoning::render(&ready.tokenizer, &messages, date, state)?;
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
            })?;
            let prepared = Prepared {
                reasoning,
                sampling,
                input,
                instructions: spec.instructions.as_deref().map(Rc::from),
                requested_limit: requested,
            };
            service.start_prepared(prepared, permit.clone())?
        };
        (output, stream, view)
    };
    transport::respond(output, stream, peer, view).await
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
        .map(Message::retain_text)
        .collect::<Result<_, _>>()?;
    let output = service.start_compaction(spec.instructions.map(Rc::from), messages, permit.clone())?;
    transport::respond(output, false, peer, transport::View::Responses).await
}
