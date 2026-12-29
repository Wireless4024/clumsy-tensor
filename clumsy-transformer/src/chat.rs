//! Chat rendering with the checkpoint's tokenizer and template.
//! The caller supplies a [`ChatDate`] so prompts are reproducible. Inference and training
//! accept user, assistant and tool turns, with at most one leading system instruction.
//! Inference accepts text or ordered text/image markers. Structured training records use explicit
//! dataset-to-template conversion; assistant labels belong to [`crate::training`].
//! Pixel ownership and image-token expansion belong to the loaded image model.
//! Templates receive `tools` and `documents` as none unless a caller supplies them, as with HF's
//! renderer; an empty tool list counts as none. Template `tojson` binds HF's `ensure_ascii`,
//! `indent`, `separators` and `sort_keys` arguments, positionally or by keyword, and follows
//! `json.dumps` layout, escaping, float spelling and `sort_keys` order. Undefined values are an
//! error, as in HF, and so are non-finite numbers, which HF writes as `NaN` or `Infinity`. Without
//! `sort_keys`, maps keep the order of the template value.
use crate::U24;
use anyhow::{
    Context,
    Result,
    anyhow,
    ensure,
};
use minijinja::{
    Environment,
    Error,
    ErrorKind,
    Value,
    context,
    value::from_args,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    fs,
    path::Path,
    sync::Arc,
};
use tokenizers::Tokenizer;

mod annotations;
mod date;
pub use clumsy_data_loader::record::Role;
pub use date::ChatDate;
#[cfg(feature = "ggml")]
pub(crate) mod gguf;
mod json;
pub mod tools;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

/// Template-facing content. Image bytes stay with the caller; templates receive
/// only an image marker in its original position among the text parts.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum ContentRef<'a> {
    Text(&'a str),
    Parts(Vec<ContentPartRef<'a>>),
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPartRef<'a> {
    Text { text: &'a str },
    Image,
}

/// Template constraints shared by ordinary and tool-aware messages. Limits on
/// image count, size and placement within a conversation belong to the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentError {
    EmptyParts,
    ImageRole,
}
impl std::fmt::Display for ContentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::EmptyParts => "message content parts must not be empty",
            Self::ImageRole => "images are supported only in user messages",
        })
    }
}
impl std::error::Error for ContentError {}

impl ContentPartRef<'_> {
    /// Validate a part before a wire adapter folds it into a message or tool result.
    pub fn validate(&self, role: Role) -> Result<(), ContentError> {
        if matches!(self, Self::Image) && role != Role::User {
            return Err(ContentError::ImageRole);
        }
        Ok(())
    }
}

impl ContentRef<'_> {
    /// Check the shape a template can consume before rendering or admitting a turn.
    pub fn validate(&self, role: Role) -> Result<(), ContentError> {
        if let Self::Parts(parts) = self {
            if parts.is_empty() {
                return Err(ContentError::EmptyParts);
            }
            for part in parts {
                part.validate(role)?;
            }
        }
        Ok(())
    }
}

/// Borrowed ordered content for the checkpoint's ordinary chat template.
#[derive(Clone, Debug, Serialize)]
pub struct StructuredMessageRef<'a> {
    pub role: Role,
    pub content: ContentRef<'a>,
}

/// Native template controls. Templates without named effort levels can use
/// only `enable_thinking`; an absent effort leaves the template's default intact.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ChatOptions<'a> {
    pub enable_thinking: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<&'a str>,
}
impl From<bool> for ChatOptions<'_> {
    fn from(enable_thinking: bool) -> Self {
        Self {
            enable_thinking,
            reasoning_effort: None,
        }
    }
}

trait ChatMessage: Serialize {
    fn role(&self) -> Role;
}
impl ChatMessage for Message {
    fn role(&self) -> Role {
        self.role
    }
}
impl ChatMessage for StructuredMessageRef<'_> {
    fn role(&self) -> Role {
        self.role
    }
}
impl ChatMessage for tools::ToolMessageRef<'_> {
    fn role(&self) -> Role {
        self.message.role
    }
}

fn admit_roles(roles: impl Iterator<Item = Role>) -> Result<()> {
    for (index, role) in roles.enumerate() {
        match role {
            Role::System => ensure!(index == 0, "only the first chat message may be system"),
            Role::Developer => anyhow::bail!("unsupported chat role: developer"),
            Role::User | Role::Assistant | Role::Tool => (),
        }
    }
    Ok(())
}

/// Admit the full conversation once, before deriving any supervision prefixes.
pub(crate) fn training_context(example: &clumsy_data_loader::record::ChatExample) -> Result<serde_json::Value> {
    admit_roles(example.messages.iter().map(|message| message.role))?;
    Ok(example.to_hf_template()?)
}

pub(crate) const CHAT_METADATA_KEY: &str = "clumsy.chat.v1";
/// Name under which the checkpoint template is compiled. minijinja picks default
/// auto-escaping from the name: the `.jinja` suffix is ignored and no `.html`,
/// `.xml` or `.json` extension remains, so output is unescaped, as in HF. Render
/// errors report this name with asset line numbers; the generation-annotation
/// rewrite keeps lines intact.
const TEMPLATE_NAME: &str = "chat_template.jinja";

/// Exact text assets shared by directory loading and portable native bundles.
/// The template is stored before rendering adaptations; no chat format is synthesized.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatAssets {
    format_version: u32,
    tokenizer_json: String,
    chat_template: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tokenizer_config_json: Option<String>,
}

/// Read a local `tokenizer.json` (up to 32 MiB) without requiring chat assets.
/// As in [`crate::PretrainedSource::load_text_tokenizer`], the caller owns
/// sequence lengths; saved padding and truncation are disabled.
pub fn load_text_tokenizer(path: impl AsRef<Path>) -> Result<Tokenizer> {
    text_tokenizer(&clumsy_nn::Sidecar::Tokenizer.bytes(path)?)
}

/// Caller-owned sequence lengths, independent of truncation/padding saved by HF.
pub(crate) fn text_tokenizer(json: &[u8]) -> Result<Tokenizer> {
    let mut tokenizer = Tokenizer::from_bytes(json).map_err(|e| anyhow!("{e}"))?;
    tokenizer.with_truncation(None).map_err(|e| anyhow!("{e}"))?;
    tokenizer.with_padding(None);
    Ok(tokenizer)
}
impl ChatAssets {
    pub(crate) fn text_tokenizer(&self) -> Result<Tokenizer> {
        text_tokenizer(self.tokenizer_json.as_bytes())
    }
    /// Read local assets without acquiring model weights or fetching remote files.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        let tokenizer_config_json = clumsy_nn::Sidecar::TokenizerConfig
            .optional_bytes(directory.join("tokenizer_config.json"))?
            .map(String::from_utf8)
            .transpose()
            .context("loading tokenizer_config.json")?;
        Ok(Self {
            format_version: 1,
            tokenizer_json: clumsy_nn::Sidecar::Tokenizer.text(directory.join("tokenizer.json"))?,
            chat_template: fs::read_to_string(directory.join("chat_template.jinja"))
                .context("loading chat_template.jinja")?,
            tokenizer_config_json,
        })
    }
    pub(crate) fn from_archive(source: &clumsy_nn::SourceArchive<'_>) -> Result<Option<Self>> {
        source
            .saved_state()?
            .metadata
            .get(CHAT_METADATA_KEY)
            .map(|json| {
                let assets: Self = serde_json::from_str(json).context("parse embedded chat assets")?;
                assets.validate_version()?;
                Ok(assets)
            })
            .transpose()
    }
    fn validate_version(&self) -> Result<()> {
        ensure!(
            self.format_version == 1,
            "unsupported chat assets version {}",
            self.format_version
        );
        Ok(())
    }
}

pub const THINK_END: &str = "</think>";

/// Builds from local or embedded assets and compiles the template once; does not
/// fetch tokenizers or synthesize a chat format.
#[derive(Clone)]
pub struct ChatTokenizer {
    tokenizer: Arc<Tokenizer>,
    environment: Environment<'static>,
    think_end: std::sync::OnceLock<Result<Arc<[U24]>, Box<str>>>,
}
impl ChatTokenizer {
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        Self::from_assets(&ChatAssets::load(directory)?)
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "chat.load"))]
    pub fn from_assets(assets: &ChatAssets) -> Result<Self> {
        assets.validate_version()?;
        let tokenizer = assets.text_tokenizer().context("loading tokenizer.json")?;
        let template = annotations::for_rendering(&assets.chat_template);
        let mut environment = Environment::new();
        environment.set_trim_blocks(true);
        environment.set_lstrip_blocks(true);
        environment.add_filter("tojson", json::tojson);
        // HF's renderer passes `tools` and `documents` to every template, as none
        // when absent. A render context that supplies either shadows these globals.
        for name in ["tools", "documents"] {
            environment.add_global(name, Value::from(()));
        }
        // HF templates receive the tokenizer's special-token strings, including
        // BOS. Encoding rendered chat must not insert these tokens a second time.
        if let Some(json) = &assets.tokenizer_config_json {
            let config: serde_json::Value = serde_json::from_str(json).context("loading tokenizer_config.json")?;
            for name in [
                "bos_token",
                "eos_token",
                "unk_token",
                "pad_token",
                "sep_token",
                "cls_token",
                "mask_token",
            ] {
                if let Some(token) = config.get(name).filter(|token| !token.is_null()) {
                    let text = token
                        .as_str()
                        .or_else(|| token.get("content").and_then(serde_json::Value::as_str))
                        .with_context(|| format!("invalid {name} in tokenizer_config.json"))?;
                    environment.add_global(name, text.to_owned());
                }
            }
        }
        environment.set_unknown_method_callback(|state, value, method, args| {
            if method == "items" && value.kind() == minijinja::value::ValueKind::Map {
                let (): () = from_args(args)?;
                return state.apply_filter("items", std::slice::from_ref(value));
            }
            if method == "get" && value.kind() == minijinja::value::ValueKind::Map {
                let (key, default): (Value, Option<Value>) = from_args(args)?;
                let item = value.get_item(&key)?;
                return Ok(if item.is_undefined() {
                    default.unwrap_or_else(|| Value::from(()))
                } else {
                    item
                });
            }
            let text = value.as_str().ok_or_else(|| Error::from(ErrorKind::UnknownMethod))?;
            let result = match method {
                "startswith" | "endswith" => {
                    let (part,): (&str,) = from_args(args)?;
                    return Ok(Value::from(if method == "startswith" {
                        text.starts_with(part)
                    } else {
                        text.ends_with(part)
                    }));
                }
                "split" => {
                    if args.first().and_then(Value::as_str) == Some("") {
                        return Err(Error::new(
                            ErrorKind::InvalidOperation,
                            "split separator must not be empty",
                        ));
                    }
                    let args = std::iter::once(value.clone())
                        .chain(args.iter().cloned())
                        .collect::<Vec<_>>();
                    let split = state.apply_filter("split", &args)?;
                    // Indexed access, including negative indices, requires a sized sequence.
                    return Ok(Value::from_iter(split.try_iter()?));
                }
                "replace" => {
                    let (from, to): (&str, &str) = from_args(args)?;
                    text.replace(from, to)
                }
                "rstrip" | "lstrip" => {
                    let (chars,): (Option<&str>,) = from_args(args)?;
                    let matches = |ch: char| chars.map_or_else(|| ch.is_whitespace(), |chars| chars.contains(ch));
                    if method == "rstrip" {
                        text.trim_end_matches(matches)
                    } else {
                        text.trim_start_matches(matches)
                    }
                    .to_owned()
                }
                _ => return Err(Error::from(ErrorKind::UnknownMethod)),
            };
            Ok(Value::from(result))
        });
        environment.add_function("raise_exception", |message: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        // Whitespace, syntax and auto-escape settings are captured when the template
        // is compiled, so any such setter must precede this call.
        environment
            .add_template_owned(TEMPLATE_NAME, template)
            .context("loading chat_template.jinja")?;
        log::debug!("chat_tokenizer_ready vocabulary={}", tokenizer.get_vocab_size(true));
        Ok(Self {
            tokenizer: tokenizer.into(),
            environment,
            think_end: Default::default(),
        })
    }
    /// Resolve the forced reasoning suffix once, without requiring ordinary
    /// chat tokenizers to support thinking when loaded.
    pub fn think_end_tokens(&self) -> Result<Arc<[U24]>> {
        self.think_end
            .get_or_init(|| {
                self.encode(THINK_END)
                    .map(Arc::from)
                    .map_err(|error| error.to_string().into())
            })
            .as_ref()
            .cloned()
            .map_err(|error| anyhow!("{error}"))
    }
    /// Render the checkpoint template, including its assistant generation prefix.
    pub fn render<'a>(
        &self,
        messages: &[Message],
        options: impl Into<ChatOptions<'a>>,
        today: ChatDate,
    ) -> Result<String> {
        self.render_messages(messages, options.into(), today, true)
    }
    /// Render ordered text/image markers without changing the checkpoint's
    /// whitespace or role boundaries. Images are supported only in user turns.
    pub fn render_structured<'a>(
        &self,
        messages: &[StructuredMessageRef<'_>],
        options: impl Into<ChatOptions<'a>>,
        today: ChatDate,
    ) -> Result<String> {
        self.render_structured_context(messages, options.into(), today, true)
    }
    /// Render the same structured conversation without an assistant generation
    /// suffix. A caller may retain this exact token prefix when a template later
    /// rewrites earlier assistant delimiters. Its tokens must still be checked
    /// against the actual generation prompt before creating a checkpoint.
    pub fn render_structured_prefix<'a>(
        &self,
        messages: &[StructuredMessageRef<'_>],
        options: impl Into<ChatOptions<'a>>,
        today: ChatDate,
    ) -> Result<String> {
        self.render_structured_context(messages, options.into(), today, false)
    }
    fn render_structured_context(
        &self,
        messages: &[StructuredMessageRef<'_>],
        options: ChatOptions<'_>,
        today: ChatDate,
        add_generation_prompt: bool,
    ) -> Result<String> {
        for message in messages {
            message.content.validate(message.role)?;
        }
        self.render_messages(messages, options, today, add_generation_prompt)
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "chat.render"))]
    fn render_messages(
        &self,
        messages: &[impl ChatMessage],
        options: ChatOptions<'_>,
        today: ChatDate,
        add_generation_prompt: bool,
    ) -> Result<String> {
        self.render_context(messages, options, today, add_generation_prompt, &[])
    }
    fn render_context(
        &self,
        messages: &[impl ChatMessage],
        options: ChatOptions<'_>,
        today: ChatDate,
        add_generation_prompt: bool,
        tools: &[serde_json::Value],
    ) -> Result<String> {
        log::trace!("chat_render messages={} options={options:?}", messages.len());
        ensure!(!messages.is_empty(), "chat needs at least one message");
        admit_roles(messages.iter().map(ChatMessage::role))?;
        self.render_chat(
            context! {
                messages => messages,
                add_generation_prompt => add_generation_prompt,
                tools => (!tools.is_empty()).then_some(tools),
                ..Value::from_serialize(options)
            },
            today,
        )
    }
    fn render_chat(&self, context: Value, today: ChatDate) -> Result<String> {
        self.render_template(context! {
            today => today,
            strftime_now => Value::from_function(move |format: &str| today.strftime(format)),
            ..context
        })
    }
    /// Render the template compiled at load. Failures stay `minijinja::Error` at
    /// the root of the `anyhow` chain so callers can inspect kind and detail.
    fn render_template(&self, context: Value) -> Result<String> {
        Ok(self.environment.get_template(TEMPLATE_NAME)?.render(context)?)
    }
    /// Render a complete training conversation without an assistant generation
    /// prompt. OpenAI function-argument strings are explicitly converted to the
    /// object values expected by HF templates; unsupported multimodal content
    /// fails instead of being silently discarded. Inference rendering is unchanged.
    pub fn render_training(
        &self,
        example: &clumsy_data_loader::record::ChatExample,
        enable_thinking: bool,
        today: ChatDate,
    ) -> Result<String> {
        self.render_training_context(&training_context(example)?, false, enable_thinking, today)
    }
    pub(crate) fn render_training_context(
        &self,
        context: &serde_json::Value,
        add_generation_prompt: bool,
        enable_thinking: bool,
        today: ChatDate,
    ) -> Result<String> {
        self.render_chat(
            context! {
                add_generation_prompt => add_generation_prompt,
                enable_thinking => enable_thinking,
                ..Value::from_serialize(context)
            },
            today,
        )
    }
    pub(crate) fn raw_tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    /// Render a task processor's own structured context with the same checkpoint
    /// template and extensions used by chat. The processor owns role validation.
    pub(crate) fn render_processor_context(&self, context: &serde_json::Value) -> Result<String> {
        self.render_template(Value::from_serialize(context))
    }
    /// Tokenize only a structured system message, without an assistant suffix.
    /// Non-chat processors use this to measure their checkpoint's prefix.
    pub(crate) fn encode_system_prefix(&self, text: &str) -> Result<Vec<U24>> {
        let rendered = self.render_template(context! {
            messages => [serde_json::json!({"role":"system", "content":[{"type":"text", "text":text}]})],
            add_generation_prompt => false,
        })?;
        self.encode(&rendered)
    }
    /// The rendered template already contains special tokens; do not add more.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "chat.encode"))]
    pub fn encode(&self, text: &str) -> Result<Vec<U24>> {
        log::trace!("chat_encode bytes={}", text.len());
        self.tokenizer
            .encode_fast(text, false)
            .map_err(|error| anyhow!("{error}"))?
            .get_ids()
            .iter()
            .map(|&id| U24::checked(id).with_context(|| format!("token ID {id} exceeds U24 capacity")))
            .collect()
    }
    /// Decode the complete generated token sequence, skipping control tokens.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "chat.decode"))]
    pub fn decode(&self, tokens: &[U24]) -> Result<String> {
        log::trace!("chat_decode tokens={}", tokens.len());
        let tokens = tokens.iter().map(|id| id.get()).collect::<Vec<_>>();
        self.tokenizer.decode(&tokens, true).map_err(|error| anyhow!("{error}"))
    }
    /// Incremental text with tokenizer-owned UTF-8 and spacing state. Control
    /// tokens may emit no text. At completion, reconcile against decode() since
    /// the upstream stream intentionally buffers incomplete character sequences.
    pub fn stream_decoder(&self) -> ChatStreamDecoder {
        ChatStreamDecoder {
            tokenizer: self.tokenizer.clone(),
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
        }
    }
}

/// Cloneable incremental decoding cursor, including an incomplete UTF-8 suffix.
/// A checkpoint of this value resumes without replaying or repeating emitted text.
#[derive(Clone)]
pub struct ChatStreamDecoder {
    tokenizer: Arc<Tokenizer>,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}
impl ChatStreamDecoder {
    pub fn push(&mut self, token: U24) -> Result<Option<String>> {
        tokenizers::tokenizer::step_decode_stream(
            &self.tokenizer,
            vec![token.get()],
            true,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
        .map_err(|error| anyhow!("{error}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_decode_preserves_utf8_spaces_specials_and_final_partial_bytes() -> Result<()> {
        let vocab = ["[UNK]", "<0xF0>", "<0x9F>", "<0x98>", "<0x80>", "<0x20>", "hi", "</s>"]
            .into_iter()
            .enumerate()
            .map(|(id, text)| (text.to_owned(), id as u32))
            .collect();
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let mut raw = Tokenizer::new(model);
        raw.with_decoder(Some(tokenizers::decoders::byte_fallback::ByteFallback::default()));
        raw.add_special_tokens(&[tokenizers::AddedToken::from("</s>", true)]);
        let tokenizer = ChatTokenizer {
            tokenizer: raw.into(),
            environment: Environment::new(),
            think_end: Default::default(),
        };
        for (ids, expected) in [
            (vec![1, 2, 3, 4, 5, 6, 7], "😀 hi"),
            (vec![1, 2], "��"),
            (vec![6, 5, 1, 2, 3, 4, 7], "hi 😀"),
        ] {
            let tokens = ids.into_iter().map(U24::new).collect::<Vec<_>>();
            let mut decode = tokenizer.stream_decoder();
            let mut emitted = String::new();
            for &token in &tokens {
                if let Some(delta) = decode.push(token)? {
                    emitted.push_str(&delta);
                }
            }
            for boundary in 0..tokens.len() {
                let mut cursor = tokenizer.stream_decoder();
                for &token in &tokens[..boundary] {
                    cursor.push(token)?;
                }
                let mut restored = cursor.clone();
                for &token in &tokens[boundary..] {
                    assert_eq!(cursor.push(token)?, restored.push(token)?);
                }
            }
            let complete = tokenizer.decode(&tokens)?;
            assert_eq!(complete, expected);
            emitted.push_str(
                complete
                    .strip_prefix(&emitted)
                    .expect("incremental decoder changed an emitted prefix"),
            );
            assert_eq!(emitted, complete);
        }
        Ok(())
    }

    /// Build through the production constructor around an empty word-level tokenizer.
    fn templated(template: &str) -> Result<ChatTokenizer> {
        ChatTokenizer::from_assets(&ChatAssets {
            format_version: 1,
            tokenizer_json: Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default())
                .to_string(false)
                .map_err(|error| anyhow!("{error}"))?,
            chat_template: template.into(),
            tokenizer_config_json: None,
        })
    }

    #[test]
    fn borrowed_messages_preserve_rendering_and_role_validation() -> Result<()> {
        let tokenizer =
            templated("{% for message in messages %}{{ message.role }}:{{ message.content }}\n{% endfor %}")?;
        let owned = [
            Message {
                role: Role::System,
                content: "quote \" and ก😀".into(),
            },
            Message {
                role: Role::User,
                content: "line\nnext".into(),
            },
        ];
        let mut borrowed = owned.each_ref().map(|message| StructuredMessageRef {
            role: message.role,
            content: ContentRef::Text(&message.content),
        });
        assert_eq!(
            tokenizer.render(&owned, false, "14 November 2026".parse()?)?,
            tokenizer.render_structured(&borrowed, false, "14 November 2026".parse()?)?
        );
        borrowed.reverse();
        assert!(
            tokenizer
                .render_structured(&borrowed, false, "14 November 2026".parse()?)
                .is_err()
        );
        assert!(
            tokenizer
                .render_structured(&[], false, "14 November 2026".parse()?)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn generation_annotations_are_tags_not_literal_text() -> Result<()> {
        let tokenizer = templated(concat!(
            "{#} {% raw %} #}{%generation%}A{%+\tendgeneration +%}",
            "{% raw %}{% generation %}{% endraw %}",
            "{{ \"{% endgeneration %}\" }}",
            "{% set literal = '%} {% generation %}' %}{{ literal }}",
            "{# {% generation %} #}"
        ))?;
        let message = StructuredMessageRef {
            role: Role::User,
            content: ContentRef::Text("hello"),
        };
        assert_eq!(
            tokenizer.render_structured(&[message], false, "14 November 2026".parse()?)?,
            "A{% generation %}{% endgeneration %}%} {% generation %}"
        );
        Ok(())
    }

    #[test]
    fn embedded_text_tokenizer_does_not_truncate_or_pad() -> Result<()> {
        let mut raw = Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
        raw.with_truncation(Some(Default::default()))
            .map_err(|e| anyhow!("{e}"))?;
        raw.with_padding(Some(Default::default()));
        let assets = ChatAssets {
            format_version: 1,
            tokenizer_json: raw.to_string(false).map_err(|e| anyhow!("{e}"))?,
            chat_template: String::new(),
            tokenizer_config_json: None,
        };
        let text = assets.text_tokenizer()?;
        assert!(text.get_truncation().is_none() && text.get_padding().is_none());
        Ok(())
    }

    #[test]
    fn trimmed_generation_annotations_preserve_whitespace() -> Result<()> {
        let raw = Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
        for (open, close, expected) in [
            ("{%", "%}", "A \n B \n C"),
            ("{%-", "%}", "A B C"),
            ("{%", "-%}", "A \nB \nC"),
            ("{%-", "-%}", "ABC"),
        ] {
            let assets = ChatAssets {
                format_version: 1,
                tokenizer_json: raw.to_string(false).unwrap(),
                chat_template: format!("A \n{open} generation {close}\n B \n{open} endgeneration {close}\n C"),
                tokenizer_config_json: None,
            };
            let tokenizer = ChatTokenizer::from_assets(&assets)?;
            let messages = [Message {
                role: Role::User,
                content: "question".into(),
            }];
            assert_eq!(
                tokenizer.render(&messages, false, "25 November 2026".parse()?)?,
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn structured_renderers_report_the_same_typed_content_errors() -> Result<()> {
        let tokenizer = templated("{{ messages|length }}")?;
        let date = "25 November 2026".parse()?;
        for (parts, error) in [
            (vec![], ContentError::EmptyParts),
            (vec![ContentPartRef::Image], ContentError::ImageRole),
        ] {
            let message = StructuredMessageRef {
                role: Role::Assistant,
                content: ContentRef::Parts(parts),
            };
            let plain = tokenizer
                .render_structured(std::slice::from_ref(&message), false, date)
                .unwrap_err();
            let tools = tokenizer
                .render_with_tools(
                    &[tools::ToolMessageRef {
                        message,
                        reasoning_content: None,
                        tool_calls: vec![],
                        tool_call_id: None,
                    }],
                    &[],
                    false,
                    date,
                )
                .unwrap_err();
            for failure in [plain, tools] {
                assert_eq!(failure.downcast_ref::<ContentError>(), Some(&error));
            }
        }
        Ok(())
    }

    #[test]
    fn native_effort_is_shared_by_all_inference_renderers_and_absence_stays_undefined() -> Result<()> {
        let tokenizer = templated(concat!(
            "{{ enable_thinking }}:",
            "{% if reasoning_effort is defined %}{{ reasoning_effort }}{% else %}default{% endif %}:",
            "{% if add_generation_prompt %}generate{% else %}prefix{% endif %}"
        ))?;
        let messages = [Message {
            role: Role::User,
            content: "question".into(),
        }];
        let structured = [StructuredMessageRef {
            role: Role::User,
            content: ContentRef::Text("question"),
        }];
        let tools = [tools::ToolMessageRef {
            message: structured[0].clone(),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
        }];
        let date = "25 November 2026".parse()?;
        assert_eq!(tokenizer.render(&messages, true, date)?, "true:default:generate");
        assert_eq!(tokenizer.render(&messages, false, date)?, "false:default:generate");
        for level in ["low", "high"] {
            let options = ChatOptions {
                enable_thinking: true,
                reasoning_effort: Some(level),
            };
            let expected = format!("true:{level}:generate");
            assert_eq!(tokenizer.render(&messages, options, date)?, expected);
            assert_eq!(tokenizer.render_structured(&structured, options, date)?, expected);
            assert_eq!(tokenizer.render_with_tools(&tools, &[], options, date)?, expected);
            assert_eq!(
                tokenizer.render_with_tools(&tools, &[serde_json::json!({"type":"function"})], options, date)?,
                expected
            );
            assert_eq!(
                tokenizer.render_structured_prefix(&structured, options, date)?,
                format!("true:{level}:prefix")
            );
        }
        Ok(())
    }

    #[test]
    fn structured_history_prefix_preserves_template_canonicalization() -> Result<()> {
        let tokenizer = templated(concat!(
            "{% for message in messages %}{{ message.role }}:",
            "{% if message.content is string %}{{ message.content|trim }}",
            "{% else %}{% for part in message.content %}",
            "{% if part.type == 'image' %}[image]{% else %}{{ part.text }}{% endif %}",
            "{% endfor %}{% endif %}\n{% endfor %}",
            "{% if add_generation_prompt %}assistant:<think></think>\n{% endif %}"
        ))?;
        let image = StructuredMessageRef {
            role: Role::User,
            content: ContentRef::Parts(vec![ContentPartRef::Image, ContentPartRef::Text { text: "describe" }]),
        };
        let date = "22 November 2026".parse()?;
        let prefix = tokenizer.render_structured_prefix(std::slice::from_ref(&image), false, date)?;
        let initial = tokenizer.render_structured(std::slice::from_ref(&image), false, date)?;
        assert_eq!(prefix, "user:[image]describe");
        assert_eq!(initial, "user:[image]describeassistant:<think></think>\n");
        let messages = [
            image,
            StructuredMessageRef {
                role: Role::Assistant,
                content: ContentRef::Text(" answer\n"),
            },
            StructuredMessageRef {
                role: Role::User,
                content: ContentRef::Text("follow up"),
            },
        ];
        let next = tokenizer.render_structured(&messages, false, date)?;
        assert!(next.starts_with(&prefix));
        assert!(!next.starts_with(&initial));
        assert_eq!(
            tokenizer.render_structured_prefix(&messages, false, date)?,
            "user:[image]describeassistant:answeruser:follow up"
        );
        Ok(())
    }

    #[test]
    fn tokenizer_boundary_preserves_u24_ids_and_rejects_overflow() -> Result<()> {
        let vocab = [
            ("[UNK]".to_owned(), 0),
            ("word".to_owned(), 65536),
            ("overflow".to_owned(), U24::MAX + 1),
        ]
        .into_iter()
        .collect();
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".into())
            .build()
            .map_err(|error| anyhow!("{error}"))?;
        let tokenizer = ChatTokenizer {
            tokenizer: Tokenizer::new(model).into(),
            environment: Environment::new(),
            think_end: Default::default(),
        };
        let tokens = tokenizer.encode("word")?;
        assert_eq!(tokens, [U24::new(65536)]);
        assert_eq!(tokenizer.decode(&tokens)?, "word");
        assert!(tokenizer.encode("overflow").is_err());
        Ok(())
    }
}
