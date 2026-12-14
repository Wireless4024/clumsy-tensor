//! Model-independent training records and explicit chat-template conversion.
//!
//! JSON input accepts exactly one of `text`, `messages`, or the string
//! `prompt`/`completion` pair. Unknown fields survive in extension maps.
//! Public typed records validate their structure when read and serialized,
//! including edits made through their public fields.
//! Reading a conversation does not select a loss policy or promise that a
//! particular model can render its roles, tools, or content parts.

use serde::{
    Deserialize,
    Deserializer,
    Serialize,
    Serializer,
    de::{
        MapAccess,
        SeqAccess,
        Visitor,
    },
    ser::SerializeMap,
};
use serde_json::{
    Map,
    Value,
};
use std::{
    error::Error,
    fmt,
};

/// Additional JSON fields retained alongside the typed record fields.
pub type Extensions = Map<String, Value>;

/// Writes a JSON value with primitive numbers. `serde_json::Value` serializes
/// its numbers as a private struct when the `arbitrary_precision` feature is
/// unified into the build, which other serializers such as `simd_json` emit as
/// an object; this keeps the wire form primitive either way. Only a `-0` literal
/// parsed by `serde_json` itself differs (`0` with the feature, `-0.0` without);
/// the loader's simd_json reader yields `0` either way.
struct Portable<'a>(&'a Value);
impl Serialize for Portable<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Value::Null => serializer.serialize_unit(),
            Value::Bool(value) => serializer.serialize_bool(*value),
            Value::Number(number) => {
                if let Some(value) = number.as_u64() {
                    serializer.serialize_u64(value)
                } else if let Some(value) = number.as_i64() {
                    serializer.serialize_i64(value)
                } else if let Some(value) = number.as_f64() {
                    serializer.serialize_f64(value)
                } else {
                    Err(serde::ser::Error::custom("JSON number outside u64, i64 and f64"))
                }
            }
            Value::String(value) => serializer.serialize_str(value),
            Value::Array(values) => serializer.collect_seq(values.iter().map(Portable)),
            Value::Object(fields) => serializer.collect_map(fields.iter().map(|(key, value)| (key, Portable(value)))),
        }
    }
}
fn portable_values<S: Serializer>(values: &[Value], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(values.iter().map(Portable))
}

/// A supported training record. Each variant retains its original JSON family.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "RecordValue")]
pub enum TrainingRecord {
    Text {
        text: String,
        extra: Extensions,
    },
    Conversation(ChatExample),
    PromptCompletion {
        prompt: String,
        completion: String,
        extra: Extensions,
    },
}

impl TrainingRecord {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            extra: Extensions::new(),
        }
    }

    pub fn conversation(example: ChatExample) -> Self {
        Self::Conversation(example)
    }

    pub fn prompt_completion(prompt: impl Into<String>, completion: impl Into<String>) -> Self {
        Self::PromptCompletion {
            prompt: prompt.into(),
            completion: completion.into(),
            extra: Extensions::new(),
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text { text, .. } => Some(text),
            _ => None,
        }
    }

    pub fn as_chat(&self) -> Option<&ChatExample> {
        match self {
            Self::Conversation(example) => Some(example),
            _ => None,
        }
    }

    pub fn as_prompt_completion(&self) -> Option<(&str, &str)> {
        match self {
            Self::PromptCompletion { prompt, completion, .. } => Some((prompt, completion)),
            _ => None,
        }
    }

    pub fn extensions(&self) -> &Extensions {
        match self {
            Self::Text { extra, .. } | Self::PromptCompletion { extra, .. } => extra,
            Self::Conversation(example) => &example.extra,
        }
    }

    /// Validate wire structure, independently of model and loss capabilities.
    pub fn validate(&self) -> Result<(), RecordError> {
        match self {
            Self::Text { extra, .. } | Self::PromptCompletion { extra, .. } => {
                reject_reserved(extra, RECORD_FIELDS, "$")
            }
            Self::Conversation(example) => example.validate(),
        }
    }
}

impl TryFrom<Value> for TrainingRecord {
    type Error = RecordError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let mut fields = object(value, "$")?;
        let text = fields.contains_key("text");
        let conversation = fields.contains_key("messages");
        let prompt_completion = fields.contains_key("prompt") || fields.contains_key("completion");
        let families = usize::from(text) + usize::from(conversation) + usize::from(prompt_completion);
        if families != 1 {
            return Err(RecordError::new(
                "$",
                if families == 0 {
                    "expected text, messages, or a string prompt/completion pair"
                } else {
                    "ambiguous training record: expected exactly one of text, messages, or prompt/completion"
                },
            ));
        }
        let record = if text {
            Self::Text {
                text: required(&mut fields, "text", "$")?,
                extra: fields,
            }
        } else if conversation {
            Self::Conversation(ChatExample::try_from(Value::Object(fields))?)
        } else {
            Self::PromptCompletion {
                prompt: required(&mut fields, "prompt", "$")?,
                completion: required(&mut fields, "completion", "$")?,
                extra: fields,
            }
        };
        record.validate()?;
        Ok(record)
    }
}

impl Serialize for TrainingRecord {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate().map_err(serde::ser::Error::custom)?;
        match self {
            Self::Conversation(example) => example.serialize(serializer),
            Self::Text { text, extra } => {
                let mut map = serializer.serialize_map(Some(1 + extra.len()))?;
                map.serialize_entry("text", text)?;
                for (key, value) in extra {
                    map.serialize_entry(key, &Portable(value))?;
                }
                map.end()
            }
            Self::PromptCompletion {
                prompt,
                completion,
                extra,
            } => {
                let mut map = serializer.serialize_map(Some(2 + extra.len()))?;
                map.serialize_entry("prompt", prompt)?;
                map.serialize_entry("completion", completion)?;
                for (key, value) in extra {
                    map.serialize_entry(key, &Portable(value))?;
                }
                map.end()
            }
        }
    }
}

/// A conversation in the OpenAI-style text/function-tool wire format.
///
/// This type retains opaque content parts and extension fields. Model support
/// is checked separately, including by [`Self::to_hf_template`]. No minimum
/// example count, final assistant turn, or hosted-model token limit is imposed.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "RecordValue")]
pub struct ChatExample {
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Vec<ToolDefinition>>,
    pub parallel_tool_calls: Option<bool>,
    pub extra: Extensions,
}

impl ChatExample {
    pub fn new(messages: Vec<ChatMessage>) -> Self {
        Self {
            messages,
            tools: None,
            parallel_tool_calls: None,
            extra: Extensions::new(),
        }
    }

    pub fn validate(&self) -> Result<(), RecordError> {
        reject_reserved(&self.extra, CHAT_FIELDS, "$")?;
        if self.messages.is_empty() {
            return Err(RecordError::new("$.messages", "expected at least one message"));
        }
        for (index, message) in self.messages.iter().enumerate() {
            message.validate_at(&format!("$.messages[{index}]"))?;
        }
        if let Some(tools) = &self.tools {
            for (index, tool) in tools.iter().enumerate() {
                tool.validate_at(&format!("$.tools[{index}]"))?;
            }
        }
        Ok(())
    }

    /// Convert to arguments for a text/function-tool Hugging Face chat template.
    ///
    /// The result is an object containing `messages` and any `tools`,
    /// `parallel_tool_calls`, and extension fields. Function argument strings
    /// are parsed with simd-json and must contain JSON objects. Text-only
    /// content parts are concatenated without inserting separators; a part
    /// with another type or additional fields is rejected. Missing/null
    /// assistant content is omitted for templates that do not handle null.
    /// Message weights and all other retained fields remain available.
    ///
    /// This conversion neither applies a template nor creates a loss mask.
    /// The original record, including each exact argument string, is unchanged.
    pub fn to_hf_template(&self) -> Result<Value, TemplateConversionError> {
        self.validate().map_err(TemplateConversionError::InvalidRecord)?;
        let mut value =
            serde_json::to_value(self).map_err(|error| TemplateConversionError::Serialization(error.to_string()))?;
        let messages = value["messages"]
            .as_array_mut()
            .expect("a serialized ChatExample has a messages array");
        let mut buffers = simd_json::Buffers::default();
        for (message_index, (message, output)) in self.messages.iter().zip(messages).enumerate() {
            let output = output.as_object_mut().expect("a serialized ChatMessage is an object");
            match &message.content {
                None | Some(Content::Null) => {
                    output.remove("content");
                }
                Some(Content::Text(_)) => {}
                Some(Content::Parts(parts)) => {
                    let mut text = String::new();
                    for (part_index, part) in parts.iter().enumerate() {
                        let path = format!("$.messages[{message_index}].content[{part_index}]");
                        let part = part.as_object().expect("validated content parts are objects");
                        let kind = part["type"].as_str().expect("validated content parts have a type");
                        if kind != "text" {
                            return Err(TemplateConversionError::UnsupportedContent {
                                path,
                                kind: kind.to_owned(),
                            });
                        }
                        if let Some(field) = part.keys().find(|key| !matches!(key.as_str(), "type" | "text")) {
                            return Err(TemplateConversionError::UnsupportedContentField {
                                path: field_path(&path, field),
                            });
                        }
                        text.push_str(part["text"].as_str().expect("validated text parts contain strings"));
                    }
                    output.insert("content".into(), Value::String(text));
                }
            }
            if let Some(calls) = &message.tool_calls {
                let outputs = output
                    .get_mut("tool_calls")
                    .expect("serialized tool calls are present")
                    .as_array_mut()
                    .expect("serialized tool calls are an array");
                for (call_index, (call, output)) in calls.iter().zip(outputs).enumerate() {
                    let path = format!("$.messages[{message_index}].tool_calls[{call_index}].function.arguments");
                    let mut bytes = call.function.arguments.as_bytes().to_vec();
                    let arguments: RecordValue = simd_json::serde::from_slice_with_buffers(&mut bytes, &mut buffers)
                        .map_err(|error| TemplateConversionError::InvalidToolArguments {
                            path: path.clone(),
                            reason: error.to_string(),
                        })?;
                    if !arguments.0.is_object() {
                        return Err(TemplateConversionError::InvalidToolArguments {
                            path,
                            reason: "expected a JSON object".into(),
                        });
                    }
                    output["function"]["arguments"] = arguments.0;
                }
            }
        }
        Ok(value)
    }
}

impl TryFrom<Value> for ChatExample {
    type Error = RecordError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let mut fields = object(value, "$")?;
        let example = Self {
            messages: required_records(&mut fields, "messages", "$")?,
            tools: optional_records(&mut fields, "tools", "$")?,
            parallel_tool_calls: optional(&mut fields, "parallel_tool_calls", "$")?,
            extra: fields,
        };
        example.validate()?;
        Ok(example)
    }
}

impl Serialize for ChatExample {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate().map_err(serde::ser::Error::custom)?;
        let fields = 1 + usize::from(self.tools.is_some()) + usize::from(self.parallel_tool_calls.is_some());
        let mut map = serializer.serialize_map(Some(fields + self.extra.len()))?;
        map.serialize_entry("messages", &self.messages)?;
        if let Some(tools) = &self.tools {
            map.serialize_entry("tools", tools)?;
        }
        if let Some(parallel_tool_calls) = self.parallel_tool_calls {
            map.serialize_entry("parallel_tool_calls", &parallel_tool_calls)?;
        }
        for (key, value) in &self.extra {
            map.serialize_entry(key, &Portable(value))?;
        }
        map.end()
    }
}

/// Message roles accepted by the modern conversation wire format.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Developer => "developer",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// Content retains the difference between a string, parts, and explicit null.
/// Omitted content is represented by `ChatMessage::content == None`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(#[serde(serialize_with = "portable_values")] Vec<Value>),
    Null,
}

impl Content {
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            _ => None,
        }
    }

    fn validate_at(&self, path: &str) -> Result<(), RecordError> {
        if let Self::Parts(parts) = self {
            if parts.is_empty() {
                return Err(RecordError::new(path, "content parts must not be empty"));
            }
            for (index, part) in parts.iter().enumerate() {
                let path = format!("{path}[{index}]");
                let part = part
                    .as_object()
                    .ok_or_else(|| RecordError::new(&path, "expected a content-part object"))?;
                let kind = part
                    .get("type")
                    .and_then(Value::as_str)
                    .filter(|kind| !kind.is_empty())
                    .ok_or_else(|| RecordError::new(field_path(&path, "type"), "expected a non-empty string"))?;
                if kind == "text" && !part.get("text").is_some_and(Value::is_string) {
                    return Err(RecordError::new(field_path(&path, "text"), "expected a string"));
                }
            }
        }
        Ok(())
    }
}

impl From<String> for Content {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for Content {
    fn from(value: &str) -> Self {
        Self::Text(value.to_owned())
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "RecordValue")]
pub struct ChatMessage {
    pub role: Role,
    pub content: Option<Content>,
    pub name: Option<String>,
    pub weight: Option<u8>,
    pub tool_calls: Option<Vec<ToolCall>>,
    pub tool_call_id: Option<String>,
    pub extra: Extensions,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<Content>) -> Self {
        Self {
            role,
            content: Some(content.into()),
            name: None,
            weight: None,
            tool_calls: None,
            tool_call_id: None,
            extra: Extensions::new(),
        }
    }

    pub fn assistant_tool_calls(calls: Vec<ToolCall>) -> Self {
        Self {
            content: None,
            tool_calls: Some(calls),
            ..Self::new(Role::Assistant, Content::Null)
        }
    }

    pub fn tool_result(id: impl Into<String>, content: impl Into<Content>) -> Self {
        Self {
            tool_call_id: Some(id.into()),
            ..Self::new(Role::Tool, content)
        }
    }

    pub fn with_weight(mut self, weight: u8) -> Result<Self, RecordError> {
        self.weight = Some(weight);
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), RecordError> {
        self.validate_at("$")
    }

    fn validate_at(&self, path: &str) -> Result<(), RecordError> {
        reject_reserved(&self.extra, MESSAGE_FIELDS, path)?;
        if let Some(weight) = self.weight
            && (self.role != Role::Assistant || weight > 1)
        {
            return Err(RecordError::new(
                field_path(path, "weight"),
                "weight must be 0 or 1 and is only valid on assistant messages",
            ));
        }
        if let Some(calls) = &self.tool_calls {
            if self.role != Role::Assistant || calls.is_empty() {
                return Err(RecordError::new(
                    field_path(path, "tool_calls"),
                    "tool_calls must be a non-empty array on an assistant message",
                ));
            }
            for (index, call) in calls.iter().enumerate() {
                call.validate_at(&format!("{path}.tool_calls[{index}]"))?;
            }
        }
        match self.role {
            Role::Tool => {
                if self.tool_call_id.as_deref().is_none_or(str::is_empty) {
                    return Err(RecordError::new(
                        field_path(path, "tool_call_id"),
                        "tool messages require a non-empty tool_call_id",
                    ));
                }
                if self.name.is_some() {
                    return Err(RecordError::new(
                        field_path(path, "name"),
                        "name is not a tool-message field",
                    ));
                }
            }
            _ if self.tool_call_id.is_some() => {
                return Err(RecordError::new(
                    field_path(path, "tool_call_id"),
                    "tool_call_id is only valid on tool messages",
                ));
            }
            _ => {}
        }
        match &self.content {
            None | Some(Content::Null) if self.role == Role::Assistant && self.tool_calls.is_some() => {}
            None | Some(Content::Null) => {
                return Err(RecordError::new(
                    field_path(path, "content"),
                    "content may be omitted or null only on an assistant message with tool calls",
                ));
            }
            Some(content) => content.validate_at(&field_path(path, "content"))?,
        }
        Ok(())
    }
}

impl TryFrom<Value> for ChatMessage {
    type Error = RecordError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let mut fields = object(value, "$")?;
        // Read content directly: Option<T>'s ordinary JSON decoding would erase
        // the distinction between omitted content and an explicit null.
        let content = fields
            .remove("content")
            .map(|value| decode(value, "$.content"))
            .transpose()?;
        let message = Self {
            role: required(&mut fields, "role", "$")?,
            content,
            name: optional(&mut fields, "name", "$")?,
            weight: optional(&mut fields, "weight", "$")?,
            tool_calls: optional_records(&mut fields, "tool_calls", "$")?,
            tool_call_id: optional(&mut fields, "tool_call_id", "$")?,
            extra: fields,
        };
        message.validate()?;
        Ok(message)
    }
}

impl Serialize for ChatMessage {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate().map_err(serde::ser::Error::custom)?;
        let fields = 1
            + usize::from(self.content.is_some())
            + usize::from(self.name.is_some())
            + usize::from(self.weight.is_some())
            + usize::from(self.tool_calls.is_some())
            + usize::from(self.tool_call_id.is_some());
        let mut map = serializer.serialize_map(Some(fields + self.extra.len()))?;
        map.serialize_entry("role", &self.role)?;
        if let Some(content) = &self.content {
            map.serialize_entry("content", content)?;
        }
        if let Some(name) = &self.name {
            map.serialize_entry("name", name)?;
        }
        if let Some(weight) = self.weight {
            map.serialize_entry("weight", &weight)?;
        }
        if let Some(tool_calls) = &self.tool_calls {
            map.serialize_entry("tool_calls", tool_calls)?;
        }
        if let Some(tool_call_id) = &self.tool_call_id {
            map.serialize_entry("tool_call_id", tool_call_id)?;
        }
        for (key, value) in &self.extra {
            map.serialize_entry(key, &Portable(value))?;
        }
        map.end()
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "RecordValue")]
pub struct ToolCall {
    pub id: String,
    kind: FunctionKind,
    pub function: FunctionCall,
    pub extra: Extensions,
}

impl ToolCall {
    pub fn function(id: impl Into<String>, name: impl Into<String>, arguments: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind: FunctionKind::Function,
            function: FunctionCall {
                name: name.into(),
                arguments: arguments.into(),
                extra: Extensions::new(),
            },
            extra: Extensions::new(),
        }
    }

    fn validate_at(&self, path: &str) -> Result<(), RecordError> {
        reject_reserved(&self.extra, &["id", "type", "function"], path)?;
        non_empty(&self.id, &field_path(path, "id"))?;
        self.function.validate_at(&field_path(path, "function"))
    }
}

impl TryFrom<Value> for ToolCall {
    type Error = RecordError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let mut fields = object(value, "$")?;
        let call = Self {
            id: required(&mut fields, "id", "$")?,
            kind: required(&mut fields, "type", "$")?,
            function: required_record(&mut fields, "function", "$")?,
            extra: fields,
        };
        call.validate_at("$")?;
        Ok(call)
    }
}

impl Serialize for ToolCall {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate_at("$").map_err(serde::ser::Error::custom)?;
        let mut map = serializer.serialize_map(Some(3 + self.extra.len()))?;
        map.serialize_entry("id", &self.id)?;
        map.serialize_entry("type", &self.kind)?;
        map.serialize_entry("function", &self.function)?;
        for (key, value) in &self.extra {
            map.serialize_entry(key, &Portable(value))?;
        }
        map.end()
    }
}

/// Function arguments stay as their original JSON-encoded string on the wire.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "RecordValue")]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
    pub extra: Extensions,
}

impl FunctionCall {
    fn validate_at(&self, path: &str) -> Result<(), RecordError> {
        reject_reserved(&self.extra, &["name", "arguments"], path)?;
        non_empty(&self.name, &field_path(path, "name"))
    }
}

impl TryFrom<Value> for FunctionCall {
    type Error = RecordError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let mut fields = object(value, "$")?;
        let function = Self {
            name: required(&mut fields, "name", "$")?,
            arguments: required(&mut fields, "arguments", "$")?,
            extra: fields,
        };
        function.validate_at("$")?;
        Ok(function)
    }
}

impl Serialize for FunctionCall {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate_at("$").map_err(serde::ser::Error::custom)?;
        let mut map = serializer.serialize_map(Some(2 + self.extra.len()))?;
        map.serialize_entry("name", &self.name)?;
        map.serialize_entry("arguments", &self.arguments)?;
        for (key, value) in &self.extra {
            map.serialize_entry(key, &Portable(value))?;
        }
        map.end()
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "RecordValue")]
pub struct ToolDefinition {
    kind: FunctionKind,
    pub function: FunctionDefinition,
    pub extra: Extensions,
}

impl ToolDefinition {
    pub fn function(name: impl Into<String>, parameters: Value) -> Self {
        Self {
            kind: FunctionKind::Function,
            function: FunctionDefinition {
                name: name.into(),
                description: None,
                parameters: Some(parameters),
                strict: None,
                extra: Extensions::new(),
            },
            extra: Extensions::new(),
        }
    }

    fn validate_at(&self, path: &str) -> Result<(), RecordError> {
        reject_reserved(&self.extra, &["type", "function"], path)?;
        self.function.validate_at(&field_path(path, "function"))
    }
}

impl TryFrom<Value> for ToolDefinition {
    type Error = RecordError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let mut fields = object(value, "$")?;
        let tool = Self {
            kind: required(&mut fields, "type", "$")?,
            function: required_record(&mut fields, "function", "$")?,
            extra: fields,
        };
        tool.validate_at("$")?;
        Ok(tool)
    }
}

impl Serialize for ToolDefinition {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate_at("$").map_err(serde::ser::Error::custom)?;
        let mut map = serializer.serialize_map(Some(2 + self.extra.len()))?;
        map.serialize_entry("type", &self.kind)?;
        map.serialize_entry("function", &self.function)?;
        for (key, value) in &self.extra {
            map.serialize_entry(key, &Portable(value))?;
        }
        map.end()
    }
}

/// Function schemas retain arbitrary nested JSON Schema properties.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "RecordValue")]
pub struct FunctionDefinition {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<Value>,
    pub strict: Option<bool>,
    pub extra: Extensions,
}

impl FunctionDefinition {
    fn validate_at(&self, path: &str) -> Result<(), RecordError> {
        reject_reserved(&self.extra, &["name", "description", "parameters", "strict"], path)?;
        non_empty(&self.name, &field_path(path, "name"))?;
        if self.parameters.as_ref().is_some_and(|value| !value.is_object()) {
            return Err(RecordError::new(
                field_path(path, "parameters"),
                "expected a JSON Schema object",
            ));
        }
        Ok(())
    }
}

impl TryFrom<Value> for FunctionDefinition {
    type Error = RecordError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let mut fields = object(value, "$")?;
        let function = Self {
            name: required(&mut fields, "name", "$")?,
            description: optional(&mut fields, "description", "$")?,
            parameters: optional(&mut fields, "parameters", "$")?,
            strict: optional(&mut fields, "strict", "$")?,
            extra: fields,
        };
        function.validate_at("$")?;
        Ok(function)
    }
}

impl Serialize for FunctionDefinition {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate_at("$").map_err(serde::ser::Error::custom)?;
        let fields = 1
            + usize::from(self.description.is_some())
            + usize::from(self.parameters.is_some())
            + usize::from(self.strict.is_some());
        let mut map = serializer.serialize_map(Some(fields + self.extra.len()))?;
        map.serialize_entry("name", &self.name)?;
        if let Some(description) = &self.description {
            map.serialize_entry("description", description)?;
        }
        if let Some(parameters) = &self.parameters {
            map.serialize_entry("parameters", &Portable(parameters))?;
        }
        if let Some(strict) = self.strict {
            map.serialize_entry("strict", &strict)?;
        }
        for (key, value) in &self.extra {
            map.serialize_entry(key, &Portable(value))?;
        }
        map.end()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum FunctionKind {
    Function,
}

/// A raw record does not satisfy the supported wire structure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordError {
    path: String,
    message: String,
}

impl RecordError {
    fn new(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            message: message.into(),
        }
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    fn under(mut self, parent: &str) -> Self {
        self.path = format!("{parent}{}", self.path.strip_prefix('$').unwrap_or(&self.path));
        self
    }
}

impl fmt::Display for RecordError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.path, self.message)
    }
}

impl Error for RecordError {}

/// A record cannot be represented by the supported text/function-tool template
/// input. These errors are separate from JSON and wire-format acceptance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TemplateConversionError {
    InvalidRecord(RecordError),
    UnsupportedContent { path: String, kind: String },
    UnsupportedContentField { path: String },
    InvalidToolArguments { path: String, reason: String },
    Serialization(String),
}

impl fmt::Display for TemplateConversionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRecord(error) => fmt::Display::fmt(error, formatter),
            Self::UnsupportedContent { path, kind } => {
                write!(
                    formatter,
                    "{path}: content type {kind:?} is unsupported by the text chat-template adapter"
                )
            }
            Self::UnsupportedContentField { path } => {
                write!(
                    formatter,
                    "{path}: cannot preserve this content-part field when converting to template text"
                )
            }
            Self::InvalidToolArguments { path, reason } => write!(formatter, "{path}: {reason}"),
            Self::Serialization(reason) => write!(formatter, "serializing chat-template input: {reason}"),
        }
    }
}

impl Error for TemplateConversionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidRecord(error) => Some(error),
            _ => None,
        }
    }
}

const RECORD_FIELDS: &[&str] = &["text", "messages", "prompt", "completion"];
const CHAT_FIELDS: &[&str] = &[
    "text",
    "messages",
    "prompt",
    "completion",
    "tools",
    "parallel_tool_calls",
    "functions",
    "function_call",
];
const MESSAGE_FIELDS: &[&str] = &[
    "role",
    "content",
    "name",
    "weight",
    "tool_calls",
    "tool_call_id",
    "function_call",
];

// A normal JSON value replaces duplicate object keys. Typed records promise
// to preserve extension fields, so ambiguous duplicate keys must fail before
// constructing that value, including inside opaque extensions/content parts.
struct RecordValue(Value);

impl<'de> Deserialize<'de> for RecordValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ValueVisitor;
        impl<'de> Visitor<'de> for ValueVisitor {
            type Value = RecordValue;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON value without duplicate object keys")
            }

            fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(RecordValue(Value::Null))
            }

            fn visit_bool<E: serde::de::Error>(self, value: bool) -> Result<Self::Value, E> {
                Ok(RecordValue(Value::Bool(value)))
            }

            fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Self::Value, E> {
                Ok(RecordValue(Value::Number(value.into())))
            }

            fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Self::Value, E> {
                Ok(RecordValue(Value::Number(value.into())))
            }

            fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Self::Value, E> {
                serde_json::Number::from_f64(value)
                    .map(|number| RecordValue(Value::Number(number)))
                    .ok_or_else(|| E::custom("expected a finite JSON number"))
            }

            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                self.visit_string(value.to_owned())
            }

            fn visit_string<E: serde::de::Error>(self, value: String) -> Result<Self::Value, E> {
                Ok(RecordValue(Value::String(value)))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
                let mut values = Vec::new();
                while let Some(value) = sequence.next_element::<RecordValue>()? {
                    values.push(value.0);
                }
                Ok(RecordValue(Value::Array(values)))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut values = Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    if values.contains_key(&key) {
                        return Err(serde::de::Error::custom(format!("duplicate JSON key {key:?}")));
                    }
                    values.insert(key, map.next_value::<RecordValue>()?.0);
                }
                Ok(RecordValue(Value::Object(values)))
            }
        }
        deserializer.deserialize_any(ValueVisitor)
    }
}

macro_rules! from_record_value {
    ($($record:ty),+ $(,)?) => {
        $(impl TryFrom<RecordValue> for $record {
            type Error = RecordError;

            fn try_from(value: RecordValue) -> Result<Self, Self::Error> {
                Self::try_from(value.0)
            }
        })+
    };
}

from_record_value!(
    TrainingRecord,
    ChatExample,
    ChatMessage,
    ToolCall,
    FunctionCall,
    ToolDefinition,
    FunctionDefinition
);

fn field_path(parent: &str, field: &str) -> String {
    format!("{parent}.{field}")
}

fn object(value: Value, path: &str) -> Result<Extensions, RecordError> {
    match value {
        Value::Object(fields) => Ok(fields),
        _ => Err(RecordError::new(path, "expected an object")),
    }
}

fn decode<T: serde::de::DeserializeOwned>(value: Value, path: &str) -> Result<T, RecordError> {
    // This traverses an already parsed value; all JSON byte parsing belongs to
    // simd-json in the reader or the explicit tool-argument conversion above.
    serde_json::from_value(value).map_err(|error| RecordError::new(path, error.to_string()))
}

fn required<T: serde::de::DeserializeOwned>(
    fields: &mut Extensions,
    field: &str,
    parent: &str,
) -> Result<T, RecordError> {
    let path = field_path(parent, field);
    let value = fields
        .remove(field)
        .ok_or_else(|| RecordError::new(&path, "missing required field"))?;
    decode(value, &path)
}

fn optional<T: serde::de::DeserializeOwned>(
    fields: &mut Extensions,
    field: &str,
    parent: &str,
) -> Result<Option<T>, RecordError> {
    fields
        .remove(field)
        .map(|value| decode(value, &field_path(parent, field)))
        .transpose()
}

fn required_record<T: TryFrom<Value, Error = RecordError>>(
    fields: &mut Extensions,
    field: &str,
    parent: &str,
) -> Result<T, RecordError> {
    let path = field_path(parent, field);
    let value = fields
        .remove(field)
        .ok_or_else(|| RecordError::new(&path, "missing required field"))?;
    T::try_from(value).map_err(|error| error.under(&path))
}

fn records<T: TryFrom<Value, Error = RecordError>>(value: Value, path: &str) -> Result<Vec<T>, RecordError> {
    let Value::Array(values) = value else {
        return Err(RecordError::new(path, "expected an array"));
    };
    values
        .into_iter()
        .enumerate()
        .map(|(index, value)| T::try_from(value).map_err(|error| error.under(&format!("{path}[{index}]"))))
        .collect()
}

fn required_records<T: TryFrom<Value, Error = RecordError>>(
    fields: &mut Extensions,
    field: &str,
    parent: &str,
) -> Result<Vec<T>, RecordError> {
    let path = field_path(parent, field);
    let value = fields
        .remove(field)
        .ok_or_else(|| RecordError::new(&path, "missing required field"))?;
    records(value, &path)
}

fn optional_records<T: TryFrom<Value, Error = RecordError>>(
    fields: &mut Extensions,
    field: &str,
    parent: &str,
) -> Result<Option<Vec<T>>, RecordError> {
    fields
        .remove(field)
        .map(|value| records(value, &field_path(parent, field)))
        .transpose()
}

fn non_empty(value: &str, path: &str) -> Result<(), RecordError> {
    if value.is_empty() {
        Err(RecordError::new(path, "expected a non-empty string"))
    } else {
        Ok(())
    }
}

fn reject_reserved(extra: &Extensions, reserved: &[&str], path: &str) -> Result<(), RecordError> {
    for key in reserved {
        if extra.contains_key(*key) {
            return Err(RecordError::new(
                field_path(path, key),
                "field is reserved by another record family, typed field, or unsupported legacy format",
            ));
        }
    }
    Ok(())
}
