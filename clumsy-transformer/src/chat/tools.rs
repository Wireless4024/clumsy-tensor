//! Template-facing function calls and the Qwen3 XML string-argument grammar.
//!
//! Parsing supplies no execution authority. The application must select an
//! allowed function, validate its schema and budgets, and own call identifiers.
use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize)]
pub struct FunctionRef<'a> {
    pub name: &'a str,
    /// Templates receive an argument object, not a JSON-encoded string.
    pub arguments: &'a serde_json::Value,
}

#[derive(Clone, Debug, Serialize)]
pub struct ToolCallRef<'a> {
    pub id: &'a str,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: FunctionRef<'a>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ToolMessageRef<'a> {
    #[serde(flatten)]
    pub message: StructuredMessageRef<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRef<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<&'a str>,
}

impl ChatTokenizer {
    /// Render explicit function definitions, calls and results through the
    /// checkpoint's actual template. Schema validation belongs to the caller.
    pub fn render_with_tools<'a>(
        &self,
        messages: &[ToolMessageRef<'_>],
        tools: &[serde_json::Value],
        options: impl Into<ChatOptions<'a>>,
        today: ChatDate,
    ) -> Result<String> {
        for message in messages {
            ensure!(
                message.reasoning_content.is_none() || message.message.role == Role::Assistant,
                "only assistants carry reasoning content"
            );
            if let ContentRef::Parts(parts) = &message.message.content {
                ensure!(!parts.is_empty(), "message content parts must not be empty");
                ensure!(
                    message.message.role == Role::User
                        || parts.iter().all(|part| matches!(part, ContentPartRef::Text { .. })),
                    "images are supported only in user messages"
                );
            }
            ensure!(
                message.tool_calls.is_empty() || message.message.role == Role::Assistant,
                "only assistants call tools"
            );
            ensure!(
                message.tool_call_id.is_none() || message.message.role == Role::Tool,
                "only tool results carry tool_call_id"
            );
        }
        self.render_context(messages, options.into(), today, true, tools)
    }

    /// Resolve a complete tokenizer token spelling without guessing numeric IDs.
    pub fn token_id(&self, spelling: &str) -> Option<U24> {
        self.tokenizer.token_to_id(spelling).and_then(U24::checked)
    }

    /// Check the loaded template's declaration/call/result contract. This is a
    /// format probe, independent of model names and exact template bytes.
    pub fn supports_qwen3_tools(&self) -> bool {
        let Some(end) = self.token_id("<|im_end|>") else {
            return false;
        };
        if self.encode("<|im_end|>").ok().as_deref() != Some(&[end]) {
            return false;
        }
        // Inference decoding skips control tokens. The selected wire markers
        // must survive that decoding, including with overridden chat assets.
        for marker in [
            "<tool_call>",
            "</tool_call>",
            "<function=text_artifact>",
            "</function>",
            "<parameter=text>",
            "<parameter=title>",
            "</parameter>",
        ] {
            if self
                .encode(marker)
                .and_then(|tokens| self.decode(&tokens))
                .ok()
                .as_deref()
                != Some(marker)
            {
                return false;
            }
        }
        let arguments = serde_json::json!({"value":"clumsy_argument_probe"});
        let definition = serde_json::json!({"type":"function","function":{
            "name":"clumsy_tool_probe","description":"clumsy_definition_probe",
            "parameters":{"type":"object","properties":{"value":{"type":"string"}},"required":["value"]}
        }});
        let messages = [
            ToolMessageRef {
                reasoning_content: None,
                message: StructuredMessageRef {
                    role: Role::User,
                    content: ContentRef::Text("clumsy_user_probe"),
                },
                tool_calls: vec![],
                tool_call_id: None,
            },
            ToolMessageRef {
                reasoning_content: None,
                message: StructuredMessageRef {
                    role: Role::Assistant,
                    content: ContentRef::Text(""),
                },
                tool_calls: vec![ToolCallRef {
                    id: "clumsy_call_probe",
                    kind: "function",
                    function: FunctionRef {
                        name: "clumsy_tool_probe",
                        arguments: &arguments,
                    },
                }],
                tool_call_id: None,
            },
            ToolMessageRef {
                reasoning_content: None,
                message: StructuredMessageRef {
                    role: Role::Tool,
                    content: ContentRef::Text("clumsy_result_probe"),
                },
                tool_calls: vec![],
                tool_call_id: Some("clumsy_call_probe"),
            },
        ];
        let date = ChatDate::from_ymd(2026, 11, 22).expect("valid probe date");
        let Ok(rendered) = self.render_with_tools(&messages, &[definition], false, date) else {
            return false;
        };
        let Some(function) = rendered.find("<function=clumsy_tool_probe>") else {
            return false;
        };
        let Some(start) = rendered[..function].rfind("<tool_call>") else {
            return false;
        };
        let Some(end) = rendered[function..].find("</tool_call>") else {
            return false;
        };
        let end = function + end + "</tool_call>".len();
        let Ok(Some(calls)) = parse_qwen3_tool_calls(&rendered[start..end], 1) else {
            return false;
        };
        let call = &calls.calls[0];
        rendered.contains("clumsy_definition_probe")
            && call.name == "clumsy_tool_probe"
            && call
                .arguments
                .get("value")
                .is_some_and(|value| value == "clumsy_argument_probe")
            && rendered[end..].trim_start().starts_with("<|im_end|>")
            && rendered.contains("<tool_response>\nclumsy_result_probe\n</tool_response>")
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Qwen3ToolCall {
    pub name: String,
    /// Raw string values. The caller's schema determines their types.
    pub arguments: BTreeMap<String, String>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Qwen3ToolCalls {
    pub content: String,
    pub calls: Vec<Qwen3ToolCall>,
}

/// Visible prefix of a possibly unfinished call. Tool-enabled callers can use
/// this at an output limit without exposing partial control markup as prose.
pub fn qwen3_visible_prefix(text: &str) -> &str {
    let mut end = ["<tool_call", "<function=", "<parameter="]
        .iter()
        .filter_map(|tag| text.find(tag))
        .min()
        .unwrap_or(text.len());
    for length in 5.."<tool_call>".len() {
        if text.ends_with(&"<tool_call>"[..length]) {
            end = end.min(text.len() - length);
        }
    }
    &text[..end]
}

/// Parse a bounded group of complete calls at an assistant turn boundary.
/// Trailing prose, duplicate parameters and missing delimiters are errors.
/// Ordinary prose (including JSON) returns `None` and grants no tool authority.
pub fn parse_qwen3_tool_calls(text: &str, max_calls: usize) -> Result<Option<Qwen3ToolCalls>> {
    let Some((content, mut body)) = text.split_once("<tool_call>") else {
        ensure!(qwen3_visible_prefix(text) == text, "incomplete Qwen tool call");
        return Ok(None);
    };
    ensure!(qwen3_visible_prefix(content) == content, "malformed tool-call prefix");
    let mut calls = Vec::new();
    loop {
        ensure!(calls.len() < max_calls, "tool-call count exceeds the selected limit");
        let (call, tail) = parse_call(body)?;
        calls.push(call);
        if tail.trim().is_empty() {
            break;
        }
        body = tail
            .trim_start()
            .strip_prefix("<tool_call>")
            .context("only adjacent complete calls are supported; trailing prose is not allowed")?;
    }
    Ok(Some(Qwen3ToolCalls {
        content: content.into(),
        calls,
    }))
}

fn parse_call(body: &str) -> Result<(Qwen3ToolCall, &str)> {
    let (name, mut rest) = opening(body, "function")?;
    let mut arguments = BTreeMap::new();
    loop {
        rest = rest.trim_start();
        if let Some(tail) = rest.strip_prefix("</function>") {
            rest = tail;
            break;
        }
        let (parameter, value) = opening(rest, "parameter")?;
        let (value, tail) = value.split_once("</parameter>").context("missing </parameter>")?;
        ensure!(
            ![
                "<parameter=",
                "<function=",
                "</function>",
                "<tool_call>",
                "</tool_call>"
            ]
            .iter()
            .any(|tag| value.contains(tag)),
            "ambiguous or unterminated tool parameter"
        );
        // The checkpoint template adds exactly these two framing newlines.
        // Broad trimming would corrupt indentation and trailing newlines.
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        ensure!(
            arguments.insert(parameter.into(), value.into()).is_none(),
            "duplicate tool parameter"
        );
        rest = tail;
    }
    let tail = rest
        .trim_start()
        .strip_prefix("</tool_call>")
        .context("missing </tool_call>")?;
    Ok((
        Qwen3ToolCall {
            name: name.into(),
            arguments,
        },
        tail,
    ))
}

fn opening<'a>(text: &'a str, kind: &str) -> Result<(&'a str, &'a str)> {
    let prefix = format!("<{kind}=");
    let (name, rest) = text
        .trim_start()
        .strip_prefix(&prefix)
        .context("missing tool opening tag")?
        .split_once('>')
        .context("unterminated tool opening tag")?;
    ensure!(
        !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-.".contains(&c)),
        "invalid tool or parameter name"
    );
    Ok((name, rest))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn call(value: &str) -> String {
        format!(
            "A note.\n<tool_call>\n<function=text_artifact>\n<parameter=text>\n{value}\n</parameter>\n</function>\n</tool_call>"
        )
    }
    #[test]
    fn string_arguments_preserve_content_and_framing() -> Result<()> {
        for value in ["", "007", "null", "false", "  if x:\n    λ()\n", "\n\n"] {
            let parsed = parse_qwen3_tool_calls(&call(value), 1)?.unwrap();
            assert_eq!(parsed.content, "A note.\n");
            assert_eq!(parsed.calls[0].name, "text_artifact");
            assert_eq!(parsed.calls[0].arguments["text"], value);
        }
        assert!(parse_qwen3_tool_calls("A JSON example: {\"name\":\"text_artifact\"}", 1)?.is_none());
        assert!(parse_qwen3_tool_calls("Use the <toolbox> element.", 1)?.is_none());
        Ok(())
    }
    #[test]
    fn incomplete_ambiguous_and_interleaved_prose_cannot_be_accepted() {
        let complete = call("x");
        for bad in [
            complete.replace("</parameter>", ""),
            complete.replace("</function>", ""),
            complete.replace("</tool_call>", ""),
            complete.replace("</function>", "<parameter=text>\ny\n</parameter></function>"),
            format!("{complete}{complete}"),
            format!("{complete} trailing"),
            "<tool_call".into(),
            call("<parameter=other>"),
        ] {
            assert!(parse_qwen3_tool_calls(&bad, 2).is_err(), "{bad}");
        }
    }
    #[test]
    fn parallel_calls_are_complete_and_bounded() -> Result<()> {
        let one = call("x");
        let second = one
            .strip_prefix("A note.\n")
            .unwrap()
            .replace("text_artifact", "lookup");
        let both = format!("{one}\n{second}");
        let parsed = parse_qwen3_tool_calls(&both, 2)?.unwrap();
        assert_eq!(parsed.content, "A note.\n");
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[1].name, "lookup");
        assert!(parse_qwen3_tool_calls(&both, 1).is_err());
        assert!(parse_qwen3_tool_calls(&both.replace("</tool_call>", ""), 2).is_err());
        Ok(())
    }
}
