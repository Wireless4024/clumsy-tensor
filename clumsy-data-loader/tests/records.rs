use clumsy_data_loader::record::{
    ChatExample,
    ChatMessage,
    Content,
    Role,
    TemplateConversionError,
    ToolCall,
    ToolDefinition,
    TrainingRecord,
};
use serde_json::{
    Value,
    json,
};

fn parse<T: serde::de::DeserializeOwned>(json: &str) -> Result<T, simd_json::Error> {
    let mut bytes = json.as_bytes().to_vec();
    simd_json::serde::from_slice_with_buffers(&mut bytes, &mut simd_json::Buffers::default())
}

fn parse_record(value: Value) -> Result<TrainingRecord, simd_json::Error> {
    parse(&serde_json::to_string(&value).unwrap())
}

#[test]
fn plain_text_and_prompt_completion_keep_text_and_extensions() {
    for value in [
        json!({"text": "  λ\n", "source": {"split": "train"}, "row": 7}),
        json!({"text": ""}),
        json!({"prompt": "Question\n", "completion": " Answer", "source": "local"}),
    ] {
        let record = parse_record(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(&record).unwrap(), value);
    }
    let text = TrainingRecord::text("exact text ");
    assert_eq!(text.as_text(), Some("exact text "));
    assert!(text.as_chat().is_none());
    let pair = TrainingRecord::prompt_completion("p", "c");
    assert_eq!(pair.as_prompt_completion(), Some(("p", "c")));
    assert!(pair.as_text().is_none());
}

#[test]
fn malformed_and_ambiguous_families_are_not_inferred() {
    for value in [
        json!(null),
        json!([]),
        json!({}),
        json!({"text": null}),
        json!({"text": 3}),
        json!({"text": "x", "messages": []}),
        json!({"text": "x", "prompt": "p"}),
        json!({"messages": [], "completion": "c"}),
        json!({"prompt": "p"}),
        json!({"completion": "c"}),
        json!({"prompt": "p", "completion": []}),
        json!({"prompt": [], "completion": "c"}),
        json!({"messages": []}),
        json!({"messages": "not an array"}),
        json!({"input": {"messages": []}, "preferred_output": [], "non_preferred_output": []}),
    ] {
        assert!(parse_record(value.clone()).is_err(), "accepted {value}");
    }
}

#[test]
fn multi_turn_weights_and_non_initial_instructions_survive() {
    let value = json!({
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "draft", "weight": 0},
            {"role": "developer", "content": "revise", "name": "editor"},
            {"role": "system", "content": "retain this context"},
            {"role": "assistant", "content": "final", "weight": 1, "annotation": {"quality": "checked"}}
        ],
        "metadata": {"id": "example-1"}
    });
    let record = parse_record(value.clone()).unwrap();
    let chat = record.as_chat().unwrap();
    assert_eq!(chat.messages[1].weight, Some(0));
    assert_eq!(chat.messages[4].weight, Some(1));
    assert_eq!(chat.messages[2].role, Role::Developer);
    assert_eq!(chat.messages[4].extra["annotation"]["quality"], "checked");
    assert_eq!(chat.to_hf_template().unwrap(), value);
    assert_eq!(serde_json::to_value(record).unwrap(), value);
}

#[test]
fn invalid_role_specific_fields_report_the_message_path() {
    for message in [
        json!({"role": "assistant", "content": "x", "weight": 2}),
        json!({"role": "assistant", "content": "x", "weight": -1}),
        json!({"role": "assistant", "content": "x", "weight": 0.5}),
        json!({"role": "assistant", "content": "x", "weight": true}),
        json!({"role": "user", "content": "x", "weight": 0}),
        json!({"role": "assistant", "content": null}),
        json!({"role": "assistant"}),
        json!({"role": "user", "content": null}),
        json!({"role": "tool", "content": "x"}),
        json!({"role": "tool", "content": "x", "tool_call_id": ""}),
        json!({"role": "tool", "content": "x", "tool_call_id": "call", "name": "f"}),
        json!({"role": "user", "content": "x", "tool_call_id": "call"}),
        json!({"role": "assistant", "content": "x", "tool_calls": []}),
        json!({"role": "assistant", "content": "x", "function_call": {"name": "legacy", "arguments": "{}"}}),
        json!({"role": "function", "content": "x", "name": "legacy"}),
    ] {
        let value = json!({"messages": [{"role": "user", "content": "context"}, message]});
        let error = parse_record(value.clone()).unwrap_err().to_string();
        assert!(error.contains("$.messages[1]"), "wrong path for {value}: {error}");
    }
}

fn tool_conversation() -> Value {
    json!({
        "messages": [
            {"role": "user", "content": "Use the calculator", "source": "manual"},
            {
                "role": "assistant",
                "content": null,
                "weight": 0,
                "tool_calls": [{
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "add", "arguments": "{ \"a\": 1, \"b\": 2 }", "x_function": 4},
                    "x_call": {"note": "preserve"}
                }],
                "x_message": "keep"
            },
            {"role": "tool", "content": "3", "tool_call_id": "call_a"},
            {"role": "assistant", "content": "Three", "weight": 1}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "add",
                "description": "Add numbers",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                    "required": ["a", "b"],
                    "additionalProperties": false
                },
                "strict": true,
                "x_definition": [1, 2]
            },
            "x_tool": "preserve"
        }],
        "parallel_tool_calls": false,
        "metadata": {"source": "unit fixture"}
    })
}

#[test]
fn tool_wire_roundtrip_is_unchanged_by_explicit_template_conversion() {
    let value = tool_conversation();
    let record = parse_record(value.clone()).unwrap();
    let chat = record.as_chat().unwrap();
    assert_eq!(chat.messages[1].content, Some(Content::Null));
    assert_eq!(
        chat.messages[1].tool_calls.as_ref().unwrap()[0].function.arguments,
        "{ \"a\": 1, \"b\": 2 }"
    );
    let hf = chat.to_hf_template().unwrap();
    assert!(hf["messages"][1].get("content").is_none());
    assert_eq!(
        hf["messages"][1]["tool_calls"][0]["function"]["arguments"],
        json!({"a": 1, "b": 2})
    );
    assert_eq!(hf["messages"][1]["weight"], 0);
    assert_eq!(hf["messages"][1]["x_message"], "keep");
    assert_eq!(
        hf["messages"][1]["tool_calls"][0]["x_call"],
        value["messages"][1]["tool_calls"][0]["x_call"]
    );
    assert_eq!(hf["messages"][1]["tool_calls"][0]["function"]["x_function"], 4);
    assert_eq!(hf["tools"], value["tools"]);
    assert_eq!(hf["parallel_tool_calls"], false);
    assert_eq!(hf["metadata"], value["metadata"]);
    assert_eq!(serde_json::to_value(&record).unwrap(), value);
}

#[test]
fn omitted_tool_only_content_and_constructors_work() {
    let mut chat = ChatExample::new(vec![
        ChatMessage::new(Role::User, "call f"),
        ChatMessage::assistant_tool_calls(vec![ToolCall::function("call", "f", "{}")]),
        ChatMessage::tool_result("call", "result"),
        ChatMessage::new(Role::Assistant, "done").with_weight(1).unwrap(),
    ]);
    chat.tools = Some(vec![ToolDefinition::function(
        "f",
        json!({"type": "object", "properties": {}}),
    )]);
    let record = TrainingRecord::conversation(chat);
    let wire = serde_json::to_value(&record).unwrap();
    assert!(wire["messages"][1].get("content").is_none());
    assert_eq!(parse_record(wire).unwrap(), record);
    assert!(record.as_chat().unwrap().to_hf_template().is_ok());
    assert!(ChatMessage::new(Role::User, "x").with_weight(0).is_err());
    assert!(ChatMessage::new(Role::Assistant, "x").with_weight(2).is_err());
}

#[test]
fn raw_tool_argument_strings_are_not_parsed_until_template_conversion() {
    for arguments in ["not JSON", "{broken", "[]", "null", "7", "\"string\""] {
        let mut value = tool_conversation();
        value["messages"][1]["tool_calls"][0]["function"]["arguments"] = json!(arguments);
        let record = parse_record(value.clone()).unwrap();
        let error = record.as_chat().unwrap().to_hf_template().unwrap_err();
        assert!(
            matches!(
                &error,
                TemplateConversionError::InvalidToolArguments { path, .. }
                    if path == "$.messages[1].tool_calls[0].function.arguments"
            ),
            "wrong conversion error: {error}"
        );
        assert_eq!(serde_json::to_value(record).unwrap(), value);
    }
    let mut object_arguments = tool_conversation();
    object_arguments["messages"][1]["tool_calls"][0]["function"]["arguments"] = json!({"a": 1});
    assert!(parse_record(object_arguments).is_err());
}

#[test]
fn images_survive_ingestion_but_cannot_be_prepared_as_text() {
    let value = json!({"messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "Describe this"},
            {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png", "detail": "high"}, "x_part": 9}
        ]},
        {"role": "assistant", "content": "Description"}
    ]});
    let record = parse_record(value.clone()).unwrap();
    assert!(matches!(
        record.as_chat().unwrap().to_hf_template(),
        Err(TemplateConversionError::UnsupportedContent { path, kind })
            if path == "$.messages[0].content[1]" && kind == "image_url"
    ));
    assert_eq!(serde_json::to_value(record).unwrap(), value);
}

#[test]
fn text_parts_are_joined_explicitly_without_losing_extra_fields() {
    let value = json!({"messages": [
        {"role": "user", "content": [{"type": "text", "text": "a "}, {"type": "text", "text": "λ\n"}]},
        {"role": "assistant", "content": "b"}
    ]});
    let record = parse_record(value.clone()).unwrap();
    assert_eq!(
        record.as_chat().unwrap().to_hf_template().unwrap()["messages"][0]["content"],
        "a λ\n"
    );
    assert_eq!(serde_json::to_value(record).unwrap(), value);
    let mut with_extra = value;
    with_extra["messages"][0]["content"][0]["annotation"] = json!("retain");
    let record = parse_record(with_extra.clone()).unwrap();
    assert!(matches!(
        record.as_chat().unwrap().to_hf_template(),
        Err(TemplateConversionError::UnsupportedContentField { path })
            if path == "$.messages[0].content[0].annotation"
    ));
    assert_eq!(serde_json::to_value(record).unwrap(), with_extra);
}

#[test]
fn malformed_parts_and_tool_wire_shapes_are_rejected() {
    for content in [json!([]), json!(["text"]), json!([{}]), json!([{"type": "text"}])] {
        assert!(parse_record(json!({"messages": [{"role": "user", "content": content}]})).is_err());
    }
    for call in [
        json!({"id": "call", "type": "custom", "custom": {"name": "x", "input": "x"}}),
        json!({"id": "call", "type": "function", "function": {"name": "f"}}),
        json!({"id": "", "type": "function", "function": {"name": "f", "arguments": "{}"}}),
    ] {
        assert!(parse_record(json!({"messages": [{"role": "assistant", "tool_calls": [call]}]})).is_err());
    }
    let mut wrong_role = tool_conversation();
    wrong_role["messages"][1]["role"] = json!("user");
    assert!(parse_record(wrong_role).is_err());
}

#[test]
fn extension_maps_cannot_override_a_record_family_or_typed_field() {
    let mut extra = serde_json::Map::new();
    extra.insert("messages".into(), json!([]));
    let record = TrainingRecord::Text {
        text: "x".into(),
        extra,
    };
    assert!(record.validate().is_err());
    assert!(serde_json::to_value(record).is_err());
    let mut chat = ChatExample::new(vec![ChatMessage::new(Role::User, "x")]);
    chat.messages[0].extra.insert("weight".into(), json!(1));
    assert!(matches!(
        chat.to_hf_template(),
        Err(TemplateConversionError::InvalidRecord(_))
    ));
}

#[test]
fn duplicate_json_keys_are_rejected_in_records_and_argument_conversion() {
    for input in [
        r#"{"text":"first","text":"last"}"#,
        r#"{"text":"x","metadata":{"id":1,"id":2}}"#,
        r#"{"messages":[{"role":"assistant","role":"user","content":"x"}]}"#,
    ] {
        let error = parse::<TrainingRecord>(input).unwrap_err().to_string();
        assert!(error.contains("duplicate JSON key"), "wrong error: {error}");
    }
    let chat = ChatExample::new(vec![ChatMessage::assistant_tool_calls(vec![ToolCall::function(
        "call",
        "f",
        r#"{"a":1,"a":2}"#,
    )])]);
    assert!(matches!(
        chat.to_hf_template(),
        Err(TemplateConversionError::InvalidToolArguments { reason, .. }) if reason.contains("duplicate JSON key")
    ));
}
