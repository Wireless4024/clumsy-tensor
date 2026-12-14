use anyhow::Result;
use clumsy_data_loader::{
    ChatExample,
    ChatMessage,
    Content,
    Dataset,
    Role,
    record::{
        FunctionCall,
        FunctionDefinition,
        ToolCall,
        ToolDefinition,
    },
};
use clumsy_runtime::{
    Backend,
    Runtime,
};
use serde::{
    Serialize,
    de::DeserializeOwned,
};
use serde_json::{
    Value,
    json,
};
use std::{
    cell::Cell,
    fmt::Debug,
    fs,
    path::PathBuf,
    rc::Rc,
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
};

#[test]
fn direct_chat_serialization_rejects_reserved_extension_collisions() {
    let mut example = ChatExample::new(vec![ChatMessage::new(Role::User, "hello")]);
    example.messages[0]
        .extra
        .insert("role".into(), serde_json::json!("assistant"));
    assert!(example.validate().is_err());
    assert!(
        simd_json::to_vec(&example).is_err(),
        "direct chat export must not create duplicate role keys"
    );
    assert!(
        simd_json::to_vec(&example.messages[0]).is_err(),
        "direct message export must reject the same collision"
    );
}

#[test]
fn direct_chat_serialization_rejects_invalid_weights() {
    let mut example = ChatExample::new(vec![ChatMessage::new(Role::Assistant, "answer")]);
    example.messages[0].weight = Some(2);
    assert!(example.validate().is_err());
    assert!(
        simd_json::to_vec(&example).is_err(),
        "direct export must reject a weight that cannot be reloaded"
    );
    assert!(simd_json::to_vec(&example.messages[0]).is_err());
}

fn assert_wire_roundtrip<T>(value: &T, expected: Value)
where
    T: Serialize + DeserializeOwned + PartialEq + Debug,
{
    let bytes = simd_json::to_vec(value).expect("valid direct record should serialize");
    let mut typed_bytes = bytes.clone();
    let restored: T = simd_json::serde::from_slice(&mut typed_bytes).expect("serialized record should reload");
    assert_eq!(&restored, value);
    let mut wire_bytes = bytes;
    let wire: Value = simd_json::serde::from_slice(&mut wire_bytes).unwrap();
    assert_eq!(wire, expected);
    assert_eq!(serde_json::to_value(value).unwrap(), expected);
}

fn assert_rejected<T: Serialize>(value: &T, path: &str) {
    let simd_error = simd_json::to_vec(value).expect_err("invalid direct record must not serialize");
    assert!(simd_error.to_string().contains(path), "{simd_error}");
    let json_error = serde_json::to_value(value).expect_err("validation must not depend on the serializer");
    assert!(json_error.to_string().contains(path), "{json_error}");
}

fn function_call() -> ToolCall {
    let mut call = ToolCall::function("call_1", "lookup", r#"{ "id": 7 }"#);
    call.extra.insert("x_call".into(), json!([true, null]));
    call.function
        .extra
        .insert("x_function".into(), json!({"source": "fixture"}));
    call
}

fn function_definition() -> ToolDefinition {
    let mut definition = ToolDefinition::function(
        "lookup",
        json!({
            "type": "object",
            "properties": {"id": {"type": "integer", "minimum": 0}},
            "required": ["id"],
            "additionalProperties": false
        }),
    );
    definition.extra.insert("x_tool".into(), json!({"category": "lookup"}));
    definition.function.description = Some("Look up an identifier".into());
    definition.function.strict = Some(false);
    definition.function.extra.insert("x_definition".into(), json!([1, 2]));
    definition
}

fn example() -> ChatExample {
    let mut assistant = ChatMessage::assistant_tool_calls(vec![function_call()]);
    assistant.content = Some(Content::Null);
    assistant.name = Some("helper".into());
    assistant.weight = Some(0);
    assistant.extra.insert("x_message".into(), json!("retain"));
    let mut example = ChatExample::new(vec![
        ChatMessage::new(Role::User, "Look up 7"),
        assistant,
        ChatMessage::tool_result("call_1", "found"),
        ChatMessage::new(Role::Assistant, "Here it is"),
    ]);
    example.tools = Some(vec![function_definition()]);
    example.parallel_tool_calls = Some(false);
    example.extra.insert("metadata".into(), json!({"id": "example-1"}));
    example
}

#[test]
fn valid_direct_records_roundtrip_all_six_public_structures() {
    let call = function_call();
    let function_wire = json!({
        "name": "lookup",
        "arguments": "{ \"id\": 7 }",
        "x_function": {"source": "fixture"}
    });
    assert_wire_roundtrip(&call.function, function_wire.clone());
    let call_wire = json!({
        "id": "call_1",
        "type": "function",
        "function": function_wire,
        "x_call": [true, null]
    });
    assert_wire_roundtrip(&call, call_wire.clone());

    let definition = function_definition();
    let definition_wire = json!({
        "name": "lookup",
        "description": "Look up an identifier",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "integer", "minimum": 0}},
            "required": ["id"],
            "additionalProperties": false
        },
        "strict": false,
        "x_definition": [1, 2]
    });
    assert_wire_roundtrip(&definition.function, definition_wire.clone());
    let tool_wire = json!({
        "type": "function",
        "function": definition_wire,
        "x_tool": {"category": "lookup"}
    });
    assert_wire_roundtrip(&definition, tool_wire.clone());

    let example = example();
    let assistant_wire = json!({
        "role": "assistant",
        "content": null,
        "name": "helper",
        "weight": 0,
        "tool_calls": [call_wire],
        "x_message": "retain"
    });
    assert_wire_roundtrip(&example.messages[1], assistant_wire.clone());
    assert_wire_roundtrip(
        &example,
        json!({
            "messages": [
                {"role": "user", "content": "Look up 7"},
                assistant_wire,
                {"role": "tool", "content": "found", "tool_call_id": "call_1"},
                {"role": "assistant", "content": "Here it is"}
            ],
            "tools": [tool_wire],
            "parallel_tool_calls": false,
            "metadata": {"id": "example-1"}
        }),
    );
}

#[test]
fn direct_serialization_preserves_omission_null_and_opaque_content() {
    let call = ToolCall::function("call", "f", "{}");
    let mut omitted = ChatMessage::assistant_tool_calls(vec![call]);
    omitted.weight = Some(1);
    let omitted_wire = json!({
        "role": "assistant",
        "weight": 1,
        "tool_calls": [{"id": "call", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    });
    assert_wire_roundtrip(&omitted, omitted_wire.clone());
    let mut explicit_null = omitted.clone();
    explicit_null.content = Some(Content::Null);
    let mut explicit_null_wire = omitted_wire.clone();
    explicit_null_wire["content"] = Value::Null;
    assert_wire_roundtrip(&explicit_null, explicit_null_wire.clone());

    let mut chat = ChatExample::new(vec![omitted, explicit_null]);
    let mut chat_wire = json!({"messages": [omitted_wire, explicit_null_wire]});
    assert_wire_roundtrip(&chat, chat_wire.clone());
    chat.tools = Some(vec![]);
    chat.parallel_tool_calls = Some(true);
    chat_wire["tools"] = json!([]);
    chat_wire["parallel_tool_calls"] = json!(true);
    assert_wire_roundtrip(&chat, chat_wire);

    let parts = vec![
        json!({"type": "text", "text": "Look", "annotation": {"keep": true}}),
        json!({"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}),
    ];
    let user = ChatMessage::new(Role::User, Content::Parts(parts.clone()));
    assert_wire_roundtrip(&user, json!({"role": "user", "content": parts}));

    let minimal = FunctionDefinition {
        name: "noop".into(),
        description: None,
        parameters: None,
        strict: None,
        extra: Default::default(),
    };
    assert_wire_roundtrip(&minimal, json!({"name": "noop"}));
}

#[test]
fn direct_serialization_rejects_all_reserved_extension_keys() {
    for key in [
        "messages",
        "tools",
        "parallel_tool_calls",
        "text",
        "prompt",
        "completion",
        "functions",
        "function_call",
    ] {
        let mut chat = ChatExample::new(vec![ChatMessage::new(Role::User, "hello")]);
        chat.extra.insert(key.into(), Value::Null);
        assert_rejected(&chat, &format!("$.{key}"));
    }
    for key in [
        "role",
        "content",
        "name",
        "weight",
        "tool_calls",
        "tool_call_id",
        "function_call",
    ] {
        let mut message = ChatMessage::new(Role::Assistant, "hello");
        message.extra.insert(key.into(), Value::Null);
        assert_rejected(&message, &format!("$.{key}"));
    }
    for key in ["id", "type", "function"] {
        let mut call = ToolCall::function("call", "f", "{}");
        call.extra.insert(key.into(), Value::Null);
        assert_rejected(&call, &format!("$.{key}"));
    }
    for key in ["name", "arguments"] {
        let mut function = ToolCall::function("call", "f", "{}").function;
        function.extra.insert(key.into(), Value::Null);
        assert_rejected(&function, &format!("$.{key}"));
    }
    for key in ["type", "function"] {
        let mut tool = ToolDefinition::function("f", json!({}));
        tool.extra.insert(key.into(), Value::Null);
        assert_rejected(&tool, &format!("$.{key}"));
    }
    for key in ["name", "description", "parameters", "strict"] {
        let mut function = FunctionDefinition {
            name: "f".into(),
            description: None,
            parameters: None,
            strict: None,
            extra: Default::default(),
        };
        function.extra.insert(key.into(), Value::Null);
        assert_rejected(&function, &format!("$.{key}"));
    }
}

#[test]
fn invalid_direct_message_and_chat_fields_fail_before_output() {
    assert_rejected(&ChatExample::new(vec![]), "$.messages");
    let mut weighted_user = ChatMessage::new(Role::User, "hello");
    weighted_user.weight = Some(0);
    assert_rejected(&weighted_user, "$.weight");
    for content in [None, Some(Content::Null), Some(Content::Parts(vec![]))] {
        let mut message = ChatMessage::new(Role::User, "hello");
        message.content = content;
        assert_rejected(&message, "$.content");
    }
    assert_rejected(&ChatMessage::assistant_tool_calls(vec![]), "$.tool_calls");
    let mut tool = ChatMessage::tool_result("call", "result");
    tool.tool_call_id = None;
    assert_rejected(&tool, "$.tool_call_id");

    let mut chat = example();
    chat.messages[1].weight = Some(2);
    let mut output = b"unchanged".to_vec();
    assert!(serde_json::to_writer(&mut output, &chat).is_err());
    assert_eq!(output, b"unchanged");
    assert_rejected(&chat, "$.messages[1].weight");
}

#[test]
fn invalid_direct_tool_and_function_fields_are_rejected() {
    assert_rejected(&ToolCall::function("", "lookup", "{}"), "$.id");
    let mut call = function_call();
    call.function.name.clear();
    assert_rejected(&call, "$.function.name");
    assert_rejected(&call.function, "$.name");
    let mut definition = function_definition();
    definition.function.name.clear();
    assert_rejected(&definition, "$.function.name");
    assert_rejected(&definition.function, "$.name");
    for parameters in [Value::Null, json!([]), json!("object"), json!(false)] {
        let definition = ToolDefinition::function("lookup", parameters);
        assert_rejected(&definition, "$.function.parameters");
        assert_rejected(&definition.function, "$.parameters");
    }
}

#[test]
fn direct_function_serialization_keeps_arguments_as_unparsed_strings() {
    for arguments in ["{ \"a\": 1 }", "not JSON", "[1]", "{\"a\":1,\"a\":2}"] {
        let function = FunctionCall {
            name: "f".into(),
            arguments: arguments.into(),
            extra: Default::default(),
        };
        assert_wire_roundtrip(&function, json!({"name": "f", "arguments": arguments}));
    }
}

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "clumsy-loader-record-export-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn runtime() -> Runtime {
    Runtime::builder()
        .backend(Backend::Poll)
        .blocking_workers(1)
        .blocking_capacity(1)
        .build()
        .unwrap()
}

#[test]
fn generic_jsonl_export_roundtrips_chat_without_training_record_wrapper() -> Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.path("chat.jsonl");
    let expected = example();
    runtime().block_on(async {
        assert_eq!(Dataset::from_iter([Ok(expected.clone())]).write_jsonl(&path).await?, 1);
        let mut rows = Dataset::<ChatExample>::jsonl(&path).await?;
        assert_eq!(rows.next().await.unwrap()?, expected);
        assert!(rows.next().await.is_none());
        Ok(())
    })
}

#[test]
fn generic_jsonl_export_stops_before_an_invalid_direct_message() -> Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.path("partial.jsonl");
    let first = ChatMessage::new(Role::Assistant, "valid");
    let mut invalid = ChatMessage::new(Role::Assistant, "invalid");
    invalid.weight = Some(2);
    let pulls = Rc::new(Cell::new(0));
    let source_pulls = pulls.clone();
    let source = [
        Ok(first.clone()),
        Ok(invalid),
        Ok(ChatMessage::new(Role::Assistant, "must not be consumed")),
    ]
    .into_iter()
    .inspect(move |_| source_pulls.set(source_pulls.get() + 1));
    runtime().block_on(async {
        let error = Dataset::from_iter(source).write_jsonl(&path).await.unwrap_err();
        let context = format!("{error:#}");
        assert!(context.contains("encoding JSONL record 2"), "{context}");
        assert!(context.contains("$.weight"), "{context}");
        assert_eq!(pulls.get(), 2);
        let mut rows = Dataset::<ChatMessage>::jsonl(&path).await?;
        assert_eq!(rows.next().await.unwrap()?, first);
        assert!(rows.next().await.is_none());
        Ok(())
    })
}
