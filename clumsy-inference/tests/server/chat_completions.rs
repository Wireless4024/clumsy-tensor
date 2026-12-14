use super::*;

fn with_options(server: &Server, path: &str, body: &Value, options: &str) -> (u16, Value) {
    let body = body.to_string();
    let mut connection = TcpStream::connect(server.address).unwrap();
    connection.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(connection,"POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nX-Clumsy-Options: {options}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",server.address,body.len()).unwrap();
    server.requests.set(server.requests.get() + 1);
    receive(connection)
}

#[test]
#[ignore = "generated tiny text checkpoint"]
fn chat_mounts_share_responses_and_exact_alias_validation() {
    let server = Server::start();
    let response = json!({"model":"tiny","input":"t1 t4","max_output_tokens":16,"temperature":0});
    let (status, expected) = server.request("POST", "/v1/responses", &response.to_string());
    assert_eq!(status, 200, "{expected}");
    let request = json!({"model":"tiny","messages":[{"role":"user","content":"t1 t4"}],"max_completion_tokens":16,"temperature":0});
    for base in ["/v1", "/api/openai", "/api/openai/v1"] {
        let (code, answer) = server.request("POST", &format!("{base}/chat/completions"), &request.to_string());
        assert_eq!(code, 200, "{answer}");
        assert_eq!(answer["object"], "chat.completion");
        assert_eq!(answer["model"], "tiny");
        assert_eq!(
            answer["choices"][0]["message"]["content"],
            expected["output"][0]["content"][0]["text"]
        );
        assert_eq!(answer["usage"]["prompt_tokens"], expected["usage"]["input_tokens"]);
        let mut followup = request.clone();
        followup["messages"]
            .as_array_mut()
            .unwrap()
            .push(answer["choices"][0]["message"].clone());
        followup["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role":"user","content":"t3"}));
        assert_eq!(
            server
                .request("POST", &format!("{base}/chat/completions"), &followup.to_string())
                .0,
            200
        );
    }
    let mut wrong = request.clone();
    wrong["model"] = "gpt-4o-mini".into();
    assert_eq!(
        server.request("POST", "/v1/chat/completions", &wrong.to_string()).0,
        404
    );
    for (field, value) in [
        ("tools", json!([{"type":"web_search"}])),
        ("n", json!(2)),
        ("max_tokens", json!(17)),
        ("stop", json!("t2")),
    ] {
        let mut invalid = request.clone();
        invalid[field] = value;
        assert_eq!(
            server.request("POST", "/v1/chat/completions", &invalid.to_string()).0,
            400,
            "{field}"
        );
    }
    for (path, mut body) in [("/v1/chat/completions", request), ("/v1/responses", response)] {
        body["seed"] = 721.into();
        assert_eq!(with_options(&server, path, &body, r#"{"seed":721}"#).0, 200);
        assert_eq!(with_options(&server, path, &body, r#"{"seed":722}"#).0, 400);
        assert_eq!(with_options(&server, path, &body, r#"{"model":"other"}"#).0, 400);
    }
}

#[cfg(feature = "openai-client")]
#[test]
#[ignore = "generated tiny text checkpoint"]
fn stock_async_openai_text_models_compact_and_streams() {
    for mode in ["resident", "host", "disk"] {
        stock_text_mode(mode);
    }
}

#[cfg(feature = "openai-client")]
fn stock_text_mode(mode: &str) {
    use async_openai::{
        Client,
        config::OpenAIConfig,
        traits::RequestOptionsBuilder,
        types::{
            chat as c,
            responses as r,
        },
    };
    use futures_util::StreamExt;
    let server = Server::start_unloaded(&[], false);
    // The generated rotary fixture has a 64-position metadata cap. Extend only
    // this isolated test bundle to fit the real handover template and history.
    let config_path = server.root.join("model/config.json");
    let mut config: Value = serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
    config["max_position_embeddings"] = 512.into();
    fs::write(&config_path, config.to_string()).unwrap();
    let mut load = server.load_request("tiny", 512);
    server.set_cache_mode(&mut load, mode);
    load["overrides"]["compaction_max_tokens"] = 32.into();
    assert_eq!(server.request("POST", "/api/models/load", &load.to_string()).0, 202);
    server.wait_state("ready");
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let client = Client::with_config(
                OpenAIConfig::new()
                    .with_api_base(format!("http://{}/v1", server.address))
                    .with_api_key("local"),
            );
            assert_eq!(client.models().list().await.unwrap().data[0].id, "tiny");
            let responses = client
                .responses()
                .header("x-clumsy-options", r#"{"seed":721}"#)
                .unwrap();
            let request = r::CreateResponseArgs::default()
                .model("tiny")
                .input("t1 t4")
                .max_output_tokens(16u32)
                .temperature(0f32)
                .build()
                .unwrap();
            let response = responses.create(request.clone()).await.unwrap();
            assert_eq!(response.model, "tiny");
            let expected = response.output_text().unwrap_or_default();
            let mut streamed = request;
            streamed.stream = Some(true);
            let mut stream = responses.create_stream(streamed).await.unwrap();
            let mut actual = String::new();
            let mut terminal = false;
            while let Some(event) = stream.next().await {
                match event.unwrap() {
                    r::ResponseStreamEvent::ResponseOutputTextDelta(delta) => actual.push_str(&delta.delta),
                    r::ResponseStreamEvent::ResponseCompleted(_) | r::ResponseStreamEvent::ResponseIncomplete(_) => {
                        terminal = true
                    }
                    r::ResponseStreamEvent::ResponseFailed(error) => panic!("{error:?}"),
                    r::ResponseStreamEvent::ResponseError(error) => panic!("{error:?}"),
                    _ => {}
                }
            }
            assert!(terminal);
            assert_eq!(actual, expected);
            let mut request = c::CreateChatCompletionRequestArgs::default()
                .model("tiny")
                .messages([c::ChatCompletionRequestUserMessage::from("t1 t4").into()])
                .max_completion_tokens(16u32)
                .temperature(0f32)
                .build()
                .unwrap();
            let chat = client.chat().header("x-clumsy-options", r#"{"seed":721}"#).unwrap();
            let answer = chat.create(request.clone()).await.unwrap();
            assert_eq!(answer.choices[0].message.content.as_deref(), Some(expected.as_str()));
            request.stream = Some(true);
            request.stream_options = Some(c::ChatCompletionStreamOptions {
                include_usage: Some(true),
                ..Default::default()
            });
            let mut stream = chat.create_stream(request).await.unwrap();
            let mut actual = String::new();
            let mut finish = 0;
            let mut usage = 0;
            let mut id = None;
            while let Some(chunk) = stream.next().await {
                let chunk = chunk.unwrap();
                if let Some(id) = &id {
                    assert_eq!(&chunk.id, id);
                } else {
                    id = Some(chunk.id.clone());
                }
                for choice in &chunk.choices {
                    if let Some(text) = &choice.delta.content {
                        actual.push_str(text);
                    }
                    finish += usize::from(choice.finish_reason.is_some());
                }
                if let Some(counts) = chunk.usage {
                    assert!(chunk.choices.is_empty());
                    assert!(counts.total_tokens > 0);
                    usage += 1;
                }
            }
            assert_eq!(actual, expected);
            assert_eq!(finish, 1);
            assert_eq!(usage, 1);
            let history = [
                r::EasyInputMessageArgs::default()
                    .role(r::Role::User)
                    .content("t1 ".repeat(64))
                    .build()
                    .unwrap(),
                r::EasyInputMessageArgs::default()
                    .role(r::Role::Assistant)
                    .content("t3 ".repeat(64))
                    .build()
                    .unwrap(),
            ];
            let compact = r::CompactResponseRequestArgs::default()
                .model("tiny")
                .input(history)
                .build()
                .unwrap();
            let compact = client.responses().compact(compact).await.unwrap();
            assert!(!compact.output.is_empty());
            assert!(compact.usage.total_tokens > 0);
        });
    println!("STOCK_TEXT mode={mode} models/responses/chat/streams/compaction=passed");
}
