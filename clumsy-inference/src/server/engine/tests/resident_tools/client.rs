use super::*;
use async_openai::{
    Client,
    config::OpenAIConfig,
};
use futures_util::StreamExt;
use std::collections::BTreeMap;

fn declaration() -> Value {
    json!({"type":"function","name":"lookup","description":"Look up a code.",
        "strict":false,"parameters":{"type":"object",
        "properties":{"code":{"type":"string"},"amount":{"type":"integer"}},
        "required":["code","amount"],"additionalProperties":false}})
}

fn client_policy(choice: Value, parallel: bool) -> Result<Policy> {
    Ok(Policy::new(
        vec![serde_json::from_value(declaration())?],
        None,
        residency::Policy::Resident,
        Some(serde_json::from_value(choice)?),
        Some(parallel),
    )?)
}

fn call(code: &str, amount: u32) -> String {
    format!(
        "<tool_call>\n<function=lookup>\n<parameter=code>\n{code}\n</parameter>\n<parameter=amount>\n{amount}\n</parameter>\n</function>\n</tool_call>"
    )
}

async fn sdk_request(client: &Client<OpenAIConfig>, chat: bool, body: Value) -> Result<Value> {
    let streaming = body["stream"] == true;
    if !streaming {
        return Ok(json!({"value":if chat {
            serde_json::to_value(client.chat().create(serde_json::from_value(body)?).await?)?
        } else {
            serde_json::to_value(client.responses().create(serde_json::from_value(body)?).await?)?
        }, "frames":[]}));
    }
    let mut frames = Vec::new();
    let value = if chat {
        let mut stream = client.chat().create_stream(serde_json::from_value(body)?).await?;
        let mut calls = BTreeMap::<usize, Value>::new();
        let mut text = String::new();
        let mut finish = Value::Null;
        while let Some(frame) = stream.next().await {
            let frame = serde_json::to_value(frame?)?;
            for choice in frame["choices"].as_array().unwrap() {
                if let Some(delta) = choice["delta"]["content"].as_str() {
                    text.push_str(delta);
                }
                if !choice["finish_reason"].is_null() {
                    finish = choice["finish_reason"].clone();
                }
                if let Some(parts) = choice["delta"]["tool_calls"].as_array() {
                    for part in parts {
                        let index = part["index"].as_u64().unwrap() as usize;
                        let accumulated = calls.entry(index).or_insert_with(|| {
                            json!({
                            "id":"","type":"function","function":{"name":"","arguments":""}})
                        });
                        if let Some(id) = part["id"].as_str() {
                            accumulated["id"] = id.into();
                        }
                        if let Some(name) = part["function"]["name"].as_str() {
                            accumulated["function"]["name"] = name.into();
                        }
                        if let Some(arguments) = part["function"]["arguments"].as_str() {
                            let joined =
                                format!("{}{arguments}", accumulated["function"]["arguments"].as_str().unwrap());
                            accumulated["function"]["arguments"] = joined.into();
                        }
                    }
                }
            }
            frames.push(frame);
        }
        assert_eq!(
            calls.keys().copied().collect::<Vec<_>>(),
            (0..calls.len()).collect::<Vec<_>>()
        );
        let mut message = json!({"role":"assistant","content":text});
        if !calls.is_empty() {
            message["tool_calls"] = calls.into_values().collect::<Vec<_>>().into();
        }
        json!({"choices":[{"message":message,"finish_reason":finish}]})
    } else {
        let mut stream = client.responses().create_stream(serde_json::from_value(body)?).await?;
        let mut terminal = None;
        while let Some(frame) = stream.next().await {
            let frame = serde_json::to_value(frame?)?;
            if frame["type"] == "response.completed" {
                assert!(terminal.is_none());
                terminal = Some(frame["response"].clone());
            }
            frames.push(frame);
        }
        terminal.context("missing completed Responses event")?
    };
    Ok(json!({"value":value,"frames":frames}))
}

#[clumsy_compute_macros::test]
async fn stock_sdk_parallel_function_round_trip_over_both_http_views() -> Result<()> {
    for chat in [false, true] {
        for streaming in [false, true] {
            let (service, mut receiver) = tool_service(8192)?;
            *service.resources.bundle.borrow_mut() = None;
            let tokenizer = service.ready()?.tokenizer;
            let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
            let address = listener.local_addr()?;
            let (send, receive) = oneshot::channel();
            let thread = std::thread::spawn(move || {
                let result = (|| -> Result<Value> {
                    tokio::runtime::Builder::new_current_thread().enable_all().build()?.block_on(async {
                        let client = Client::with_config(OpenAIConfig::new()
                            .with_api_base(format!("http://{address}/v1")).with_api_key("local"));
                        let mut function = declaration();
                        function.as_object_mut().unwrap().remove("type");
                        let user = json!({"role":"user","content":"Look up codes 007 and 008."});
                        let body = if chat {
                            json!({"model":"tiny","messages":[{"role":"system","content":"Keep exact codes."},user.clone()],
                                "tools":[{"type":"function","function":function}],"parallel_tool_calls":true,
                                "tool_choice":"required",
                                "max_completion_tokens":1024,"stream":streaming,
                                "stream_options":if streaming {json!({"include_usage":true})} else {Value::Null}})
                        } else {
                            json!({"model":"tiny","input":[user.clone()],"instructions":"Keep exact codes.","tools":[declaration()],
                                "tool_choice":"required",
                                "parallel_tool_calls":true,"max_output_tokens":1024,"stream":streaming})
                        };
                        let first = sdk_request(&client, chat, body).await?;
                        let mut input = vec![user];
                        let calls = if chat {
                            assert_eq!(first["value"]["choices"][0]["finish_reason"], "tool_calls");
                            let message = &first["value"]["choices"][0]["message"];
                            input.push(message.clone());
                            message["tool_calls"].as_array().unwrap().clone()
                        } else {
                            let output = first["value"]["output"].as_array().unwrap();
                            input.extend(output.iter().cloned());
                            output.iter().filter(|item| item["type"] == "function_call").cloned().collect()
                        };
                        assert_eq!(calls.len(), 2);
                        for (index, item) in calls.iter().enumerate() {
                            let args = if chat { &item["function"]["arguments"] } else { &item["arguments"] };
                            assert_eq!(serde_json::from_str::<Value>(args.as_str().unwrap())?,
                                json!({"code":if index == 0 {"007"} else {"008"},"amount":index+7}));
                        }
                        let id_key = if chat { "id" } else { "call_id" };
                        assert_ne!(calls[0][id_key], calls[1][id_key]);
                        // Results may arrive in a different order from parallel calls.
                        for (index, item) in calls.iter().enumerate().rev() {
                            input.push(if chat {
                                json!({"role":"tool","tool_call_id":item["id"],"content":format!("result {}",index+7)})
                            } else {
                                json!({"type":"function_call_output","call_id":item["call_id"],
                                    "output":[{"type":"input_text","text":"result"},{"type":"input_text","text":format!("{}",index+7)}]})
                            });
                        }
                        let second = if chat {
                            json!({"model":"tiny","messages":input,"tool_choice":"none",
                                "max_completion_tokens":128,"stream":streaming})
                        } else {
                            json!({"model":"tiny","input":input,"tool_choice":"none",
                                "max_output_tokens":128,"stream":streaming})
                        };
                        let second = sdk_request(&client, chat, second).await?;
                        Ok(json!({"first":first,"second":second}))
                    })
                })();
                if let Err(error) = &result {
                    eprintln!("SDK chat={chat} streaming={streaming}: {error:#}");
                }
                let _ = send.send(result);
            });
            let observed = service.clone();
            let controller = Controller::with_instance(service.clone()).0;
            let connection = clumsy_runtime::spawn(async move {
                while let Ok((stream, _)) = listener.accept().await {
                    let peer = LocalSocket::new(stream.clone());
                    let controller = controller.clone();
                    http1::Builder::new()
                        .half_close(true)
                        .serve_connection(
                            HyperStream::new(stream),
                            service_fn(move |request| {
                                let controller = controller.clone();
                                let peer = peer.clone();
                                async move {
                                    Ok::<_, Infallible>(
                                        routes::handle(request, controller, peer, None)
                                            .await
                                            .unwrap_or_else(ApiError::response),
                                    )
                                }
                            }),
                        )
                        .await?;
                }
                Ok::<(), hyper::Error>(())
            });
            let first = generate(next(&mut receiver).await);
            let prompt = tokenizer.decode(&first.prompt)?;
            assert!(prompt.contains("Look up a code."));
            assert!(prompt.contains("Keep exact codes."));
            assert_eq!(prompt.matches("system\n").count(), 1);
            answer_text(
                first,
                &tokenizer,
                &format!(
                    "{}{}\n{}",
                    if streaming { "Checking.\n" } else { "" },
                    call("007", 7),
                    call("008", 8)
                ),
                FinishReason::Eos,
            )
            .await;
            let second = generate(next(&mut receiver).await);
            let prompt = tokenizer.decode(&second.prompt)?;
            assert_eq!(prompt.matches("<function=lookup>").count(), 2, "{prompt}");
            assert_eq!(prompt.matches("<tool_response>").count(), 2, "{prompt}");
            assert!(!prompt.contains("<tools>"), "replay must not re-enable functions");
            assert!(prompt.contains("result") && prompt.contains("007"));
            let result = |amount| {
                let separator = if chat { " " } else { "\n" };
                prompt
                    .find(&format!("<tool_response>\nresult{separator}{amount}\n"))
                    .unwrap()
            };
            assert!(
                result(7) < result(8),
                "results must follow their corresponding call order: {prompt}"
            );
            answer_text(second, &tokenizer, "007: 7; 008: 8.", FinishReason::Eos).await;
            let report = clumsy_runtime::time::timeout(Duration::from_secs(10), receive).await???;
            thread.join().expect("SDK thread panicked");
            let _ = connection.cancel().await;
            let answer = &report["second"]["value"];
            if chat {
                assert_eq!(answer["choices"][0]["message"]["content"], "007: 7; 008: 8.");
                assert_eq!(answer["choices"][0]["finish_reason"], "stop");
                if streaming {
                    assert_eq!(
                        report["first"]["frames"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .filter(|frame| frame["choices"].as_array().unwrap().is_empty())
                            .count(),
                        1
                    );
                }
            } else {
                assert_eq!(answer["output"][0]["content"][0]["text"], "007: 7; 008: 8.");
                if streaming {
                    let frames = report["first"]["frames"].as_array().unwrap();
                    assert_eq!(
                        frames
                            .iter()
                            .filter(|frame| frame["type"] == "response.function_call_arguments.delta")
                            .count(),
                        2
                    );
                    for frame in frames.iter().filter(|frame| {
                        frame["type"] == "response.output_item.added" && frame["item"]["type"] == "function_call"
                    }) {
                        assert_eq!(frame["item"]["arguments"], "");
                    }
                }
            }
            assert_eq!(observed.artifacts.borrow().revision, 0);
            assert_eq!(observed.accepted.get(), 0);
            assert!(receiver.try_recv().is_err());
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn streamed_chat_reports_unknown_tool_as_a_request_error() -> Result<()> {
    let (service, mut receiver) = tool_service(8192)?;
    let output = service.start_tool_response(
        vec![user("look up")],
        client_policy(json!("required"), true)?,
        None,
        1024,
        Sampling::default(),
        service.admit()?,
        None,
    )?;
    let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
    let _client = clumsy_runtime::net::TcpStream::connect(listener.local_addr()?).await?;
    let (peer, _) = listener.accept().await?;
    let response = transport::respond(
        output,
        true,
        LocalSocket::new(peer),
        transport::View::Chat { include_usage: false },
    )
    .await?;
    let text = call("007", 7).replace("function=lookup", "function=other");
    answer_text(
        generate(next(&mut receiver).await),
        &service.ready()?.tokenizer,
        &text,
        FinishReason::Eos,
    )
    .await;

    let bytes = response.into_body().collect().await?.to_bytes();
    let mut frames = std::str::from_utf8(&bytes)?
        .lines()
        .filter_map(|line| line.strip_prefix("data: "));
    assert_eq!(frames.next_back(), Some("[DONE]"));
    let event: Value = serde_json::from_str(frames.next_back().unwrap())?;
    assert_eq!(event["error"]["code"], "unknown_tool");
    assert_eq!(event["error"]["type"], "invalid_request_error");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn client_choice_and_partial_calls_never_publish_an_executable_call() -> Result<()> {
    for (choice, parallel, text, finish_reason, error) in [
        (
            json!("required"),
            true,
            "No call.".into(),
            FinishReason::Eos,
            Some("tool_choice_not_satisfied"),
        ),
        (
            json!({"type":"function","name":"lookup"}),
            true,
            call("007", 7).replace("function=lookup", "function=other"),
            FinishReason::Eos,
            Some("unknown_tool"),
        ),
        (
            json!("none"),
            true,
            call("007", 7),
            FinishReason::Eos,
            Some("tool_not_allowed"),
        ),
        (
            json!("auto"),
            false,
            format!("{}\n{}", call("007", 7), call("008", 8)),
            FinishReason::Eos,
            Some("invalid_tool_call"),
        ),
        (json!("auto"), true, call("007", 7), FinishReason::TokenLimit, None),
    ] {
        let (service, mut receiver) = tool_service(8192)?;
        let tokenizer = service.ready()?.tokenizer;
        let mut output = service.start_tool_response(
            vec![user("look up")],
            client_policy(choice, parallel)?,
            None,
            1024,
            Sampling::default(),
            service.admit()?,
            None,
        )?;
        answer_text(generate(next(&mut receiver).await), &tokenizer, &text, finish_reason).await;
        let mut calls = 0;
        let result = loop {
            match output.next().await {
                Some(Ok(Event::Item(item))) => {
                    calls += usize::from(matches!(
                        item,
                        response::Item::Tool(tools::ToolItem::FunctionCall { .. })
                    ));
                }
                Some(Ok(Event::Finished(done))) => break Ok(done.response.into_value()),
                Some(Err(error)) => break Err(error),
                Some(Ok(_)) => {}
                None => panic!("missing terminal result"),
            }
        };
        assert_eq!(calls, 0);
        match error {
            Some(code) => assert_eq!(result.unwrap_err().code, code),
            None => assert_eq!(result?["status"], "incomplete"),
        }
        assert_eq!(service.artifacts.borrow().revision, 0);
        assert_eq!(service.accepted.get(), 0);
    }
    Ok(())
}

#[test]
fn client_history_requires_complete_unique_groups_and_preserves_opaque_results() -> Result<()> {
    let item = |value: Value| -> Result<HistoryItem> {
        Ok(HistoryItem::Tool(
            serde_json::from_value::<tools::ToolItem>(value)?.normalized(),
        ))
    };
    let first =
        item(json!({"type":"function_call","call_id":"call-1","name":"lookup","arguments":"{\"code\":\"007\"}"}))?;
    let second = item(json!({"type":"function_call","call_id":"call-2","name":"lookup","arguments":"{}"}))?;
    let result = item(json!({"type":"function_call_output","call_id":"call-1","output":"plain output"}))?;
    let other = item(
        json!({"type":"function_call_output","call_id":"call-2","output":[{"type":"input_text","text":"another"}]}),
    )?;
    tools::validate_history(&[
        user("lookup"),
        first.clone(),
        second.clone(),
        other.clone(),
        result.clone(),
    ])?;
    for history in [
        vec![first.clone()],
        vec![result.clone()],
        vec![first.clone(), other.clone()],
        vec![first.clone(), first.clone(), result.clone()],
        vec![
            first.clone(),
            second.clone(),
            result.clone(),
            first.clone(),
            other.clone(),
        ],
        vec![first.clone(), user("interleaved"), result.clone()],
        vec![first.clone(), result.clone(), result.clone()],
    ] {
        assert!(tools::validate_history(&history).is_err());
    }
    let different = item(json!({"type":"function_call_output","call_id":"call-1","output":"different output"}))?;
    let (HistoryItem::Tool(a), HistoryItem::Tool(b)) = (&result, &different) else {
        unreachable!()
    };
    assert!(!a.same_payload(b));
    let builtin = item(json!({"type":"function_call","call_id":"call-1","name":"text_artifact",
        "arguments":"{\"title\":\"title\",\"text\":\"body\"}"}))?;
    assert!(tools::validate_history(&[builtin, result]).is_err());
    let (service, _) = tool_service(8192)?;
    let id = service.create_session(SessionSettings::default())?;
    let result = service.start_session(
        &id,
        Turn {
            input: "lookup".into(),
            tools: vec![serde_json::from_value(declaration())?],
            ..Default::default()
        },
        false,
        service.admit()?,
    );
    assert!(result.is_err(), "named sessions have no caller-result channel");
    Ok(())
}
