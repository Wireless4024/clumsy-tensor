use super::*;
use crate::server::tools::{
    HistoryItem,
    Policy,
    Segment,
    Selection,
};

mod client;

// An independently authored template exercising the same structured contract;
// the trained-checkpoint smoke check uses the checkpoint's own full template.
const TOOL_TEMPLATE: &str = r#"{% if tools %}<tools>{{ tools | tojson }}</tools>
{% endif %}{% for message in messages %}<|im_start|>{{ message.role }}
{% if message.role == 'tool' %}<tool_response>
{{ message.content }}
</tool_response>{% else %}{{ message.content }}{% endif %}{% if message.tool_calls %}{% for call in message.tool_calls %}
<tool_call>
<function={{ call.function.name }}>
{% for name, value in call.function.arguments.items() %}<parameter={{ name }}>
{{ value }}
</parameter>
{% endfor %}</function>
</tool_call>{% endfor %}{% endif %}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"#;

fn tool_tokenizer(template: &str, special_marker: Option<&str>) -> Result<Rc<ChatTokenizer>> {
    let mut alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect::<Vec<_>>();
    alphabet.sort_unstable();
    let vocab: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), id as u32))
        .collect();
    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(vocab, vec![])
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::default().add_prefix_space(false),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer.add_special_tokens(&[
        tokenizers::AddedToken::from("<|im_end|>", true),
        tokenizers::AddedToken::from("<|im_start|>", true),
    ]);
    if let Some(marker) = special_marker {
        tokenizer.add_special_tokens(&[tokenizers::AddedToken::from(marker, true)]);
    }
    let assets = serde_json::from_value(
        json!({"format_version":1,"tokenizer_json":tokenizer.to_string(false).unwrap(),"chat_template":template}),
    )?;
    let tokenizer = Rc::new(ChatTokenizer::from_assets(&assets)?);
    Ok(tokenizer)
}
fn tool_service(context: usize) -> Result<(Rc<Service>, mpsc::Receiver<Command>)> {
    let (service, receiver) = service(context, 1, TOOL_TEMPLATE)?;
    let tokenizer = tool_tokenizer(TOOL_TEMPLATE, None)?;
    assert!(tools::tool_stop(&tokenizer).is_some());
    let mut ready = service.ready.borrow_mut();
    let ready = ready.as_mut().unwrap();
    ready.vocab_size = 258;
    ready.tokenizer = tokenizer;
    ready.tools = true;
    Ok((service.clone(), receiver))
}

fn thinking_template() -> String {
    TOOL_TEMPLATE
        .replace("{% else %}{{ message.content }}{% endif %}",
                 "{% else %}{% if message.reasoning_content %}<think>{{ message.reasoning_content }}</think>{% endif %}{{ message.content }}{% endif %}")
        .replace("<|im_start|>assistant\n{% endif %}", "<|im_start|>assistant\n{% if enable_thinking %}<think>\n{% endif %}{% endif %}")
}
fn thinking_service(context: usize) -> Result<(Rc<Service>, mpsc::Receiver<Command>)> {
    let (service, receiver) = tool_service(context)?;
    let tokenizer = tool_tokenizer(&thinking_template(), None)?;
    service.ready.borrow_mut().as_mut().unwrap().tokenizer = tokenizer;
    Ok((service, receiver))
}

#[test]
fn reasoning_effort_is_boolean_without_native_levels_and_budget_is_optional() -> Result<()> {
    let (service, _) = thinking_service(8192)?;
    let tokenizer = service.ready()?.tokenizer;
    let history = [user("question")];
    let messages = tools::plain_messages(&history)?;
    let mut expected = None;
    for effort in [
        reasoning::Effort::Minimal,
        reasoning::Effort::Low,
        reasoning::Effort::Medium,
        reasoning::Effort::High,
        reasoning::Effort::Xhigh,
    ] {
        let state = reasoning::State::resolve(Some(effort), None, None, Some(0), 16)?.unwrap();
        let rendered = reasoning::render(&tokenizer, &messages, service.today(), Some(&state))?;
        assert_eq!(expected.get_or_insert_with(|| rendered.clone()), &rendered);
        assert!(rendered.trim_end().ends_with("<think>"));
        for (spent, limit) in [(0, 16), (1000, 1)] {
            assert!(
                reasoning::Decoder::new(&reasoning::Plan::new(&state, &tokenizer, spent, limit)?, &tokenizer)?
                    .is_none(),
                "an output limit must not manufacture a thinking cap"
            );
        }
        service.tool_prompt(&history, &policy(2), service.today(), Some(&state), Segment::Initial)?;
    }
    let state = reasoning::State::resolve(Some(reasoning::Effort::High), None, Some(1), Some(0), 128)?.unwrap();
    let mut decoder = reasoning::Decoder::new(&reasoning::Plan::new(&state, &tokenizer, 0, 128)?, &tokenizer)?.unwrap();
    decoder.observe(tokenizer.encode("x")?[0])?;
    assert_eq!(tokenizer.decode(decoder.force(15).unwrap())?, "</think>");
    let disabled = reasoning::render(&tokenizer, &messages, service.today(), None)?;
    assert!(!disabled.trim_end().ends_with("<think>"));
    Ok(())
}

#[test]
fn answer_reserve_uses_actual_prompt_headroom_and_switches_off_monotonically() -> Result<()> {
    let (service, _) = thinking_service(8192)?;
    let tokenizer = service.ready()?.tokenizer;
    let history = [user("question")];
    let messages = tools::plain_messages(&history)?;
    for (output, reserve) in [(128, 32), (512, 128), (1024, 256), (8192, 256)] {
        let state = reasoning::State::resolve(Some(reasoning::Effort::High), None, None, None, output)?.unwrap();
        assert_eq!(state.answer_reserve_tokens, reserve);
    }
    let state = reasoning::State::resolve(Some(reasoning::Effort::High), None, None, None, 8192)?.unwrap();
    let render = |state: Option<&reasoning::State>| -> Result<reasoning::Prompt, ApiError> {
        let text = reasoning::render(&tokenizer, &messages, service.today(), state)?;
        Ok(reasoning::Prompt::text(service.tokenize(&text)?))
    };
    let thinking_length = render(Some(&state))?.tokens.len();
    for (headroom, enabled) in [(300, true), (250, false)] {
        service.max_seq_len.set(thinking_length + headroom);
        let input = reasoning::prepare(&service, Some(&state), 8192, 0, render)?;
        let plan = input.reasoning.as_ref().unwrap();
        assert_eq!(plan.enabled, enabled);
        assert_eq!(
            tokenizer.decode(&input.prompt)?.trim_end().ends_with("<think>"),
            enabled
        );
        if enabled {
            assert_eq!(input.limit, 300);
            assert_eq!(plan.effective_budget_tokens, Some(25));
        } else {
            assert_eq!(plan.disabled_reason, Some("answer_reserve"));
            assert!(input.limit > 250, "the off prompt must recover its prefix tokens");
        }
    }
    // Native effort instructions can themselves exhaust context. Both measured
    // text and an image planner's typed context failure must allow an off retry.
    service.max_seq_len.set(512);
    for planner_rejects in [false, true] {
        let mut modes = Vec::new();
        let input = reasoning::prepare(&service, Some(&state), 8192, 0, |mode| {
            modes.push(mode.is_some());
            if mode.is_some() && planner_rejects {
                return Err(ApiError::new(
                    StatusCode::BAD_REQUEST,
                    "context_length_exceeded",
                    "expanded prompt",
                ));
            }
            Ok(reasoning::Prompt::text(vec![
                U24::new(1);
                if mode.is_some() { 600 } else { 32 }
            ]))
        })?;
        assert_eq!(modes, [true, false]);
        assert_eq!(input.limit, 480);
        assert!(
            !input.reasoning.unwrap().enabled,
            "extra off-mode room must not re-enable thinking"
        );
    }
    Ok(())
}

#[test]
fn automatic_reserve_survives_marker_grace_and_forced_closure() -> Result<()> {
    let (service, _) = thinking_service(8192)?;
    let tokenizer = service.ready()?.tokenizer;
    let state = reasoning::State::resolve(Some(reasoning::Effort::Low), None, None, None, 128)?.unwrap();
    let plan = reasoning::Plan::new(&state, &tokenizer, 0, 128)?;
    let threshold = plan.effective_budget_tokens.unwrap() as usize;
    let mut decoder = reasoning::Decoder::new(&plan, &tokenizer)?.unwrap();
    let mut tokens = tokenizer.encode(&("x".repeat(threshold - 1) + "<"))?;
    assert_eq!(tokens.len(), threshold);
    for &token in &tokens {
        decoder.observe(token)?;
    }
    assert!(decoder.force(128 - tokens.len()).is_none());
    let hidden = tokenizer.token_id("<|im_start|>").unwrap();
    for _ in 0..11 {
        decoder.observe(hidden)?;
        tokens.push(hidden);
    }
    let closing = decoder.force(128 - tokens.len()).unwrap();
    assert_eq!(tokenizer.decode(closing)?, "</think>");
    assert_eq!(128 - tokens.len() - closing.len(), 32);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn exhausted_explicit_thinking_budget_makes_tool_continuation_plain() -> Result<()> {
    let (service, mut receiver) = thinking_service(8192)?;
    let tokenizer = service.ready()?.tokenizer;
    let state = reasoning::State::resolve(Some(reasoning::Effort::High), None, Some(8), None, 1024)?;
    let mut output = service.start_tool_response(
        vec![user("Write a note.")],
        policy(2),
        None,
        1024,
        Sampling::default(),
        service.admit()?,
        state,
    )?;
    let first = generate(next(&mut receiver).await);
    assert!(first.reasoning.as_ref().unwrap().enabled);
    answer_text(
        first,
        &tokenizer,
        &format!("x</think>{}", wire("Title", "text")),
        FinishReason::Eos,
    )
    .await;
    let second = generate(next(&mut receiver).await);
    assert!(!second.reasoning.as_ref().unwrap().enabled);
    assert_eq!(
        second.reasoning.as_ref().unwrap().disabled_reason,
        Some("thinking_budget_exhausted")
    );
    assert!(!tokenizer.decode(&second.prompt)?.trim_end().ends_with("<think>"));
    answer_text(second, &tokenizer, "done", FinishReason::Eos).await;
    let completed = finish(&mut output).await?;
    let items = completed.response["output"].as_array().unwrap();
    assert_eq!(items.iter().filter(|item| item["type"] == "reasoning").count(), 1);
    assert_eq!(items.last().unwrap()["content"][0]["text"], "done");
    assert_eq!(
        completed.response["usage"]["output_tokens_details"]["reasoning_tokens"],
        9
    );
    assert_eq!(completed.response["reasoning"]["segments"][1]["enabled"], false);
    assert_eq!(service.accepted.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn unhelpful_handover_still_allows_a_shorter_nonthinking_prompt() -> Result<()> {
    let (service, mut receiver) = thinking_service(8192)?;
    let tokenizer = service.ready()?.tokenizer;
    let id = service.create_session(SessionSettings::default())?;
    let mut first = service.start_session(
        &id,
        Turn {
            input: "q".into(),
            ..Default::default()
        },
        false,
        service.admit()?,
    )?;
    answer_text(generate(next(&mut receiver).await), &tokenizer, "a", FinishReason::Eos).await;
    finish(&mut first).await?;
    let template = format!(
        "{{% if enable_thinking %}}{}{{% endif %}}{}",
        "p".repeat(8200),
        thinking_template()
    );
    let tokenizer = tool_tokenizer(&template, None)?;
    service.ready.borrow_mut().as_mut().unwrap().tokenizer = tokenizer.clone();
    let mut output = service.start_session(
        &id,
        Turn {
            input: "q".into(),
            max_output_tokens: Some(128),
            reasoning_effort: Some(reasoning::Effort::High),
            ..Default::default()
        },
        false,
        service.admit()?,
    )?;
    let job = futures_util::select_biased! {
        command = receiver.recv().fuse() => generate(command.unwrap()),
        result = output.finish().fuse() => panic!("turn rejected before off fallback: {:?}", result.err().unwrap()),
    };
    assert!(!job.compacting);
    assert!(!job.reasoning.as_ref().unwrap().enabled);
    assert!(!tokenizer.decode(&job.prompt)?.trim_end().ends_with("<think>"));
    answer_text(job, &tokenizer, "answer", FinishReason::Eos).await;
    let completed = finish(&mut output).await?;
    assert_eq!(completed.response["status"], "completed");
    assert_eq!(
        completed.response["usage"]["output_tokens_details"]["reasoning_tokens"],
        0
    );
    let session = service.sessions.borrow().get(&id)?.value();
    assert_eq!(session["compactions"], 0);
    assert_eq!(session["messages"].as_array().unwrap().len(), 4);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn reserve_disabled_session_streams_and_saves_an_ordinary_answer() -> Result<()> {
    let (mut service, mut receiver) = thinking_service(8192)?;
    Rc::get_mut(&mut service).unwrap().cache_mode = clumsy_transformer::decoder::CacheMode::Host;
    let template = "{% if enable_thinking %}thinking {% endif %}".to_owned() + &thinking_template();
    service.ready.borrow_mut().as_mut().unwrap().tokenizer = tool_tokenizer(&template, None)?;
    let tokenizer = service.ready()?.tokenizer;
    let id = service.create_session(SessionSettings {
        auto_compact: false,
        ..Default::default()
    })?;
    let output = service.start_session(
        &id,
        Turn {
            input: "question".into(),
            max_output_tokens: Some(128),
            reasoning_effort: Some(reasoning::Effort::High),
            answer_reserve_tokens: Some(128),
            ..Default::default()
        },
        false,
        service.admit()?,
    )?;
    let job = generate(next(&mut receiver).await);
    assert!(!job.reasoning.as_ref().unwrap().enabled);
    assert!(!tokenizer.decode(&job.prompt)?.trim_end().ends_with("<think>"));
    let prefix = job.stable_prefix_tokens.unwrap();
    assert_eq!(job.prompt[prefix..], tokenizer.encode("<|im_start|>assistant\n")?);
    answer_text(job, &tokenizer, "plain answer", FinishReason::Eos).await;
    let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
    let _client = clumsy_runtime::net::TcpStream::connect(listener.local_addr()?).await?;
    let (peer, _) = listener.accept().await?;
    let response = transport::respond(output, true, LocalSocket::new(peer), transport::View::Responses).await?;
    let wire = String::from_utf8(response.into_body().collect().await?.to_bytes().to_vec())?;
    let events = wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert!(
        !events
            .iter()
            .any(|event| event["type"] == "response.reasoning_text.delta")
    );
    let answer = events
        .iter()
        .filter(|event| event["type"] == "response.output_text.delta")
        .map(|event| event["delta"].as_str().unwrap())
        .collect::<String>();
    assert_eq!(answer, "plain answer");
    let final_response = &events.last().unwrap()["response"];
    assert_eq!(final_response["status"], "completed");
    assert_eq!(final_response["usage"]["output_tokens_details"]["reasoning_tokens"], 0);
    assert_eq!(final_response["reasoning"]["segments"][0]["enabled"], false);
    let session = service.sessions.borrow().get(&id)?.value();
    assert_eq!(session["messages"].as_array().unwrap().len(), 2);
    assert_eq!(session["messages"][1]["role"], "assistant");
    assert_eq!(session["messages"][1]["content"], "plain answer");
    Ok(())
}

#[test]
fn native_effort_reaches_plain_tool_and_prefix_prompts_without_hiding_rejections() -> Result<()> {
    let (service, _) = thinking_service(8192)?;
    let template = concat!(
        "{% if reasoning_effort is defined and reasoning_effort not in ['low', 'high'] %}",
        "{{ raise_exception('unsupported native effort') }}{% endif %}",
        "native={{ reasoning_effort if reasoning_effort is defined else 'default' }}\n"
    )
    .to_owned()
        + &thinking_template().replace(
            "if message.reasoning_content %}",
            "if message.reasoning_content and reasoning_effort is defined %}",
        );
    let tokenizer = tool_tokenizer(&template, None)?;
    service.ready.borrow_mut().as_mut().unwrap().tokenizer = tokenizer.clone();
    let history = [user("question")];
    let messages = tools::plain_messages(&history)?;
    for (effort, label) in [(reasoning::Effort::Low, "low"), (reasoning::Effort::High, "high")] {
        let state = reasoning::State::resolve(Some(effort), None, None, None, 128)?.unwrap();
        let rendered = reasoning::render(&tokenizer, &messages, service.today(), Some(&state))?;
        assert!(rendered.starts_with(&format!("native={label}\n")));
        let prefix =
            tokenizer.render_structured_prefix(&messages, reasoning::options(Some(&state)), service.today())?;
        assert!(rendered.starts_with(&prefix));
        let prompt = service.tool_prompt(&history, &policy(2), service.today(), Some(&state), Segment::Initial)?;
        assert!(tokenizer.decode(&prompt)?.starts_with(&format!("native={label}\n")));
    }
    let budget_only = reasoning::State::resolve(None, None, Some(32), None, 128)?.unwrap();
    let rendered = reasoning::render(&tokenizer, &messages, service.today(), Some(&budget_only))?;
    assert!(rendered.starts_with("native=default\n"));
    let unsupported = reasoning::State::resolve(Some(reasoning::Effort::Medium), None, None, None, 128)?.unwrap();
    let error = reasoning::render(&tokenizer, &messages, service.today(), Some(&unsupported)).unwrap_err();
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    assert!(error.message.contains("unsupported native effort"));
    let error = service
        .tool_prompt(
            &history,
            &policy(2),
            service.today(),
            Some(&unsupported),
            Segment::Initial,
        )
        .unwrap_err();
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    assert!(error.message.contains("unsupported native effort"));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn failed_stream_keeps_recorded_reasoning_plans_including_disabled_mode() -> Result<()> {
    for (started, reserve) in [(false, 32), (true, 32), (true, 128)] {
        let (service, mut receiver) = thinking_service(8192)?;
        let id = service.create_session(SessionSettings {
            auto_compact: false,
            ..Default::default()
        })?;
        let before = service.sessions.borrow().get(&id)?.value();
        let output = service.start_session(
            &id,
            Turn {
                input: "question".into(),
                max_output_tokens: Some(128),
                reasoning_effort: Some(reasoning::Effort::High),
                answer_reserve_tokens: Some(reserve),
                ..Default::default()
            },
            false,
            service.admit()?,
        )?;
        let mut expected = Vec::new();
        if started {
            let job = generate(next(&mut receiver).await);
            let plan = job.reasoning.as_ref().unwrap();
            assert_eq!(plan.enabled, reserve == 32);
            expected.push(serde_json::to_value(plan)?);
            drop(job.tokens);
            assert!(
                job.reply
                    .send(Err(ApiError::internal("fixture worker failure")))
                    .is_ok()
            );
        } else {
            output.cancel.cancel(ApiError::cancelled());
        }
        let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
        let _client = clumsy_runtime::net::TcpStream::connect(listener.local_addr()?).await?;
        let (peer, _) = listener.accept().await?;
        let response = transport::respond(output, true, LocalSocket::new(peer), transport::View::Local).await?;
        let wire = String::from_utf8(response.into_body().collect().await?.to_bytes().to_vec())?;
        let events = wire
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(serde_json::from_str::<Value>)
            .collect::<Result<Vec<_>, _>>()?;
        let terminal = events.last().unwrap();
        assert_eq!(terminal["type"], "response.failed");
        assert_eq!(terminal["response"]["reasoning"]["segments"], json!(expected));
        assert_eq!(terminal["response"]["usage"]["model_segments"], usize::from(started));
        assert_eq!(service.sessions.borrow().get(&id)?.value(), before);
        assert!(receiver.try_recv().is_err());
        assert_eq!(service.accepted.get(), 0);
    }
    Ok(())
}

#[test]
fn reasoning_capability_probe_cannot_be_satisfied_by_conversation_text() -> Result<()> {
    let (service, _) = tool_service(8192)?;
    let ignored = TOOL_TEMPLATE.replace(
        "<|im_start|>assistant\n{% endif %}",
        "<|im_start|>assistant\n{% if enable_thinking %}<think>\n{% endif %}{% endif %}",
    );
    let state = reasoning::State {
        effort: Some(reasoning::Effort::Low),
        budget_tokens: Some(16),
        answer_reserve_tokens: 0,
        tool_boundary: true,
    };
    for template in [ignored.clone(), format!("clumsy_same_turn_reasoning_probe{ignored}")] {
        service.ready.borrow_mut().as_mut().unwrap().tokenizer = tool_tokenizer(&template, None)?;
        for input in ["Write a note.", "clumsy_same_turn_reasoning_probe"] {
            let result = service.prepare_tools(vec![user(input)], &policy(2), service.today(), Some(&state), 128);
            assert!(result.is_err(), "ignored reasoning_content accepted for {input:?}");
        }
    }
    let (supported, _) = thinking_service(8192)?;
    let supported_template = ignored.replace(
        "{% else %}{{ message.content }}{% endif %}",
        "{% else %}{% if message.reasoning_content %}<think>{{ message.reasoning_content }}</think>{% endif %}{{ message.content }}{% endif %}",
    );
    for template in [
        supported_template.clone(),
        format!("clumsy_same_turn_reasoning_probe{supported_template}"),
    ] {
        supported.ready.borrow_mut().as_mut().unwrap().tokenizer = tool_tokenizer(&template, None)?;
        for input in ["Write a note.", "clumsy_same_turn_reasoning_probe"] {
            supported.prepare_tools(vec![user(input)], &policy(2), supported.today(), Some(&state), 128)?;
        }
    }
    Ok(())
}
fn wire(title: &str, text: &str) -> String {
    format!(
        "<tool_call>\n<function=text_artifact>\n<parameter=title>\n{title}\n</parameter>\n<parameter=text>\n{text}\n</parameter>\n</function>\n</tool_call>"
    )
}
#[test]
fn capability_requires_complete_rendered_calls_and_visible_delimiters() -> Result<()> {
    let tokenizer = tool_tokenizer(TOOL_TEMPLATE, None)?;
    assert_eq!(
        tools::tool_stop(&tokenizer),
        Some(tokenizer.token_id("<|im_end|>").unwrap())
    );
    let malformed = tool_tokenizer(&TOOL_TEMPLATE.replace("<tool_call>", ""), None)?;
    assert!(tools::tool_stop(&malformed).is_none());
    for marker in [
        "<tool_call>",
        "</parameter>",
        "</function>",
        "<function=text_artifact>",
        "<parameter=title>",
    ] {
        let tokenizer = tool_tokenizer(TOOL_TEMPLATE, Some(marker))?;
        assert!(
            tools::tool_stop(&tokenizer).is_none(),
            "tool capability must reject erased {marker}"
        );
        if marker.starts_with("<function=") || marker.starts_with("<parameter=") {
            assert!(tokenizer.qwen3_tool_stop("other", &["value"]).is_some());
        }
    }
    let prose = tool_tokenizer(
        "<function=example><parameter=x>text</parameter></function><tool_response>text</tool_response>",
        None,
    )?;
    assert!(tools::tool_stop(&prose).is_none());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn missing_resident_plan_rejects_new_tools_before_generation() -> Result<()> {
    let (service, mut receiver) = tool_service(8192)?;
    *service.resources.bundle.borrow_mut() = None;
    let error = service
        .start_tool_response(
            vec![user("Write a note.")],
            policy(2),
            None,
            128,
            Sampling::default(),
            service.admit()?,
            None,
        )
        .err()
        .expect("a nonresident plan cannot execute artifact tools");
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    assert_eq!(error.code, "tools_unsupported");
    assert!(error.message.contains("fully resident"));
    assert!(receiver.try_recv().is_err());
    assert_eq!(service.accepted.get(), 0);
    assert!(!service.phase_busy.get());
    assert_eq!(service.artifacts.borrow().revision, 0);
    // A previous call/result transcript still uses the tokenizer protocol;
    // replay without enabled tools needs no child component plan.
    service.tool_prompt(
        &[user("Continue.")],
        &Policy::default(),
        service.today(),
        None,
        Segment::Initial,
    )?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn interrupted_worker_keeps_observed_cache_and_timing() -> Result<()> {
    let (service, receiver) = service(64, 1, TEMPLATE)?;
    let model = clumsy_transformer::AutoTransformerModel::load(
        fixtures::fixture("smollm3"),
        Device::Cpu,
        DecoderConfig {
            max_seq_len: 64,
            block_size: 2,
            ..Default::default()
        },
    )
    .await?;
    let worker = clumsy_runtime::spawn(super::super::generate(
        model.into_generator(std::num::NonZeroUsize::new(16).unwrap())?,
        receiver,
        service.clone(),
    ));
    let prompt = vec![U24::new(1); 16];
    let (warm, warm_output, _) = service.operation(None, 16, Sampling::default(), None, service.admit()?);
    service.generate_text(&warm, prompt.clone(), 1, false).await?;
    drop(warm_output);
    drop(warm);

    let (operation, output, _) = service.operation(None, 16, Sampling::default(), None, service.admit()?);
    let mut segment = Box::pin(service.generate_text(&operation, prompt, 16, false));
    let observed = clumsy_runtime::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| {
            if let Poll::Ready(result) = segment.as_mut().poll(cx) {
                return Poll::Ready(Err(anyhow::anyhow!(
                    "segment ended before interruption: {:?}",
                    result.as_ref().map(|r| r.generated.tokens.len())
                )));
            }
            let metrics = service
                .status
                .borrow()
                .recent
                .iter()
                .find(|item| item.borrow().request_id == operation.meta.id)
                .map(|row| row.borrow().metrics());
            if let Some(metrics) = metrics
                && metrics.cached_tokens > 0
                && metrics.output_tokens >= 2
            {
                return Poll::Ready(Ok(metrics));
            }
            Poll::Pending
        }),
    )
    .await??;
    operation.cancel.cancel(ApiError::cancelled());
    assert!(
        clumsy_runtime::time::timeout(Duration::from_secs(5), segment)
            .await?
            .is_err()
    );
    service.finish_operation(&operation, &Err(ApiError::cancelled()));
    let final_metrics = service
        .status
        .borrow()
        .recent
        .iter()
        .find(|item| item.borrow().request_id == operation.meta.id)
        .unwrap()
        .borrow()
        .metrics();
    let usage = output.accounting.borrow().usage().value();
    let _ = worker.cancel().await;
    assert!(observed.ttft_ms.is_some());
    assert_eq!(final_metrics.cached_tokens, observed.cached_tokens);
    assert_eq!(usage["input_tokens_details"]["cached_tokens"], observed.cached_tokens);
    assert_eq!(final_metrics.ttft_ms, observed.ttft_ms);
    assert!(final_metrics.queue_ms.unwrap() >= observed.queue_ms.unwrap());
    assert!(final_metrics.decode_tokens_per_second.is_some());
    assert!(final_metrics.output_tokens >= observed.output_tokens);
    Ok(())
}
fn policy(max: u32) -> Policy {
    Policy::new(
        vec![Selection::TextArtifact],
        Some(max),
        residency::Policy::Resident,
        None,
        None,
    )
    .unwrap()
}

#[clumsy_compute_macros::test]
async fn phase_host_denial_precedes_worker_release_and_artifact_acceptance() -> Result<()> {
    let (mut service, mut receiver) = tool_service(8192)?;
    Rc::get_mut(&mut service).unwrap().resources.policy.host_bytes = Some(0);
    let (_controller, mut changes) = lifecycle::Controller::with_instance(service.clone());
    service.can_release.set(true);
    let tokenizer = service.ready()?.tokenizer;
    let mut tools = policy(2);
    tools.residency = residency::Policy::ReleaseReplay;
    let mut output = service.start_tool_response(
        vec![user("Write.")],
        tools,
        None,
        2048,
        Sampling::default(),
        service.admit()?,
        None,
    )?;
    answer_text(
        generate(next(&mut receiver).await),
        &tokenizer,
        &wire("Note", "body"),
        FinishReason::Eos,
    )
    .await;
    let error = finish(&mut output).await.err().expect("host policy must reject");
    assert_eq!(error.code, "memory_admission_failed");
    assert_eq!(service.phase.get(), ModelState::Ready);
    assert_eq!(service.artifacts.borrow().revision, 0);
    assert_eq!(output.accounting.borrow().tool_calls, 0);
    assert!(changes.try_recv().is_err());
    assert_eq!(service.accepted.get(), 0);
    assert!(!service.phase_busy.get());
    assert!(!service.exclusive.get());
    let report = service.status.borrow().memory_admission.clone().unwrap();
    assert!(!report.accepted);
    assert_eq!(
        report
            .phases
            .iter()
            .map(|phase| phase.name.as_ref())
            .collect::<Vec<_>>(),
        ["text_artifact", "return_to_text"]
    );
    assert!(service.admit().is_ok());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn post_release_return_denial_rolls_back_before_publication() -> Result<()> {
    let (service, mut receiver) = tool_service(8192)?;
    let mut bundle = clumsy_nn::resource::Bundle::default();
    let backing = bundle.backing("text", clumsy_nn::resource::Arena::on(&Device::Cpu)?, 100);
    bundle.component("text", [backing])?;
    *service.resources.bundle.borrow_mut() = Some(bundle);
    let snapshots = Rc::new(Cell::new(0));
    let observed = snapshots.clone();
    *service.resources.capacity.borrow_mut() = Some(Rc::new(move |_| {
        let index = observed.get();
        observed.set(index + 1);
        Ok(Some(clumsy_tensor::memory::AllocationMemory {
            device: clumsy_tensor::DeviceMemory {
                free_bytes: if index == 1 { 99 } else { 100 },
                total_bytes: 1000,
            },
            pool: None,
        }))
    }));
    let (_controller, mut changes) = lifecycle::Controller::with_instance(service.clone());
    service.can_release.set(true);
    let tokenizer = service.ready()?.tokenizer;
    let mut tools = policy(2);
    tools.residency = residency::Policy::ReleaseReplay;
    let mut output = service.start_tool_response(
        vec![user("Write.")],
        tools,
        None,
        2048,
        Sampling::default(),
        service.admit()?,
        None,
    )?;
    answer_text(
        generate(next(&mut receiver).await),
        &tokenizer,
        &wire("Note", "body"),
        FinishReason::Eos,
    )
    .await;
    let change = clumsy_runtime::time::timeout(Duration::from_secs(5), changes.recv())
        .await?
        .unwrap();
    let lifecycle::Change::Release(residency::Transition {
        reply,
        permit,
        tool: Some(_),
        ..
    }) = change
    else {
        panic!("expected release");
    };
    let ready = service.ready.borrow_mut().take().unwrap();
    service.set_phase(ModelState::Released);
    reply.send(Ok(())).unwrap();
    drop(permit);
    let change = clumsy_runtime::time::timeout(Duration::from_secs(5), changes.recv())
        .await?
        .unwrap();
    let lifecycle::Change::Restore(residency::Transition {
        reply,
        permit,
        tool: Some(accounting),
        ..
    }) = change
    else {
        panic!("expected rollback restore");
    };
    assert_eq!(service.artifacts.borrow().revision, 0);
    assert_eq!(accounting.borrow().tool_calls, 0);
    assert!(service.phase_busy.get());
    service.check_return_resources(&permit, &accounting)?;
    *service.ready.borrow_mut() = Some(ready);
    *service.device.borrow_mut() = Some(Device::Cpu);
    service.set_phase(ModelState::Ready);
    reply.send(Ok(())).unwrap();
    drop(permit);
    let error = finish(&mut output).await.err().expect("fresh capacity must reject");
    assert_eq!(error.code, "memory_admission_failed");
    assert_eq!(snapshots.get(), 3, "pre-release, post-release, fresh rollback check");
    assert_eq!(service.phase.get(), ModelState::Ready);
    assert_eq!(service.artifacts.borrow().revision, 0);
    assert!(!service.phase_busy.get());
    assert_eq!(service.accepted.get(), 0);
    assert!(service.admit().is_ok());
    let reports = &output.accounting.borrow().memory_admissions;
    assert!(reports[0].accepted && !reports[1].accepted && reports[2].accepted);
    assert_eq!(reports[1].phases[1].devices[0].shortfall_bytes, Some(1));
    Ok(())
}

#[test]
fn api_replay_requires_completed_paired_valid_calls() {
    let call = json!({"type":"function_call","id":"fc_1","call_id":"call_1","name":"text_artifact",
        "arguments":json!({"title":"Note","text":"body"}).to_string(),"status":"completed"});
    let result = json!({"type":"function_call_output","id":"fco_1","call_id":"call_1",
        "output":json!({"ok":false,"error":{"code":"artifact_capacity"}}).to_string(),"status":"completed"});
    let mut mismatched = result.clone();
    mismatched["call_id"] = "call_2".into();
    let mut incomplete = call.clone();
    incomplete["status"] = "incomplete".into();
    let mut unknown = call.clone();
    unknown["name"] = "unregistered".into();
    let mut invalid = call.clone();
    invalid["arguments"] = r#"{"title":7,"text":"body"}"#.into();
    for (label, items, valid) in [
        ("typed failure round trip", vec![call.clone(), result.clone()], true),
        ("missing result", vec![call.clone()], false),
        ("unmatched result", vec![result.clone()], false),
        (
            "duplicate call ID",
            vec![call.clone(), result.clone(), call.clone(), result.clone()],
            false,
        ),
        ("mismatched result", vec![call.clone(), mismatched], false),
        ("incomplete call", vec![incomplete, result.clone()], false),
        (
            "historical caller function without a current declaration",
            vec![unknown, result.clone()],
            true,
        ),
        ("invalid arguments", vec![invalid, result], false),
    ] {
        let mut input = vec![json!({"role":"user","content":"Write a note."})];
        input.extend(items);
        input.push(json!({"role":"user","content":"Continue."}));
        let mut body = serde_json::to_vec(&json!({"model":"tiny","input":input})).unwrap();
        let mut buffers = simd_json::Buffers::default();
        let accepted = openai::parse_request(&mut body, &mut buffers)
            .and_then(|request| openai::history(&request.input, request.instructions.as_deref().map(Rc::from)))
            .is_ok();
        assert_eq!(accepted, valid, "{label}");
    }
}

#[clumsy_compute_macros::test]
async fn committed_ids_are_idempotent_and_tool_failure_can_continue() -> Result<()> {
    let (service, mut receiver) = tool_service(8192)?;
    let tokenizer = service.ready()?.tokenizer.clone();
    let mut output = service.start_tool_response(
        vec![user("Write.")],
        policy(2),
        None,
        2048,
        Sampling::default(),
        service.admit()?,
        None,
    )?;
    let job = generate(next(&mut receiver).await);
    for index in 0..128 {
        let mut store = service.artifacts.borrow_mut();
        let call = format!("fixture_{index}");
        let first = store.publish(
            &job.meta,
            &call,
            crate::server::tools::Arguments {
                title: "Stored".into(),
                text: "original".into(),
            },
        );
        let repeated = store.publish(
            &job.meta,
            &call,
            crate::server::tools::Arguments {
                title: "Changed".into(),
                text: "replacement".into(),
            },
        );
        assert_eq!(first, repeated);
    }
    assert_eq!(service.artifacts.borrow().revision, 128);
    let retained = service.artifacts.borrow().managed_bytes();
    assert!(retained > 128 * "original".len() as u64);
    answer_text(job, &tokenizer, &wire("Full store", "new content"), FinishReason::Eos).await;
    let continuation = generate(next(&mut receiver).await);
    assert!(tokenizer.decode(&continuation.prompt)?.contains("artifact_capacity"));
    answer_text(
        continuation,
        &tokenizer,
        "The artifact store is full.",
        FinishReason::Eos,
    )
    .await;
    let done = finish(&mut output).await?;
    assert_eq!(done.response["status"], "completed");
    assert_eq!(done.metrics.tool_calls, 1);
    let result: Value = serde_json::from_str(done.response["output"][1]["output"].as_str().unwrap())?;
    assert_eq!(result["ok"], false);
    assert_eq!(result["error"]["code"], "artifact_capacity");
    assert_eq!(service.artifacts.borrow().list(None).len(), 128);
    assert_eq!(
        service.artifacts.borrow().managed_bytes(),
        retained,
        "failed publication retains no payload charge"
    );
    service.set_phase(ModelState::Retired);
    assert_eq!(
        service.artifacts.borrow().get("artifact_fixture_0")?["text"],
        "original"
    );
    service.artifacts.borrow_mut().remove("artifact_fixture_0")?;
    assert_eq!(service.artifacts.borrow().revision, 129);
    assert_eq!(service.artifacts.borrow().list(None).len(), 127);
    assert!(service.artifacts.borrow().managed_bytes() < retained);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn streaming_items_keep_ids_order_usage_and_one_terminal_envelope() -> Result<()> {
    for cancel in [false, true] {
        let (service, mut receiver) = tool_service(8192)?;
        let tokenizer = service.ready()?.tokenizer.clone();
        let output = service.start_tool_response(
            vec![user("Write.")],
            policy(2),
            None,
            2048,
            Sampling::default(),
            service.admit()?,
            None,
        )?;
        let cancellation = output.cancel.clone();
        let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
        let _client = clumsy_runtime::net::TcpStream::connect(listener.local_addr()?).await?;
        let (peer, _) = listener.accept().await?;
        let response = transport::respond(output, true, LocalSocket::new(peer), transport::View::Local).await?;
        let generated = answer_text(
            generate(next(&mut receiver).await),
            &tokenizer,
            &wire("Note", "body"),
            FinishReason::Eos,
        )
        .await;
        let continuation = generate(next(&mut receiver).await);
        let prior_cached = continuation.accounting.borrow().cached_tokens;
        if cancel {
            let now = Instant::now();
            let active = Active {
                reasoning: None,
                job: continuation,
                history: Vec::new(),
                tokens: vec![U24::new(1); 2],
                cached_tokens: 7,
                admitted: Some(now),
                first: Some(now),
                last: Some(now),
            };
            active.observe_progress();
            cancellation.cancel(ApiError::cancelled());
            drop(active);
        } else {
            answer_text(continuation, &tokenizer, "Created.", FinishReason::Eos).await;
        }
        let bytes = response.into_body().collect().await?.to_bytes();
        let text = String::from_utf8(bytes.to_vec())?;
        let events = text
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(serde_json::from_str::<Value>)
            .collect::<Result<Vec<_>, _>>()?;
        for (index, event) in events.iter().enumerate() {
            assert_eq!(event["sequence_number"], index);
        }
        assert_eq!(events.iter().filter(|e| e["type"] == "response.created").count(), 1);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(
                    e["type"].as_str(),
                    Some("response.completed" | "response.incomplete" | "response.failed")
                ))
                .count(),
            1
        );
        let items = events
            .iter()
            .filter(|e| e["type"] == "response.output_item.done")
            .map(|event| event["item"].clone())
            .collect::<Vec<_>>();
        let terminal = events.last().unwrap();
        assert_eq!(terminal["response"]["output"], json!(items));
        assert_eq!(items[0]["call_id"], items[1]["call_id"]);
        assert_eq!(terminal["response"]["usage"]["tool_calls"], 1);
        assert!(terminal["response"]["usage"]["output_tokens"].as_u64().unwrap() >= generated as u64);
        if cancel {
            assert_eq!(
                terminal["response"]["usage"]["input_tokens_details"]["cached_tokens"],
                prior_cached + 7
            );
            assert_eq!(terminal["response"]["usage"]["output_tokens"], generated + 2);
        }
        for event in events.iter().filter(|e| e["type"] == "response.output_text.delta") {
            assert!(!event["delta"].as_str().unwrap().contains("<tool_call>"));
        }
        assert_eq!(
            terminal["type"],
            if cancel {
                "response.failed"
            } else {
                "response.completed"
            }
        );
        assert_eq!(service.artifacts.borrow().list(None).len(), 1);
    }
    Ok(())
}
fn user(text: &str) -> HistoryItem {
    Message {
        role: Role::User,
        content: text.into(),
    }
    .into()
}
async fn answer_text(job: Job, tokenizer: &ChatTokenizer, text: &str, finish: FinishReason) -> usize {
    let mut tokens = tokenizer.encode(text).unwrap();
    if finish == FinishReason::Eos {
        tokens.push(tokenizer.token_id("<|im_end|>").unwrap());
    }
    assert!(
        tokens.len() <= job.limit as usize,
        "fixture exceeds the actual segment allowance"
    );
    let count = tokens.len();
    for token in &tokens {
        job.tokens.send(*token).await.unwrap();
    }
    let now = Instant::now();
    let _ = job.reply.send(Ok(Generated {
        tokens,
        cached_tokens: 16,
        finish,
        admitted: Some(now),
        first: Some(now),
        last: Some(now),
        queued: job.queued,
    }));
    count
}
fn generate(command: Command) -> Job {
    match command {
        Command::Generate(job) => job,
        _ => panic!("expected generation without lifecycle or another admission"),
    }
}

#[clumsy_compute_macros::test]
async fn two_tools_share_one_admission_identity_budget_and_transaction() -> Result<()> {
    for thinking in [false, true] {
        for residency in [residency::Policy::Resident, residency::Policy::ReleaseReplay] {
            let (service, mut receiver) = if thinking {
                thinking_service(8192)?
            } else {
                tool_service(8192)?
            };
            let (_controller, mut changes) = lifecycle::Controller::with_instance(service.clone());
            service.can_release.set(true);
            let tokenizer = service.ready()?.tokenizer.clone();
            let id = service.create_session(SessionSettings {
                auto_compact: true,
                ..Default::default()
            })?;
            let mut output = service.start_session(
                &id,
                Turn {
                    input: "Create two notes, then summarize.".into(),
                    reasoning_effort: thinking.then_some(reasoning::Effort::High),
                    tools: vec![Selection::TextArtifact],
                    max_tool_calls: Some(2),
                    tool_residency: residency,
                    max_output_tokens: Some(2048),
                    ..Default::default()
                },
                false,
                service.admit()?,
            )?;
            let response_id = output.meta.id.clone();
            let mut input_tokens = 0;
            let mut output_tokens = 0;
            let mut first_input = 0;
            for (index, text) in [
                if thinking {
                    format!("first_thought</think>{}", wire("First", "  λ\n"))
                } else {
                    wire("First", "  λ\n")
                },
                if thinking {
                    format!("second_thought{}</think>", wire("Second", "007"))
                } else {
                    wire("Second", "007")
                },
                if thinking {
                    "final_thought</think>Both notes are ready.".into()
                } else {
                    "Both notes are ready.".into()
                },
            ]
            .into_iter()
            .enumerate()
            {
                if index > 0 && residency == residency::Policy::ReleaseReplay {
                    simulate_transition(&service, &mut changes, &mut receiver, index - 1).await?;
                }
                let job = generate(next(&mut receiver).await);
                assert_eq!(job.meta.id, response_id);
                assert_eq!(job.limit as usize, 2048 - output_tokens);
                assert_eq!(service.accepted.get(), 1);
                if index == 0 {
                    first_input = job.prompt.len();
                } else {
                    let prompt = tokenizer.decode(&job.prompt)?;
                    if thinking {
                        assert!(prompt.contains("<think>first_thought</think>"), "{prompt}");
                        if index == 2 {
                            assert!(prompt.contains("<think>second_thought</think>"), "{prompt}");
                        }
                    }
                    assert!(prompt.contains("<function=text_artifact>"));
                    assert!(prompt.contains("<tool_response>"));
                    assert!(prompt.contains(&format!("call_{response_id}_0")));
                    assert!(prompt.contains("  λ\\n") || prompt.contains("  λ\n"));
                }
                input_tokens += job.prompt.len();
                output_tokens += answer_text(job, &tokenizer, &text, FinishReason::Eos).await;
            }
            let mut emitted = Vec::new();
            let mut phases = Vec::new();
            let completed = loop {
                match output.next().await.unwrap()? {
                    Event::Item(item) => emitted.push(json!(item)),
                    Event::Finished(result) => break WireResult::from(result),
                    Event::Answer(_) | Event::Thought { .. } => panic!("tool segments must not stream raw text"),
                    Event::Phase(phase) => phases.push(json!(phase)),
                }
            };
            assert_eq!(completed.response["output"], json!(emitted));
            let expected = if thinking {
                vec![
                    "reasoning",
                    "function_call",
                    "function_call_output",
                    "reasoning",
                    "function_call",
                    "function_call_output",
                    "reasoning",
                    "message",
                ]
            } else {
                vec![
                    "function_call",
                    "function_call_output",
                    "function_call",
                    "function_call_output",
                    "message",
                ]
            };
            assert_eq!(
                emitted
                    .iter()
                    .map(|item| item["type"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                expected
            );
            let calls = emitted
                .iter()
                .filter(|item| item["type"] == "function_call")
                .collect::<Vec<_>>();
            let results = emitted
                .iter()
                .filter(|item| item["type"] == "function_call_output")
                .collect::<Vec<_>>();
            assert_eq!(calls[0]["call_id"], results[0]["call_id"]);
            assert_eq!(calls[1]["call_id"], results[1]["call_id"]);
            assert_ne!(calls[0]["call_id"], calls[1]["call_id"]);
            let thought_tokens = completed.response["usage"]["output_tokens_details"]["reasoning_tokens"]
                .as_u64()
                .unwrap();
            let expected_reasoning = if thinking {
                [
                    "first_thought</think>",
                    "second_thought<tool_call>",
                    "final_thought</think>",
                ]
                .into_iter()
                .map(|text| tokenizer.encode(text).unwrap().len())
                .sum::<usize>()
            } else {
                0
            };
            assert_eq!(thought_tokens as usize, expected_reasoning);
            let unique = emitted
                .iter()
                .map(|item| item["id"].as_str().unwrap())
                .collect::<std::collections::BTreeSet<_>>();
            assert_eq!(unique.len(), emitted.len());
            assert_eq!(completed.metrics.input_tokens, input_tokens);
            assert_eq!(completed.metrics.output_tokens, output_tokens);
            assert_eq!(completed.metrics.cached_tokens, 48);
            assert_eq!(completed.metrics.replayed_input_tokens, input_tokens - first_input);
            assert_eq!(completed.metrics.tool_calls, 2);
            assert_eq!(completed.metrics.model_segments, 3);
            assert_eq!(
                completed.metrics.model_reloads,
                if residency == residency::Policy::ReleaseReplay {
                    2
                } else {
                    0
                }
            );
            if residency == residency::Policy::ReleaseReplay {
                assert_eq!(completed.metrics.releases.len(), 2);
                assert_eq!(
                    service
                        .sessions
                        .borrow()
                        .retained_histories(service.instance_id, None)
                        .len(),
                    1,
                    "only the final worker's history can be republished"
                );
                assert_eq!(
                    phases,
                    [
                        "generating",
                        "unloading_model",
                        "running_tool",
                        "reloading_model",
                        "continuing",
                        "unloading_model",
                        "running_tool",
                        "reloading_model",
                        "continuing"
                    ]
                );
            }
            assert_eq!(
                completed.response["usage"]["total_tokens"],
                input_tokens + output_tokens
            );
            assert_eq!(service.artifacts.borrow().list(None).len(), 2);
            let session = service.sessions.borrow().get(&id)?.value();
            assert_eq!(session["revision"], 1);
            assert_eq!(
                session["messages"].as_array().unwrap().len(),
                if thinking { 9 } else { 6 }
            );
            assert_eq!(session["tool_history"], true);
            assert_eq!(session["regeneration"]["supported"], false);
            let replay = Turn {
                regenerate_revision: Some(1),
                ..Default::default()
            };
            let error = service
                .start_session(&id, replay, false, service.admit()?)
                .err()
                .unwrap();
            assert_eq!(error.code, "regeneration_unavailable");
            assert_eq!(service.accepted.get(), 0);
            assert!(output.next().await.is_none());
            assert!(receiver.try_recv().is_err());

            // The exact API output can be replayed; history alone grants no new calls.
            let mut replay = vec![json!({"role":"user","content":"Create two notes."})];
            replay.extend(emitted);
            replay.push(json!({"role":"user","content":"Continue."}));
            let mut body = serde_json::to_vec(&json!({"model":"tiny","input":replay}))?;
            let parsed = openai::parse_request(&mut body, &mut simd_json::Buffers::default())?;
            let history = openai::history(&parsed.input, parsed.instructions.as_deref().map(Rc::from))?;
            *service.resources.bundle.borrow_mut() = None;
            let rendered =
                service.tool_prompt(&history, &Policy::default(), service.today(), None, Segment::Initial)?;
            let rendered = tokenizer.decode(&rendered)?;
            assert!(rendered.contains("<tool_response>"));
            assert!(!rendered.contains("first_thought"));
            assert!(!rendered.contains("second_thought"));
            assert!(!rendered.contains("final_thought"));
            assert_eq!(service.artifacts.borrow().list(None).len(), 2);
            assert!(
                service
                    .start_session(&id, Turn::default(), true, service.admit()?)
                    .is_err()
            );
        }
    }
    Ok(())
}

// Contract fixture: exercise the real parser/loop with controlled lifecycle
// acknowledgements. Native worker destruction is qualified separately.
async fn simulate_transition(
    service: &Rc<Service>,
    changes: &mut mpsc::Receiver<lifecycle::Change>,
    receiver: &mut mpsc::Receiver<Command>,
    published: usize,
) -> Result<()> {
    let release = clumsy_runtime::time::timeout(Duration::from_secs(5), changes.recv())
        .await?
        .unwrap();
    let lifecycle::Change::Release(residency::Transition {
        reply,
        tool: Some(accounting),
        permit,
        ..
    }) = release
    else {
        panic!("expected release");
    };
    assert!(service.admit().is_err());
    assert_eq!(
        service.artifacts.borrow().list(None).len(),
        published,
        "tool cannot execute before release acknowledgement"
    );
    let mut ready = service.ready.borrow_mut().take().unwrap();
    service.sessions.borrow_mut().retire_instance(service.instance_id);
    service.pending_histories.borrow_mut().clear();
    service.set_phase(ModelState::Released);
    accounting.borrow_mut().releases.push(residency::Release {
        worker_generation: service.worker_generation.get(),
        resident_weight_bytes: 0,
        cache_allocated_bytes: 0,
        before: None,
        after: None,
    });
    reply.send(Ok(())).unwrap();
    drop(permit);
    let restore = clumsy_runtime::time::timeout(Duration::from_secs(5), changes.recv())
        .await?
        .unwrap();
    let lifecycle::Change::Restore(residency::Transition {
        reply,
        tool: Some(accounting),
        permit,
        ..
    }) = restore
    else {
        panic!("expected restore");
    };
    assert_eq!(service.artifacts.borrow().list(None).len(), published + 1);
    assert!(service.admit().is_err());
    let (queue, next) = mpsc::channel(service.capacity + 1);
    ready.queue = queue;
    *receiver = next;
    *service.ready.borrow_mut() = Some(ready);
    *service.device.borrow_mut() = Some(Device::Cpu);
    service.worker_generation.set(service.worker_generation.get() + 1);
    accounting.borrow_mut().model_reloads += 1;
    service.set_phase(ModelState::Ready);
    reply.send(Ok(())).unwrap();
    drop(permit);
    Ok(())
}

#[test]
fn replay_reserves_the_existing_admission_and_rejects_conflicts() -> Result<()> {
    let (service, _) = tool_service(8192)?;
    let (_controller, _changes) = lifecycle::Controller::with_instance(service.clone());
    service.can_release.set(true);
    assert!(Policy::new(vec![], None, residency::Policy::ReleaseReplay, None, None).is_err());
    let first = service.admit()?;
    // The capacity-one fixture rejects another body reader at admission.
    assert!(service.admit().is_err());
    service.claim_residency(residency::Policy::ReleaseReplay, &first)?;
    let cleanup = first.clone();
    drop(first);
    assert!(service.exclusive.get());
    assert!(service.admit().is_err());
    drop(cleanup);
    assert!(!service.exclusive.get());
    assert!(service.admit().is_ok());
    let (other, _) = crate::server::tests::service_with_compaction(8192, 2, TOOL_TEMPLATE, 64)?;
    let (_controller, _changes) = lifecycle::Controller::with_instance(other.clone());
    other.can_release.set(true);
    let body = other.admit()?;
    let tool = other.admit()?;
    assert_eq!(
        other
            .claim_residency(residency::Policy::ReleaseReplay, &tool)
            .unwrap_err()
            .code,
        "model_busy"
    );
    assert!(!other.exclusive.get());
    drop(body);
    other.claim_residency(residency::Policy::ReleaseReplay, &tool)?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn interrupted_transitions_keep_cleanup_admission_and_published_results() -> Result<()> {
    for stage in ["release", "restore", "restore_failure"] {
        let (service, mut receiver) = tool_service(8192)?;
        let (_controller, mut changes) = lifecycle::Controller::with_instance(service.clone());
        service.can_release.set(true);
        let tokenizer = service.ready()?.tokenizer.clone();
        let id = service.create_session(SessionSettings::default())?;
        let before = service.sessions.borrow().get(&id)?.value();
        let mut output = service.start_session(
            &id,
            Turn {
                input: "Write a note.".into(),
                tools: vec![Selection::TextArtifact],
                tool_residency: residency::Policy::ReleaseReplay,
                max_output_tokens: Some(2048),
                ..Default::default()
            },
            false,
            service.admit()?,
        )?;
        answer_text(
            generate(next(&mut receiver).await),
            &tokenizer,
            &wire("Retained", "body"),
            FinishReason::Eos,
        )
        .await;
        let change = clumsy_runtime::time::timeout(Duration::from_secs(5), changes.recv())
            .await?
            .unwrap();
        let lifecycle::Change::Release(residency::Transition {
            reply,
            permit,
            tool: Some(_),
            ..
        }) = change
        else {
            panic!("release missing");
        };
        service.set_phase(ModelState::Released);
        let pending = if stage == "release" {
            (reply, permit)
        } else {
            reply.send(Ok(())).unwrap();
            drop(permit);
            let change = clumsy_runtime::time::timeout(Duration::from_secs(5), changes.recv())
                .await?
                .unwrap();
            let lifecycle::Change::Restore(residency::Transition {
                reply,
                permit,
                tool: Some(_),
                ..
            }) = change
            else {
                panic!("restore missing");
            };
            (reply, permit)
        };
        let (reply, permit) = pending;
        if stage == "restore_failure" {
            service.fail("fixture restore failure");
            reply
                .send(Err(ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "model_restore_failed",
                    "fixture restore failure",
                )))
                .unwrap();
        } else {
            output.cancel.cancel(ApiError::cancelled());
            drop(reply);
        }
        let error = finish(&mut output).await.err().expect("transition must fail");
        assert_eq!(
            error.code,
            if stage == "restore_failure" {
                "model_restore_failed"
            } else {
                "request_cancelled"
            }
        );
        assert_eq!(service.sessions.borrow().get(&id)?.value(), before);
        assert_eq!(
            service.artifacts.borrow().list(None).len(),
            usize::from(stage != "release")
        );
        assert_eq!(service.accepted.get(), 1, "cleanup retains the original admission");
        assert!(service.exclusive.get());
        assert!(service.phase_busy.get(), "driver cleanup retains the phase lease");
        drop(permit);
        assert_eq!(service.accepted.get(), 0);
        assert!(!service.exclusive.get());
        assert!(!service.phase_busy.get());
        assert!(service.status.borrow().recent[0].borrow().output_tokens > 0);
        if stage == "release" {
            // Cleanup can finish after the outer response already recorded
            // cancellation. Its observed release must reach that same metric.
            service.observe_release(
                &output.accounting,
                residency::Release {
                    worker_generation: 0,
                    resident_weight_bytes: 32,
                    cache_allocated_bytes: 16,
                    before: None,
                    after: None,
                },
            );
            let status = service.status.borrow();
            assert_eq!(status.recent[0].borrow().releases.len(), 1);
            assert_eq!(status.recent[0].borrow().phase, RequestPhase::Cancelled);
            assert!(status.recent[0].borrow().error.is_some());
        }
        assert!(
            changes.try_recv().is_err(),
            "cancellation cannot start another transition"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn output_and_call_limits_do_not_restart_after_an_artifact() -> Result<()> {
    for residency in [residency::Policy::Resident, residency::Policy::ReleaseReplay] {
        for token_limit in [false, true] {
            let (service, mut receiver) = tool_service(8192)?;
            let (_controller, mut changes) = lifecycle::Controller::with_instance(service.clone());
            service.can_release.set(true);
            let tokenizer = service.ready()?.tokenizer.clone();
            let call = wire("Note", "content");
            let exact = tokenizer.encode(&call)?.len() as u32 + 1;
            let requested = if token_limit { exact } else { exact * 3 };
            let mut tools = policy(1);
            tools.residency = residency;
            let mut output = service.start_tool_response(
                vec![user("Write a note.")],
                tools,
                None,
                requested,
                Sampling::default(),
                service.admit()?,
                None,
            )?;
            let job = generate(next(&mut receiver).await);
            let used = answer_text(job, &tokenizer, &call, FinishReason::Eos).await;
            if residency == residency::Policy::ReleaseReplay {
                simulate_transition(&service, &mut changes, &mut receiver, 0).await?;
            }
            if !token_limit {
                let job = generate(next(&mut receiver).await);
                assert_eq!(job.limit, requested - used as u32);
                answer_text(job, &tokenizer, &call, FinishReason::Eos).await;
            }
            let done = finish(&mut output).await?;
            assert_eq!(done.response["status"], "incomplete");
            assert_eq!(
                done.response["incomplete_details"]["reason"],
                if token_limit {
                    "max_output_tokens"
                } else {
                    "max_tool_calls"
                }
            );
            assert_eq!(done.metrics.tool_calls, 1);
            assert_eq!(
                done.metrics.model_reloads,
                usize::from(residency == residency::Policy::ReleaseReplay)
            );
            assert_eq!(service.phase.get(), ModelState::Ready);
            assert_eq!(service.artifacts.borrow().list(None).len(), 1);
            assert_eq!(service.accepted.get(), 0);
            assert!(receiver.try_recv().is_err());
            assert!(
                changes.try_recv().is_err(),
                "the exhausted budget cannot start another release"
            );
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cancellation_and_context_failure_keep_published_artifacts_but_roll_back_history() -> Result<()> {
    for residency in [residency::Policy::Resident, residency::Policy::ReleaseReplay] {
        for context_failure in [false, true] {
            let (service, mut receiver) = tool_service(8192)?;
            let (_controller, mut changes) = lifecycle::Controller::with_instance(service.clone());
            service.can_release.set(true);
            let tokenizer = service.ready()?.tokenizer.clone();
            let id = service.create_session(SessionSettings::default())?;
            let before = service.sessions.borrow().get(&id)?.value();
            let call = wire("Retained", &"x".repeat(300));
            if context_failure {
                let first = service.tool_prompt(
                    &[user("Write a note.")],
                    &policy(2),
                    service.today(),
                    None,
                    Segment::Initial,
                )?;
                service
                    .max_seq_len
                    .set(first.len() + tokenizer.encode(&call)?.len() + 2);
            }
            let mut output = service.start_session(
                &id,
                Turn {
                    input: "Write a note.".into(),
                    tools: vec![Selection::TextArtifact],
                    tool_residency: residency,
                    max_output_tokens: Some(2048),
                    ..Default::default()
                },
                false,
                service.admit()?,
            )?;
            answer_text(
                generate(next(&mut receiver).await),
                &tokenizer,
                &call,
                FinishReason::Eos,
            )
            .await;
            if residency == residency::Policy::ReleaseReplay {
                simulate_transition(&service, &mut changes, &mut receiver, 0).await?;
            }
            if !context_failure {
                let job = generate(next(&mut receiver).await);
                assert_eq!(service.artifacts.borrow().list(Some(&id)).len(), 1);
                output.cancel.cancel(ApiError::cancelled());
                drop(job);
            }
            let error = finish(&mut output).await.err().expect("continuation must fail");
            assert_eq!(
                error.code,
                if context_failure {
                    "context_length_exceeded"
                } else {
                    "request_cancelled"
                }
            );
            assert_eq!(service.sessions.borrow().get(&id)?.value(), before);
            let artifacts = service.artifacts.borrow().list(Some(&id));
            assert_eq!(artifacts.len(), 1);
            let artifact = service.artifacts.borrow().get(artifacts[0]["id"].as_str().unwrap())?;
            assert_eq!(artifact["text"], "x".repeat(300));
            assert_eq!(service.status.borrow().recent[0].borrow().tool_calls, 1);
            assert!(service.status.borrow().recent[0].borrow().output_tokens > 0);
            assert_eq!(
                service.status.borrow().recent[0].borrow().model_reloads,
                usize::from(residency == residency::Policy::ReleaseReplay)
            );
            assert_eq!(service.accepted.get(), 0);
            assert!(receiver.try_recv().is_err());
            assert!(changes.try_recv().is_err());
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn malformed_unapproved_and_truncated_calls_have_no_effect() -> Result<()> {
    let valid = wire("Title", "text");
    for (text, finish_reason, enabled, expected) in [
        (
            valid.replace("</parameter>", ""),
            FinishReason::Eos,
            true,
            Some("invalid_tool_call"),
        ),
        (
            valid.replace("text_artifact", "unregistered"),
            FinishReason::Eos,
            true,
            Some("unknown_tool"),
        ),
        (
            valid.replace("<parameter=title>", "<parameter=unexpected>"),
            FinishReason::Eos,
            true,
            Some("invalid_parameter"),
        ),
        (valid.clone(), FinishReason::Eos, false, Some("tool_not_allowed")),
        (valid.replace("</tool_call>", ""), FinishReason::TokenLimit, true, None),
    ] {
        let (service, mut receiver) = tool_service(8192)?;
        let tokenizer = service.ready()?.tokenizer.clone();
        let mut output = service.start_tool_response(
            vec![user("Write.")],
            if enabled { policy(2) } else { Policy::default() },
            None,
            2048,
            Sampling::default(),
            service.admit()?,
            None,
        )?;
        answer_text(generate(next(&mut receiver).await), &tokenizer, &text, finish_reason).await;
        let result = finish(&mut output).await;
        if let Some(code) = expected {
            assert_eq!(result.err().unwrap().code, code);
        } else {
            let result = result?;
            assert_eq!(result.response["status"], "incomplete");
            assert_eq!(result.response["output"], json!([]));
        }
        assert!(service.artifacts.borrow().list(None).is_empty());
        assert_eq!(service.accepted.get(), 0);
    }
    Ok(())
}

#[test]
fn reasoning_budget_resolves_partial_markers_before_forcing() -> Result<()> {
    let (service, _) = thinking_service(8192)?;
    let tokenizer = service.ready()?.tokenizer;
    let state = reasoning::State {
        effort: Some(reasoning::Effort::Low),
        budget_tokens: Some(1),
        answer_reserve_tokens: 0,
        tool_boundary: true,
    };
    let plan = reasoning::Plan::new(&state, &tokenizer, 0, 256)?;
    for text in ["<tool_call>", "</think>"] {
        let tokens = tokenizer.encode(text)?;
        let mut control = reasoning::Decoder::new(&plan, &tokenizer)?.unwrap();
        for token in tokens {
            control.observe(token)?;
            assert!(control.force(256).is_none(), "must not force inside or after {text}");
        }
        for token in tokenizer.encode("<parameter=text>literal </think>")? {
            control.observe(token)?;
            assert!(control.force(256).is_none());
        }
    }
    let mut repeated = reasoning::Decoder::new(&plan, &tokenizer)?.unwrap();
    let less = tokenizer.encode("<")?;
    assert_eq!(less.len(), 1);
    repeated.observe(less[0])?;
    assert!(repeated.force(256).is_none());
    repeated.observe(less[0])?;
    assert!(
        repeated.force(256).is_some(),
        "fresh prefixes cannot restart budget grace"
    );
    let mut skipped = reasoning::Decoder::new(&plan, &tokenizer)?.unwrap();
    skipped.observe(less[0])?;
    assert!(skipped.force(256).is_none());
    let hidden = tokenizer.token_id("<|im_start|>").unwrap();
    for _ in 0..10 {
        skipped.observe(hidden)?;
        assert!(skipped.force(256).is_none());
    }
    skipped.observe(hidden)?;
    assert!(
        skipped.force(256).is_some(),
        "invisible tokens cannot keep a prefix pending forever"
    );

    let mut control = reasoning::Decoder::new(&plan, &tokenizer)?.unwrap();
    let token = tokenizer.encode("x")?;
    assert_eq!(token.len(), 1);
    control.observe(token[0])?;
    let forced = control.force(255).unwrap().to_vec();
    assert_eq!(tokenizer.decode(&forced)?, "</think>");
    assert!(control.force(255).is_none(), "closure is scheduled only once");
    let call = wire("Note", "literal </think> in argument");
    let text = format!("thought{call}</think>\n");
    let mut producer = reasoning::Producer::new(Some(&plan), None);
    producer.observe(Some(&text))?;
    let result = producer.finish(text)?;
    let answer = result.answer().unwrap();
    assert_eq!(answer, call);
    assert_eq!(
        clumsy_transformer::chat::tools::parse_qwen3_tool_calls(answer, 1)?
            .unwrap()
            .calls[0]
            .arguments["text"],
        "literal </think> in argument"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn thinking_session_history_mode_changes_and_cancellation_are_transactional() -> Result<()> {
    let (service, mut receiver) = thinking_service(8192)?;
    let tokenizer = service.ready()?.tokenizer;
    let id = service.create_session(SessionSettings {
        auto_compact: false,
        ..Default::default()
    })?;
    let mut first = service.start_session(
        &id,
        Turn {
            input: "first question".into(),
            max_output_tokens: Some(128),
            reasoning_effort: Some(reasoning::Effort::High),
            ..Default::default()
        },
        false,
        service.admit()?,
    )?;
    let job = generate(next(&mut receiver).await);
    assert!(tokenizer.decode(&job.prompt)?.trim_end().ends_with("<think>"));
    answer_text(
        job,
        &tokenizer,
        "private_thought</think>visible answer",
        FinishReason::Eos,
    )
    .await;
    let first = WireResult::from(first.finish().await?);
    assert_eq!(first.response["output"][0]["type"], "reasoning");
    assert_eq!(first.response["output"][1]["content"][0]["text"], "visible answer");
    let before = service.sessions.borrow().get(&id)?.value();
    assert_eq!(before["messages"][1]["content"][0]["text"], "private_thought");
    assert_eq!(before["messages"][2]["content"], "visible answer");

    let mut cancelled = service.start_session(
        &id,
        Turn {
            input: "second question".into(),
            ..Default::default()
        },
        false,
        service.admit()?,
    )?;
    let job = generate(next(&mut receiver).await);
    let prompt = tokenizer.decode(&job.prompt)?;
    assert!(prompt.contains("visible answer"));
    assert!(!prompt.contains("private_thought"));
    assert!(!prompt.trim_end().ends_with("<think>"));
    cancelled.cancel.cancel(ApiError::cancelled());
    drop(job);
    assert!(cancelled.finish().await.is_err());
    assert_eq!(service.sessions.borrow().get(&id)?.value(), before);

    let mut retry = service.start_session(
        &id,
        Turn {
            input: "retry question".into(),
            reasoning_effort: Some(reasoning::Effort::Low),
            ..Default::default()
        },
        false,
        service.admit()?,
    )?;
    let job = generate(next(&mut receiver).await);
    assert!(job.meta.reasoning.is_some());
    answer_text(job, &tokenizer, "unfinished thought", FinishReason::TokenLimit).await;
    let result = WireResult::from(retry.finish().await?);
    assert_eq!(result.response["status"], "incomplete");
    assert_eq!(result.response["output"].as_array().unwrap().len(), 1);
    let session = service.sessions.borrow().get(&id)?.value();
    assert_eq!(session["revision"], 2);
    assert_eq!(session["messages"].as_array().unwrap().len(), 5);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn compaction_segment_does_not_inherit_reply_reasoning() -> Result<()> {
    let (service, mut receiver) = thinking_service(8192)?;
    let tokenizer = service.ready()?.tokenizer;
    let (operation, _output, _) = service.operation_with_options(
        None,
        128,
        Sampling::default(),
        None,
        service.admit()?,
        ResponseOptions {
            reasoning: reasoning::State::resolve(Some(reasoning::Effort::High), None, None, None, 128)?,
            ..Default::default()
        },
    );
    let task_service = service.clone();
    let future = clumsy_runtime::spawn(async move {
        task_service
            .generate_text(&operation, vec![U24::new(1)], 128, true)
            .await
    });
    let job = generate(next(&mut receiver).await);
    assert!(job.compacting);
    answer_text(job, &tokenizer, "ordinary handover", FinishReason::Eos).await;
    let result = future.await??;
    assert_eq!(result.reasoning_tokens, 0);
    assert_eq!(result.text.thought(), None);
    assert_eq!(result.text.answer(), Some("ordinary handover"));
    Ok(())
}
