use super::engine::{
    Generated,
    ResponseMeta,
};
use super::openai::{
    Content,
    Input,
    parse_request,
};
use super::*;

pub(super) fn service(
    context: usize,
    capacity: usize,
    template: &str,
) -> Result<(Rc<Service>, mpsc::Receiver<Command>)> {
    service_with_compaction(context, capacity, template, (context / 8).clamp(16, 256) as u32)
}
pub(super) fn service_with_compaction(
    context: usize,
    capacity: usize,
    template: &str,
    budget: u32,
) -> Result<(Rc<Service>, mpsc::Receiver<Command>)> {
    // Concurrent clock reads can return the same nanosecond; never share fixtures.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!(
            "inference-unit-{}-{}-{}",
            std::process::id(),
            time::OffsetDateTime::now_utc().unix_timestamp_nanos(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&directory)?;
    let vocab = std::iter::once(("[UNK]".to_owned(), 0))
        .chain((1..32).map(|id| (format!("t{id}"), id)))
        .collect();
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(vocab)
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::WhitespaceSplit));
    tokenizer.add_special_tokens(&[tokenizers::AddedToken::from("t2", true)]);
    tokenizer.save(directory.join("tokenizer.json"), false).unwrap();
    std::fs::write(directory.join("chat_template.jinja"), template)?;
    let tokenizer = Rc::new(ChatTokenizer::load(&directory)?);
    std::fs::remove_dir_all(directory)?;
    let (queue, receiver) = mpsc::channel(capacity + 1);
    let shared = Shared::new(None, capacity, Some("14 November 2026".parse()?), oneshot::channel().0);
    let instance_id = shared.serial();
    let service = Rc::new(Service {
        tuning: tuning::State::new(tuning::Options::default()),
        resources: resources::State::fixture(),
        shared,
        instance_id,
        phase: Cell::new(ModelState::Ready),
        configuration: RefCell::new(Value::Null),
        model: "tiny".into(),
        cache_dir: None,
        source_paths: Box::default(),
        accepts_images: false,
        cache_mode: clumsy_transformer::decoder::CacheMode::Resident,
        max_seq_len: Cell::new(context),
        lanes: 1,
        compaction_max_tokens: budget,
        compaction: RefCell::new(None),
        ready: RefCell::new(Some(Ready {
            resident_gpu: None,
            tools: tools::tool_stop(&tokenizer).is_some(),
            sampling: Sampling::default(),
            tokenizer,
            queue,
            vocab_size: 32,
            model_max_seq_len: context,
            images: None,
        })),
        device: RefCell::new(Some(Device::Cpu)),
        progress: LoadProgress::default(),
        status: RefCell::new(RuntimeStatus::default()),
        pending_histories: Rc::new(RefCell::new(HashMap::new())),
        json_buffers: RefCell::new(simd_json::Buffers::default()),
        accepted: Rc::new(Cell::new(0)),
        pending_admissions: Rc::new(RefCell::new(Vec::new())),
        lifecycle: RefCell::new(None),
        reload: RefCell::new(None),
        suspended: RefCell::new(None),
        host_cache: RefCell::new(None),
        copy_retirement: RefCell::new(None),
        text_context: Cell::new(None),
        text_session: RefCell::new(None),
        exclusive: Rc::new(Cell::new(false)),
        can_release: Cell::new(false),
        worker_generation: Cell::new(0),
    });
    service.configure_compaction()?;
    service.progress.stage("ready");
    Ok((service, receiver))
}

#[test]
fn response_status_and_usage_follow_the_actual_finish() {
    let meta = ResponseMeta {
        reasoning: None,
        tools: tools::Policy::default(),
        id: "resp_test".into(),
        item_id: "msg_test".into(),
        created_at: 1,
        model: "tiny".into(),
        instructions: None,
        max_output_tokens: 16,
        sampling: Sampling::default(),
        session_id: None,
    };
    for finish in [FinishReason::Eos, FinishReason::TokenLimit, FinishReason::ContextLimit] {
        let result = response::Generation::plain(
            &Rc::new(meta.clone()),
            5,
            &engine::GenerationResult {
                generated: Generated {
                    tokens: vec![U24::new(3)],
                    cached_tokens: 4,
                    finish,
                    admitted: None,
                    first: None,
                    last: None,
                    queued: Instant::now(),
                },
                text: reasoning::Text::Plain("answer".into()),
                reasoning_tokens: 0,
                reasoning: None,
                history: Vec::new(),
            },
        )
        .value();
        assert_eq!(
            result["status"],
            if finish == FinishReason::Eos {
                "completed"
            } else {
                "incomplete"
            }
        );
        assert_eq!(result["output"][0]["content"][0]["text"], "answer");
        assert_eq!(result["usage"]["total_tokens"], 6);
        assert_eq!(result["usage"]["input_tokens_details"]["cached_tokens"], 4);
        assert_eq!(result["usage"]["input_tokens_details"]["cache_write_tokens"], 1);
        assert_eq!(result["incomplete_details"].is_null(), finish == FinishReason::Eos);
    }
}
#[test]
fn request_strings_borrow_the_body_after_unescaping_and_scratch_reuse() {
    let mut body =
        br#"{"model":"ti\u006ey","input":"line\n\"quoted\"\\\u0e01\uD83D\uDE00","instructions":"hi \u0061"}"#.to_vec();
    let base = body.as_ptr() as usize;
    let end = base + body.len();
    let mut buffers = simd_json::Buffers::default();
    let spec = parse_request(&mut body, &mut buffers).unwrap();
    let Input::Text(input) = spec.input else {
        panic!("expected borrowed string")
    };
    assert_eq!(spec.model, "tiny");
    assert_eq!(input, "line\n\"quoted\"\\ก😀");
    assert_eq!(spec.instructions.as_deref(), Some("hi a"));
    for text in [spec.model, input, spec.instructions.as_deref().unwrap()] {
        let pointer = text.as_ptr() as usize;
        assert!(pointer >= base && pointer + text.len() <= end);
    }
    let mut other =
        br#"{"model":"other","input":[{"role":"user","content":[{"type":"input_text","text":"different\ntext"}]}]}"#
            .to_vec();
    let next = parse_request(&mut other, &mut buffers).unwrap();
    let Input::Messages(messages) = next.input else {
        panic!("expected history")
    };
    let openai::InputItem::Message(message) = &messages[0] else {
        panic!("expected message")
    };
    let Content::Parts(parts) = &message.content else {
        panic!("expected parts")
    };
    assert_eq!(parts[0].text, Some("different\ntext"));
    assert_eq!(input, "line\n\"quoted\"\\ก😀");
}

#[test]
fn compaction_capability_preserves_preferences_without_shrinking_the_buffer() -> Result<()> {
    let (service, _) = service_with_compaction(
        2048,
        1,
        "{% for message in messages %}{{ message.content }} {% endfor %}",
        8192,
    )?;
    assert_eq!(service.status()["compaction"]["supported"], false);
    assert_eq!(service.status()["compaction"]["max_output_tokens"], 8192);
    service.compaction.borrow_mut().take();
    let id = service.create_session(SessionSettings::default()).unwrap();
    assert_eq!(
        service.sessions.borrow().get(&id).unwrap().value()["settings"]["auto_compact"],
        true
    );
    service.configure_compaction()?;
    assert_eq!(
        service.sessions.borrow().get(&id).unwrap().value()["settings"]["auto_compact"],
        true
    );
    assert_eq!(
        service.set_auto_compact(&id, true).err().unwrap().code,
        "compaction_unsupported"
    );
    let enabled = service.create_session(SessionSettings::default()).unwrap();
    assert_eq!(
        service.sessions.borrow().get(&enabled).unwrap().value()["settings"]["auto_compact"],
        true
    );
    Ok(())
}

#[test]
fn unusable_compaction_allowance_is_reported_as_unsupported() -> Result<()> {
    let (service, _) = service_with_compaction(
        32768,
        1,
        "{% for message in messages %}{{ message.content }} {% endfor %}",
        1,
    )?;
    let capability = &service.status()["compaction"];
    assert_eq!(capability["supported"], false);
    assert_eq!(capability["reason_code"], "allowance_too_small");
    assert_eq!(capability["max_output_tokens"], 1);
    let id = service.create_session(SessionSettings::default()).unwrap();
    assert_eq!(
        service.sessions.borrow().get(&id).unwrap().value()["settings"]["auto_compact"],
        true
    );
    Ok(())
}

#[test]
fn response_output_round_trips_with_unicode_and_known_metadata() {
    let meta = ResponseMeta {
        reasoning: None,
        tools: tools::Policy::default(),
        id: "resp_test".into(),
        item_id: "msg_test".into(),
        created_at: 1,
        model: "tiny".into(),
        instructions: None,
        max_output_tokens: 16,
        sampling: Sampling::default(),
        session_id: None,
    };
    for finish in [FinishReason::Eos, FinishReason::TokenLimit] {
        let response = response::Generation::plain(
            &Rc::new(meta.clone()),
            3,
            &engine::GenerationResult {
                generated: Generated {
                    tokens: vec![U24::new(3)],
                    cached_tokens: 0,
                    finish,
                    admitted: None,
                    first: None,
                    last: None,
                    queued: Instant::now(),
                },
                text: reasoning::Text::Plain("ก😀\nquoted \"text\"".into()),
                reasoning_tokens: 0,
                reasoning: None,
                history: Vec::new(),
            },
        )
        .value();
        let mut history = response["output"].as_array().unwrap().clone();
        history.push(json!({"role":"user","content":"Continue."}));
        let mut bytes = serde_json::to_vec(&json!({"model":"tiny","instructions":"","input":history})).unwrap();
        let spec = parse_request(&mut bytes, &mut simd_json::Buffers::default()).unwrap();
        let messages = openai::messages(&spec.input, spec.instructions.as_deref(), true).unwrap();
        assert_eq!(messages[0].role, Role::System);
        assert_eq!(serde_json::to_value(&messages[0].content).unwrap(), "");
        assert_eq!(
            serde_json::to_value(&messages[1].content).unwrap(),
            "ก😀\nquoted \"text\""
        );
        assert_eq!(serde_json::to_value(&messages[2].content).unwrap(), "Continue.");
    }
    for item in [
        json!({"type":"compaction","encrypted_content":"opaque"}),
        json!({"type":"function_call","name":"run","arguments":"{}"}),
        json!({"role":"assistant","status":"in_progress","content":"partial"}),
        json!({"role":"user","content":[{"type":"input_image","image_url":"x"}]}),
        json!({"role":"assistant","content":[{"type":"output_text","text":"x","annotations":[{}]}]}),
        json!({"role":"assistant","content":[{"type":"output_text","text":"x","logprobs":[{}]}]}),
    ] {
        let mut bytes = serde_json::to_vec(&json!({"model":"tiny","input":[item]})).unwrap();
        if let Ok(spec) = parse_request(&mut bytes, &mut simd_json::Buffers::default()) {
            assert!(openai::messages(&spec.input, None, false).is_err());
        }
    }
}
