#[path = "../../../tests/fixtures/mod.rs"]
mod fixtures;
mod resident_tools;

use super::super::tests::service;
use super::*;
use clumsy_transformer::decoder::Submission;
use std::future::Future;
const TEMPLATE: &str = "{% for message in messages %}{{ message.content }} {% endfor %}";

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn named_text_session_reuses_the_stable_prefix_when_the_assistant_suffix_changes() -> Result<()> {
    use clumsy_transformer::decoder::CacheMode;
    let template = concat!(
        "{% for message in messages %}",
        "{% if message.role == 'assistant' %}t7 {% else %}{{ message.content }} {% endif %}",
        "{% endfor %}{% if add_generation_prompt %}t10 t11{% endif %}"
    );
    let (mut service, receiver) = service(64, 1, template)?;
    Rc::get_mut(&mut service).unwrap().cache_mode = CacheMode::Host;
    let generator = clumsy_transformer::AutoTransformerModel::load(
        fixtures::fixture("qwen3_5"),
        Device::Cpu,
        DecoderConfig {
            max_seq_len: 64,
            cache_mode: CacheMode::Host,
            ..Default::default()
        },
    )
    .await?
    .into_generator(std::num::NonZeroUsize::new(8).unwrap())?;
    let worker = clumsy_runtime::spawn(generate(generator, receiver, service.clone()));
    let id = service.create_session(SessionSettings {
        max_output_tokens: 16,
        auto_compact: false,
        ..Default::default()
    })?;
    for (input, expected) in [("t1", 0), ("t3", 1), ("t4", 3)] {
        let mut output = service.start_session(
            &id,
            Turn {
                input: input.into(),
                ..Default::default()
            },
            false,
            service.admit()?,
        )?;
        let turn = finish(&mut output).await?;
        assert_eq!(turn.metrics.cached_tokens, expected);
        assert_eq!(
            turn.response["usage"]["input_tokens_details"]["cached_tokens"],
            expected
        );
    }
    service.ready.borrow_mut().take();
    worker.await??;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn named_text_session_ignores_empty_failed_and_nonprefix_renderings() -> Result<()> {
    for alternate in ["", "t3", "{{ raise_exception('no prefix') }}"] {
        let template = format!("{{% if add_generation_prompt %}}t1 t4{{% else %}}{alternate}{{% endif %}}");
        let (mut service, mut receiver) = service(64, 1, &template)?;
        Rc::get_mut(&mut service).unwrap().cache_mode = clumsy_transformer::decoder::CacheMode::Host;
        let id = service.create_session(SessionSettings {
            auto_compact: false,
            ..Default::default()
        })?;
        let mut output = service.start_session(
            &id,
            Turn {
                input: "t1".into(),
                ..Default::default()
            },
            false,
            service.admit()?,
        )?;
        let Command::Generate(job) = next(&mut receiver).await else {
            panic!("expected text job")
        };
        assert_eq!(job.prompt, [1, 4].map(U24::new));
        assert_eq!(job.stable_prefix_tokens, None);
        answer(job, &[3, 2]);
        finish(&mut output).await?;
    }
    Ok(())
}

#[test]
fn capacity_errors_remain_request_local_and_only_waiting_resumes_queue() {
    use clumsy_transformer::decoder::CapacityError;
    let error = ApiError::generation(
        CapacityError::Impossible {
            required: 4,
            capacity: 3,
        }
        .into(),
    );
    assert_eq!(
        (error.status, error.code),
        (StatusCode::BAD_REQUEST, "kv_capacity_exceeded")
    );
    let error = ApiError::generation(
        CapacityError::QueueFull {
            requests: 2,
            tokens: 40,
        }
        .into(),
    );
    assert_eq!(
        (error.status, error.code),
        (StatusCode::TOO_MANY_REQUESTS, "server_busy")
    );
    assert_eq!(
        resume_or_queue(
            CapacityError::Waiting {
                required: 2,
                available: 1
            }
            .into()
        )
        .unwrap(),
        clumsy_transformer::decoder::ResumeContext::Incompatible
    );
    assert!(
        resume_or_queue(
            CapacityError::Impossible {
                required: 4,
                capacity: 3
            }
            .into()
        )
        .is_err()
    );
    assert!(resume_or_queue(anyhow::anyhow!("device failure")).is_err());
    let files = CapacityError::BackingFiles {
        required_files: 4,
        capacity_files: 3,
    };
    assert!(resume_or_queue(files.into()).is_err());
    let error = ApiError::generation(files.into());
    assert_eq!(
        (error.status, error.code),
        (StatusCode::SERVICE_UNAVAILABLE, "backing_capacity_exceeded")
    );
    let error = ApiError::generation(
        CapacityError::BackingBudget {
            required_bytes: 128,
            capacity_bytes: 0,
        }
        .into(),
    );
    assert_eq!(
        (error.status, error.code),
        (StatusCode::SERVICE_UNAVAILABLE, "backing_capacity_exceeded")
    );
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn resident_barrier_and_failed_enqueue_preserve_the_selected_context_owner() -> Result<()> {
    use clumsy_transformer::decoder::GenerationLimits;
    let (service, _receiver) = service(64, 2, TEMPLATE)?;
    let model = clumsy_transformer::AutoTransformerModel::load(
        fixtures::fixture("smollm3"),
        Device::Cpu,
        DecoderConfig {
            max_seq_len: 64,
            ..Default::default()
        },
    )
    .await?;
    let mut generator = model.into_generator(std::num::NonZeroUsize::new(8).unwrap())?;
    generator.set_limits(GenerationLimits {
        max_queued_tokens: 1,
        ..Default::default()
    })?;
    let (_, context) = generator.submit_retained(Submission::new(vec![U24::new(1)], 1))?;
    let mut active = HashMap::new();
    let (reply, result) = oneshot::channel();
    admit(
        Command::SaveContext { preserve: false, reply },
        &mut generator,
        &mut active,
        &service,
    )
    .await;
    assert_eq!(result.await?.err().unwrap().code, "model_busy");
    while !generator.is_idle() {
        generator.step().await?;
    }
    service.text_context.set(Some(context));
    *service.text_session.borrow_mut() = Some("original".into());
    let before = generator.cache_usage();
    let (_operation, _output, job, reply) = request(&service, vec![U24::new(3), U24::new(4)], Some("rejected".into()));
    admit(Command::Generate(job), &mut generator, &mut active, &service).await;
    assert_eq!(reply.await?.unwrap_err().code, "server_busy");
    assert_eq!(service.text_context.get(), Some(context));
    assert_eq!(service.text_session.borrow().as_deref(), Some("original"));
    assert_eq!(generator.cache_usage(), before);
    let (reply, result) = oneshot::channel();
    admit(
        Command::SaveContext { preserve: false, reply },
        &mut generator,
        &mut active,
        &service,
    )
    .await;
    assert!(result.await??.is_none());
    assert_eq!(generator.cache_usage().host_bytes, 0);
    assert!(matches!(
        generator.resume_context(context, Submission::new(vec![U24::new(1), U24::new(5)], 1))?,
        clumsy_transformer::decoder::ResumeContext::Submitted(_)
    ));
    assert_eq!(generator.step().await?.tokens.len(), 1);
    Ok(())
}
fn request(
    service: &Service,
    prompt: Vec<U24>,
    session: Option<String>,
) -> (
    Operation,
    Output,
    Job,
    oneshot::Receiver<std::result::Result<Generated, ApiError>>,
) {
    let permit = Admission::acquire(&service.accepted, service.capacity).unwrap();
    let (operation, output, _done) = service.operation(None, 16, Sampling::default(), session, permit);
    let (tokens, _receive) = mpsc::channel(32);
    let (reply, result) = oneshot::channel();
    let job = Job {
        accounting: operation.accounting.clone(),
        meta: operation.meta.clone(),
        reasoning: None,
        prompt,
        stable_prefix_tokens: None,
        image: None,
        image_result: operation.image.clone(),
        limit: 16,
        span: RequestSpan::new("test"),
        tokens,
        reply,
        cancel: operation.cancel.clone(),
        _permit: operation.permit.clone(),
        queued: Instant::now(),
        compacting: false,
    };
    (operation, output, job, result)
}
fn answer(job: Job, tokens: &[u32]) {
    let tokens = tokens.iter().copied().map(U24::new).collect::<Vec<_>>();
    for &token in &tokens {
        job.tokens.try_send(token).unwrap();
    }
    let now = Instant::now();
    let _ = job.reply.send(Ok(Generated {
        tokens,
        cached_tokens: 16,
        finish: FinishReason::Eos,
        admitted: Some(now),
        first: Some(now),
        last: Some(now),
        queued: job.queued,
    }));
}
async fn next(receiver: &mut mpsc::Receiver<Command>) -> Command {
    clumsy_runtime::time::timeout(Duration::from_secs(3), receiver.recv())
        .await
        .expect("owner command timed out")
        .unwrap()
}
struct WireResult {
    response: Value,
    metrics: Metrics,
}
impl From<Completed> for WireResult {
    fn from(done: Completed) -> Self {
        Self {
            response: done.response.into_value(),
            metrics: done.metrics,
        }
    }
}
async fn finish(output: &mut Output) -> std::result::Result<WireResult, ApiError> {
    clumsy_runtime::time::timeout(Duration::from_secs(3), output.finish())
        .await
        .expect("operation timed out")
        .map(WireResult::from)
}

#[clumsy_compute_macros::test]
async fn external_channel_reply_wakes_the_local_runtime() -> Result<()> {
    let (reply, mut received) = oneshot::channel();
    let (release, start) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        start.recv().expect("local receiver did not reach Pending");
        reply.send(23u32).expect("local receiver was cancelled");
    });
    let mut release = Some(release);
    let value = clumsy_runtime::time::timeout(
        Duration::from_secs(3),
        std::future::poll_fn(|cx| {
            let polled = std::pin::Pin::new(&mut received).poll(cx);
            if let Some(release) = release.take() {
                assert!(
                    polled.is_pending(),
                    "reply must wait until its local receiver is registered"
                );
                release.send(()).expect("reply worker stopped");
            }
            polled
        }),
    )
    .await??;
    worker.join().expect("reply worker panicked");
    assert_eq!(value, 23);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn buffered_pipeline_disconnect_cancels_after_stream_headers() -> Result<()> {
    for vision_passes in [0, 1] {
        for (streaming, path) in [
            (false, "/v1/responses"),
            (true, "/api/openai/v1/responses"),
            (false, "/api/openai/responses"),
        ] {
            let (service, mut receiver) = service(64, 1, TEMPLATE)?;
            let accepted = service.accepted.clone();
            let observed = service.clone();
            let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
            let client = clumsy_runtime::net::TcpStream::connect(listener.local_addr()?).await?;
            let (stream, _) = listener.accept().await?;
            let connection = clumsy_runtime::spawn(async move {
                let peer = LocalSocket::new(stream.clone());
                http1::Builder::new()
                    .half_close(true)
                    .serve_connection(
                        HyperStream::new(stream),
                        service_fn(move |request| {
                            let service = service.clone();
                            let peer = peer.clone();
                            async move {
                                Ok::<_, Infallible>(
                                    routes::handle(request, Controller::with_instance(service).0, peer, None)
                                        .await
                                        .unwrap_or_else(ApiError::response),
                                )
                            }
                        }),
                    )
                    .await
            });
            let body = json!({"model":"tiny","input":"t1","max_output_tokens":16,"stream":streaming}).to_string();
            let wire = format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
                body.len()
            );
            client.write_all(wire.into_bytes()).await.0?;
            let Command::Generate(mut job) = next(&mut receiver).await else {
                panic!("expected generation")
            };
            job.accounting.borrow_mut().vision_passes = vision_passes;
            assert_eq!(accepted.get(), 1);
            drop(client);
            clumsy_runtime::time::timeout(Duration::from_secs(3), job.reply.closed()).await?;
            assert_eq!(
                accepted.get(),
                1,
                "only the owner may release the remaining admission permit"
            );
            drop(job);
            assert_eq!(accepted.get(), 0);
            let _ = clumsy_runtime::time::timeout(Duration::from_secs(3), connection)
                .await?
                .expect("connection task panicked");
            let status = observed.status.borrow();
            let metric = status
                .recent
                .front()
                .expect("cancelled operation must be recorded")
                .borrow();
            assert_eq!(metric.phase, RequestPhase::Cancelled);
            assert_eq!(
                metric.vision_passes, vision_passes,
                "completed encoding must survive cancellation"
            );
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn responses_reject_images_before_rendering_a_text_only_template() -> Result<()> {
    for path in ["/v1/responses", "/api/openai/v1/responses", "/api/openai/responses"] {
        let (service, mut receiver) = service(64, 1, "{{ messages[0].content.startswith('x') }}")?;
        let accepted = service.accepted.clone();
        let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
        let client = clumsy_runtime::net::TcpStream::connect(listener.local_addr()?).await?;
        let (stream, _) = listener.accept().await?;
        let connection = clumsy_runtime::spawn(async move {
            let peer = LocalSocket::new(stream.clone());
            http1::Builder::new()
                .serve_connection(
                    HyperStream::new(stream),
                    service_fn(move |request| {
                        let service = service.clone();
                        let peer = peer.clone();
                        async move {
                            Ok::<_, Infallible>(
                                routes::handle(request, Controller::with_instance(service).0, peer, None)
                                    .await
                                    .unwrap_or_else(ApiError::response),
                            )
                        }
                    }),
                )
                .await
        });
        let body = json!({"model":"tiny","input":[{"role":"user","content":[
            {"type":"input_text","text":"x"},
            {"type":"input_image","image_url":"data:image/png;base64,AAAA"}
        ]}]})
        .to_string();
        client.write_all(format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).into_bytes()).await.0?;
        let received = clumsy_runtime::time::timeout(Duration::from_secs(3), async {
            let mut received = Vec::new();
            loop {
                let (count, chunk) = client.read(Vec::with_capacity(4096)).await;
                if count? == 0 {
                    break;
                }
                received.extend_from_slice(&chunk);
            }
            Ok::<_, anyhow::Error>(received)
        })
        .await??;
        let response = String::from_utf8(received)?;
        assert!(response.starts_with("HTTP/1.1 400"), "{response}");
        assert!(
            response.contains(if cfg!(feature = "image-io") {
                "images enabled"
            } else {
                "image-io"
            }),
            "{response}"
        );
        assert!(
            receiver.try_recv().is_err(),
            "rejected images must not queue generation"
        );
        assert_eq!(accepted.get(), 0);
        clumsy_runtime::time::timeout(Duration::from_secs(3), connection)
            .await?
            .expect("connection task panicked")?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn cancelled_operations_retain_admission_until_owner_cleanup() -> Result<()> {
    let (service, receiver) = service(64, 2, TEMPLATE)?;
    let (controller, _changes) = Controller::with_instance(service.clone());
    let fixture = fixtures::fixture("smollm3");
    let model = clumsy_transformer::AutoTransformerModel::load(
        fixture,
        Device::Cpu,
        DecoderConfig {
            max_seq_len: 64,
            block_size: 2,
            ..Default::default()
        },
    )
    .await?;
    let (operation, output, job, mut result) = request(&service, vec![U24::new(1); 48], None);
    let (queued, queued_output, queued_job, _) = request(&service, vec![U24::new(2); 48], None);
    let queue = service.ready().unwrap().queue;
    queue.try_send(Command::Generate(job)).ok().unwrap();
    queue.try_send(Command::Generate(queued_job)).ok().unwrap();
    assert_eq!(service.accepted.get(), 2);
    drop(queued_output);
    drop(queued);
    let mut owner = Box::pin(generate(
        model.into_generator(std::num::NonZeroUsize::MIN)?,
        receiver,
        service.clone(),
    ));
    poll_fn(|cx| {
        assert!(owner.as_mut().poll(cx).is_pending());
        Poll::Ready(())
    })
    .await;
    assert_eq!(service.accepted.get(), 1);
    assert!(matches!(result.try_recv(), Err(oneshot::error::TryRecvError::Empty)));
    drop(output);
    drop(operation);
    assert_eq!(
        service.accepted.get(),
        1,
        "the generation owner retains admission until cleanup"
    );
    assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
    // A generation step can suspend at multiple CPU checkpoints before
    // its cancellation scan. Let those wakes reach the actual scheduler.
    clumsy_runtime::time::timeout(
        Duration::from_secs(3),
        poll_fn(|cx| {
            assert!(owner.as_mut().poll(cx).is_pending());
            if service.accepted.get() == 0 {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        }),
    )
    .await?;
    assert_eq!(service.accepted.get(), 0);
    assert!(controller.can_change().is_ok());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn regeneration_replaces_only_the_saved_reply_after_success() -> Result<()> {
    let (service, mut receiver) = service(128, 1, TEMPLATE)?;
    let id = service.create_session(SessionSettings {
        auto_compact: false,
        max_output_tokens: 16,
        ..Default::default()
    })?;
    let start = |turn| service.start_session(&id, turn, false, service.admit()?);
    let saved = || service.sessions.borrow().get(&id).unwrap().value();
    let regenerate = || {
        start(Turn {
            regenerate_revision: Some(2),
            ..Default::default()
        })
    };
    assert_eq!(saved()["regeneration"]["supported"], false);
    let mut previous = Vec::new();
    for text in ["t3", "t5"] {
        let mut output = start(Turn {
            input: text.into(),
            ..Default::default()
        })?;
        let Command::Generate(job) = next(&mut receiver).await else {
            panic!("expected answer")
        };
        previous = job.prompt.clone();
        answer(job, &[4, 2]);
        finish(&mut output).await?;
    }
    let original = saved();
    assert_eq!(original["regeneration"]["supported"], true);
    let mut cancelled = regenerate()?;
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected replay")
    };
    assert_eq!(job.prompt, previous);
    assert_eq!(saved()["messages"], original["messages"]);
    service.cancel_session(&id)?;
    assert_eq!(finish(&mut cancelled).await.err().unwrap().code, "request_cancelled");
    drop(job);
    assert_eq!(saved(), original);
    let mut failed = regenerate()?;
    {
        let Command::Generate(job) = next(&mut receiver).await else {
            panic!("expected replay")
        };
        let _ = job.reply.send(Err(ApiError::internal("failed decode")));
    }
    assert_eq!(finish(&mut failed).await.err().unwrap().code, "generation_error");
    assert_eq!(saved(), original);
    let mut replacement = regenerate()?;
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected replay")
    };
    answer(job, &[6, 2]);
    let Command::Evict { paths, keep, reply, .. } = next(&mut receiver).await else {
        panic!("expected cleanup")
    };
    assert_eq!((paths.len(), keep.len()), (1, 2));
    let _ = reply.send(0);
    finish(&mut replacement).await?;
    let mut expected = original;
    expected["revision"] = 3.into();
    expected["messages"][3]["content"] = "t6".into();
    assert_eq!(saved(), expected);
    assert_eq!(regenerate().err().unwrap().code, "session_changed");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn terminal_handover_is_transactional_and_uses_one_admission() -> Result<()> {
    let (service, mut receiver) = service(512, 1, TEMPLATE)?;
    let id = service
        .create_session(SessionSettings {
            instructions: "t3".into(),
            max_output_tokens: 16,
            auto_compact: true,
        })
        .unwrap();
    let input = std::iter::repeat_n("t1", 100).collect::<Vec<_>>().join(" ");
    let mut output = service
        .start_session(
            &id,
            Turn {
                input: input.into(),
                max_output_tokens: Some(16),
                ..Default::default()
            },
            false,
            service.admit().unwrap(),
        )
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected answer")
    };
    let prefix = job.prompt.clone();
    answer(job, &[4, 2]);
    finish(&mut output).await.unwrap();
    let before = service.sessions.borrow().get(&id).unwrap().value();
    assert_eq!(before["messages"].as_array().unwrap().len(), 2);
    let mut compact = service
        .start_session(&id, Turn::default(), true, service.admit().unwrap())
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected handover")
    };
    assert!(job.compacting);
    assert!(job.prompt.starts_with(&prefix));
    assert_eq!(service.accepted.get(), 1);
    assert_eq!(
        service
            .start_session(
                &id,
                Turn {
                    input: "t1".into(),
                    ..Default::default()
                },
                false,
                job._permit.clone()
            )
            .err()
            .unwrap()
            .code,
        "session_busy"
    );
    answer(job, &[5, 2]);
    let Command::Evict { reply, .. } = next(&mut receiver).await else {
        panic!("expected cleanup")
    };
    compact.cancel.cancel(ApiError::cancelled());
    let _ = reply.send(3);
    assert_eq!(finish(&mut compact).await.err().unwrap().code, "request_cancelled");
    let unchanged = service.sessions.borrow().get(&id).unwrap().value();
    assert_eq!(unchanged["revision"], before["revision"]);
    assert_eq!(unchanged["messages"], before["messages"]);
    assert!(unchanged["busy"].is_null());
    let mut compact = service
        .start_session(&id, Turn::default(), true, service.admit().unwrap())
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected handover")
    };
    answer(job, &[5, 2]);
    let Command::Evict { reply, .. } = next(&mut receiver).await else {
        panic!("expected cleanup")
    };
    reply.send(3).unwrap();
    let done = finish(&mut compact).await.unwrap();
    assert_eq!(done.response["compaction"]["evicted_cached_blocks"], 3);
    assert_eq!(done.response["compaction"]["cached_input_tokens"], 16);
    let after = service.sessions.borrow().get(&id).unwrap().value();
    assert_eq!(after["settings"]["instructions"], "t3");
    assert_eq!(after["summary"], "t5");
    assert_eq!(after["messages"], json!([]));
    assert_eq!(service.accepted.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn stateless_compaction_preserves_instructions_pending_input_and_named_sessions() -> Result<()> {
    let template = "{% for message in messages %}{{ message.role }} {{ message.content }} end {% endfor %}";
    let (service, mut receiver) = service(512, 1, template)?;
    let id = service.create_session(SessionSettings::default()).unwrap();
    let before = service.sessions.borrow().get(&id).unwrap().value();
    for instructions in [None, Some(""), Some("t3")] {
        for pending in [None, Some("t30 ก😀\nkeep \"exactly\"")] {
            let history = vec![
                Message {
                    role: Role::User,
                    content: std::iter::repeat_n("t1", 100).collect::<Vec<_>>().join(" ").into(),
                },
                Message {
                    role: Role::Assistant,
                    content: "t4".into(),
                },
            ];
            let mut original = Vec::new();
            if let Some(instructions) = instructions {
                original.push(clumsy_transformer::chat::StructuredMessageRef {
                    role: Role::System,
                    content: clumsy_transformer::chat::ContentRef::Text(instructions),
                });
            }
            original.extend(history.iter().map(Message::as_ref));
            let rendered = service
                .ready()
                .unwrap()
                .tokenizer
                .render_structured(&original, false, service.today())
                .unwrap();
            let prefix = service.tokenize(&rendered).unwrap();
            let mut input = history.clone();
            if let Some(pending) = pending {
                input.push(Message {
                    role: Role::User,
                    content: pending.into(),
                });
            }
            let mut output = service
                .start_compaction(instructions.map(Rc::from), input, service.admit().unwrap())
                .unwrap();
            let Command::Generate(job) = next(&mut receiver).await else {
                panic!("expected terminal handover")
            };
            assert!(job.compacting);
            assert_eq!(job.meta.session_id, None);
            assert_eq!(job.meta.instructions.as_deref(), instructions);
            assert!(job.prompt.starts_with(&prefix));
            assert!(
                !job.prompt.contains(&U24::new(30)),
                "pending user input must not be summarized"
            );
            let input_tokens = job.prompt.len();
            answer(job, &[5, 2]);
            let Command::Evict {
                reply,
                exclude,
                exclude_request,
                ..
            } = next(&mut receiver).await
            else {
                panic!("expected temporary cache cleanup")
            };
            assert_eq!(exclude, None);
            assert_eq!(exclude_request.as_deref(), Some(output.meta.id.as_str()));
            reply.send(2).unwrap();
            let done = finish(&mut output).await.unwrap();
            assert_eq!(done.response["object"], "response.compaction");
            assert_eq!(done.response["usage"]["input_tokens"], input_tokens);
            assert_eq!(done.response["usage"]["output_tokens"], 2);
            assert_eq!(done.response["usage"]["input_tokens_details"]["cached_tokens"], 16);
            assert_eq!(
                done.response["usage"]["input_tokens_details"]["cache_write_tokens"],
                input_tokens - 16
            );
            let mut replay = done.response["output"].as_array().unwrap().clone();
            for message in &replay {
                assert!(message["id"].is_string());
                assert_eq!(message["type"], "message");
                assert_eq!(message["status"], "completed");
            }
            if let Some(pending) = pending {
                assert_eq!(replay.last().unwrap()["content"][0]["text"], pending);
                assert_ne!(replay[0]["id"], replay[1]["id"]);
            } else {
                replay.push(json!({"role":"user","content":"Continue."}));
            }
            let mut bytes =
                serde_json::to_vec(&json!({"model":"tiny","instructions":instructions,"input":replay})).unwrap();
            let spec = openai::parse_request(&mut bytes, &mut simd_json::Buffers::default()).unwrap();
            let messages = openai::messages(&spec.input, spec.instructions.as_deref(), true).unwrap();
            assert_eq!(
                messages.first().unwrap().role,
                if instructions.is_some() {
                    Role::System
                } else {
                    Role::Assistant
                }
            );
            assert_eq!(
                serde_json::to_value(&messages.last().unwrap().content).unwrap(),
                pending.unwrap_or("Continue.")
            );
            assert_eq!(service.sessions.borrow().list().len(), 1);
            assert_eq!(service.sessions.borrow().get(&id).unwrap().value(), before);
            assert_eq!(service.accepted.get(), 0);
        }
    }
    let messages = vec![
        Message {
            role: Role::User,
            content: std::iter::repeat_n("t1", 100).collect::<Vec<_>>().join(" ").into(),
        },
        Message {
            role: Role::Assistant,
            content: "t4".into(),
        },
    ];
    let mut output = service
        .start_compaction(None, messages, service.admit().unwrap())
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected terminal handover")
    };
    answer(job, &[5, 2]);
    let Command::Evict { reply, .. } = next(&mut receiver).await else {
        panic!("expected cleanup")
    };
    output.cancel.cancel(ApiError::cancelled());
    let _ = reply.send(0);
    assert_eq!(finish(&mut output).await.err().unwrap().code, "request_cancelled");
    assert_eq!(service.sessions.borrow().get(&id).unwrap().value(), before);
    assert_eq!(service.accepted.get(), 0);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn automatic_handover_then_answer_and_fresh_output_clamping() -> Result<()> {
    let (service, mut receiver) = service(1024, 1, TEMPLATE)?;
    let id = service
        .create_session(SessionSettings {
            max_output_tokens: 128,
            ..Default::default()
        })
        .unwrap();
    let mut first = service
        .start_session(
            &id,
            Turn {
                input: std::iter::repeat_n("t1", 600).collect::<Vec<_>>().join(" ").into(),
                max_output_tokens: Some(500),
                ..Default::default()
            },
            false,
            service.admit().unwrap(),
        )
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("first turn must generate")
    };
    assert!(!job.compacting);
    assert!(job.limit < 500);
    answer(job, &[3, 2]);
    finish(&mut first).await.unwrap();
    let mut second = service
        .start_session(
            &id,
            Turn {
                input: "t4".into(),
                ..Default::default()
            },
            false,
            service.admit().unwrap(),
        )
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected handover")
    };
    assert!(job.compacting);
    answer(job, &[5, 2]);
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected answer without another permit")
    };
    assert!(!job.compacting);
    assert_eq!(service.accepted.get(), 1);
    answer(job, &[6, 2]);
    let Command::Evict { reply, .. } = next(&mut receiver).await else {
        panic!("expected cleanup")
    };
    reply.send(2).unwrap();
    let done = finish(&mut second).await.unwrap();
    assert!(done.metrics.compaction.is_some());
    assert_eq!(done.metrics.model_segments, 1, "handover isn't a replay");
    assert_eq!(done.metrics.output_tokens, 2);
    assert_eq!(service.status()["runtime"]["recent"][0], json!(done.metrics));
    let history = service.sessions.borrow().get(&id).unwrap().value();
    assert_eq!(history["summary"], "t5");
    assert_eq!(history["messages"][0]["content"], "t4");
    assert_eq!(history["messages"][1]["content"], "t6");
    assert_eq!(service.accepted.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn slow_consumer_keeps_its_terminal_failure_separate() -> Result<()> {
    let (service, mut receiver) = service(64, 2, TEMPLATE)?;
    let (operation, mut output, done) =
        service.operation(None, 128, Sampling::default(), None, service.admit().unwrap());
    let id = service.create_session(SessionSettings::default()).unwrap();
    let mut unrelated = service
        .start_session(
            &id,
            Turn {
                input: "t1".into(),
                ..Default::default()
            },
            false,
            service.admit().unwrap(),
        )
        .unwrap();
    clumsy_runtime::yield_now().await;
    assert!(matches!(receiver.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
    assert_eq!(service.accepted.get(), 2);
    for _ in 0..EVENT_BACKLOG {
        operation.emit(Event::Answer("x".into())).unwrap();
    }
    let error = operation.emit(Event::Answer("overflow".into())).unwrap_err();
    assert_eq!(error.code, "slow_consumer");
    assert!(done.send(Err(error)).is_ok());
    drop(operation);
    let mut count = 0;
    let mut terminal_error = false;
    while let Some(event) = output.next().await {
        match event {
            Ok(Event::Answer(_)) => count += 1,
            Err(error) => {
                assert_eq!(error.code, "slow_consumer");
                terminal_error = true;
                break;
            }
            _ => panic!("unexpected terminal event"),
        }
    }
    assert_eq!(count, EVENT_BACKLOG);
    assert!(
        terminal_error,
        "the terminal failure must not be lost behind buffered deltas"
    );
    assert_eq!(service.accepted.get(), 1);
    assert!(!unrelated.cancel.is_cancelled());
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected unrelated request after FIFO cleanup");
    };
    assert!(!job.cancel.is_cancelled());
    answer(job, &[3, 2]);
    assert_eq!(
        finish(&mut unrelated).await.unwrap().response["output"][0]["content"][0]["text"],
        "t3"
    );
    assert_eq!(service.accepted.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn insufficient_handover_keeps_committed_history() -> Result<()> {
    let (service, mut receiver) = service(512, 1, TEMPLATE)?;
    let id = service.create_session(SessionSettings::default()).unwrap();
    let mut first = service
        .start_session(
            &id,
            Turn {
                input: std::iter::repeat_n("t1", 80).collect::<Vec<_>>().join(" ").into(),
                ..Default::default()
            },
            false,
            service.admit().unwrap(),
        )
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected answer")
    };
    answer(job, &[3, 2]);
    finish(&mut first).await.unwrap();
    let before = service.sessions.borrow().get(&id).unwrap().value();
    let mut compact = service
        .start_session(&id, Turn::default(), true, service.admit().unwrap())
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected handover")
    };
    answer(job, &[2]);
    let Command::Evict { reply, .. } = next(&mut receiver).await else {
        panic!("temporary cache must be retired")
    };
    reply.send(0).unwrap();
    let error = finish(&mut compact).await.err().unwrap();
    assert_eq!(error.code, "compaction_insufficient");
    assert!(error.message.contains("empty_summary"));
    let after = service.sessions.borrow().get(&id).unwrap().value();
    assert_eq!(before, after);
    assert_eq!(service.accepted.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn tiny_history_skips_compaction_and_large_reply_limits_still_continue() -> Result<()> {
    let (service, mut receiver) = service(512, 1, TEMPLATE)?;
    let id = service.create_session(SessionSettings::default()).unwrap();
    let mut first = service
        .start_session(
            &id,
            Turn {
                input: "t1".into(),
                ..Default::default()
            },
            false,
            service.admit().unwrap(),
        )
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected answer")
    };
    answer(job, &[3, 2]);
    finish(&mut first).await.unwrap();
    let before = service.sessions.borrow().get(&id).unwrap().value();
    let mut compact = service
        .start_session(&id, Turn::default(), true, service.admit().unwrap())
        .unwrap();
    assert_eq!(finish(&mut compact).await.err().unwrap().code, "compaction_not_useful");
    assert!(matches!(receiver.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
    assert_eq!(service.sessions.borrow().get(&id).unwrap().value(), before);
    let mut next_turn = service
        .start_session(
            &id,
            Turn {
                input: "t4".into(),
                max_output_tokens: Some(500),
                ..Default::default()
            },
            false,
            service.admit().unwrap(),
        )
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected clamped answer")
    };
    assert!(!job.compacting);
    assert!(job.limit < 500);
    answer(job, &[6, 2]);
    assert!(finish(&mut next_turn).await.unwrap().metrics.compaction.is_none());
    assert_eq!(service.accepted.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn large_handover_allowance_is_bounded_by_replaceable_history() -> Result<()> {
    let template =
        "{% for message in messages %}role {{ message.role }} content {{ message.content }} end {% endfor %}assistant";
    let (service, mut receiver) = super::super::tests::service_with_compaction(16384, 1, template, 8192)?;
    assert_eq!(service.status()["compaction"]["max_output_tokens"], 8192);
    assert_eq!(service.status()["compaction"]["supported"], true);
    let id = service.create_session(SessionSettings::default()).unwrap();
    let mut first = service
        .start_session(
            &id,
            Turn {
                input: std::iter::repeat_n("t1", 100).collect::<Vec<_>>().join(" ").into(),
                ..Default::default()
            },
            false,
            service.admit().unwrap(),
        )
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected answer")
    };
    let prefix = job.prompt[..job.prompt.len() - 1].to_vec();
    answer(job, &[3, 2]);
    finish(&mut first).await.unwrap();
    let mut compact = service
        .start_session(&id, Turn::default(), true, service.admit().unwrap())
        .unwrap();
    let Command::Generate(job) = next(&mut receiver).await else {
        panic!("expected handover")
    };
    let budget = job.limit;
    assert!((16..100).contains(&budget));
    assert!(job.prompt.starts_with(&prefix));
    answer(job, &[5, 2]);
    let Command::Evict { reply, .. } = next(&mut receiver).await else {
        panic!("expected cleanup")
    };
    reply.send(0).unwrap();
    let done = finish(&mut compact).await.unwrap();
    assert_eq!(done.response["compaction"]["summary_token_budget"], budget);
    assert!(
        done.response["compaction"]["after_tokens"].as_u64().unwrap()
            < done.response["compaction"]["before_tokens"].as_u64().unwrap()
    );
    assert_eq!(service.accepted.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn completed_uncommitted_session_path_stays_protected() -> Result<()> {
    let (service, receiver) = service(64, 2, TEMPLATE)?;
    let (controller, _changes) = Controller::with_instance(service.clone());
    let fixture = fixtures::fixture("smollm3");
    let model = clumsy_transformer::AutoTransformerModel::load(
        fixture,
        Device::Cpu,
        DecoderConfig {
            max_seq_len: 64,
            block_size: 2,
            ..Default::default()
        },
    )
    .await?;
    let path = vec![U24::new(1); 16];
    let (operation, output, mut job, result) = request(&service, path.clone(), Some("held-session".into()));
    let (tokens, _receive) = mpsc::channel(32);
    job.tokens = tokens;
    job.limit = 1;
    service
        .ready()
        .unwrap()
        .queue
        .send(Command::Generate(job))
        .await
        .ok()
        .unwrap();
    let worker = clumsy_runtime::spawn(generate(
        model.into_generator(std::num::NonZeroUsize::new(16).unwrap())?,
        receiver,
        service.clone(),
    ));
    let generated = clumsy_runtime::time::timeout(Duration::from_secs(5), result)
        .await?
        .unwrap()
        .unwrap();
    assert_eq!(generated.tokens.len(), 1);
    assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
    assert!(service.pending_histories.borrow().contains_key(&operation.meta.id));
    // Remove the retained lane's page references so this test isolates the
    // unpublished session path's protection, rather than live-lane ownership.
    service
        .release_contexts(vec![service.text_context.take().unwrap()], operation.permit.clone())
        .await?;
    assert_eq!(
        service
            .evict_histories(
                vec![path.clone()],
                None,
                None,
                Vec::new(),
                Admission::acquire(&service.accepted, service.capacity + 1).unwrap()
            )
            .await
            .unwrap(),
        0
    );
    drop(output);
    drop(operation);
    assert!(
        service
            .evict_histories(
                vec![path],
                None,
                None,
                Vec::new(),
                Admission::acquire(&service.accepted, service.capacity + 1).unwrap()
            )
            .await
            .unwrap()
            > 0
    );
    assert!(service.pending_histories.borrow().is_empty());
    let _ = worker.cancel().await;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn output_keeps_queued_events_when_a_temporary_waiter_is_cancelled() -> Result<()> {
    let (service, _) = service(64, 1, TEMPLATE)?;
    let (operation, mut output, done) =
        service.operation(None, 16, Sampling::default(), None, service.admit().unwrap());
    let mut waiter = Box::pin(output.next());
    assert!(futures_util::poll!(&mut waiter).is_pending());
    operation.emit(Event::Answer("assigned".into())).unwrap();
    drop(waiter);
    assert!(matches!(output.next().await, Some(Ok(Event::Answer(value))) if &*value == "assigned"));
    let mut waiter = Box::pin(output.next());
    assert!(futures_util::poll!(&mut waiter).is_pending());
    operation.emit(Event::Answer("last".into())).unwrap();
    assert!(done.send(Err(ApiError::slow())).is_ok());
    drop(operation);
    drop(waiter);
    assert!(matches!(output.next().await, Some(Ok(Event::Answer(value))) if &*value == "last"));
    assert!(matches!(output.next().await, Some(Err(error)) if error.code == "slow_consumer"));
    assert!(output.next().await.is_none());
    assert_eq!(service.accepted.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cloned_command_senders_keep_capacity_and_cancelled_sends_do_not_enqueue() -> Result<()> {
    let (service, mut receiver) = service(64, 1, TEMPLATE)?;
    let ready = service.ready().unwrap();
    let permit = service.admit().unwrap();
    for _ in 0..2 {
        let (reply, _) = oneshot::channel();
        ready
            .clone()
            .queue
            .try_send(Command::Evict {
                paths: Vec::new(),
                exclude: None,
                exclude_request: None,
                keep: Vec::new(),
                reply,
                _permit: permit.clone(),
            })
            .ok()
            .unwrap();
    }
    let (reply, _) = oneshot::channel();
    let error = ready
        .clone()
        .queue
        .try_send(Command::Evict {
            paths: Vec::new(),
            exclude: None,
            exclude_request: None,
            keep: Vec::new(),
            reply,
            _permit: permit.clone(),
        })
        .expect_err("cloning Ready must not add channel capacity");
    assert!(matches!(error, mpsc::error::TrySendError::Full(_)));
    drop(error);
    let (operation, output, _) = service.operation(None, 16, Sampling::default(), None, permit.clone());
    let mut pending = Box::pin(service.generate_text(&operation, vec![U24::new(1)], 1, false));
    assert!(futures_util::poll!(&mut pending).is_pending());
    drop(pending);
    drop(output);
    drop(operation);
    drop(permit);
    assert_eq!(service.accepted.get(), 1, "queued eviction retains its operation");
    for _ in 0..2 {
        assert!(matches!(receiver.try_recv(), Ok(Command::Evict { .. })));
    }
    assert!(matches!(receiver.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
    assert_eq!(service.accepted.get(), 0);
    let permit = service.admit().unwrap();
    let (reply, _) = oneshot::channel();
    ready
        .queue
        .try_send(Command::Evict {
            paths: Vec::new(),
            exclude: None,
            exclude_request: None,
            keep: Vec::new(),
            reply,
            _permit: permit.clone(),
        })
        .expect("a cancelled sender must not retain capacity");
    assert!(matches!(receiver.try_recv(), Ok(Command::Evict { .. })));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn pipeline_bytes_after_sse_headers_cancel_the_generation() -> Result<()> {
    let (service, mut receiver) = service(64, 1, TEMPLATE)?;
    let accepted = service.accepted.clone();
    let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
    let client = clumsy_runtime::net::TcpStream::connect(listener.local_addr()?).await?;
    let (stream, _) = listener.accept().await?;
    let connection = clumsy_runtime::spawn(async move {
        let peer = LocalSocket::new(stream.clone());
        http1::Builder::new()
            .half_close(true)
            .serve_connection(
                HyperStream::new(stream),
                service_fn(move |request| {
                    let service = service.clone();
                    let peer = peer.clone();
                    async move {
                        Ok::<_, Infallible>(
                            routes::handle(request, Controller::with_instance(service).0, peer, None)
                                .await
                                .unwrap_or_else(ApiError::response),
                        )
                    }
                }),
            )
            .await
    });
    let body = json!({"model":"tiny","input":"t1","max_output_tokens":16,"stream":true}).to_string();
    client.write_all(format!("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).into_bytes()).await.0?;
    let Command::Generate(mut job) = next(&mut receiver).await else {
        panic!("expected generation");
    };
    clumsy_runtime::time::timeout(Duration::from_secs(3), async {
        let mut received = Vec::new();
        loop {
            let chunk = client.read(Vec::with_capacity(4096)).await;
            anyhow::ensure!(chunk.0? > 0, "SSE closed before its initial event");
            received.extend_from_slice(&chunk.1);
            if clumsy_simd::utf8::from_utf8_lossy(&received).contains("response.created") {
                break;
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    client
        .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec())
        .await
        .0?;
    let tail = clumsy_runtime::time::timeout(Duration::from_secs(3), client.read_to_end(Vec::new())).await?;
    // Closing with unread pipelined bytes may reset TCP (RFC 9293 section 3.6.1).
    // The rejection payload and owner cancellation must still both be observed.
    if let Err(error) = tail.0 {
        assert_eq!(error.kind(), std::io::ErrorKind::ConnectionReset, "{error}");
    }
    assert!(clumsy_simd::utf8::from_utf8_lossy(&tail.1).contains("pipelining_unsupported"));
    clumsy_runtime::time::timeout(Duration::from_secs(3), job.reply.closed()).await?;
    assert_eq!(accepted.get(), 1);
    drop(job);
    assert_eq!(accepted.get(), 0);
    connection.await.expect("connection task panicked")?;
    Ok(())
}

mod image_context_cleanup {
    use super::*;
    use clumsy_nn::{
        BF16,
        Tensor,
    };
    use clumsy_transformer::{
        ImageFeatures,
        Logits,
        PreparedPrompt,
        decoder::{
            CacheLayout,
            ContinuousBatcher,
            DecoderStep,
            GenerationContextId,
            LaneStorage,
            StateSpec,
            TokenModel,
        },
        gemma::gemma4,
    };

    struct ContextModel;
    impl TokenModel for ContextModel {
        type Cache = LaneStorage;
        type Observation = ();
        fn vocab_size(&self) -> usize {
            32
        }
        fn max_seq_len(&self) -> usize {
            32
        }
        fn eos_token(&self) -> Option<U24> {
            Some(U24::new(2))
        }
        fn validate_prompt(&self, _: &PreparedPrompt) -> clumsy_nn::Result<()> {
            Ok(())
        }
        fn allocate_cache(&self, layout: CacheLayout) -> impl Future<Output = clumsy_nn::Result<LaneStorage>> {
            LaneStorage::new(layout, StateSpec::default())
        }
        async fn forward_batch(
            &self,
            _: &mut LaneStorage,
            step: &DecoderStep<'_>,
            output: Logits,
            _: Option<impl FnMut((), &Tensor)>,
        ) -> clumsy_nn::Result<Tensor> {
            assert_eq!(output, Logits::Last);
            let mut logits = vec![0f32; step.lanes.len() * 32];
            for index in 0..step.lanes.len() {
                logits[index * 32 + 3] = 1.;
            }
            Tensor::from_vec(logits, &[step.lanes.len(), 32])
        }
    }

    async fn completed_context() -> Result<(ContinuousBatcher<'static, ContextModel>, GenerationContextId)> {
        static MODEL: ContextModel = ContextModel;
        let mut config: Value = serde_json::from_str(include_str!(
            "../../../../clumsy-transformer/tests/fixtures/gemma4/config.json"
        ))?;
        config["image_token_id"] = json!(32);
        let config = gemma4::Config::from_json(config)?;
        let feature = ImageFeatures::new(
            1,
            Tensor::from_vec(
                vec![BF16::from_f32(0.5); config.embedding.hidden_size],
                &[1, config.embedding.hidden_size],
            )?,
        )
        .await?;
        let prompt = config.prepare_prompt([3, 32, 4].into_iter().map(U24::new).collect(), vec![feature])?;
        let mut generator = ContinuousBatcher::new(
            &MODEL,
            DecoderConfig {
                lane_count: 1,
                max_seq_len: 32,
                block_size: 2,
                ..Default::default()
            },
            std::num::NonZeroUsize::new(8).unwrap(),
        )
        .await?;
        let (_, context) = generator.submit_retained(Submission::prepared(prompt, 1))?;
        let step = generator.step().await?;
        assert_eq!(step.tokens[0].finish, Some(FinishReason::TokenLimit));
        assert!(generator.is_idle());
        assert_eq!(generator.decoder().info(0)?.seq_len, 3);
        Ok((generator, context))
    }

    fn fill_command_queue(service: &Service, permit: &Rc<Admission>) -> usize {
        let queue = service.ready().unwrap().queue;
        let mut count = 0;
        loop {
            let (reply, _) = oneshot::channel();
            match queue.try_send(Command::Evict {
                paths: Vec::new(),
                exclude: None,
                exclude_request: None,
                keep: Vec::new(),
                reply,
                _permit: permit.clone(),
            }) {
                Ok(()) => count += 1,
                Err(mpsc::error::TrySendError::Full(_)) => break,
                Err(mpsc::error::TrySendError::Closed(_)) => panic!("test owner queue closed"),
            }
        }
        assert!(count > 0);
        count
    }

    #[clumsy_compute_macros::test]
    async fn cancellation_after_terminal_result_keeps_context_cleanup_owned_on_a_full_queue() -> Result<()> {
        let (mut generator, context) = completed_context().await?;
        let (service, mut receiver) = service(64, 1, TEMPLATE)?;
        let (controller, _changes) = Controller::with_instance(service.clone());
        let (operation, output, done) =
            service.operation(None, 16, Sampling::default(), None, service.admit().unwrap());
        let blockers = fill_command_queue(&service, &operation.permit);
        *operation.image.borrow_mut() = Some(media::ImageState {
            encoded: Vec::new(),
            context,
        });
        done.send(Ok(Completed {
            response: response::Body::Generation(response::Generation {
                meta: operation.meta.clone(),
                items: Box::new([]),
                usage: Default::default(),
                incomplete: None,
                plans: Box::new([]),
            }),
            metrics: Metrics::default(),
            retention: operation.retention.clone(),
        }))
        .ok()
        .unwrap();
        drop(output);
        assert!(operation.cancel.is_cancelled());
        drop(operation);
        clumsy_runtime::yield_now().await;
        for _ in 0..blockers {
            let command = receiver.try_recv().unwrap();
            assert!(matches!(command, Command::Evict { .. }));
            drop(command);
        }
        assert_eq!(
            service.accepted.get(),
            1,
            "pending context cleanup must retain admission after transport drop"
        );
        assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
        let Command::ReleaseContexts {
            contexts,
            reply,
            _permit,
        } = next(&mut receiver).await
        else {
            panic!("expected detached context cleanup");
        };
        assert_eq!(contexts, [context]);
        assert!(reply.is_none());
        for context in contexts {
            assert!(generator.release_context(context));
        }
        drop(_permit);
        assert_eq!(generator.decoder().info(0)?.seq_len, 0);
        assert_eq!(service.accepted.get(), 0);
        assert!(controller.can_change().is_ok());
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn deleting_an_image_session_survives_disconnect_before_cleanup_can_enqueue() -> Result<()> {
        let (mut generator, context) = completed_context().await?;
        let (service, mut receiver) = service(64, 2, TEMPLATE)?;
        let id = service.create_session(SessionSettings::default()).unwrap();
        service.sessions.borrow_mut().attach_image_state(
            &id,
            service.instance_id,
            media::ImageState {
                encoded: Vec::new(),
                context,
            },
        );
        let (controller, _changes) = Controller::with_instance(service.clone());
        let blocker_permit = service.admit().unwrap();
        let blockers = fill_command_queue(&service, &blocker_permit);
        drop(blocker_permit);
        let mut deletion = Box::pin(controller.delete_session(&id));
        assert!(futures_util::poll!(&mut deletion).is_pending());
        assert!(service.sessions.borrow().get(&id).is_err());
        drop(deletion);
        clumsy_runtime::yield_now().await;
        for _ in 0..blockers {
            let command = receiver.try_recv().unwrap();
            assert!(matches!(command, Command::Evict { .. }));
            drop(command);
        }
        assert_eq!(
            service.accepted.get(),
            1,
            "deletion cleanup must outlive the disconnected caller"
        );
        assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
        let Command::ReleaseContexts {
            contexts,
            reply,
            _permit,
        } = next(&mut receiver).await
        else {
            panic!("expected deleted session's retained-context release");
        };
        assert_eq!(contexts, [context]);
        for context in contexts {
            assert!(generator.release_context(context));
        }
        reply.expect("deletion waits for owner cleanup").send(()).unwrap();
        drop(_permit);
        clumsy_runtime::time::timeout(Duration::from_secs(3), async {
            while service.accepted.get() != 0 {
                clumsy_runtime::yield_now().await;
            }
        })
        .await?;
        assert_eq!(generator.decoder().info(0)?.seq_len, 0);
        assert!(controller.can_change().is_ok());
        assert!(matches!(receiver.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn a_new_image_after_a_committed_text_turn_is_rejected_without_changing_history() -> Result<()> {
        let (service, mut receiver) = service(64, 1, TEMPLATE)?;
        let id = service
            .create_session(SessionSettings {
                auto_compact: false,
                ..Default::default()
            })
            .unwrap();
        let mut output = service
            .start_session(
                &id,
                Turn {
                    input: "t1".into(),
                    ..Default::default()
                },
                false,
                service.admit().unwrap(),
            )
            .unwrap();
        let Command::Generate(job) = next(&mut receiver).await else {
            panic!("expected first text turn");
        };
        answer(job, &[3, 2]);
        finish(&mut output).await.unwrap();
        let before = service.sessions.borrow().get(&id).unwrap().value();
        assert_eq!(before["revision"], 1);
        let error = service
            .start_session(
                &id,
                Turn {
                    input: media::Content::Parts(
                        [media::Part::Image {
                            image_url: "data:image/png;base64,AAAA".into(),
                        }]
                        .into(),
                    ),
                    ..Default::default()
                },
                false,
                service.admit().unwrap(),
            )
            .err()
            .expect("an image cannot be appended to existing history");
        assert!(error.message.contains("first turn"), "{}", error.message);
        assert_eq!(service.sessions.borrow().get(&id).unwrap().value(), before);
        assert_eq!(service.accepted.get(), 0);
        assert!(matches!(receiver.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
        Ok(())
    }
}

#[clumsy_compute_macros::test]
async fn reasoning_items_stream_account_and_replay_without_entering_answer_text() -> Result<()> {
    for (thinking, complete, text, thought, answer_text) in [
        (false, true, "plain", "", Some("plain")),
        (true, true, "</think>", "", Some("")),
        (true, true, "héllo</think>\nanswer", "héllo", Some("\nanswer")),
        (true, true, "thought only", "thought only", None),
        (true, false, "héllo</thi", "héllo</thi", None),
        (true, false, "héllo</think>partial", "héllo", Some("partial")),
    ] {
        for (stream, chat) in [(false, false), (true, false), (false, true), (true, true)] {
            let (service, _) = service(64, 1, TEMPLATE)?;
            let (operation, output, done) = service.operation_with_options(
                None,
                16,
                Sampling::default(),
                None,
                service.admit()?,
                ResponseOptions {
                    reasoning: thinking.then_some(reasoning::State {
                        effort: Some(reasoning::Effort::Medium),
                        budget_tokens: Some(4),
                        answer_reserve_tokens: 0,
                        tool_boundary: false,
                    }),
                    ..Default::default()
                },
            );
            let tokens = if thinking && answer_text.is_none() {
                vec![U24::new(3)]
            } else {
                vec![U24::new(3), U24::new(30), U24::new(4)]
            };
            let generated = Generated {
                tokens,
                cached_tokens: 0,
                finish: if complete {
                    FinishReason::Eos
                } else {
                    FinishReason::TokenLimit
                },
                admitted: None,
                first: None,
                last: None,
                queued: Instant::now(),
            };
            let plan = operation
                .meta
                .reasoning
                .as_ref()
                .map(|state| reasoning::Plan::new(state, &service.ready().unwrap().tokenizer, 0, 16))
                .transpose()?;
            let mut producer = reasoning::Producer::new(plan.as_ref(), Some(&operation));
            for character in text.chars() {
                producer.observe(Some(&character.to_string()))?;
            }
            let response = response::Generation::plain(
                &operation.meta,
                1,
                &GenerationResult {
                    generated,
                    text: producer.finish(text.into())?,
                    reasoning_tokens: if !thinking {
                        0
                    } else if answer_text.is_some() {
                        2
                    } else {
                        1
                    },
                    reasoning: plan,
                    history: vec![],
                },
            );
            let expected = response.value();
            assert!(
                done.send(Ok(Completed {
                    response: response::Body::Generation(response),
                    metrics: Metrics::default(),
                    retention: operation.retention.clone(),
                }))
                .is_ok()
            );
            let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
            let _client = clumsy_runtime::net::TcpStream::connect(listener.local_addr()?).await?;
            let (peer, _) = listener.accept().await?;
            let view = if chat {
                transport::View::Chat { include_usage: true }
            } else {
                transport::View::Responses
            };
            let response = transport::respond(output, stream, LocalSocket::new(peer), view).await;
            let missing_end = thinking && complete && answer_text.is_none();
            if chat && !stream && missing_end {
                assert_eq!(response.err().unwrap().code, "generation_incomplete");
                continue;
            }
            let bytes = response?.into_body().collect().await?.to_bytes();
            if chat {
                if stream {
                    let wire = std::str::from_utf8(&bytes)?;
                    assert_eq!(wire.matches("data: [DONE]").count(), 1);
                    let events = wire
                        .lines()
                        .filter_map(|line| line.strip_prefix("data: "))
                        .filter(|line| *line != "[DONE]")
                        .map(serde_json::from_str::<Value>)
                        .collect::<Result<Vec<_>, _>>()?;
                    let answer: String = events
                        .iter()
                        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                        .collect();
                    assert_eq!(answer, answer_text.unwrap_or_default());
                    let streamed_thought: String = events
                        .iter()
                        .filter_map(|event| event["choices"][0]["delta"]["reasoning_content"].as_str())
                        .collect();
                    assert_eq!(streamed_thought, thought);
                    if missing_end {
                        assert_eq!(events.last().unwrap()["error"]["code"], "generation_incomplete");
                        assert_eq!(events.last().unwrap()["error"]["type"], "server_error");
                    } else {
                        let usage = events.last().unwrap();
                        assert_eq!(usage["choices"], json!([]));
                        assert_eq!(
                            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
                            expected["usage"]["output_tokens_details"]["reasoning_tokens"]
                        );
                        assert_eq!(
                            events[events.len() - 2]["choices"][0]["finish_reason"],
                            if complete { "stop" } else { "length" }
                        );
                    }
                } else {
                    let answer: Value = serde_json::from_slice(&bytes)?;
                    assert_eq!(
                        answer["choices"][0]["message"]["content"],
                        answer_text.unwrap_or_default()
                    );
                    assert_eq!(
                        answer["usage"]["completion_tokens_details"]["reasoning_tokens"],
                        expected["usage"]["output_tokens_details"]["reasoning_tokens"]
                    );
                }
                continue;
            }
            if stream {
                let wire = String::from_utf8(bytes.to_vec())?;
                let events = wire
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .map(serde_json::from_str::<Value>)
                    .collect::<Result<Vec<_>, _>>()?;
                for (index, event) in events.iter().enumerate() {
                    assert_eq!(event["sequence_number"], index);
                }
                let delta_text = |kind: &str| {
                    events
                        .iter()
                        .filter(|e| e["type"] == kind)
                        .map(|e| e["delta"].as_str().unwrap())
                        .collect::<String>()
                };
                assert_eq!(delta_text("response.reasoning_text.delta"), thought);
                assert_eq!(
                    delta_text("response.output_text.delta"),
                    answer_text.unwrap_or_default()
                );
                let items = events
                    .iter()
                    .filter(|e| e["type"] == "response.output_item.done")
                    .map(|e| e["item"].clone())
                    .collect::<Vec<_>>();
                assert_eq!(json!(items), expected["output"]);
                assert_eq!(events.last().unwrap()["response"], expected);
                assert_eq!(
                    events.last().unwrap()["type"],
                    if complete && (!thinking || answer_text.is_some()) {
                        "response.completed"
                    } else {
                        "response.incomplete"
                    }
                );
            } else {
                assert_eq!(serde_json::from_slice::<Value>(&bytes)?, expected);
            }
            let items = expected["output"].as_array().unwrap();
            if thinking && complete && answer_text.is_none() {
                assert_eq!(expected["status"], "incomplete");
                assert_eq!(expected["incomplete_details"]["reason"], "reasoning_end_missing");
            }
            if thinking {
                assert_eq!(items[0]["type"], "reasoning");
                assert_eq!(items[0]["content"][0]["type"], "reasoning_text");
                assert_eq!(items[0]["content"][0]["text"], thought);
                assert_eq!(
                    items[0]["status"],
                    if answer_text.is_some() {
                        "completed"
                    } else {
                        "incomplete"
                    }
                );
            }
            assert_eq!(items.len(), usize::from(thinking) + usize::from(answer_text.is_some()));
            assert_eq!(
                expected["usage"]["output_tokens_details"]["reasoning_tokens"],
                if !thinking {
                    0
                } else if answer_text.is_some() {
                    2
                } else {
                    1
                },
            );
            let mut history = items.clone();
            history.push(json!({"role":"user","content":"t5"}));
            let mut bytes = serde_json::to_vec(&json!({"model":"tiny","input":history}))?;
            let request = openai::parse_request(&mut bytes, &mut simd_json::Buffers::default())?;
            let messages = openai::messages(&request.input, None, true)?;
            assert_eq!(messages.len(), 1 + usize::from(answer_text.is_some()));
            if let Some(answer_text) = answer_text {
                assert_eq!(serde_json::to_value(&messages[0].content)?, answer_text);
            }
        }
    }
    Ok(())
}
