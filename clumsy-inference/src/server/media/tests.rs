use super::*;
use crate::server::tests::service;

const TEXT_TEMPLATE: &str = "{% for message in messages %}{{ message.content }} {% endfor %}";
const ORDERED_TEMPLATE: &str = "{% for message in messages %}{% if message.content is string %}{{ message.content }}{% else %}{% for part in message.content %}{% if part.type == 'image' %}[image]{% else %}{{ part.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}";
const DATA_URL: &str = "data:image/png;base64,AAAA";

fn image_content(url: &str) -> Content {
    Content::Parts([Part::Image { image_url: url.into() }].into())
}

#[test]
fn image_sources_and_encoded_payloads_are_bounded_before_decoding() {
    for media_type in ["png", "jpeg", "webp"] {
        validate_image_url(&format!("data:image/{media_type};base64,AAAA")).unwrap();
    }
    for url in [
        "https://example.test/photo.png",
        "http://127.0.0.1/photo.png",
        "file:///tmp/photo.png",
        "/tmp/photo.png",
        "data:image/svg+xml;base64,AAAA",
        "data:image/png,AAAA",
        "data:image/png;base64",
        "data:image/png;base64,",
    ] {
        let error = validate_image_url(url).unwrap_err();
        assert_eq!(error.param, Some("input"), "{url}");
    }
    let oversized = format!(
        "data:image/png;base64,{}",
        "A".repeat(MAX_ENCODED_BYTES.div_ceil(3) * 4 + 1)
    );
    assert!(validate_image_url(&oversized).is_err());
}

#[test]
fn structured_content_preserves_order_without_exposing_image_bytes_to_the_template() -> Result<()> {
    let (service, _) = service(64, 1, ORDERED_TEMPLATE)?;
    let content = Content::Parts(
        [
            Part::Text { text: "before".into() },
            Part::Image {
                image_url: DATA_URL.into(),
            },
            Part::Text { text: "after".into() },
        ]
        .into(),
    );
    content.validate().unwrap();
    assert_eq!(content.text(), "beforeafter");
    assert_eq!(content.text_bytes(), "beforeafter".len());
    assert_eq!(content.images().len(), 1);
    let message = Message {
        role: Role::User,
        content,
    };
    let rendered = service
        .ready()
        .unwrap()
        .tokenizer
        .render_structured(&[message.as_ref()], false, service.today())?;
    assert_eq!(rendered, "before[image]after");
    assert!(!rendered.contains("data:"));
    assert!(!rendered.contains("AAAA"));
    Ok(())
}

#[test]
fn content_rejects_empty_parts_multiple_images_and_oversized_text() {
    assert!(Content::Parts(Rc::default()).validate().is_err());
    assert!(Content::Text("x".repeat(BODY_LIMIT + 1).into()).validate().is_err());
    let twice = Content::Parts(
        [
            Part::Image {
                image_url: DATA_URL.into(),
            },
            Part::Image {
                image_url: DATA_URL.into(),
            },
        ]
        .into(),
    );
    assert!(twice.validate().is_err());
    assert!(
        serde_json::from_value::<Content>(json!([
            {"type":"input_image", "image_url":DATA_URL, "detail":"high"}
        ]))
        .is_err()
    );
}

fn response_messages(input: Value) -> Result<Value, ApiError> {
    let mut body = serde_json::to_vec(&json!({"model":"tiny", "input":input})).unwrap();
    let spec = openai::parse_request(&mut body, &mut simd_json::Buffers::default())?;
    let messages = openai::messages(&spec.input, None, true)?;
    Ok(serde_json::to_value(messages).unwrap())
}

#[test]
fn responses_accept_automatic_image_detail_without_changing_prepared_content() {
    let input = json!([
        {"role":"user", "content":[
            {"type":"input_text", "text":"before"},
            {"type":"input_image", "image_url":DATA_URL},
            {"type":"input_text", "text":"after"}
        ]},
        {"role":"assistant", "content":[{"type":"output_text", "text":"answer"}]},
        {"role":"user", "content":"continue"}
    ]);
    let expected = response_messages(input.clone()).unwrap();
    for detail in [json!("auto"), Value::Null] {
        let mut explicit = input.clone();
        explicit[0]["content"][1]["detail"] = detail;
        assert_eq!(response_messages(explicit).unwrap(), expected);
    }
    for detail in ["low", "high", "original", "", "AUTO"] {
        let mut explicit = input.clone();
        explicit[0]["content"][1]["detail"] = json!(detail);
        let error = response_messages(explicit).unwrap_err();
        assert_eq!(error.param, Some("input"));
        assert!(error.message.contains("supports only auto"), "{}", error.message);
    }
    for kind in ["input_text", "output_text"] {
        let error = response_messages(json!([
            {"role":"user", "content":[{"type":kind, "text":"before", "detail":"auto"}]}
        ]))
        .unwrap_err();
        assert_eq!(error.param, Some("input"));
        assert!(error.message.contains("only on input_image"), "{}", error.message);
    }
    for invalid in [json!(1), json!({"value":"auto"})] {
        let mut explicit = input.clone();
        explicit[0]["content"][1]["detail"] = invalid;
        assert!(response_messages(explicit).is_err());
    }
    let mut unknown = input;
    unknown[0]["content"][1]["unsupported"] = json!(true);
    assert!(response_messages(unknown).is_err());
}

#[test]
fn responses_keep_image_part_order_and_reject_images_outside_the_initial_user_message() {
    let image = json!({"type":"input_image", "image_url":DATA_URL});
    let valid = response_messages(json!([
        {"role":"user", "content":[{"type":"input_text", "text":"before"}, image, {"type":"input_text", "text":"after"}]},
        {"role":"assistant", "content":"answer"},
        {"role":"user", "content":"continue"}
    ])).unwrap();
    assert_eq!(
        valid[0]["content"],
        json!([
            {"type":"text", "text":"before"}, {"type":"image"}, {"type":"text", "text":"after"}
        ])
    );
    for input in [
        json!([{"role":"user","content":[]}]),
        json!([{"role":"user", "content":[image.clone(), image.clone()]}]),
        json!([{"role":"assistant", "content":[image.clone()]}, {"role":"user", "content":"continue"}]),
        json!([{"role":"user", "content":"first"}, {"role":"user", "content":[image]}]),
        json!([{"role":"user", "content":[{"type":"input_image", "image_url":"https://example.test/a.png"}]}]),
    ] {
        let error = response_messages(input).unwrap_err();
        assert_eq!((error.status, error.param), (StatusCode::BAD_REQUEST, Some("input")));
    }
}

#[test]
fn plain_and_retained_parts_share_order_and_text_budget_without_copying_plain_text() -> Result<()> {
    let mut bytes = serde_json::to_vec(&json!({"model":"tiny","input":[{"role":"user","content":[
        {"type":"input_text","text":"é"}, {"type":"input_text","text":"x".repeat(BODY_LIMIT-3)}
    ]}]}))?;
    let buffer = bytes.as_ptr_range();
    let request = openai::parse_request(&mut bytes, &mut simd_json::Buffers::default())?;
    let plain = openai::messages(&request.input, Some("!"), true)?;
    let ContentRef::Parts(parts) = &plain[1].content else {
        panic!("expected ordered parts")
    };
    for part in parts {
        let ContentPartRef::Text { text } = part else {
            panic!("expected text")
        };
        assert!(buffer.contains(&text.as_ptr()));
    }
    let history = openai::history(&request.input, Some("!".into()))?;
    assert_eq!(json!(plain), json!(tools::plain_messages(&history)?));
    assert_eq!(
        openai::messages(&request.input, Some("!!"), true).unwrap_err().param,
        Some("input")
    );
    assert_eq!(
        openai::history(&request.input, Some("!!".into())).unwrap_err().param,
        Some("input")
    );
    Ok(())
}

#[test]
fn image_capability_rejection_preserves_an_empty_session_and_admission() -> Result<()> {
    let (service, mut receiver) = service(64, 1, TEXT_TEMPLATE)?;
    let id = service.create_session(SessionSettings::default()).unwrap();
    let before = service.sessions.borrow().get(&id).unwrap().value();
    let error = service
        .start_session(
            &id,
            Turn {
                input: image_content(DATA_URL),
                ..Default::default()
            },
            false,
            service.admit().unwrap(),
        )
        .err()
        .expect("image input must be rejected by the text-only fixture");
    let expected = if cfg!(feature = "image-io") {
        "images enabled"
    } else {
        "image-io"
    };
    assert!(error.message.contains(expected), "{}", error.message);
    assert_eq!(service.sessions.borrow().get(&id).unwrap().value(), before);
    assert_eq!(service.accepted.get(), 0);
    assert_eq!(service.media_budget.used.get(), 0);
    assert!(matches!(receiver.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
    Ok(())
}

#[cfg(feature = "image-io")]
mod decoding {
    use super::*;
    use clumsy_transformer::image::{
        ImageAssets,
        ImageInput,
        ImageInputFuture,
    };

    // A verified 12x12 RGB PNG; decoding needs no model weights or vision kernels.
    const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAwAAAAMCAIAAADZF8uwAAABx0lEQVR4nAG8AUP+AAAfPg0sSxo5WCdGZTRTckFgf05tjFt6mWiHpnWUs4KhwI+uzQARME8ePVwrSmk4V3ZFZINScZBffp1si6p5mLeGpcSTstGgv94AIkFgL05tPFt6SWiHVnWUY4KhcI+ufZy7iqnIl7bVpMPisdDvADNScUBffk1si1p5mGeGpXSTsoGgv46tzJu62ajH5rXU88LhAABEY4JRcI9efZxriql4l7aFpMOSsdCfvt2sy+q52PfG5QTT8hEAVXSTYoGgb46tfJu6iajHlrXUo8LhsM/uvdz7yukI1/YV5AMiAGaFpHOSsYCfvo2sy5q52KfG5bTT8sHg/87tDNv6GegHJvUUMwB3lrWEo8KRsM+evdyryum41/bF5APS8RDf/h3sCyr5GDcGJUQAiKfGlbTTosHgr87tvNv6yegH1vUU4wIh8A8u/Rw7CilIFzZVAJm416bF5LPS8cDf/s3sC9r5GOcGJfQTMgEgPw4tTBs6WShHZgCqyei31vXE4wLR8A/e/RzrCin4FzYFJEMSMVAfPl0sS2o5WHcAu9r5yOcG1fQT4gEg7w4t/Bs6CShHFjVUI0JhME9uPVx7SmmI8+bjwZ6ODCEAAAAASUVORK5CYII=";

    struct DecodeOnly {
        assets: ImageAssets,
    }
    impl ImageInput for DecodeOnly {
        fn placeholder_tokens(&self) -> Vec<U24> {
            unreachable!("the decode-only fixture does not construct prompts")
        }
        fn validate_tokenizer(&self, _: &ChatTokenizer) -> clumsy_nn::Result<()> {
            Ok(())
        }
        fn plan(&self, _: Vec<U24>, _: &[[usize; 2]], _: ImageRequestLimits) -> clumsy_nn::Result<ImagePromptPlan> {
            anyhow::bail!("planning intentionally rejected by the decode-only fixture")
        }
        fn encode<'a>(&'a self, _: &'a ImagePromptPlan, _: &'a [RgbImage]) -> ImageInputFuture<'a, Vec<EncodedImage>> {
            Box::pin(async { anyhow::bail!("decode-only fixture must not encode") })
        }
        fn prepare(
            &self,
            _: ImagePromptPlan,
            _: &[EncodedImage],
        ) -> clumsy_nn::Result<clumsy_transformer::PreparedPrompt> {
            anyhow::bail!("decode-only fixture must not prepare")
        }
        fn assets(&self) -> &ImageAssets {
            &self.assets
        }
    }
    fn image_service() -> Result<(Rc<Service>, mpsc::Receiver<Command>)> {
        let (service, receiver) = service(64, 1, ORDERED_TEMPLATE)?;
        service.ready.borrow_mut().as_mut().unwrap().images = Some(Rc::new(DecodeOnly {
            assets: ImageAssets::new("{}")?,
        }));
        Ok((service, receiver))
    }
    fn png_url() -> String {
        format!("data:image/png;base64,{PNG}")
    }

    #[test]
    fn decoded_media_reservation_follows_the_last_shared_owner() -> Result<()> {
        let (service, _) = image_service()?;
        let url = png_url();
        let media = service.decode_image(&url).unwrap();
        assert_eq!(media.image.size(), [12, 12]);
        assert_eq!(media.image.pixels().len(), 432);
        let reservation = url.len() + 432;
        assert_eq!(service.media_budget.used.get(), reservation);
        let shared = media.clone();
        drop(media);
        assert_eq!(service.media_budget.used.get(), reservation);
        let independent = service.decode_image(&url).unwrap();
        assert_eq!(service.media_budget.used.get(), reservation * 2);
        drop(shared);
        assert_eq!(service.media_budget.used.get(), reservation);
        drop(independent);
        assert_eq!(service.media_budget.used.get(), 0);
        Ok(())
    }

    #[test]
    fn decode_rejects_invalid_base64_mime_and_insufficient_budget_without_reserving() -> Result<()> {
        let (service, _) = image_service()?;
        for url in [
            "data:image/png;base64,%%%%".to_owned(),
            format!("data:image/jpeg;base64,{PNG}"),
        ] {
            assert!(service.decode_image(&url).is_err());
            assert_eq!(service.media_budget.used.get(), 0);
        }
        let url = png_url();
        let baseline = MAX_RETAINED_BYTES - url.len() - 431;
        service.media_budget.used.set(baseline);
        assert!(service.decode_image(&url).is_err());
        assert_eq!(service.media_budget.used.get(), baseline);
        let baseline = MAX_RETAINED_BYTES - url.len() - MAX_DECODED_BYTES;
        service.media_budget.used.set(baseline);
        let media = service.decode_image(&url).unwrap();
        assert_eq!(service.media_budget.used.get(), baseline + url.len() + 432);
        drop(media);
        assert_eq!(service.media_budget.used.get(), baseline);
        service.media_budget.used.set(0);
        Ok(())
    }

    #[test]
    fn rejected_first_image_turn_releases_decoded_media_and_leaves_history_unchanged() -> Result<()> {
        let (service, mut receiver) = image_service()?;
        let id = service.create_session(SessionSettings::default()).unwrap();
        let before = service.sessions.borrow().get(&id).unwrap().value();
        let error = service
            .start_session(
                &id,
                Turn {
                    input: image_content(&png_url()),
                    max_output_tokens: Some(1),
                    ..Default::default()
                },
                false,
                service.admit().unwrap(),
            )
            .err()
            .expect("invalid output limit must reject the turn");
        assert_eq!(error.param, Some("max_output_tokens"));
        assert_eq!(service.sessions.borrow().get(&id).unwrap().value(), before);
        assert_eq!(service.media_budget.used.get(), 0);
        assert_eq!(service.accepted.get(), 0);
        assert!(matches!(receiver.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn failed_image_planning_clears_busy_and_provisional_media() -> Result<()> {
        let (service, mut receiver) = image_service()?;
        let id = service.create_session(SessionSettings::default()).unwrap();
        let before = service.sessions.borrow().get(&id).unwrap().value();
        let mut output = service
            .start_session(
                &id,
                Turn {
                    input: image_content(&png_url()),
                    ..Default::default()
                },
                false,
                service.admit().unwrap(),
            )
            .unwrap();
        let error = clumsy_runtime::time::timeout(Duration::from_secs(3), output.finish())
            .await?
            .err()
            .expect("the fixture rejects planning before a model job is submitted");
        assert!(
            error.message.contains("planning intentionally rejected"),
            "{}",
            error.message
        );
        assert_eq!(service.sessions.borrow().get(&id).unwrap().value(), before);
        assert_eq!(service.media_budget.used.get(), 0);
        assert_eq!(service.accepted.get(), 0);
        assert!(matches!(receiver.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
        Ok(())
    }
}
