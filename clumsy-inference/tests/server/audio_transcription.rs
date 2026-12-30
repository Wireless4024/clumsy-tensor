//! WAV and multipart boundaries, FIFO handoff and native cleanup ownership.
use super::*;

#[cfg(feature = "audio-io")]
mod enabled {
    use super::*;

    const BOUNDARY: &str = "clumsy-http-whisper-boundary";
    const PATH: &str = "/v1/audio/transcriptions";

    fn configuration(tokens: usize) -> Value {
        json!({"source":fixtures::fixture("whisper-serving"),"model":"speech-fixture",
            "device":std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_| "cpu".into()),
            "offline":true,"max_new_tokens":tokens})
    }
    fn asr_configuration(tokens: usize) -> Value {
        let root = std::env::var_os("CLUMSY_QWEN3_ASR_FIXTURE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| fixtures::fixture("qwen3-asr"));
        let mut settings = configuration(tokens);
        settings["source"] = root.join("serving").to_string_lossy().as_ref().into();
        settings
    }
    fn configure(server: &Server, tokens: usize) {
        let (code, result) = server.request("POST", "/api/audio/configuration", &configuration(tokens).to_string());
        assert_eq!(code, 200, "{result}");
        assert_eq!(result["busy"], false);
    }

    #[test]
    #[ignore = "local trained Qwen3-ASR projector and reference transcripts: see MANUAL_TESTS.md"]
    fn served_projector_adapter_matches_reference_then_restores_bare() {
        let case = PathBuf::from(std::env::var_os("CLUMSY_ASR_PROJECTOR_CASE").expect("local reference case"));
        check_served_adapter(case, "projector_adapter");
    }

    #[test]
    #[ignore = "local trained Qwen3-ASR projector and reference transcript: see MANUAL_TESTS.md"]
    fn served_projector_survives_cache_removal_and_rejects_wrong_width() {
        let case = PathBuf::from(std::env::var_os("CLUMSY_ASR_PROJECTOR_CASE").expect("local reference case"));
        let server = Server::start_idle(&["--profiles-dir", "profiles"], false);
        let profile = server.root.join("profiles");
        // An offline, unavailable Hub model still owns its fresh cache allocation.
        let id = "fixture/unused";
        let (code, job) = server.request("POST", "/models", &json!({"model":id,"offline":true}).to_string());
        assert!(matches!(code, 200 | 202), "{job}");
        assert_eq!(models::download_terminal(&server, id)["state"], "failed");
        let allocation = fs::read_dir(profile.join("model-cache"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let adapter = profile.join("adapter");
        fs::create_dir(&adapter).unwrap();
        for name in [clumsy_nn::peft::CONFIG, clumsy_nn::peft::WEIGHTS] {
            fs::copy(case.join("adapter").join(name), adapter.join(name)).unwrap();
        }
        let lookup = allocation.join("../../adapter");
        let mut settings = configuration(64);
        settings["source"] = json!(case.join("base"));
        settings["projector_adapter"] = json!(lookup);
        let (code, result) = server.request("POST", "/api/audio/configuration", &settings.to_string());
        assert_eq!(code, 200, "{result}");
        let (code, result) = server.request("DELETE", "/models?model=fixture%2Funused", "");
        assert_eq!(code, 200, "{result}");
        assert!(!lookup.exists() && adapter.is_dir());

        let wrong = server.root.join("wrong-width");
        adapters::adapter(&wrong, &[("model.multi_modal_projector.linear_2", 1, 1)], json!({}));
        settings["projector_adapter"] = json!(wrong);
        let (code, error) = server.request("POST", "/api/audio/configuration", &settings.to_string());
        assert_eq!(code, 400, "{error}");
        assert_eq!(error["error"]["param"], "projector_adapter");
        let body = multipart(&[&fs::read(case.join("speech.wav")).unwrap()], &[("language", b"en")]);
        let (code, actual) = receive(send(&server, PATH, &body));
        assert_eq!(code, 200, "{actual}");
        let expected: Value = serde_json::from_slice(&fs::read(case.join("adapted.json")).unwrap()).unwrap();
        for field in ["text", "tokens", "finish_reason"] {
            assert_eq!(actual[field], expected[field], "{field}");
        }
    }

    #[test]
    #[ignore = "local trained Whisper decoder adapter and reference transcripts: see MANUAL_TESTS.md"]
    fn served_whisper_decoder_adapter_matches_reference_then_restores_bare() {
        let case = PathBuf::from(std::env::var_os("CLUMSY_WHISPER_DECODER_CASE").expect("local reference case"));
        check_served_adapter(case, "decoder_adapter");
    }

    fn check_served_adapter(case: PathBuf, field: &str) {
        let answer = |name| serde_json::from_slice::<Value>(&fs::read(case.join(name)).unwrap()).unwrap();
        let bare = answer("bare.json");
        let adapted = answer("adapted.json");
        assert_ne!(bare["text"].as_str().unwrap(), adapted["text"].as_str().unwrap());
        let body = multipart(&[&fs::read(case.join("speech.wav")).unwrap()], &[("language", b"en")]);
        let server = Server::start_idle(&[], false);
        let mut settings = configuration(64);
        settings["source"] = json!(case.join("base"));
        for (adapter, expected) in [(None, &bare), (Some(case.join("adapter")), &adapted), (None, &bare)] {
            settings[field] = json!(adapter);
            let (code, result) = server.request("POST", "/api/audio/configuration", &settings.to_string());
            assert_eq!(code, 200, "{result}");
            if adapter.is_some() {
                let mut invalid = settings.clone();
                invalid[field] = json!(case.join("adapter/adapter_model.safetensors"));
                let (code, error) = server.request("POST", "/api/audio/configuration", &invalid.to_string());
                assert_eq!(code, 400, "{error}");
                assert_eq!(error["error"]["param"], field);
            }
            let (code, actual) = receive(send(&server, PATH, &body));
            assert_eq!(code, 200, "{actual}");
            assert!(expected["tokens"].as_array().is_some_and(|ids| !ids.is_empty()));
            assert!(expected["finish_reason"].is_string());
            for field in ["text", "tokens", "finish_reason"] {
                assert_eq!(actual[field], expected[field], "{field}");
            }
        }
    }
    #[cfg(feature = "openai-client")]
    #[test]
    #[ignore = "generated Whisper serving fixture"]
    fn stock_async_openai_transcription_json_and_text() {
        stock_client_transcription(false);
    }
    #[cfg(feature = "openai-client")]
    #[test]
    #[ignore = "generated Qwen3-ASR serving fixture"]
    fn qwen_asr_stock_async_openai_transcription() {
        stock_client_transcription(true);
    }
    #[cfg(feature = "openai-client")]
    fn stock_client_transcription(asr: bool) {
        use async_openai::{
            Client,
            config::OpenAIConfig,
            types::audio as a,
        };
        let server = Server::start_idle(&[], false);
        if asr {
            let (code, result) = server.request("POST", "/api/audio/configuration", &asr_configuration(4).to_string());
            assert_eq!(code, 200, "{result}");
        } else {
            configure(&server, 4);
        }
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
                // Stock multipart omits the per-file MIME type; ingress sniffs bytes.
                let mut request = a::CreateTranscriptionRequestArgs::default()
                    .model("speech-fixture")
                    .file(a::AudioInput::from_vec_u8(
                        "recording.wav".into(),
                        wav_at_rate(4800, true, 48000),
                    ))
                    .response_format(a::AudioResponseFormat::Json)
                    .build()
                    .unwrap();
                if asr {
                    request.language = Some("th".into());
                    request.prompt = Some("Clumsy Tensor".into());
                }
                let result = client.audio().transcription().create(request.clone()).await.unwrap();
                let a::TranscriptionUsage::Duration(usage) = result.usage else {
                    panic!("expected duration usage");
                };
                assert!((usage.seconds - 0.1).abs() < 1e-6);
                request.response_format = Some(a::AudioResponseFormat::Text);
                let text = client.audio().transcription().create_raw(request).await.unwrap();
                assert_eq!(std::str::from_utf8(&text).unwrap(), result.text);
            });
        idle(&server);
    }
    fn wav(samples: usize, float: bool) -> Vec<u8> {
        wav_at_rate(samples, float, 16000)
    }
    fn wav_at_rate(samples: usize, float: bool, rate: u32) -> Vec<u8> {
        let sample_bytes = if float { 4u16 } else { 2u16 };
        let length = samples as u32 * u32::from(sample_bytes);
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&(length + 36).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt \x10\0\0\0");
        bytes.extend_from_slice(&(if float { 3u16 } else { 1u16 }).to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * u32::from(sample_bytes)).to_le_bytes());
        bytes.extend_from_slice(&sample_bytes.to_le_bytes());
        bytes.extend_from_slice(&(sample_bytes * 8).to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&length.to_le_bytes());
        bytes.resize(bytes.len() + length as usize, 0);
        bytes
    }
    fn multipart(files: &[&[u8]], extra: &[(&str, &[u8])]) -> Vec<u8> {
        let mut body =
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nspeech-fixture\r\n")
                .into_bytes();
        for bytes in files {
            body.extend_from_slice(format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
            body.extend_from_slice(bytes);
            body.extend_from_slice(b"\r\n");
        }
        for (name, value) in extra {
            body.extend_from_slice(
                format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            );
            body.extend_from_slice(value);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
        body
    }
    fn send_headers(server: &Server, path: &str, body: &[u8], content_type: &str, origin: Option<&str>) -> TcpStream {
        let mut connection = TcpStream::connect(server.address).unwrap();
        connection.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        connection.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
        write!(connection, "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n", server.address, body.len()).unwrap();
        if let Some(origin) = origin {
            write!(connection, "Origin: {origin}\r\n").unwrap();
        }
        connection.write_all(b"\r\n").unwrap();
        connection.write_all(body).unwrap();
        server.requests.set(server.requests.get() + 1);
        connection
    }
    fn send(server: &Server, path: &str, body: &[u8]) -> TcpStream {
        send_headers(
            server,
            path,
            body,
            &format!("multipart/form-data; boundary={BOUNDARY}"),
            None,
        )
    }
    fn wait(server: &Server, description: &str, predicate: impl Fn(&Value) -> bool) -> Value {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let (code, status) = server.request("GET", "/api/status", "");
            assert_eq!(code, 200);
            if predicate(&status) {
                return status;
            }
            assert!(Instant::now() < deadline, "never reached {description}: {status}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    fn idle(server: &Server) -> Value {
        wait(server, "audio cleanup", |status| {
            status["audio_transcription"]["busy"] == false && status["accepted_requests"] == 0
        })
    }
    fn active_decoder(server: &Server) -> Value {
        wait(server, "audio decoder after native encoder work", |status| {
            status["audio_transcription"]["busy"] == true
                && status["audio_transcription"]["job"]["phase"] == "transcribing"
                && status["audio_transcription"]["load"]["stage"] == "audio_decoder"
        })
    }

    #[test]
    fn audio_ingress_is_bounded_and_rejects_unsupported_fields_before_configuration() {
        let server = Server::start_idle(&[], false);
        let audio = wav(1600, false);
        let body = multipart(&[&audio], &[]);
        let (code, missing) = receive(send(&server, PATH, &body));
        assert_eq!(code, 503, "{missing}");
        assert_eq!(missing["error"]["code"], "audio_not_configured");
        assert_eq!(server.request("POST", PATH, "{}").0, 415);
        assert_eq!(
            receive(send_headers(&server, PATH, &body, "multipart/form-data", None)).0,
            400
        );
        assert_eq!(
            receive(send_headers(
                &server,
                PATH,
                &body,
                &format!("multipart/form-data; boundary={BOUNDARY}"),
                Some("http://foreign.example")
            ))
            .0,
            403
        );
        for (name, value) in [
            ("language", &b""[..]),
            ("temperature", &b"1"[..]),
            ("response_format", &b"verbose_json"[..]),
            ("stream", &b"true"[..]),
            ("unknown", &b"unsupported"[..]),
            ("timestamp_granularities[]", &b"word"[..]),
            ("model", &b"duplicate"[..]),
        ] {
            let (code, error) = receive(send(&server, PATH, &multipart(&[&audio], &[(name, value)])));
            assert_eq!(code, 400, "{name}: {error}");
        }
        assert_eq!(receive(send(&server, PATH, &multipart(&[], &[]))).0, 400);
        assert_eq!(receive(send(&server, PATH, &multipart(&[&audio, &audio], &[]))).0, 400);
        let oversized = vec![0; 48000 * 30 * 4 + 2 * 65536 + 1];
        assert_eq!(receive(send(&server, PATH, &oversized)).0, 413);
        let status = idle(&server);
        assert!(status["audio_transcription"]["job"].is_null());
        assert!(status["audio_transcription"]["configuration"].is_null());
    }

    #[test]
    #[ignore = "generated Whisper serving checkpoint: fixture_generators/whisper_serving.py"]
    fn audio_http_resamples_rates_and_applies_normalized_limit() {
        let server = Server::start_idle(&[], false);
        configure(&server, 2);
        let (_, status) = server.request("GET", "/api/status", "");
        assert_eq!(
            status["audio_transcription"]["capabilities"]["input_sample_rate"],
            json!({"min":8000,"max":48000})
        );
        for (rate, samples, float) in [(8000, 240000, false), (48000, 1440000, true), (24000, 2401, true)] {
            let audio = wav_at_rate(samples, float, rate);
            let (code, result) = receive(send(&server, PATH, &multipart(&[&audio], &[])));
            assert_eq!(code, 200, "{result}");
            assert_eq!(result["text"], "!!");
            assert_eq!(result["duration_seconds"], samples as f64 / f64::from(rate));
            let status = idle(&server);
            assert_eq!(
                status["audio_transcription"]["job"]["samples"],
                (samples as u64 * 16000).div_ceil(u64::from(rate))
            );
            assert_eq!(
                status["audio_transcription"]["job"]["duration_seconds"],
                result["duration_seconds"]
            );
        }
        let over = wav_at_rate(1440001, true, 48000);
        assert_eq!(receive(send(&server, PATH, &multipart(&[&over], &[]))).0, 400);
        let mut limited = configuration(2);
        limited["max_samples"] = 1600.into();
        assert_eq!(
            server
                .request("POST", "/api/audio/configuration", &limited.to_string())
                .0,
            200
        );
        let audio = wav_at_rate(2401, true, 24000);
        assert_eq!(receive(send(&server, PATH, &multipart(&[&audio], &[]))).0, 400);
        limited["max_samples"] = 1601.into();
        assert_eq!(
            server
                .request("POST", "/api/audio/configuration", &limited.to_string())
                .0,
            200
        );
        assert_eq!(receive(send(&server, PATH, &multipart(&[&audio], &[]))).0, 200);
    }

    #[test]
    #[ignore = "generated Whisper serving checkpoint: fixture_generators/whisper_serving.py"]
    fn audio_http_formats_prefixes_validation_and_admission_retry() {
        let server = Server::start_idle(&[], false);
        configure(&server, 2);
        let (_, models) = server.request("GET", "/v1/models", "");
        assert_eq!(models["data"][0]["id"], "speech-fixture");
        assert_eq!(models["data"][0]["capabilities"]["task"], "audio_transcription");
        let mut invalid = configuration(2);
        invalid["source"] = "/missing-whisper-model".into();
        assert_eq!(
            server
                .request("POST", "/api/audio/configuration", &invalid.to_string())
                .0,
            400
        );
        assert_eq!(
            idle(&server)["audio_transcription"]["configuration"]["model"],
            "speech-fixture"
        );
        for audio in [b"not WAV".to_vec(), wav(0, false), wav(480001, false)] {
            let (code, error) = receive(send(&server, PATH, &multipart(&[&audio], &[])));
            assert_eq!(code, 400, "{error}");
        }
        let mut nan = wav(1, true);
        nan[44..48].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(receive(send(&server, PATH, &multipart(&[&nan], &[]))).0, 400);
        assert!(idle(&server)["audio_transcription"]["job"].is_null());
        for (name, value) in [("language", &b"fr"[..]), ("prompt", &b"hint"[..])] {
            assert_eq!(
                receive(send(&server, PATH, &multipart(&[&wav(1600, false)], &[(name, value)]))).0,
                400
            );
        }
        let pcm = wav(1600, false);
        let body = multipart(&[&pcm], &[("language", b"en"), ("temperature", b"0")]);
        let mut limited = configuration(2);
        limited["phase_memory"] = json!({"host_bytes":1});
        assert_eq!(
            server
                .request("POST", "/api/audio/configuration", &limited.to_string())
                .0,
            200
        );
        let (code, error) = receive(send(&server, PATH, &body));
        assert_eq!(code, 503, "{error}");
        assert_eq!(error["error"]["code"], "memory_admission_failed");
        assert_eq!(
            idle(&server)["audio_transcription"]["job"]["memory_admission"]["accepted"],
            false
        );
        configure(&server, 2);
        for path in [
            PATH,
            "/api/openai/audio/transcriptions",
            "/api/openai/v1/audio/transcriptions",
        ] {
            let (code, headers, body) = receive_text(send(&server, path, &body));
            assert_eq!(code, 200, "{path}: {body}");
            let result: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(result["tokens"], json!([0, 0]));
            assert_eq!(result["text"], "!!");
            assert_eq!(result["finish_reason"], "length");
            assert_eq!(result["duration_seconds"], 0.1);
            assert!(result["clumsy"]["request_id"].as_str().unwrap().starts_with("audio"));
            assert!(headers.to_ascii_lowercase().contains("x-clumsy-finish-reason: length"));
        }
        let float = wav(1600, true);
        let (code, headers, text) = receive_text(send(
            &server,
            PATH,
            &multipart(&[&float], &[("response_format", b"text")]),
        ));
        assert_eq!(code, 200, "{text}");
        assert_eq!(text, "!!");
        assert!(headers.to_ascii_lowercase().contains("content-type: text/plain"));
        assert!(headers.to_ascii_lowercase().contains("x-clumsy-finish-reason: length"));
        let status = idle(&server);
        assert_eq!(status["audio_transcription"]["job"]["state"], "succeeded");
        assert_eq!(status["ready"], false);
        assert_eq!(server.request("DELETE", "/api/audio/configuration", "").0, 200);
        assert_eq!(receive(send(&server, PATH, &body)).0, 503);
    }

    #[test]
    #[ignore = "generated Whisper and Qwen checkpoints: fixture_generators/whisper_serving.py"]
    fn audio_fifo_cancellation_disconnect_and_text_restore() {
        cancellation_and_restore(configuration);
    }
    #[test]
    #[ignore = "generated Qwen3-ASR serving fixture"]
    fn qwen_asr_capabilities_languages_admission_and_retry() {
        let server = Server::start_idle(&[], false);
        let configure = |settings: &Value| {
            let (code, result) = server.request("POST", "/api/audio/configuration", &settings.to_string());
            assert_eq!(code, 200, "{result}");
            result
        };
        let mut capabilities = configure(&asr_configuration(2))["capabilities"].take();
        assert_eq!(capabilities["architecture"], "qwen3_asr");
        assert_eq!(capabilities["dtype"], "bf16");
        assert_eq!(capabilities["cached_decoding"], true);
        assert_eq!(capabilities["language_detection"], true);
        assert!(capabilities["languages"].as_array().unwrap().contains(&json!("th")));
        let (_, models) = server.request("GET", "/v1/models", "");
        // Discovery also identifies media aliases as unavailable for chat.
        capabilities["chat"] = false.into();
        assert_eq!(models["data"][0]["capabilities"], capabilities);
        let wav = wav_at_rate(2401, true, 24000);
        let oversized_prompt = vec![b'a'; 4097];
        for controls in [
            vec![("language", &b"xx"[..])],
            vec![("prompt", oversized_prompt.as_slice())],
        ] {
            let (code, error) = receive(send(&server, PATH, &multipart(&[&wav], &controls)));
            assert_eq!(code, 400, "{error}");
        }
        assert!(idle(&server)["audio_transcription"]["job"].is_null());
        let mut limited = asr_configuration(2);
        limited["phase_memory"] = json!({"host_bytes":1});
        configure(&limited);
        let body = multipart(&[&wav], &[("language", b"th"), ("prompt", b"Clumsy Tensor")]);
        let (code, error) = receive(send(&server, PATH, &body));
        assert_eq!(code, 503, "{error}");
        assert_eq!(error["error"]["code"], "memory_admission_failed");
        idle(&server);
        configure(&asr_configuration(2));
        for (path, forced) in [
            (PATH, None),
            ("/api/openai/audio/transcriptions", Some("th")),
            ("/api/openai/v1/audio/transcriptions", Some("en")),
        ] {
            let mut fields: Vec<(&str, &[u8])> = vec![("prompt", b"Clumsy Tensor")];
            if let Some(language) = forced {
                fields.push(("language", language.as_bytes()));
            }
            let (code, result) = receive(send(&server, path, &multipart(&[&wav], &fields)));
            assert_eq!(code, 200, "{result}");
            assert_eq!(result["text"], "!!");
            assert_eq!(result["tokens"], json!([0, 0]));
            assert_eq!(result["finish_reason"], "length");
            if let Some(language) = forced {
                assert_eq!(result["language"], if language == "th" { "Thai" } else { "English" });
            }
            assert_eq!(result["duration_seconds"], 2401.0 / 24000.0);
            idle(&server);
        }
        let overlong = wav_at_rate(48001 * 30, false, 48000);
        assert_eq!(receive(send(&server, PATH, &multipart(&[&overlong], &[]))).0, 400);
        let (_, _, text) = receive_text(send(
            &server,
            PATH,
            &multipart(&[&wav], &[("response_format", b"text")]),
        ));
        assert_eq!(text, "!!");
        idle(&server);
    }
    #[test]
    #[ignore = "generated Qwen3-ASR serving and Qwen text fixtures"]
    fn qwen_asr_fifo_cancellation_disconnect_and_text_restore() {
        cancellation_and_restore(asr_configuration);
    }
    #[cfg(unix)]
    #[test]
    #[ignore = "generated Qwen3-ASR serving fixture"]
    fn qwen_asr_shutdown_drains_active_decode() {
        let mut server = Server::start_idle(&[], false);
        let (code, status) = server.request("POST", "/api/audio/configuration", &asr_configuration(512).to_string());
        assert_eq!(code, 200, "{status}");
        let wav = wav(1600, false);
        let _pending_response = send(&server, PATH, &multipart(&[&wav], &[]));
        active_decoder(&server);
        // Keep the response owner alive: shutdown itself must cancel work,
        // drain the request's accepted I/O and device, and exit successfully.
        server.shutdown();
    }
    fn cancellation_and_restore(configuration: fn(usize) -> Value) {
        for mode in ["host", "disk"] {
            cancellation_and_restore_mode(configuration, mode);
        }
    }

    fn cancellation_and_restore_mode(configuration: fn(usize) -> Value, mode: &str) {
        let configure = |server: &Server, tokens| {
            let (code, result) = server.request("POST", "/api/audio/configuration", &configuration(tokens).to_string());
            assert_eq!(code, 200, "{result}");
        };
        let server = Server::start_process(Some("qwen3_5"), false, &[], false, None);
        let tokenizer_path = server.root.join("model/tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&fs::read(&tokenizer_path).unwrap()).unwrap();
        for token in tokenizer["added_tokens"].as_array_mut().unwrap() {
            token["single_word"] = true.into();
        }
        fs::write(tokenizer_path, tokenizer.to_string()).unwrap();
        configure(&server, 446);
        let mut load = server.load_request("text", 64);
        server.set_cache_mode(&mut load, mode);
        load["overrides"]["device"] = configuration(2)["device"].clone();
        load["overrides"]["lanes"] = 1.into();
        let first = json!({"model":"text","input":"t1 t4 t7 t3","max_output_tokens":16});
        assert_eq!(server.request("POST", "/api/models/load", &load.to_string()).0, 202);
        server.wait_state("ready");
        let (code, first_response) = server.request("POST", "/v1/responses", &first.to_string());
        assert_eq!(code, 200, "{first_response}");
        let continuation = json!({"model":"text","max_output_tokens":16,"input":[
            {"role":"user","content":"t1 t4 t7 t3"},
            {"role":"assistant","content":first_response["output"][0]["content"][0]["text"]},
            {"role":"user","content":"t9 t10"}]});
        let (code, reference) = server.request("POST", "/v1/responses", &continuation.to_string());
        assert_eq!(code, 200, "{reference}");
        assert!(
            reference["usage"]["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert_eq!(server.request("POST", "/api/models/unload", "{}").0, 200);
        assert_eq!(server.request("POST", "/api/models/load", &load.to_string()).0, 202);
        let ready = server.wait_state("ready");
        assert_eq!(server.request("POST", "/v1/responses", &first.to_string()).0, 200);

        let audio = wav(1600, false);
        let body = multipart(&[&audio], &[]);
        let pending = send(&server, PATH, &body);
        let active = active_decoder(&server);
        let id = active["audio_transcription"]["job"]["id"].as_str().unwrap();
        assert_eq!(server.request("POST", "/api/models/load", &load.to_string()).0, 409);
        assert_eq!(
            server
                .request("POST", "/api/audio/configuration", &configuration(2).to_string())
                .0,
            409
        );
        assert_eq!(server.request("DELETE", "/api/audio/configuration", "").0, 409);
        let waiting = send(&server, PATH, &body);
        wait(&server, "queued audio", |status| status["scheduler"]["waiting"] == 1);
        drop(waiting);
        let queue = wait(&server, "queued disconnect", |status| {
            status["scheduler"]["waiting"] == 0
        });
        assert_eq!(queue["audio_transcription"]["job"]["id"], id);
        let text = server.send("POST", "/v1/responses", &continuation.to_string());
        wait(&server, "queued text", |status| status["scheduler"]["waiting"] == 1);
        assert_eq!(server.request("POST", "/api/audio/stale/cancel", "{}").0, 404);
        assert_eq!(server.request("POST", &format!("/api/audio/{id}/cancel"), "{}").0, 200);
        let (code, error) = receive(pending);
        assert_eq!(code, 400, "{error}");
        assert_eq!(error["error"]["code"], "request_cancelled");
        let (code, restored) = receive(text);
        assert_eq!(code, 200, "{restored}");
        assert_eq!(restored["output"][0]["content"], reference["output"][0]["content"]);
        assert!(
            restored["usage"]["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                > 0
        );
        let status = idle(&server);
        assert_eq!(status["audio_transcription"]["job"]["state"], "cancelled");
        assert_eq!(status["instance_id"], ready["instance_id"]);
        assert_eq!(
            status["worker_generation"].as_u64().unwrap(),
            ready["worker_generation"].as_u64().unwrap() + 1
        );
        assert_eq!(status["state"], "ready");

        let disconnected = send(&server, PATH, &body);
        let active = active_decoder(&server);
        assert_ne!(active["audio_transcription"]["job"]["id"], id);
        assert_eq!(server.request("POST", &format!("/api/audio/{id}/cancel"), "{}").0, 404);
        drop(disconnected);
        let status = idle(&server);
        assert_eq!(status["audio_transcription"]["job"]["state"], "cancelled");
        assert_eq!(status["state"], "released");
        assert_preserved_cache(&status, mode);
        assert!(status["device"].is_null());
        configure(&server, 2);
        let (code, retry) = receive(send(&server, PATH, &body));
        assert_eq!(code, 200, "{retry}");
        assert_eq!(retry["tokens"], json!([0, 0]));
        assert_eq!(idle(&server)["state"], "released");
        println!(
            "TRANSCRIPTION_FIFO mode={mode} model={} cancel/disconnect/exact_restore/retry=passed",
            configuration(2)["model"]
        );
    }
}

#[cfg(not(feature = "audio-io"))]
#[test]
fn audio_routes_report_the_disabled_feature() {
    let server = Server::start_idle(&[], false);
    let (_, status) = server.request("GET", "/api/status", "");
    assert_eq!(status["audio_transcription"]["enabled"], false);
    let (code, error) = server.request("POST", "/api/audio/configuration", "{}");
    assert_eq!(code, 501, "{error}");
    assert_eq!(error["error"]["code"], "audio_transcription_unavailable");
    assert_eq!(server.request("DELETE", "/api/audio/configuration", "").0, 501);
    assert_eq!(server.request("POST", "/api/audio/stale/cancel", "{}").0, 501);
}
