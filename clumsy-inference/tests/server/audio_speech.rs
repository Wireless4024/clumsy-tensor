//! Native-rate binary speech, rejection, FIFO handoff and cancellation.
use super::*;

#[cfg(feature = "audio-io")]
#[path = "audio_speech/enabled"]
mod enabled {
    use super::*;
    use base64::Engine;
    use std::io::{
        BufRead,
        BufReader,
    };
    mod voices;
    const PATH: &str = "/v1/audio/speech";
    #[test]
    #[ignore = "local 1.7B Base and published Cantonese adapter"]
    fn cantonese_base_adapter() {
        let case = std::path::PathBuf::from(std::env::var_os("CLUMSY_TTS_ADAPTER_CASE").expect("TTS case directory"));
        let server = Server::start_idle(&[], false);
        let frames = std::env::var("CLUMSY_TTS_TEST_FRAMES").map_or(64, |v| v.parse::<usize>().unwrap());
        let mut settings = json!({"profile":"cantonese","overrides":{
            "source":case.join("base"),"adapter":case.join("adapter"),"offline":true,
            "device":std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_|"cpu".into()),"max_frames":frames}});
        let configure = |settings: &Value| server.request("POST", "/api/speech/configuration", &settings.to_string());
        let (status, reply) = configure(&settings);
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["capabilities"]["voices"], json!(["hk_voice_343", "hk_voice_777"]));
        settings["overrides"]["adapter"] = json!(case.join("absent"));
        assert_eq!(configure(&settings).0, 400);
        let text = json!({"model":"qwen3-tts","voice":"hk_voice_343","input":"你好呀，今日天氣好好。","clumsy":{"language":"chinese","seed":721}});
        let stream = server.send("POST", PATH, &text.to_string());
        stream.set_read_timeout(Some(Duration::from_secs(600))).unwrap();
        let (headers, bytes) = wav(stream);
        let samples = bytes[56..].as_chunks::<4>().0;
        let rms = (samples
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)).powi(2))
            .sum::<f64>()
            / samples.len() as f64)
            .sqrt();
        assert!(rms > 0., "silent output");
        eprintln!("{headers}\nsamples={} rms={rms}", samples.len());
        if let Some(output) = std::env::var_os("CLUMSY_TTS_SAMPLE_WAV") {
            std::fs::write(output, bytes).unwrap();
        }
        idle(&server);
        settings["overrides"]["adapter"] = Value::Null;
        let (status, reply) = configure(&settings);
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["capabilities"]["model_type"], "base");
        assert_eq!(server.request("POST", PATH, &text.to_string()).0, 400);
    }
    fn configuration(eos: bool, frames: usize) -> Value {
        json!({"profile":"tts-fixture", "overrides":{"source":fixtures::fixture("qwen3_tts_synthesis").join(if eos {"eos-model"} else {"model"}),
            "model":"tts-fixture", "device":std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_| "cpu".into()),
            "offline":true,"max_frames":frames}})
    }
    fn configure(server: &Server, eos: bool, frames: usize) {
        let (status, value) = server.request(
            "POST",
            "/api/speech/configuration",
            &configuration(eos, frames).to_string(),
        );
        assert_eq!(status, 200, "{value}");
        assert_eq!(value["busy"], false);
    }
    fn request() -> Value {
        json!({"model":"tts-fixture","input":"Hello, this is a speech test.","voice":"ryan",
            "response_format":"wav", "clumsy":{"language":"english","do_sample":false,
                "predictor_do_sample":false,"seed":721}})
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
        wait(server, "speech cleanup", |s| {
            s["audio_speech"]["busy"] == false
                && s["accepted_requests"] == 0
                && s["speech_output"]["managed_bytes"] == 0
        })
    }
    fn wav(mut connection: TcpStream) -> (String, Vec<u8>) {
        let mut bytes = Vec::new();
        connection.read_to_end(&mut bytes).unwrap();
        let split = bytes.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let headers = String::from_utf8(bytes[..split].to_vec()).unwrap().to_ascii_lowercase();
        assert!(
            headers.starts_with("http/1.1 200 "),
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert!(headers.contains("content-type: audio/wav"));
        assert!(headers.contains("x-clumsy-sample-rate: 24000"));
        let bytes = bytes[split + 4..].to_vec();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(u16::from_le_bytes(bytes[20..22].try_into().unwrap()), 3);
        assert_eq!(u16::from_le_bytes(bytes[22..24].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 24000);
        assert_eq!(
            u32::from_le_bytes(bytes[52..56].try_into().unwrap()) as usize + 56,
            bytes.len()
        );
        assert!(bytes[56..].as_chunks::<4>().0.iter().all(|b| {
            let x = f32::from_le_bytes(*b);
            x.is_finite() && x.abs() <= 1.
        }));
        (headers, bytes)
    }
    struct SpeechEvents {
        connection: BufReader<TcpStream>,
        headers: String,
        pending: Vec<u8>,
    }
    impl SpeechEvents {
        fn new(connection: TcpStream) -> Self {
            let mut connection = BufReader::new(connection);
            let mut headers = String::new();
            loop {
                let mut line = String::new();
                assert!(connection.read_line(&mut line).unwrap() > 0);
                if line == "\r\n" {
                    break;
                }
                headers.push_str(&line);
            }
            assert!(headers.starts_with("HTTP/1.1 200 "), "{headers}");
            let lower = headers.to_ascii_lowercase();
            assert!(lower.contains("content-type: text/event-stream"));
            assert!(lower.contains("transfer-encoding: chunked"));
            Self {
                connection,
                headers,
                pending: Vec::new(),
            }
        }
        fn event(&mut self) -> Option<Value> {
            self.event_result().expect("valid completed speech body")
        }
        fn event_result(&mut self) -> std::io::Result<Option<Value>> {
            loop {
                if let Some(end) = self.pending.windows(2).position(|bytes| bytes == b"\n\n") {
                    let event = String::from_utf8(self.pending.drain(..end + 2).collect()).unwrap();
                    let value: Value =
                        serde_json::from_str(event.lines().find_map(|line| line.strip_prefix("data: ")).unwrap())
                            .unwrap();
                    assert_eq!(
                        event.lines().next().unwrap().strip_prefix("event: ").unwrap(),
                        value["type"].as_str().unwrap()
                    );
                    return Ok(Some(value));
                }
                let mut line = String::new();
                if self.connection.read_line(&mut line)? == 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "speech ended without its HTTP terminator",
                    ));
                }
                let count = usize::from_str_radix(line.trim().split(';').next().unwrap(), 16).unwrap();
                if count == 0 {
                    self.connection.read_line(&mut String::new())?;
                    assert!(self.pending.is_empty());
                    return Ok(None);
                }
                let mut chunk = vec![0; count + 2];
                self.connection.read_exact(&mut chunk)?;
                assert_eq!(&chunk[count..], b"\r\n");
                self.pending.extend_from_slice(&chunk[..count]);
            }
        }
    }
    fn streaming_request(chunk_frames: usize) -> Value {
        let mut request = request();
        request["response_format"] = "pcm".into();
        request["stream_format"] = "sse".into();
        request["clumsy"]["chunk_frames"] = chunk_frames.into();
        request
    }
    #[cfg(feature = "openai-client")]
    #[test]
    #[ignore = "generated Qwen3-TTS synthesis fixture"]
    fn stock_async_openai_speech_formats_usage_and_failed_body() {
        use async_openai::{
            Client,
            config::OpenAIConfig,
            traits::RequestOptionsBuilder,
            types::audio as a,
        };
        use futures_util::StreamExt;
        let server = Server::start_idle(&[], false);
        configure(&server, true, 4);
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
                let audio = client.audio();
                let speech = audio
                    .speech()
                    .header(
                        "x-clumsy-options",
                        r#"{"seed":721,"do_sample":false,"predictor_do_sample":false}"#,
                    )
                    .unwrap();
                let mut request = a::CreateSpeechRequestArgs::default()
                    .model(a::SpeechModel::Other("tts-fixture".into()))
                    .voice(a::Voice::Other("ryan".into()))
                    .input("Hello, this is a speech test.")
                    .response_format(a::SpeechResponseFormat::Wav)
                    .build()
                    .unwrap();
                let wav = speech.create(request.clone()).await.unwrap().bytes;
                assert_eq!(&wav[..4], b"RIFF");
                let expected: Vec<u8> = wav[56..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|bytes| {
                        ((f32::from_le_bytes(*bytes) * 32768.).round().clamp(-32768., 32767.) as i16).to_le_bytes()
                    })
                    .collect();
                request.response_format = Some(a::SpeechResponseFormat::Pcm);
                assert_eq!(speech.create(request.clone()).await.unwrap().bytes.as_ref(), expected);
                request.stream_format = Some(a::StreamFormat::SSE);
                let mut stream = speech.create_stream(request.clone()).await.unwrap();
                let mut pcm = Vec::new();
                let mut done = 0;
                while let Some(event) = stream.next().await {
                    match event.unwrap() {
                        a::CreateSpeechResponseStreamEvent::SpeechAudioDelta(delta) => {
                            pcm.extend(base64::engine::general_purpose::STANDARD.decode(delta.audio).unwrap())
                        }
                        a::CreateSpeechResponseStreamEvent::SpeechAudioDone(event) => {
                            done += 1;
                            assert_eq!(event.usage.output_tokens, 33);
                            assert_eq!(event.usage.total_tokens, event.usage.input_tokens + 33);
                        }
                    }
                }
                assert_eq!(done, 1);
                assert_eq!(pcm, expected);
                idle(&server);
                let mut wrong = request.clone();
                wrong.model = a::SpeechModel::Other("gpt-4o-mini-tts".into());
                assert!(speech.create_stream(wrong).await.is_err());
                configure(&server, false, 64);
                let audio = client.audio();
                let speech = audio
                    .speech()
                    .header(
                        "x-clumsy-options",
                        r#"{"seed":721,"do_sample":false,"predictor_do_sample":false,"chunk_frames":1}"#,
                    )
                    .unwrap();
                let mut stream = speech.create_stream(request).await.unwrap();
                assert!(matches!(
                    stream.next().await.unwrap().unwrap(),
                    a::CreateSpeechResponseStreamEvent::SpeechAudioDelta(_)
                ));
                let (_, active) = server.request("GET", "/api/status", "");
                assert_eq!(active["audio_speech"]["busy"], true);
                let id = active["audio_speech"]["job"]["id"].as_str().unwrap();
                assert_eq!(server.request("POST", &format!("/api/speech/{id}/cancel"), "{}").0, 200);
                let mut failed = false;
                while let Some(event) = stream.next().await {
                    match event {
                        Err(_) => {
                            failed = true;
                            break;
                        }
                        Ok(a::CreateSpeechResponseStreamEvent::SpeechAudioDelta(_)) => {}
                        Ok(a::CreateSpeechResponseStreamEvent::SpeechAudioDone(_)) => {
                            panic!("cancelled stream reported success")
                        }
                    }
                }
                assert!(failed, "stock SDK must observe the incomplete HTTP body");
                drop(stream);
                assert_eq!(idle(&server)["audio_speech"]["job"]["state"], "cancelled");
            });
    }
    #[test]
    fn speech_request_schema_and_missing_configuration() {
        let server = Server::start_idle(&[], false);
        assert_eq!(server.request("POST", PATH, "{}").0, 400);
        let (status, value) = server.request("POST", PATH, &request().to_string());
        assert_eq!(status, 503, "{value}");
        assert_eq!(value["error"]["code"], "speech_not_configured");
        let mut body = request();
        body["instructions"] = "unsupported".into();
        assert_eq!(server.request("POST", PATH, &body.to_string()).0, 400);
        assert!(idle(&server)["audio_speech"]["job"].is_null());
    }
    #[test]
    #[ignore = "generated Qwen3-TTS synthesis fixtures"]
    fn speech_formats_bounds_memory_denial_and_retry() {
        let server = Server::start_idle(&[], false);
        configure(&server, true, 4);
        let (_, models) = server.request("GET", "/v1/models", "");
        assert_eq!(models["data"][0]["id"], "tts-fixture");
        assert_eq!(models["data"][0]["capabilities"]["sample_rate"], 24000);
        let mut invalid = configuration(true, 4);
        invalid["overrides"]["source"] = "/missing-speech-model".into();
        assert_eq!(
            server
                .request("POST", "/api/speech/configuration", &invalid.to_string())
                .0,
            400
        );
        assert_eq!(idle(&server)["audio_speech"]["configuration"]["model"], "tts-fixture");
        for (key, value) in [
            ("input", json!(" ")),
            ("voice", json!("unknown")),
            ("model", json!("unknown")),
            ("response_format", json!("mp3")),
            ("response_format", json!("sse")),
            ("stream_format", json!("sse")),
            ("stream_format", json!("unsupported")),
            ("speed", json!(1.2)),
            ("clumsy", json!({"max_frames":5})),
            ("clumsy", json!({"temperature":0})),
            ("clumsy", json!({"language":"unknown"})),
            ("clumsy", json!({"chunk_frames":4})),
        ] {
            let mut invalid = request();
            invalid[key] = value;
            let (code, error) = server.request("POST", PATH, &invalid.to_string());
            assert_eq!(code, 400, "{key}: {error}");
        }
        let mut first = None;
        for path in [PATH, "/api/openai/audio/speech", "/api/openai/v1/audio/speech"] {
            let (headers, bytes) = wav(server.send("POST", path, &request().to_string()));
            assert!(headers.contains("x-clumsy-finish-reason: stop"));
            assert_eq!(bytes.len(), 56 + 2 * 1920 * 4);
            if let Some(expected) = &first {
                assert_eq!(&bytes, expected);
            } else {
                first = Some(bytes);
            }
            assert_eq!(idle(&server)["audio_speech"]["job"]["state"], "succeeded");
        }
        let mut limited = configuration(true, 4);
        limited["overrides"]["phase_memory"] = json!({"host_bytes":1});
        assert_eq!(
            server
                .request("POST", "/api/speech/configuration", &limited.to_string())
                .0,
            200
        );
        let (code, error) = server.request("POST", PATH, &request().to_string());
        assert_eq!(code, 503, "{error}");
        assert_eq!(error["error"]["code"], "memory_admission_failed");
        assert_eq!(idle(&server)["speech_output"]["managed_bytes"], 0);
        configure(&server, true, 2);
        let (headers, _) = wav(server.send("POST", PATH, &request().to_string()));
        assert!(headers.contains("x-clumsy-finish-reason: length"));
        idle(&server);
        assert_eq!(server.request("DELETE", "/api/speech/configuration", "").0, 200);
        assert_eq!(server.request("POST", PATH, &request().to_string()).0, 503);
    }

    #[test]
    #[ignore = "generated Qwen3-TTS synthesis fixtures"]
    fn speech_streaming_uses_standard_pcm_and_usage() {
        let server = Server::start_idle(&[], false);
        configure(&server, true, 4);
        for chunk_frames in [0, 17] {
            assert_eq!(
                server
                    .request("POST", PATH, &streaming_request(chunk_frames).to_string())
                    .0,
                400
            );
        }
        let (_, native_wav) = wav(server.send("POST", PATH, &request().to_string()));
        let mut events = SpeechEvents::new(server.send("POST", PATH, &streaming_request(4).to_string()));
        assert!(events.headers.contains("x-clumsy-audio-format: pcm_s16le"));
        let audio = events.event().unwrap();
        assert_eq!(audio["type"], "speech.audio.delta");
        assert_eq!(audio.as_object().unwrap().len(), 2);
        let pcm = base64::engine::general_purpose::STANDARD
            .decode(audio["audio"].as_str().unwrap())
            .unwrap();
        let expected: Vec<u8> = native_wav[56..]
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|bytes| {
                ((f32::from_le_bytes(*bytes) * 32768.).round().clamp(-32768., 32767.) as i16).to_le_bytes()
            })
            .collect();
        assert_eq!(pcm, expected);
        let terminal = events.event().unwrap();
        assert_eq!(terminal["type"], "speech.audio.done");
        assert_eq!(terminal["usage"]["output_tokens"], 33);
        let input = terminal["usage"]["input_tokens"].as_u64().unwrap();
        assert!(input > 0);
        assert_eq!(terminal["usage"]["total_tokens"], input + 33);
        assert!(events.event().is_none());
        drop(events);
        let status = idle(&server);
        assert_eq!(status["audio_speech"]["job"]["state"], "succeeded");
        assert_eq!(status["audio_speech"]["job"]["streamed_samples"], 3840);
        let mut raw = streaming_request(4);
        raw["stream_format"] = "audio".into();
        let mut bytes = Vec::new();
        server
            .send("POST", PATH, &raw.to_string())
            .read_to_end(&mut bytes)
            .unwrap();
        let split = bytes.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let headers = String::from_utf8_lossy(&bytes[..split]);
        assert!(headers.contains("content-type: application/octet-stream"));
        let mut wire = &bytes[split + 4..];
        let mut raw_pcm = Vec::new();
        loop {
            let end = wire.windows(2).position(|w| w == b"\r\n").unwrap();
            let count = usize::from_str_radix(std::str::from_utf8(&wire[..end]).unwrap(), 16).unwrap();
            wire = &wire[end + 2..];
            if count == 0 {
                assert_eq!(wire, b"\r\n");
                break;
            }
            raw_pcm.extend_from_slice(&wire[..count]);
            assert_eq!(&wire[count..count + 2], b"\r\n");
            wire = &wire[count + 2..];
        }
        assert_eq!(raw_pcm, expected);
        idle(&server);
    }

    #[test]
    #[ignore = "generated Qwen3-TTS synthesis fixtures"]
    fn speech_streaming_cancel_disconnect_and_shutdown_drain_the_worker() {
        let mut server = Server::start_idle(&[], false);
        configure(&server, false, 64);
        for disconnect in [false, true] {
            let mut events = SpeechEvents::new(server.send("POST", PATH, &streaming_request(1).to_string()));
            let first = events.event().unwrap();
            assert_eq!(first["type"], "speech.audio.delta");
            assert_eq!(
                base64::engine::general_purpose::STANDARD
                    .decode(first["audio"].as_str().unwrap())
                    .unwrap()
                    .len(),
                3840
            );
            let (_, active) = server.request("GET", "/api/status", "");
            assert_eq!(
                active["audio_speech"]["busy"], true,
                "first PCM must precede completion"
            );
            let id = active["audio_speech"]["job"]["id"].as_str().unwrap();
            if !disconnect {
                assert_eq!(server.request("POST", &format!("/api/speech/{id}/cancel"), "{}").0, 200);
                loop {
                    match events.event_result() {
                        Ok(Some(event)) => assert_eq!(event["type"], "speech.audio.delta"),
                        Ok(None) => panic!("cancelled speech sent a successful HTTP terminator"),
                        Err(_) => break,
                    }
                }
            }
            drop(events);
            let status = idle(&server);
            assert_eq!(status["audio_speech"]["job"]["state"], "cancelled");
            assert!(status["device"].is_null());
        }
        // A successful retry establishes that cancellation returned admission.
        configure(&server, true, 4);
        wav(server.send("POST", PATH, &request().to_string()));
        idle(&server);
        #[cfg(unix)]
        {
            configure(&server, false, 64);
            let mut events = SpeechEvents::new(server.send("POST", PATH, &streaming_request(1).to_string()));
            assert_eq!(events.event().unwrap()["type"], "speech.audio.delta");
            server.shutdown();
            drop(events);
        }
    }

    #[test]
    #[ignore = "generated Qwen3-TTS synthesis and Qwen3.5 fixtures"]
    fn speech_fifo_cancellation_disconnect_and_text_restore() {
        for mode in ["host", "disk"] {
            speech_fifo_restore(mode);
        }
    }

    fn speech_fifo_restore(mode: &str) {
        let server = Server::start_process(Some("qwen3_5"), false, &[], false, None);
        let path = server.root.join("model/tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        for token in tokenizer["added_tokens"].as_array_mut().unwrap() {
            token["single_word"] = true.into();
        }
        fs::write(path, tokenizer.to_string()).unwrap();
        configure(&server, false, 64);
        let mut load = server.load_request("text", 64);
        server.set_cache_mode(&mut load, mode);
        load["overrides"]["device"] = configuration(false, 64)["overrides"]["device"].clone();
        load["overrides"]["lanes"] = 1.into();
        let first = json!({"model":"text","input":"t1 t4 t7 t3","max_output_tokens":16});
        let (code, body) = server.request("POST", "/api/models/load", &load.to_string());
        assert_eq!(code, 202, "{body}");
        server.wait_state("ready");
        let (code, initial) = server.request("POST", "/v1/responses", &first.to_string());
        assert_eq!(code, 200, "{initial}");
        let continuation = json!({"model":"text","max_output_tokens":16,"input":[
            {"role":"user","content":"t1 t4 t7 t3"},
            {"role":"assistant","content":initial["output"][0]["content"][0]["text"]},
            {"role":"user","content":"t9 t10"}]});
        let (code, expected) = server.request("POST", "/v1/responses", &continuation.to_string());
        assert_eq!(code, 200, "{expected}");
        assert_eq!(server.request("POST", "/api/models/unload", "{}").0, 200);
        assert_eq!(server.request("POST", "/api/models/load", &load.to_string()).0, 202);
        let ready = server.wait_state("ready");
        assert_eq!(server.request("POST", "/v1/responses", &first.to_string()).0, 200);
        let mut invalid = request();
        invalid["voice"] = "unknown".into();
        assert_eq!(server.request("POST", PATH, &invalid.to_string()).0, 400);
        assert_eq!(idle(&server)["worker_generation"], ready["worker_generation"]);
        let pending = server.send("POST", PATH, &request().to_string());
        let active = wait(&server, "speech generation", |s| {
            s["audio_speech"]["busy"] == true && s["audio_speech"]["load"]["stage"] == "tts_generation"
        });
        let id = active["audio_speech"]["job"]["id"].as_str().unwrap();
        assert!(active["speech_output"]["managed_bytes"].as_u64().unwrap() > 0);
        assert_eq!(server.request("POST", "/api/models/load", &load.to_string()).0, 409);
        assert_eq!(server.request("DELETE", "/api/speech/configuration", "").0, 409);
        let waiting = server.send("POST", PATH, &request().to_string());
        wait(&server, "queued speech", |s| s["scheduler"]["waiting"] == 1);
        drop(waiting);
        wait(&server, "queued speech disconnect", |s| s["scheduler"]["waiting"] == 0);
        let text = server.send("POST", "/v1/responses", &continuation.to_string());
        wait(&server, "queued text", |s| s["scheduler"]["waiting"] == 1);
        assert_eq!(server.request("POST", "/api/speech/stale/cancel", "{}").0, 404);
        assert_eq!(server.request("POST", &format!("/api/speech/{id}/cancel"), "{}").0, 200);
        let (code, error) = receive(pending);
        assert_eq!(code, 400, "{error}");
        assert_eq!(error["error"]["code"], "request_cancelled");
        let (code, actual) = receive(text);
        assert_eq!(code, 200, "{actual}");
        assert_eq!(actual["output"][0]["content"], expected["output"][0]["content"]);
        assert!(
            actual["usage"]["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                > 0
        );
        let restored = idle(&server);
        assert_eq!(restored["state"], "ready");
        assert_eq!(restored["instance_id"], ready["instance_id"]);
        assert_eq!(restored["audio_speech"]["job"]["state"], "cancelled");
        let disconnected = server.send("POST", PATH, &request().to_string());
        wait(&server, "second speech generation", |s| {
            s["audio_speech"]["busy"] == true && s["audio_speech"]["load"]["stage"] == "tts_generation"
        });
        drop(disconnected);
        let status = idle(&server);
        assert_eq!(status["audio_speech"]["job"]["state"], "cancelled");
        assert_eq!(status["state"], "released");
        assert_preserved_cache(&status, mode);
        assert!(status["device"].is_null());
        configure(&server, true, 2);
        wav(server.send("POST", PATH, &request().to_string()));
        idle(&server);
        println!("SPEECH_FIFO mode={mode} cancel/disconnect/exact_restore/retry=passed");
    }
}

#[cfg(not(feature = "audio-io"))]
#[test]
fn speech_routes_report_the_disabled_feature() {
    let server = Server::start_idle(&[], false);
    assert_eq!(server.request("POST", "/api/speech/configuration", "{}").0, 501);
    let (code, error) = server.request("POST", "/v1/audio/speech", "{}");
    assert_eq!(code, 501, "{error}");
    assert_eq!(error["error"]["code"], "audio_speech_unavailable");
    assert_eq!(server.request("POST", "/api/speech/stale/cancel", "{}").0, 501);
    assert_eq!(server.request("DELETE", "/api/speech/configuration", "").0, 501);
}
