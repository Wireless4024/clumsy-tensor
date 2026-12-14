//! CLI audio validation and fixture transcription through the public loader.
#[cfg(feature = "audio-io")]
mod fixtures;
use std::process::Command;

fn inference() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"));
    command.env_remove("CLUMSY_TRACE_FILE").env_remove("RUST_LOG");
    command
}

#[test]
fn transcribe_cli_exposes_the_bounded_audio_options() {
    let result = inference().args(["transcribe", "--help"]).output().unwrap();
    assert!(result.status.success());
    let help = String::from_utf8_lossy(&result.stdout);
    for option in [
        "--model",
        "--audio",
        "--device",
        "--revision",
        "--cache-dir",
        "--offline",
        "--max-new-tokens",
        "--language",
        "--prompt",
        "--output",
    ] {
        assert!(help.contains(option), "{help}");
    }
}

#[cfg(feature = "audio-io")]
struct AudioFile(std::path::PathBuf);
#[cfg(feature = "audio-io")]
impl AudioFile {
    fn new(bytes: &[u8]) -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("clumsy-cli-audio-{}-{stamp}.wav", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}
#[cfg(feature = "audio-io")]
impl Drop for AudioFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(feature = "audio-io")]
#[test]
fn transcribe_cli_rejects_audio_and_limits_before_model_resolution() {
    let audio = AudioFile::new(b"not a WAV file");
    let result = inference()
        .args(["transcribe", "--model", "/missing-whisper-model", "--audio"])
        .arg(&audio.0)
        .arg("--offline")
        .output()
        .unwrap();
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("RIFF/WAVE"), "{stderr}");
    assert!(!String::from_utf8_lossy(&result.stdout).contains("Compiled backends"));
    for tokens in ["0", "513"] {
        let result = inference()
            .args([
                "transcribe",
                "--model",
                "/missing-whisper-model",
                "--audio",
                "/missing-audio.wav",
                "--max-new-tokens",
                tokens,
                "--offline",
            ])
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("max-new-tokens"));
    }
}

#[cfg(feature = "audio-io")]
#[test]
#[ignore = "generated Whisper serving checkpoint: fixture_generators/whisper_serving.py"]
fn transcribe_cli_json_and_text_report_length_stop() {
    fixture_transcription(false);
}

#[cfg(feature = "audio-io")]
#[test]
#[ignore = "generated Qwen3-ASR serving checkpoint"]
fn qwen_asr_cli_language_prompt_json_and_text() {
    fixture_transcription(true);
}

#[cfg(feature = "audio-io")]
fn fixture_transcription(asr: bool) {
    let model = if asr {
        std::path::PathBuf::from(std::env::var_os("CLUMSY_QWEN3_ASR_FIXTURE").expect("set CLUMSY_QWEN3_ASR_FIXTURE"))
            .join("serving")
    } else {
        fixtures::fixture("whisper-serving")
    };
    for rate in [16000u32, 24000, 48000] {
        let samples = rate / 10 + 1;
        let mut wav = b"RIFF".to_vec();
        wav.extend_from_slice(&(samples * 2 + 36).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * 2).to_le_bytes());
        wav.extend_from_slice(b"\x02\0\x10\0data");
        wav.extend_from_slice(&(samples * 2).to_le_bytes());
        wav.resize(44 + samples as usize * 2, 0);
        let audio = AudioFile::new(&wav);
        for format in ["json", "text"] {
            let mut command = inference();
            if asr {
                command.args(["transcribe", "--language", "th", "--prompt", "Clumsy Tensor"]);
            } else {
                command.arg("transcribe");
            }
            let result = command
                .arg("--model")
                .arg(&model)
                .arg("--audio")
                .arg(&audio.0)
                .args([
                    "--device",
                    &std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_| "cpu".into()),
                    "--offline",
                    "--max-new-tokens",
                    "2",
                    "--output",
                    format,
                ])
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(result.status.success(), "{stderr}");
            if format == "json" {
                let value: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
                assert_eq!(value["text"], "!!");
                assert_eq!(value["tokens"], serde_json::json!([0, 0]));
                assert_eq!(value["finish_reason"], "length");
                if asr {
                    assert_eq!(value["language"], "Thai");
                }
                assert_eq!(value["duration_seconds"], f64::from(samples) / f64::from(rate));
            } else {
                assert_eq!(String::from_utf8_lossy(&result.stdout).trim(), "!!");
                assert!(stderr.contains("finish_reason=length"), "{stderr}");
            }
        }
    }
}

#[cfg(not(feature = "audio-io"))]
#[test]
fn transcribe_cli_reports_the_disabled_feature() {
    let result = inference()
        .args(["transcribe", "--model", "unused", "--audio", "unused.wav"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("requires the audio-io feature"));
}
