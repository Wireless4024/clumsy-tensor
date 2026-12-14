//! Private fixed-length VoiceDesign bundles for worker ownership checks.
use anyhow::{
    Context,
    Result,
    ensure,
};
use serde_json::{
    Value,
    json,
};
use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};

pub struct Fixture {
    root: PathBuf,
    base: PathBuf,
    designer: PathBuf,
}

impl Fixture {
    pub fn new() -> Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let reference = PathBuf::from(
            std::env::var("CLUMSY_TTS_VOICES_REFERENCE")
                .context("set CLUMSY_TTS_VOICES_REFERENCE to the prepared Base/VoiceDesign reference directory")?,
        );
        let codec =
            workspace.join("clumsy-transformer/tests/fixtures/generated/qwen3_tts_synthesis/model/speech_tokenizer");
        let root = workspace.join("target").join(format!(
            "speech-voices-lifecycle-{}-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&root)?;
        let fixture = Self {
            base: root.join("base"),
            designer: root.join("voice_design"),
            root,
        };
        for (kind, destination) in [("base", &fixture.base), ("voice_design", &fixture.designer)] {
            fs::create_dir(destination)?;
            let source = reference.join(kind).join("model");
            let config: Value = serde_json::from_slice(&fs::read(source.join("config.json"))?)?;
            ensure!(config["tts_model_type"] == kind, "wrong prepared {kind} fixture");
            for name in [
                "config.json",
                "model.safetensors",
                "vocab.json",
                "merges.txt",
                "tokenizer_config.json",
            ] {
                if kind == "voice_design" && name == "model.safetensors" {
                    // The controlled generator below must never edit a shared fixture inode.
                    fs::copy(source.join(name), destination.join(name))?;
                } else {
                    link_or_copy(&source.join(name), &destination.join(name))?;
                }
            }
            let paired = destination.join("speech_tokenizer");
            fs::create_dir(&paired)?;
            for name in ["config.json", "model.safetensors"] {
                link_or_copy(&codec.join(name), &paired.join(name))?;
            }
        }
        fixed_length_designer(&fixture.designer.join("model.safetensors"))?;
        Ok(fixture)
    }

    pub fn profiles(&self) -> PathBuf {
        self.root.join("profiles")
    }

    pub fn configuration(&self, frames: usize) -> Value {
        json!({"profile":"voices-lifecycle", "overrides":{
            "source":self.base, "designer_source":self.designer, "model":"voices-fixture",
            "device":std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_| "cpu".into()),
            "offline":true, "max_frames":frames, "phase_memory":{}
        }})
    }

    pub fn voice_directory(&self, id: &str) -> PathBuf {
        self.profiles().join("speech/voices-lifecycle/voices").join(id)
    }

    pub fn assert_unpublished(&self, id: &str) {
        let destination = self.voice_directory(id);
        for path in [
            destination.clone(),
            destination.parent().unwrap().join(format!(".{id}.pending")),
        ] {
            assert!(
                fs::symlink_metadata(&path).is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
                "unexpected published or staging voice: {}",
                path.display()
            );
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

pub fn design_request() -> Value {
    json!({"input":"Hello, this is a speech test.", "instructions":"A warm, clear narrator.",
        "language":"english", "seed":721})
}

pub fn save_request(preview_id: &str, id: &str) -> Value {
    json!({"preview_id":preview_id, "id":id, "name":"Lifecycle narrator"})
}

fn link_or_copy(source: &Path, destination: &Path) -> Result<()> {
    fs::hard_link(source, destination)
        .or_else(|_| fs::copy(source, destination).map(|_| ()))
        .with_context(|| format!("copy prepared fixture {}", source.display()))
}

fn fixed_length_designer(path: &Path) -> Result<()> {
    // As in the existing controlled EOS synthesis fixture, change actual private
    // checkpoint weights. Residual layers are zero, codec embeddings/final norm
    // are one, and 64 valid code rows outrank EOS. Default top-k=50 therefore
    // excludes EOS even after repetition penalties, until the requested cap.
    let mut bytes = fs::read(path)?;
    let header_bytes = usize::try_from(u64::from_le_bytes(bytes[..8].try_into()?))?;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_bytes])?;
    for (name, tensor) in header.as_object().context("safetensors header object")? {
        ensure!(
            name == "__metadata__" || tensor["dtype"] == "BF16",
            "expected seeded BF16 tensor {name}"
        );
    }
    let width = usize::try_from(
        header["talker.codec_head.weight"]["shape"][1]
            .as_u64()
            .context("head width")?,
    )?;
    let payload = &mut bytes[8 + header_bytes..];
    payload.fill(0);
    let mut ones = |name: &str, count: Option<usize>| -> Result<()> {
        let offsets = &header[name]["data_offsets"];
        let start = usize::try_from(offsets[0].as_u64().context("tensor start")?)?;
        let end = usize::try_from(offsets[1].as_u64().context("tensor end")?)?;
        let length = count.map_or(end - start, |values| values * 2);
        ensure!(length <= end - start, "controlled tensor extent");
        for value in payload[start..start + length].as_chunks_mut::<2>().0 {
            value.copy_from_slice(&0x3f80_u16.to_le_bytes());
        }
        Ok(())
    };
    ones("talker.model.codec_embedding.weight", None)?;
    ones("talker.model.norm.weight", None)?;
    ones("talker.codec_head.weight", Some(64 * width))?;
    fs::write(path, bytes)?;
    Ok(())
}
