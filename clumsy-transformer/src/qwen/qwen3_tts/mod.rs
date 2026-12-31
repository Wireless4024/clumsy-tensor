//! Qwen3-TTS speech-specific model owners.
//!
//! CustomVoice uses a BF16 code generator and a separate native-rate F32 codec.
//! Speech requests are independent of the text Auto/token-generation registry.
mod adapter;
pub mod codec;
pub mod generator;
pub mod speaker;
mod synthesis;
mod voice;

/// The speaker frontend and codec use the same native mono sample clock.
pub use speaker::SAMPLE_RATE;
/// Native samples emitted for one complete frame of codec IDs.
pub const SAMPLES_PER_FRAME: usize = 1_920;

pub(crate) const DISCOVERY: crate::catalog::TaskFamily = crate::catalog::TaskFamily {
    description: crate::catalog::Description {
        id: "qwen3-tts",
        label: "Qwen3-TTS",
        tasks: &["speech"],
        roles: &[
            crate::catalog::Role {
                id: "custom_voice",
                label: "Preset voices",
                source_field: "source",
                description: "Choose a CustomVoice source to use its named preset speakers.",
                requires: &[],
                examples: &[
                    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                ],
            },
            crate::catalog::Role {
                id: "base",
                label: "Saved or cloned voices",
                source_field: "source",
                description: "Choose a Base source for prepared speaker voices. Voice design also needs a VoiceDesign source.",
                requires: &[],
                examples: &["Qwen/Qwen3-TTS-12Hz-0.6B-Base", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"],
            },
            crate::catalog::Role {
                id: "voice_design",
                label: "Design a voice",
                source_field: "designer_source",
                description: "VoiceDesign creates previews; a Base source prepares and saves the resulting voice.",
                requires: &["base"],
                examples: &["Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"],
            },
        ],
        requirements: &[
            "12 Hz Base and CustomVoice support 0.6B or 1.7B; VoiceDesign requires 1.7B.",
            "The main speech source must be Base or CustomVoice. Designing voices requires Base plus VoiceDesign.",
            "Acquire the root checkpoint and its nested speech_tokenizer configuration and weights together.",
        ],
        examples: &["Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"],
    },
    architectures: &[],
    model_type: Some("qwen3_tts"),
};
// The donor declares its base; there is no Transformers class default for TTS.
const ROPE: crate::rotary::RopeClass = crate::rotary::RopeClass {
    theta: None,
    ..crate::qwen::dense::ROPE
};
pub use synthesis::{
    StreamingOptions,
    Synthesis,
    SynthesisChunk,
    SynthesisOptions,
    SynthesisSummary,
    Synthesizer,
    Waveform,
};
pub use voice::{
    ModelIdentity,
    PreparedSpeaker,
    Voice,
};
