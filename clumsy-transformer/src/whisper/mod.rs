//! F32 Whisper audio-conditioned encoder/decoder and bounded English speech
//! transcription. Audio features and request state are explicit; Whisper does
//! not implement the text-only token-model interface.
mod assets;
pub mod frontend;
mod model;
mod transcription;

pub(crate) const DISCOVERY: crate::catalog::TaskFamily = crate::catalog::TaskFamily {
    description: crate::catalog::Description {
        id: "whisper",
        label: "Whisper",
        tasks: &["transcription"],
        roles: &[],
        requirements: &[
            "English speech transcription with the checkpoint's processor and tokenizer assets.",
            "Configure as a transcription source; it does not synthesize speech.",
        ],
        examples: &["openai/whisper-tiny.en"],
    },
    architectures: &[],
    model_type: Some("whisper"),
};

pub use assets::{
    ProcessorConfig,
    mel_filters,
};
pub use frontend::WhisperFrontend;
pub use model::{
    Config,
    LoadOptions,
    Model,
    PreparedDecoder,
};
pub use transcription::{
    TranscribeOptions,
    Transcriber,
    Transcription,
};
