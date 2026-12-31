//! Architecture-specific transformer models over [`clumsy_nn`].
//!
//! Model configuration, checkpoint name mapping and per-request inference state
//! belong here. Transformer-specific operations use the public Tensor kernel
//! and derivative interfaces; Tensor retains storage and device ownership.
//!
//! [`AutoTransformerModel`] selects a supported architecture from a local HF-style
//! directory. [`TransformerModel`] shares full-sequence inference/training forward;
//! cached requests retain each concrete model's state. Weight storage follows the
//! checkpoint and load options.
//!
//! Concrete models live under [`gemma`], [`qwen`], [`smollm`] and [`whisper`].

mod audio;
pub mod catalog;
pub mod chat;
pub mod decoder;
pub mod denoising;
pub mod dspark;
mod gated_delta;
pub mod gated_mlp;
pub mod gemma;
pub mod grouped_attention;
pub mod image;
pub mod input;
mod model;
mod placed;
pub mod pretrained;
pub mod progress;
pub mod qwen;
pub mod rotary;
mod selection;
pub mod smollm;
mod speech;
pub mod text_config;
pub mod training;
pub mod transcription;
mod vision;
mod weights;
pub mod whisper;
pub use audio::{
    MAX_SAMPLES as MAX_AUDIO_SAMPLES,
    SAMPLE_RATE as AUDIO_SAMPLE_RATE,
    mel_filters,
};
pub use clumsy_nn::{
    SamplingHints,
    U24,
};
pub use image::{
    EncodedImage,
    ImageAssets,
    ImageInput,
    ImageLoadOptions,
    ImagePromptPlan,
    ImageRequestLimits,
};
pub use input::{
    ImageFeatures,
    PreparedInput,
    PreparedLaneInput,
    PreparedPrompt,
};
pub use model::checkpoint::TransformerExport;
pub use model::{
    ArchiveConfig,
    AutoGenerator,
    AutoSession,
    AutoTransformerModel,
    DraftCandidate,
    DraftHeadInfo,
    DraftOptions,
    Drafter,
    EncodingFormat,
    EncodingFormatDescription,
    EncodingOptions,
    EncodingPreset,
    EncodingPresetDescription,
    EncodingRole,
    Logits,
    ModelCapabilities,
    ModelLoadOptions,
    ProjectionEncoding,
    ResidentOptions,
    TransformerConfig,
    TransformerModel,
    UnsupportedArchiveFormat,
    WeightSource,
    WeightStreaming,
    causal_lm_loss,
};
pub use pretrained::{
    AdapterSource,
    HubRuntime,
    ModelLoadPlan,
    ModelPreview,
    PreparedSource,
    PretrainedOptions,
    PretrainedSource,
    open_archive,
};

#[cfg(test)]
#[path = "../tests/support/numerics.rs"]
mod test_numerics;
