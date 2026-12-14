//! Qwen model family.

pub(crate) mod dense;
#[cfg(feature = "ggml")]
mod gguf;
pub mod image2_1;
pub mod qwen3_5;
pub mod qwen3_asr;
pub mod qwen3_embedding;
pub mod qwen3_tts;
pub mod qwen3_vl;
pub mod vision;

use crate::model::Architecture;

pub(crate) const ARCHITECTURES: &[&Architecture] = &[&qwen3_5::ARCHITECTURE];
