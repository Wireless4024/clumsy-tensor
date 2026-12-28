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

/// Check added tokens as well as the base vocabulary. ASR also needs the
/// longest stored token to bound decoded output, so get the vocabulary once.
fn check_speech_tokenizer(
    tokenizer: &tokenizers::Tokenizer,
    model: &str,
    vocabulary: usize,
    controls: &[(&str, u32)],
) -> anyhow::Result<usize> {
    let mut longest = 0;
    for (text, id) in tokenizer.get_vocab(true) {
        anyhow::ensure!((id as usize) < vocabulary, "{model} tokenizer exceeds model vocabulary");
        longest = longest.max(text.len());
    }
    for &(text, id) in controls {
        anyhow::ensure!(
            tokenizer.token_to_id(text) == Some(id),
            "{model} tokenizer control {text} disagrees with config"
        );
    }
    Ok(longest)
}
