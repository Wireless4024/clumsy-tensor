//! Qwen parameter layout and adapter compatibility. The archive owns name lookup.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WeightLayout {
    Hf,
    Ggml,
}
impl WeightLayout {
    pub(super) fn from_archive(source: &SourceArchive<'_>) -> Result<Self> {
        Ok(if source.uses_gguf_layout()? {
            Self::Ggml
        } else {
            Self::Hf
        })
    }

    pub(super) fn check_peft_target(self, scope: &str, delta: &DeltaConfig) -> Result<()> {
        // HF orders value heads by (key, copy), GGML by (copy, key).
        // With only one key or one copy, the flattened coordinates coincide.
        ensure!(
            !(self == Self::Ggml
                && delta.linear_num_key_heads > 1
                && delta.linear_num_value_heads > delta.linear_num_key_heads
                && scope.contains(".linear_attn.")),
            "unsupported HF PEFT target {scope}: Qwen3.5 GGUF DeltaNet uses a different value-head order"
        );
        Ok(())
    }
}
