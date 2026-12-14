//! Qwen parameter conventions. Bindings only change which checked source range
//! a module requests; group names, leases and packed storage remain unchanged.
use super::*;
use std::collections::BTreeMap;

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

    pub(super) fn bindings(self, config: &Config) -> BTreeMap<String, std::rc::Rc<str>> {
        let mut names = BTreeMap::new();
        if self == Self::Hf {
            return names;
        }
        for (i, kind) in config.decoder.layer_types.iter().enumerate() {
            if kind.as_ref() != "linear_attention" {
                continue;
            }
            for (local, source) in [
                ("linear_attn.in_proj_qkv.weight", "attn_qkv.weight"),
                ("linear_attn.in_proj_z.weight", "attn_gate.weight"),
                ("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
                ("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
                ("linear_attn.out_proj.weight", "ssm_out.weight"),
                ("linear_attn.conv1d.weight", "ssm_conv1d.weight"),
                ("linear_attn.A_log", "ssm_a"),
                ("linear_attn.dt_bias", "ssm_dt.bias"),
                ("linear_attn.norm.weight", "ssm_norm.weight"),
            ] {
                names.insert(format!("model.layers.{i}.{local}"), format!("blk.{i}.{source}").into());
            }
        }
        names
    }
}
