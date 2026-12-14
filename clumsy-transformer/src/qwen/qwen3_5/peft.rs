//! PEFT naming for Qwen3.5: the module paths an adapter uses for the text
//! decoder, and a writer for its full-attention and MLP projections. A written
//! directory stores F32 `(A, B)` in the projection's HF orientation; neither
//! base weights nor optimizer state are part of it. Reading any PEFT LoRA
//! adapter is [`crate::AdapterSource`].
use crate::AutoTransformerModel;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    LoraConfig,
    LoraFactors,
};
use std::path::Path;
/// GGUF holds only the text decoder. Choose the HF module namespace of the
/// model that will receive the adapter, not the GGUF tensor name.
#[derive(Clone, Copy)]
pub enum HfTextTower {
    CausalLm,
    ConditionalGeneration,
}
impl HfTextTower {
    fn prefix(self) -> &'static str {
        match self {
            Self::CausalLm => "model.layers.",
            Self::ConditionalGeneration => "model.language_model.layers.",
        }
    }
}

/// Projection scope of an HF module path, for a source whose decoder sits at
/// `decoder`. PEFT names modules of the model that was adapted, so any of those
/// four layer paths addresses that decoder. The bare multimodal model holds the
/// vision tower without the task head's `model`. Every other module keeps its
/// path.
pub(super) fn scope(decoder: &str, module: &str) -> String {
    if let Some(scope) =
        crate::pretrained::text_decoder_target(decoder, module.strip_prefix("model.").unwrap_or(module))
    {
        scope
    } else if let Some(tower) = module.strip_prefix("visual.") {
        format!("model.visual.{tower}")
    } else {
        module.to_owned()
    }
}

fn projection(scope: &str) -> Result<&str> {
    let path = scope
        .strip_prefix(HfTextTower::CausalLm.prefix())
        .or_else(|| scope.strip_prefix(HfTextTower::ConditionalGeneration.prefix()))
        .with_context(|| format!("unknown Qwen text namespace: {scope}"))?;
    let (index, module) = path
        .split_once('.')
        .with_context(|| format!("missing layer or projection: {scope}"))?;
    ensure!(index.parse::<usize>()?.to_string() == index, "invalid layer index");
    // DeltaNet's value heads can be ordered differently in GGUF and HF.
    // Its factors cannot in general be exported by renaming the projection.
    ensure!(
        matches!(
            module,
            "self_attn.q_proj"
                | "self_attn.k_proj"
                | "self_attn.v_proj"
                | "self_attn.o_proj"
                | "mlp.gate_proj"
                | "mlp.up_proj"
                | "mlp.down_proj"
        ),
        "unsupported Qwen PEFT export target: {scope}; expected a full-attention or MLP projection"
    );
    Ok(path)
}

/// Write a new adapter directory for a caller-identified HF base model. Refuse
/// to replace an existing directory or accidentally write into the base model.
pub async fn save(model: &AutoTransformerModel, directory: &Path, hf_base: &str, tower: HfTextTower) -> Result<()> {
    ensure!(
        model.config().downcast_ref::<super::Config>().is_some(),
        "expected Qwen3.5"
    );
    ensure!(
        !hf_base.trim().is_empty(),
        "supply the matching HF base model name or path"
    );
    let config = model
        .placement()
        .lora_config()
        .context("no resident LoRA configuration")?;
    let store = model.training_state().context("missing adapter factors")?;
    let mut targets = Vec::new();
    let mut factors = LoraFactors::new();
    for scope in &config.targets {
        let hf = format!("{}{}", tower.prefix(), projection(scope)?);
        factors
            .insert(
                &hf,
                &store.get(&format!("{scope}.lora.a.weight"))?,
                &store.get(&format!("{scope}.lora.b.weight"))?,
            )
            .await?;
        targets.push(hf);
    }
    clumsy_nn::peft::save(
        directory,
        &LoraConfig { targets, ..config },
        &factors,
        Some(hf_base),
        Some("CAUSAL_LM"),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::{
        projection,
        scope,
    };

    #[test]
    fn export_requires_a_canonical_full_attention_or_mlp_layer() {
        assert_eq!(
            projection("model.language_model.layers.12.mlp.down_proj").unwrap(),
            "12.mlp.down_proj"
        );
        for target in [
            "model.layers.01.self_attn.q_proj",
            "model.layers.1.linear_attn.out_proj",
            "model.layers.1.mlp.down_proj.weight",
            "model.visual.layers.1.self_attn.o_proj",
            "lm_head",
        ] {
            assert!(projection(target).is_err(), "{target}");
        }
    }

    #[test]
    fn every_hf_namespace_addresses_the_selected_decoder() {
        for decoder in ["model", "model.language_model"] {
            for module in [
                "layers.3.mlp.down_proj",
                "model.layers.3.mlp.down_proj",
                "language_model.layers.3.mlp.down_proj",
                "model.language_model.layers.3.mlp.down_proj",
            ] {
                assert_eq!(scope(decoder, module), format!("{decoder}.layers.3.mlp.down_proj"));
            }
            for module in ["visual.merger.linear_fc2", "model.visual.merger.linear_fc2"] {
                assert_eq!(scope(decoder, module), "model.visual.merger.linear_fc2");
            }
            // Not a decoder layer or a vision module: the load decides whether it exists.
            for module in ["lm_head", "model.embed_tokens", "blocks.0.attn.qkv"] {
                assert_eq!(scope(decoder, module), module);
            }
        }
    }
}
