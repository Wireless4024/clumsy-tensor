use super::Config;
use crate::rotary::{
    Rope,
    RopeScaling,
    RopeType,
};
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use clumsy_nn::{
    GgufArchive,
    MetadataArray,
    MetadataValue,
};

pub(super) fn tokenizer(archive: &GgufArchive<'_>, _vocab_size: usize) -> Result<tokenizers::Tokenizer> {
    // Qwen3.5 tokenizer.json split; unlike the HF sidecar, GGUF does not normalize to NFC.
    const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    crate::chat::gguf::byte_level(archive, "qwen35", SPLIT, false)
}

impl Config {
    /// Read dense Qwen3.5 text geometry from a GGUF inventory without loading weights.
    /// Uses the file's tokenizer EOS, which need not equal the HF base config's
    /// EOS. This does not import a tokenizer or translate GGML tensor layouts.
    pub(super) fn read_gguf_geometry(archive: &GgufArchive<'_>) -> Result<Self> {
        use crate::model::gguf::{
            Eos,
            TextGeometry,
        };
        #[derive(serde::Deserialize)]
        struct Qwen {
            nextn_predict_layers: Option<u32>,
            full_attention_interval: u32,
            feed_forward_length: u32,
            #[serde(rename = "ssm.time_step_rank")]
            value_heads: u32,
            #[serde(rename = "ssm.inner_size")]
            inner: u32,
            #[serde(rename = "ssm.conv_kernel")]
            kernel: u32,
            #[serde(rename = "ssm.state_size")]
            state: u32,
            #[serde(rename = "ssm.group_count")]
            groups: u32,
        }
        let common: TextGeometry = archive.deserialize_metadata("qwen35")?;
        let fields: Qwen = archive.deserialize_metadata("qwen35")?;
        ensure!(
            fields.nextn_predict_layers.unwrap_or(0) == 0
                && !archive.metadata().contains_key("qwen35.attention.recurrent_layers"),
            "MTP and explicit recurrent masks are not supported by this GGUF config reader"
        );
        ensure!(
            !archive
                .tensors()
                .keys()
                .any(|name| name.starts_with("blk.") && name.contains(".attn_") && name.ends_with(".bias")),
            "GGUF Qwen attention projection biases are not supported"
        );
        let layers = common.num_hidden_layers as usize;
        let interval = fields.full_attention_interval as usize;
        ensure!(
            interval > 0 && layers <= archive.tensors().len(),
            "invalid GGUF layer count or interval"
        );
        for name in archive.tensors().keys() {
            let Some((index, marker)) = name.strip_prefix("blk.").and_then(|s| s.split_once('.')) else {
                continue;
            };
            let full = GgufArchive::text_block_role("qwen35", marker) == Some("self_attn.q_proj.weight");
            if full || marker == "ssm_a" {
                let index = index.parse::<usize>().context("invalid GGUF block index")?;
                ensure!(
                    index < layers && ((index + 1) % interval == 0) == full,
                    "GGUF layer inventory disagrees with block_count or full_attention_interval: {name}"
                );
            }
        }
        let layer_types = (0..layers)
            .map(|i| {
                let full = (i + 1) % interval == 0;
                let present = if full {
                    archive
                        .weight_tensor(&format!("model.layers.{i}.self_attn.q_proj.weight"))?
                        .is_some()
                } else {
                    archive.tensors().contains_key(format!("blk.{i}.ssm_a").as_str())
                };
                ensure!(present, "GGUF layer inventory disagrees with full_attention_interval");
                Ok(if full { "full_attention" } else { "linear_attention" })
            })
            .collect::<Result<Vec<_>>>()?;
        let hidden = common.hidden_size as usize;
        let vocab = match archive.metadata().get("tokenizer.ggml.tokens") {
            Some(MetadataValue::Array(MetadataArray::String(tokens))) => tokens.len(),
            _ => bail!("expected GGUF tokenizer.ggml.tokens string array"),
        };
        ensure!(
            archive
                .weight_tensor("model.embed_tokens.weight")?
                .context("missing GGUF token embedding")?
                .shape
                .as_ref()
                == [vocab, hidden],
            "GGUF embedding shape disagrees with vocabulary/hidden size"
        );
        let output = archive.weight_tensor("lm_head.weight")?;
        ensure!(
            output.is_none_or(|w| w.shape.as_ref() == [vocab, hidden]),
            "GGUF output shape disagrees with vocabulary/hidden size"
        );
        let head = common.key_length as usize;
        let rotary = common.rotary as usize;
        ensure!(
            head > 0 && head == common.value_length as usize,
            "unsupported GGUF attention head widths"
        );
        let context = common.max_position_embeddings as usize;
        let fraction = rotary as f64 / head as f64;
        ensure!(
            (head as f64 * fraction) as usize == rotary,
            "GGUF rotary width cannot be represented exactly"
        );
        let (rope_type, scaling) = rope_scaling(archive, context)?;
        let values = fields.value_heads as usize;
        let inner = fields.inner as usize;
        ensure!(
            values > 0 && inner.is_multiple_of(values),
            "invalid GGUF SSM inner size/value heads"
        );
        // Text positions coincide across all MRoPE sections, so the rotary
        // width is sufficient here; this config is not a multimodal import.
        // The qwen35 graph uses a SiLU gated MLP. SSM inner size is value
        // heads times value width (not the model's feed-forward width).
        let config: Self = serde_json::from_value(serde_json::json!({
            "model_type": "qwen3_5_text",
            "vocab_size": vocab,
            "eos_token_id": archive.deserialize_metadata::<Eos<u32>>("")?.eos_token_id,
            "hidden_size": hidden,
            "intermediate_size": fields.feed_forward_length as usize,
            "num_hidden_layers": layers,
            "num_attention_heads": common.num_attention_heads as usize,
            "num_key_value_heads": common.num_key_value_heads as usize,
            "head_dim": head,
            "linear_conv_kernel_dim": fields.kernel as usize,
            "linear_key_head_dim": fields.state as usize,
            "linear_value_head_dim": inner / values,
            "linear_num_key_heads": fields.groups as usize,
            "linear_num_value_heads": values,
            "max_position_embeddings": context,
            "rms_norm_eps": common.rms_norm_eps,
            "hidden_act": clumsy_nn::Activation::Silu,
            "tie_word_embeddings": output.is_none(),
            "attention_bias": false,
            "layer_types": layer_types,
            "rope_parameters": (Rope {
                rope_type,
                rope_theta: common.rope_theta,
                partial_rotary_factor: Some(fraction),
                mrope_section: None,
                scaling,
            }),
        }))?;
        Ok(config)
    }
}

/// The `rope_type` and YaRN parameters of a file's `qwen35.rope.scaling.*`
/// fields. A file is taken only where llama.cpp and Transformers turn its
/// fields into the same rotations: a factor, the trained context length (the
/// file's context length when unset) and rotation bounds in their usual order.
/// Anything else is refused. llama.cpp does not read `yarn_truncate`, replaces
/// a stored attention factor with its own and reads zero or reversed bounds
/// differently, and Transformers has no arithmetic for the remaining fields.
fn rope_scaling(archive: &GgufArchive<'_>, context: usize) -> Result<(RopeType, RopeScaling)> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Scaling<'a> {
        #[serde(rename = "type", borrow)]
        kind: Option<&'a str>,
        factor: Option<f32>,
        original_context_length: Option<u32>,
        yarn_beta_fast: Option<f32>,
        yarn_beta_slow: Option<f32>,
        yarn_truncate: Option<bool>,
    }
    const PREFIX: &str = "qwen35.rope.scaling";
    let s: Scaling = match archive.deserialize_metadata(PREFIX) {
        Ok(s) => s,
        Err(clumsy_nn::MetadataError::Missing { name }) if name.as_ref() == PREFIX => {
            return Ok((RopeType::Default, RopeScaling::default()));
        }
        Err(error) => return Err(error.into()),
    };
    let yarn = match s.kind {
        None | Some("none") => false,
        Some("yarn") => true,
        Some(other) => bail!("unsupported GGUF RoPE scaling type {other}"),
    };
    ensure!(
        s.yarn_truncate != Some(false),
        "unsupported GGUF qwen35.rope.scaling.yarn_truncate"
    );
    let mut scaling = RopeScaling {
        factor: s.factor,
        original_max_position_embeddings: s.original_context_length.map(|n| n as usize),
        beta_fast: s.yarn_beta_fast,
        beta_slow: s.yarn_beta_slow,
        ..Default::default()
    };
    if !yarn {
        ensure!(
            scaling == RopeScaling::default(),
            "GGUF RoPE scaling fields need the scaling type yarn"
        );
        return Ok((RopeType::Default, scaling));
    }
    ensure!(scaling.factor.is_some(), "GGUF YaRN scaling needs a factor");
    let (fast, slow) = (scaling.beta_fast.unwrap_or(32.), scaling.beta_slow.unwrap_or(1.));
    ensure!(
        fast.is_finite() && slow > 0. && fast >= slow,
        "unsupported GGUF YaRN rotation bounds"
    );
    scaling.original_max_position_embeddings.get_or_insert(context);
    Ok((RopeType::Yarn, scaling))
}
