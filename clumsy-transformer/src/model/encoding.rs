//! Versioned model-owned projection recipes. A preset selects existing codecs;
//! it neither defines a numerical encoder nor changes the native file container.
use super::TransformerConfig;
use anyhow::ensure;
use clumsy_nn::{
    ExportDecision,
    QuantizedFormat,
    Result,
    StateInfo,
};
use serde::{
    Deserialize,
    Serialize,
};

/// The direct encoders available to native projection export. Full codec
/// discovery remains owned by `QuantizedFormat::ALL`.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
pub enum EncodingFormat {
    #[default]
    #[serde(rename = "q8_0")]
    Q8_0,
    #[serde(rename = "iq4_xs")]
    IQ4_XS,
    #[serde(rename = "q4_k")]
    Q4_K,
    #[serde(rename = "q5_k")]
    Q5_K,
    #[serde(rename = "q6_k")]
    Q6_K,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct EncodingFormatDescription {
    pub id: &'static str,
    pub label: &'static str,
    pub codec: QuantizedFormat,
    pub default_tiers: Option<[EncodingFormat; 3]>,
}

impl EncodingFormat {
    pub const ALL: &[Self] = &[Self::Q8_0, Self::IQ4_XS, Self::Q4_K, Self::Q5_K, Self::Q6_K];

    pub fn from_name(name: &str) -> Result<Self> {
        let format = match name.to_ascii_lowercase().as_str() {
            "q8_0" | "ggml.q8_0.v1" => Self::Q8_0,
            "iq4_xs" | "ggml.iq4_xs.v1" => Self::IQ4_XS,
            "q4_k" | "ggml.q4_k.v1" => Self::Q4_K,
            "q5_k" | "ggml.q5_k.v1" => Self::Q5_K,
            "q6_k" | "ggml.q6_k.v1" => Self::Q6_K,
            _ => anyhow::bail!("unknown export format {name}; use q8_0, iq4_xs, q4_k, q5_k or q6_k"),
        };
        format.validate()?;
        Ok(format)
    }
    pub fn from_format(format: QuantizedFormat) -> Result<Self> {
        Self::from_name(format.name())
    }
    pub fn validate(self) -> Result<()> {
        clumsy_nn::Direct::validate(self.codec())
    }
    pub const fn codec(self) -> QuantizedFormat {
        match self {
            Self::Q8_0 => QuantizedFormat::Q8_0,
            Self::IQ4_XS => QuantizedFormat::IQ4_XS,
            Self::Q4_K => QuantizedFormat::Q4_K,
            Self::Q5_K => QuantizedFormat::Q5_K,
            Self::Q6_K => QuantizedFormat::Q6_K,
        }
    }
    pub const fn default_tiers(self) -> Option<[Self; 3]> {
        match self {
            Self::IQ4_XS | Self::Q4_K => Some([self, Self::Q5_K, Self::Q6_K]),
            Self::Q5_K => Some([self, Self::Q6_K, Self::Q8_0]),
            Self::Q6_K => Some([self, Self::Q8_0, Self::Q8_0]),
            Self::Q8_0 => None,
        }
    }
    pub fn nominal_bits(self) -> f64 {
        let codec = self.codec();
        codec.block_bytes() as f64 * 8.0 / codec.block_values() as f64
    }
    pub const fn description(self) -> EncodingFormatDescription {
        let (id, label) = match self {
            Self::Q8_0 => ("q8_0", "Q8_0"),
            Self::IQ4_XS => ("iq4_xs", "IQ4_XS"),
            Self::Q4_K => ("q4_k", "Q4_K"),
            Self::Q5_K => ("q5_k", "Q5_K"),
            Self::Q6_K => ("q6_k", "Q6_K"),
        };
        EncodingFormatDescription {
            id,
            label,
            codec: self.codec(),
            default_tiers: self.default_tiers(),
        }
    }
}

/// A layer policy independent of the requested base encoding. Model-owned roles
/// determine eligibility; every eligible projection follows the same layer tier.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EncodingPreset {
    #[default]
    Uniform,
    Balanced,
}
#[derive(Clone, Copy, Debug, Serialize)]
pub struct EncodingPresetDescription {
    pub id: &'static str,
    pub recipe_id: &'static str,
    pub recipe_version: u32,
    pub label: &'static str,
    pub description: &'static str,
    pub differences: &'static str,
    pub model_types: &'static [&'static str],
}
impl EncodingPreset {
    pub const ALL: &[Self] = &[Self::Uniform, Self::Balanced];
    pub fn from_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "uniform" => Ok(Self::Uniform),
            "balanced" => Ok(Self::Balanced),
            _ => anyhow::bail!("unknown encoding policy {name}; use uniform or balanced"),
        }
    }
    pub const fn description(self) -> EncodingPresetDescription {
        let mixed = matches!(self, Self::Balanced);
        EncodingPresetDescription {
            id: if mixed { "balanced" } else { "uniform" },
            label: if mixed { "Balanced" } else { "Uniform" },
            recipe_id: if mixed {
                "clumsy.projection.balanced.v1"
            } else {
                "clumsy.projection.uniform.v1"
            },
            recipe_version: 1,
            description: if mixed {
                "Use three successive model-layer bands with increasing precision. All eligible projections in a layer use its tier; protected weights stay unchanged."
            } else {
                "Encode selected dense BF16 projections with one codec; protected weights and unselected layers remain unchanged."
            },
            differences: if mixed {
                "User-directed progressive layer policy for native bundles, not a llama.cpp mixed-role preset. Original layer positions remain stable under selection; no imatrix, requantization or shape fallback."
            } else {
                "Projection-only native export; not a llama.cpp whole-model recipe. Incompatible selected shapes are rejected."
            },
            model_types: &["smollm3", "qwen3_5_text", "gemma4_text"],
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EncodingOptions {
    pub format: EncodingFormat,
    #[serde(default)]
    pub preset: EncodingPreset,
    /// Zero-based model layers to encode. None selects all; an empty list is an error.
    pub layers: Option<Box<[usize]>>,
    /// Optional early/middle/late codecs. Tier zero must match `format`; nominal
    /// bits must not decrease. Available only with the balanced policy.
    pub tier_formats: Option<[EncodingFormat; 3]>,
}
impl EncodingOptions {
    pub fn validate(&self) -> Result<()> {
        self.tiers().map(|_| ())
    }
    pub fn tiers(&self) -> Result<[EncodingFormat; 3]> {
        self.format.validate()?;
        if self.preset == EncodingPreset::Uniform {
            ensure!(
                self.tier_formats.is_none(),
                "encoding tiers require the balanced policy"
            );
            return Ok([self.format; 3]);
        }
        let defaults = self.format.default_tiers().ok_or_else(|| {
            anyhow::anyhow!("Q8_0 has no higher-precision direct export codec; select the uniform policy")
        })?;
        let tiers = self.tier_formats.unwrap_or(defaults);
        ensure!(
            tiers[0] == self.format,
            "the first encoding tier must match the base format"
        );
        for format in tiers {
            format.validate()?;
        }
        ensure!(
            tiers
                .windows(2)
                .all(|pair| pair[0].nominal_bits() <= pair[1].nominal_bits()),
            "balanced encoding tiers must have nondecreasing nominal bits per weight"
        );
        Ok(tiers)
    }
    pub fn label(&self) -> Box<str> {
        if self.preset == EncodingPreset::Uniform {
            return format!("{} · Uniform", self.format.description().label).into();
        }
        format!("{} · Balanced", self.format.description().label).into()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EncodingRole {
    AttentionQuery,
    AttentionKey,
    AttentionValue,
    AttentionOutput,
    FfnGate,
    FfnUp,
    FfnDown,
    LinearAttentionQkv,
    LinearAttentionGate,
    LinearAttentionA,
    LinearAttentionB,
    LinearAttentionOutput,
}
impl EncodingRole {
    /// Full-attention and MLP modules shared by the encoder and HF adapter writer.
    pub(crate) fn attention_or_mlp(module: &str) -> Option<Self> {
        Some(match module {
            "self_attn.q_proj" => Self::AttentionQuery,
            "self_attn.k_proj" => Self::AttentionKey,
            "self_attn.v_proj" => Self::AttentionValue,
            "self_attn.o_proj" => Self::AttentionOutput,
            "mlp.gate_proj" => Self::FfnGate,
            "mlp.up_proj" => Self::FfnUp,
            "mlp.down_proj" => Self::FfnDown,
            _ => return None,
        })
    }
    pub const fn name(self) -> &'static str {
        match self {
            Self::AttentionQuery => "attention_query",
            Self::AttentionKey => "attention_key",
            Self::AttentionValue => "attention_value",
            Self::AttentionOutput => "attention_output",
            Self::FfnGate => "ffn_gate",
            Self::FfnUp => "ffn_up",
            Self::FfnDown => "ffn_down",
            Self::LinearAttentionQkv => "linear_attention_qkv",
            Self::LinearAttentionGate => "linear_attention_gate",
            Self::LinearAttentionA => "linear_attention_a",
            Self::LinearAttentionB => "linear_attention_b",
            Self::LinearAttentionOutput => "linear_attention_output",
        }
    }
}

/// Validated family geometry and selection, reusable by planning and writing.
#[derive(Clone, Debug)]
pub struct ProjectionEncoding {
    options: EncodingOptions,
    tiers: [EncodingFormat; 3],
    layer_count: usize,
    model_type: &'static str,
}
impl TransformerConfig {
    pub fn projection_encoding(&self, options: &EncodingOptions) -> Result<ProjectionEncoding> {
        let layer_count = if let Some(config) = self.downcast_ref::<crate::smollm::smollm3::Config>() {
            config.decoder.num_hidden_layers
        } else if let Some(config) = self.downcast_ref::<crate::qwen::qwen3_5::Config>() {
            config.decoder.num_hidden_layers
        } else if let Some(config) = self.downcast_ref::<crate::gemma::gemma4::Config>() {
            config.attention.num_hidden_layers
        } else {
            anyhow::bail!("no export encoding policy for {}", self.model_type());
        };
        ensure!(layer_count > 0, "export encoding requires at least one model layer");
        let tiers = options.tiers()?;
        let mut options = options.clone();
        if let Some(layers) = &mut options.layers {
            ensure!(!layers.is_empty(), "select at least one layer to encode");
            layers.sort_unstable();
            ensure!(
                layers.windows(2).all(|pair| pair[0] != pair[1]),
                "encoding layer selection contains duplicates"
            );
            ensure!(
                layers.last().is_some_and(|layer| *layer < layer_count),
                "encoding layer selection is outside 0..{layer_count}"
            );
        }
        Ok(ProjectionEncoding {
            options,
            tiers,
            layer_count,
            model_type: self.model_type(),
        })
    }
}
impl ProjectionEncoding {
    pub const METADATA_KEY: &'static str = "clumsy.encoding.recipe.v1";
    pub fn metadata(&self) -> serde_json::Value {
        serde_json::json!({
            "recipe": self.options.preset.description(),
            "label": self.options.label(),
            "selection": self.options,
            "resolved_tier_formats": self.tiers,
            "model_type": self.model_type,
            "layer_count": self.layer_count,
        })
    }
    pub fn decision(&self, info: &StateInfo) -> Result<ExportDecision> {
        let Some((layer, role)) = projection_role(&info.name) else {
            return Ok(ExportDecision::retain("protected or non-projection weight"));
        };
        ensure!(
            layer < self.layer_count,
            "projection {} names a layer outside 0..{}",
            info.name,
            self.layer_count
        );
        let selected = self
            .options
            .layers
            .as_ref()
            .is_none_or(|layers| layers.binary_search(&layer).is_ok());
        let mut decision = if !selected {
            ExportDecision::retain("layer is outside the selection")
        } else if self.options.preset == EncodingPreset::Balanced {
            let tier = ((layer as u128 * 3) / self.layer_count as u128).min(2) as usize;
            ExportDecision::encode(self.tiers[tier].codec(), format!("balanced layer band {}/3", tier + 1))
        } else {
            ExportDecision::encode(self.options.format.codec(), "selected projection uses the base codec")
        };
        decision.role = Some(role.name().into());
        decision.layer = Some(layer);
        Ok(decision)
    }
}

// The supported dense family declarations use these logical names. Vision,
// embeddings, output heads, normalization, bias, convolution, PLE and MTP names
// intentionally have no projection role here.
fn projection_role(name: &str) -> Option<(usize, EncodingRole)> {
    let rest = name
        .strip_prefix("model.language_model.layers.")
        .or_else(|| name.strip_prefix("model.layers."))?;
    let (layer, rest) = rest.split_once('.')?;
    let layer = layer.parse::<usize>().ok()?;
    let role = match rest.strip_suffix(".weight")? {
        "linear_attn.in_proj_qkv" => EncodingRole::LinearAttentionQkv,
        "linear_attn.in_proj_z" => EncodingRole::LinearAttentionGate,
        "linear_attn.in_proj_a" => EncodingRole::LinearAttentionA,
        "linear_attn.in_proj_b" => EncodingRole::LinearAttentionB,
        "linear_attn.out_proj" => EncodingRole::LinearAttentionOutput,
        module => EncodingRole::attention_or_mlp(module)?,
    };
    Some((layer, role))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_nn::{
        DType,
        Role,
    };

    fn info(name: &str) -> StateInfo {
        StateInfo {
            name: name.into(),
            role: Role::Parameter,
            dtype: DType::BF16,
            shape: vec![2, 256],
            encoding: None,
            policy: None,
            gradient_dtype: None,
            held: None,
        }
    }
    fn fixture_policy(format: EncodingFormat, layers: Option<Box<[usize]>>) -> ProjectionEncoding {
        ProjectionEncoding {
            options: EncodingOptions {
                format,
                preset: EncodingPreset::Balanced,
                layers,
                tier_formats: None,
            },
            tiers: format.default_tiers().unwrap(),
            layer_count: 40,
            model_type: "smollm3",
        }
    }
    #[test]
    fn mixed_preset_preserves_layer_positions_roles_and_protected_names() -> Result<()> {
        let policy = fixture_policy(EncodingFormat::Q4_K, None);
        for layer in 0..40 {
            let expected = if layer <= 13 {
                QuantizedFormat::Q4_K
            } else if layer <= 26 {
                QuantizedFormat::Q5_K
            } else {
                QuantizedFormat::Q6_K
            };
            for suffix in [
                "self_attn.q_proj.weight",
                "self_attn.v_proj.weight",
                "mlp.down_proj.weight",
                "linear_attn.in_proj_qkv.weight",
            ] {
                let decision = policy.decision(&info(&format!("model.layers.{layer}.{suffix}")))?;
                assert_eq!(decision.layer, Some(layer));
                assert_eq!(decision.encoding, Some(expected));
            }
        }
        for name in [
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.0.mlp.experts.0.down_proj.weight",
            "model.visual.layers.0.self_attn.v_proj.weight",
        ] {
            assert!(policy.decision(&info(name))?.encoding.is_none(), "{name}");
        }
        let selected = fixture_policy(EncodingFormat::Q4_K, Some(vec![14].into_boxed_slice()));
        assert_eq!(
            selected
                .decision(&info("model.language_model.layers.14.mlp.down_proj.weight"))?
                .encoding,
            Some(QuantizedFormat::Q5_K)
        );
        assert!(
            selected
                .decision(&info("model.layers.1.mlp.down_proj.weight"))?
                .encoding
                .is_none()
        );
        assert!(policy.decision(&info("model.layers.40.mlp.down_proj.weight")).is_err());
        Ok(())
    }
    #[test]
    fn recipe_identity_is_distinct_from_its_block_codecs() {
        let description = EncodingPreset::Balanced.description();
        assert_eq!(description.recipe_id, "clumsy.projection.balanced.v1");
        assert_eq!(description.recipe_version, 1);
        assert_eq!(EncodingFormat::Q4_K.codec(), QuantizedFormat::Q4_K);
        assert_eq!(serde_json::to_value(EncodingPreset::Balanced).unwrap(), "balanced");
        for (format, name) in [
            (EncodingFormat::Q8_0, "q8_0"),
            (EncodingFormat::IQ4_XS, "iq4_xs"),
            (EncodingFormat::Q4_K, "q4_k"),
            (EncodingFormat::Q5_K, "q5_k"),
            (EncodingFormat::Q6_K, "q6_k"),
        ] {
            let serialized = serde_json::to_value(format).unwrap();
            assert_eq!(serialized, name);
            assert_eq!(format.description().id, name);
            assert_eq!(
                serde_json::from_value::<EncodingFormat>(serde_json::json!(name)).unwrap(),
                format
            );
            assert_eq!(serde_json::from_value::<EncodingFormat>(serialized).unwrap(), format);
        }
    }
    #[test]
    fn one_layer_policy_uses_each_base_schedule_without_relabeling_the_codec() -> Result<()> {
        for format in [
            EncodingFormat::IQ4_XS,
            EncodingFormat::Q4_K,
            EncodingFormat::Q5_K,
            EncodingFormat::Q6_K,
        ] {
            let policy = fixture_policy(format, None);
            let tiers = format.default_tiers().unwrap();
            for (layer, tier) in [(0, 0), (14, 1), (27, 2)] {
                for suffix in ["mlp.down_proj.weight", "mlp.up_proj.weight", "self_attn.k_proj.weight"] {
                    assert_eq!(
                        policy
                            .decision(&info(&format!("model.layers.{layer}.{suffix}")))?
                            .encoding,
                        Some(tiers[tier].codec())
                    );
                }
            }
        }
        assert!(EncodingFormat::Q8_0.default_tiers().is_none());
        Ok(())
    }
    #[cfg(feature = "ggml")]
    #[test]
    fn explicit_tiers_validate_order_base_and_policy() -> Result<()> {
        let mut options = EncodingOptions {
            format: EncodingFormat::IQ4_XS,
            preset: EncodingPreset::Balanced,
            layers: None,
            tier_formats: Some([EncodingFormat::IQ4_XS, EncodingFormat::Q4_K, EncodingFormat::Q6_K]),
        };
        assert_eq!(options.tiers()?, options.tier_formats.unwrap());
        options.tier_formats = Some([EncodingFormat::Q4_K, EncodingFormat::Q5_K, EncodingFormat::Q6_K]);
        assert!(options.validate().is_err());
        options.tier_formats = Some([EncodingFormat::IQ4_XS, EncodingFormat::Q6_K, EncodingFormat::Q5_K]);
        assert!(options.validate().is_err());
        options.tier_formats = Some([EncodingFormat::IQ4_XS; 3]);
        options.preset = EncodingPreset::Uniform;
        assert!(options.validate().is_err());
        Ok(())
    }
    #[cfg(feature = "ggml")]
    #[test]
    fn family_geometry_validates_selection_before_loading_weights() -> Result<()> {
        for text in [
            include_str!("../../tests/fixtures/smollm3/config.json"),
            include_str!("../../tests/fixtures/qwen3_5/config.json"),
            include_str!("../../tests/fixtures/gemma4/config.json"),
        ] {
            let config = TransformerConfig::from_json(serde_json::from_str(text)?)?;
            let policy = config.projection_encoding(&EncodingOptions::default())?;
            assert!(policy.layer_count > 0);
            for layers in [vec![], vec![0, 0], vec![policy.layer_count]] {
                assert!(
                    config
                        .projection_encoding(&EncodingOptions {
                            format: EncodingFormat::Q4_K,
                            preset: EncodingPreset::Balanced,
                            layers: Some(layers.into_boxed_slice()),
                            tier_formats: None
                        })
                        .is_err()
                );
            }
            assert!(
                config
                    .projection_encoding(&EncodingOptions {
                        format: EncodingFormat::Q8_0,
                        preset: EncodingPreset::Balanced,
                        layers: None,
                        tier_formats: None
                    })
                    .is_err()
            );
        }
        Ok(())
    }
}
