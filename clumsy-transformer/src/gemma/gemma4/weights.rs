//! Inspect the stored dtypes, embedding encodings and rotary geometry used by Gemma.
use super::Config;
use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    SourceArchive,
    VarBuilder,
    Weight,
};
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Import {
    dtypes: BTreeMap<String, DType>,
    pub packed_tokens: bool,
    pub packed_ple: bool,
    pub factor_count: Option<usize>,
}
impl Import {
    pub fn from_gguf_layout(c: &Config, source: &SourceArchive<'_>, prefix: &str) -> Result<Self> {
        let mut import = Self::default();
        let state = source.inspect_state()?;
        // GGUF supplies its bindings in the container; native full exports
        // carry those same logical names as state aliases.
        let info = |name: &str| {
            state.state_info(if source.is_gguf() {
                source.weight_name(name)?
            } else {
                name
            })
        };
        let mut record_dtype = |name: String| -> Result<()> {
            let dtype = info(&name)?.dtype;
            import.dtypes.insert(name, dtype);
            Ok(())
        };
        for role in ["norm", "per_layer_model_projection", "per_layer_projection_norm"] {
            record_dtype(format!("{prefix}.{role}.weight"))?;
        }
        for i in 0..c.attention.num_hidden_layers {
            for role in [
                "input_layernorm",
                "post_attention_layernorm",
                "self_attn.q_norm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
                "per_layer_input_gate",
                "per_layer_projection",
                "post_per_layer_input_norm",
            ] {
                record_dtype(format!("{prefix}.layers.{i}.{role}.weight"))?;
            }
            if i < c.attention.shared_start() {
                record_dtype(format!("{prefix}.layers.{i}.self_attn.k_norm.weight"))?;
            }
            record_dtype(format!("{prefix}.layers.{i}.layer_scalar"))?;
        }
        import.packed_tokens = info(&format!("{prefix}.embed_tokens.weight"))?.encoding.is_some();
        import.packed_ple = info(&format!("{prefix}.embed_tokens_per_layer.weight"))?
            .encoding
            .is_some();
        // The converter represents proportional global RoPE with one divisor per
        // frequency. Sliding layers have their own base and never use this table.
        if c.attention
            .layer_types
            .iter()
            .any(|kind| kind.as_ref() == "full_attention")
        {
            ensure!(
                c.rope["full_attention"].rope_type != crate::rotary::RopeType::Yarn,
                "Gemma global YaRN cannot be combined with a GGUF frequency table"
            );
            let info = state.state_info("rope_freqs.weight")?;
            ensure!(
                info.dtype == DType::F32
                    && info.encoding.is_none()
                    && c.attention
                        .layer_types
                        .iter()
                        .enumerate()
                        .filter(|(_, kind)| kind.as_ref() == "full_attention")
                        .all(|(i, _)| info.shape == [c.attention.head_size(i) / 2]),
                "invalid Gemma global RoPE frequency table"
            );
            import.factor_count = Some(info.shape[0]);
        }
        Ok(import)
    }
    pub fn parameter(&self, v: VarBuilder, name: &str) -> VarBuilder {
        if self.dtypes.is_empty() {
            return v;
        }
        let dtype = self.dtypes[&format!("{}.{name}", v.prefix())];
        v.with_dtype(dtype)
    }
    pub fn weight(&self, v: VarBuilder) -> VarBuilder {
        self.parameter(v, "weight")
    }
    pub async fn layer_scalar(&self, v: VarBuilder) -> Result<Weight> {
        // GGUF declares its bound weights as parameters even for inference-only
        // scales. The dense HF scale is a buffer, not an optimizer parameter.
        if let Some(&dtype) = self.dtypes.get(&format!("{}.layer_scalar", v.prefix())) {
            v.with_dtype(dtype).get_weight(&[1], "layer_scalar").await
        } else {
            v.get_constant_weight(&[1], "layer_scalar").await
        }
    }
}

/// Host rotary construction uses this small constant after placement admission,
/// never by reading payload bytes during the header-only declaration pass.
pub(super) async fn read_factors(weight: Option<Weight>) -> Result<Option<Vec<f32>>> {
    let Some(weight) = weight else { return Ok(None) };
    let lease = weight.acquire().await?;
    let host = lease.to_device(&Device::Cpu).await;
    lease.finish().await?;
    let host = host?;
    let values = host.as_slice::<f32>()?;
    ensure!(
        values.iter().all(|&x| x.is_finite() && x > 0.),
        "invalid Gemma global RoPE divisor"
    );
    Ok(Some(values.to_vec()))
}

#[cfg(all(test, feature = "ggml"))]
mod tests {
    use super::*;
    use clumsy_nn::{
        GgufArchive,
        Placement,
        PlacementOwner,
    };

    fn gguf_source() -> Result<SourceArchive<'static>> {
        let physical = "blk.0.layer_output_scale.weight";
        // One dense F32 tensor in a v3 GGUF, with its first payload at offset zero.
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        let key = "general.architecture";
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key.bytes());
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(6u64.to_le_bytes());
        bytes.extend(b"gemma4");
        bytes.extend((physical.len() as u64).to_le_bytes());
        bytes.extend(physical.bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(0.875f32.to_le_bytes());
        Ok(GgufArchive::from_bytes(&bytes)?
            .into_inference_weight_source()?
            .into_owned())
    }

    #[test]
    fn assistant_rejects_gguf_before_reading_donor_geometry() -> Result<()> {
        use super::super::assistant;
        let target = Config::from_json(serde_json::from_str(include_str!(
            "../../../tests/fixtures/gemma4/config.json"
        ))?)?;
        let mut source = gguf_source()?;
        let invalid = serde_json::Value::Null;
        let err = assistant::adopt(&target, &mut source, gguf_source()?, invalid.clone()).unwrap_err();
        assert!(err.to_string().contains("safetensors"), "{err:#}");
        source.set_index_metadata("gemma4_assistant.config", invalid);
        let err = assistant::Config::attached(&source, &target, &Default::default(), crate::decoder::KvFormat::Bf16)
            .err()
            .expect("must reject a GGUF with an attached assistant");
        assert!(err.to_string().contains("safetensors"), "{err:#}");
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn gguf_layer_scalar_retains_archive_role_and_dtype() -> Result<()> {
        let local = "model.layers.0.layer_scalar";
        let source = gguf_source()?;
        let placement = Placement::from_archive(source, vec![PlacementOwner::new("model", Device::Cpu, u64::MAX)])?;
        let import = Import {
            dtypes: [(local.into(), DType::F32)].into(),
            ..Default::default()
        };
        let builder = placement.builder(DType::BF16)?.pp("model.layers.0");
        let scalar = builder
            .with_group("decoder_layer", async |v| import.layer_scalar(v).await)
            .await?;
        placement.resolve(None)?;
        placement.materialize_resident().await?;
        let lease = scalar.acquire().await?;
        assert_eq!(lease.as_slice::<f32>()?, &[0.875]);
        lease.finish().await
    }
}
