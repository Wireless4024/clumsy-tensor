//! Shared validation and dense weight ownership for resident vision encoders.
use crate::image::{
    ImagePlan,
    geometry,
};
use crate::rotary::{
    Rope,
    RopeClass,
    RopeType,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Linear,
    Result,
    SourceArchive,
    Tensor,
    VarBuilder,
    Weight,
};
use clumsy_tensor::operation::shape;

pub(crate) async fn linear(input: usize, output: usize, bias: bool, variables: VarBuilder) -> Result<Linear> {
    let layer = clumsy_nn::linear_b(input, output, bias, variables).await?;
    ensure!(
        !layer.uses_encoded_weight() && layer.bias().is_none_or(|b| b.quantization().is_none()),
        "vision projections require dense weights"
    );
    Ok(layer)
}
pub(crate) async fn weight(shape: &[usize], name: &str, variables: &VarBuilder) -> Result<Weight> {
    let weight = variables.get_weight(shape, name).await?;
    ensure!(
        weight.quantization().is_none(),
        "vision weight {name} must remain dense"
    );
    Ok(weight)
}
pub(crate) fn stored_state(source: &SourceArchive<'_>) -> Result<Option<clumsy_nn::PlacementInventory>> {
    (source.index_metadata().contains_key(clumsy_nn::STATE_METADATA_KEY)
        || source
            .shards()
            .iter()
            .any(|shard| shard.metadata.contains_key(clumsy_nn::STATE_METADATA_KEY)))
    .then(|| source.inspect_state())
    .transpose()
}
/// Check the actual paired source, not just the model config: a pre-adapted
/// HF archive, like a packed native checkpoint, has no dense training master.
pub(crate) fn require_dense_training_source(
    source: &SourceArchive<'_>,
    state: Option<&clumsy_nn::PlacementInventory>,
) -> Result<()> {
    let encoded = match state {
        Some(state) => state
            .state
            .iter()
            .find(|info| info.encoding.is_some())
            .map(|info| &info.name),
        None => source
            .tensors()
            .keys()
            .find(|name| source.hf_fp8_encoding(name).is_some()),
    };
    if let Some(name) = encoded {
        anyhow::bail!("paired training requires dense weights; {name} is encoded");
    }
    Ok(())
}
pub(crate) fn constant_dtype(source: &SourceArchive<'_>, name: &str) -> Result<DType> {
    let dtype = if let Some(state) = stored_state(source)? {
        state.state_info(name)?.dtype
    } else {
        source.tensor(name)?.tensor_dtype()?
    };
    ensure!(
        matches!(dtype, DType::BF16 | DType::F32),
        "vision constant {name} requires BF16 or F32 storage"
    );
    Ok(dtype)
}
pub(crate) async fn constant(shape: &[usize], name: &str, dtype: DType, variables: &VarBuilder) -> Result<Weight> {
    let weight = variables.with_dtype(dtype).get_constant_weight(shape, name).await?;
    ensure!(
        weight.quantization().is_none(),
        "vision constant {name} must remain dense"
    );
    Ok(weight)
}
pub(crate) fn tensor(value: &Tensor, dtype: DType, shape: &[usize], device: &Device) -> Result<()> {
    dense_tensor(value, dtype, shape, device)?;
    ensure!(
        !value.requires_grad(),
        "processor inputs must be untracked; training differentiates the vision weights"
    );
    Ok(())
}
/// Validate a dense tensor without changing its differentiation history.
pub(crate) fn dense_tensor(value: &Tensor, dtype: DType, shape: &[usize], device: &Device) -> Result<()> {
    ensure!(
        value.quantization().is_none() && value.dtype() == dtype && value.layout().dims().eq(shape.iter().copied()),
        "vision input shape or representation mismatch"
    );
    ensure!(
        value.device().same_device(&device.as_ref()),
        "vision inputs must be on the encoder's device"
    );
    Ok(())
}
pub(crate) fn check_patch_geometry(plan: &ImagePlan, patch: usize, merge: usize) -> Result<()> {
    for g in &plan.images {
        ensure!(
            *g == geometry(g.source_size, g.resized_size, patch, merge)?,
            "image geometry does not match vision patch/merge dimensions"
        );
    }
    Ok(())
}

/// BF16 operands with the ordinary vendor reduction policy and final bias epilogue.
/// Keep the biased Linear boundary distinct from ordinary matmul plus BF16 add.
pub(crate) async fn affine(layer: &Linear, input: &Tensor) -> Result<Tensor> {
    let weight = layer.weight().acquire().await?;
    let bias = layer
        .bias()
        .context("affine projection requires bias")?
        .acquire()
        .await?;
    let output = input.matmul(&weight.permute(&[1, 0])?, Some(&bias)).await;
    bias.finish().await?;
    weight.finish().await?;
    layer.apply_adapter(input, output?).await
}

/// Unrepeated F32 axial angles, shape `[patch_rows, 2, inverse.len()]`.
/// Families own the axis order, repetition, rotation pairing and BF16 boundaries.
pub(crate) async fn angles(positions: &[[f32; 2]], inverse: &[f32], device: &Device) -> Result<Tensor> {
    let positions = Tensor::from_slice_on(positions.as_flattened(), &[positions.len(), 2, 1], device).await?;
    positions
        .mul(&Tensor::from_slice_on(inverse, &[1, 1, inverse.len()], device).await?)
        .await
}
pub(crate) async fn rotate_half(input: &Tensor) -> Result<Tensor> {
    let half = input.layout().dims().last().context("rotary input rank")? / 2;
    shape::cat(
        &[&input.narrow(-1, half, half)?.neg().await?, &input.narrow(-1, 0, half)?],
        -1,
    )
    .await
}

pub(crate) const fn axial_class(theta: f32) -> RopeClass {
    RopeClass {
        theta: Some(theta),
        kind: RopeType::Axial,
        kinds: &[RopeType::Axial],
        partial_rotary_factor: None,
    }
}

pub(crate) fn axial_rule(rope_theta: f32) -> Rope {
    Rope {
        rope_theta,
        rope_type: RopeType::Axial,
        partial_rotary_factor: None,
        mrope_section: None,
        scaling: Default::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        gemma::gemma4,
        qwen::{
            qwen3_5,
            qwen3_vl,
        },
        rotary::Frequencies,
    };
    use serde_json::{
        Value,
        json,
    };

    #[clumsy_compute_macros::test]
    async fn vision_towers_match_axial_oracle() -> Result<()> {
        let reference: Value = serde_json::from_str(include_str!("../tests/fixtures/rope_oracle.json"))?;
        for (wrapper, family) in [
            ("gemma4", "gemma4_vision"),
            ("qwen3_5", "qwen3_5_vision"),
            ("qwen3_vl", "qwen3_vl_vision"),
        ] {
            for (name, probe) in reference["probes"][family].as_object().context("probes")? {
                let mut geometry = reference["geometry"][family].clone();
                let object = geometry.as_object_mut().context("geometry")?;
                object.extend(
                    json!({"deepstack_visual_indexes":[], "out_hidden_size":64, "num_key_value_heads":4})
                        .as_object()
                        .unwrap()
                        .clone(),
                );
                object.extend(probe["members"].as_object().context("members")?.clone());
                let json = json!({"model_type":wrapper, "image_token_id":1,
                    "text_config":{"hidden_size":64,"vocab_size":64,"num_hidden_layers":2}, "vision_config":geometry});
                let (rope, class, width) = if wrapper == "gemma4" {
                    let c = gemma4::VisionConfig::from_json(json)?;
                    (c.rope, &gemma4::vision::ROPE, c.block.head_dim)
                } else {
                    let tower = if wrapper == "qwen3_vl" {
                        qwen3_vl::vision::VisionConfig::from_json(json)?.tower
                    } else {
                        qwen3_5::VisionConfig::from_json(json)?.tower
                    };
                    (
                        tower.rope,
                        &crate::qwen::vision::ROPE,
                        tower.block.hidden_size / tower.block.num_heads,
                    )
                };
                let frequencies = Frequencies::from_config(class, &rope, width);
                if probe["build"] != "ok" {
                    assert!(frequencies.is_err(), "{family}/{name}");
                    continue;
                }
                let frequencies = frequencies?;
                let bits: Vec<u32> = serde_json::from_value(probe["inv_freq"].clone())?;
                let actual = angles(&[[1., 3.]], &frequencies.inverse, &Device::Cpu).await?;
                assert_eq!(actual.shape(), [1, 2, bits.len()]);
                let data = actual.as_slice::<f32>()?;
                for (i, &bits) in bits.iter().enumerate() {
                    let f = f32::from_bits(bits);
                    for (axis, position) in [1., 3.].into_iter().enumerate() {
                        let expected = f * position;
                        assert!(
                            (data[axis * frequencies.inverse.len() + i] - expected).abs() <= expected * 1e-5,
                            "{family}/{name}: axis {axis} pair {i}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
