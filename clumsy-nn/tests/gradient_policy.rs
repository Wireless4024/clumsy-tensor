use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use serde_json::Value;

fn builder(state: &VarStore) -> VarBuilder {
    VarBuilder::from_store(state.clone(), DType::F32, Device::Cpu).pp("optimizer")
}
fn rewrite(bytes: &[u8], change: impl FnOnce(&mut Value)) -> Result<Vec<u8>> {
    let (_, metadata) = safetensors::SafeTensors::read_metadata(bytes)?;
    let mut manifest: Value = serde_json::from_str(&metadata.metadata().as_ref().unwrap()[STATE_METADATA_KEY])?;
    change(&mut manifest);
    let tensors = safetensors::SafeTensors::deserialize(bytes)?;
    let metadata = [(STATE_METADATA_KEY.to_string(), serde_json::to_string(&manifest)?)]
        .into_iter()
        .collect();
    Ok(safetensors::serialize(tensors.iter(), Some(metadata))?)
}
#[clumsy_compute_macros::test]
async fn explicit_gradient_survives_inference_roundtrip_and_training_restore() -> Result<()> {
    let source = VarStore::for_training()?;
    source.insert_parameter("p", TensorMut::from_slice(&[2f32], &[1])?.with_grad_dtype(DType::BF16)?)?;
    source.alias("tied", "p")?;
    assert_eq!(source.info()[0].gradient_dtype, Some(DType::BF16));
    let bytes = source.to_safetensors().await?;
    let inference = VarStore::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference).await?;
    assert!(!inference.get("p")?.requires_grad());
    assert_eq!(inference.info(), source.info());
    assert_eq!(inference.to_safetensors().await?, bytes);
    let loaded =
        VarStore::from_safetensors(&inference.to_safetensors().await?, Device::Cpu, LoadMode::Training).await?;
    let p = loaded.get("p")?;
    let id = p.id();
    assert_eq!(p.gradient_spec().unwrap().dtype(), DType::BF16);
    assert_eq!(loaded.get("tied")?.id(), id);
    loaded.get_mutable("p")?.fill(9f32).await?;
    let conflict = rewrite(&bytes, |m| {
        m["state"][0]["gradient_dtype"] = serde_json::to_value(DType::F32).unwrap()
    })?;
    assert!(loaded.restore_safetensors(&conflict).await.is_err());
    assert_eq!(p.as_slice::<f32>()?, [9.]);
    loaded.restore_safetensors(&bytes).await?;
    assert_eq!(p.as_slice::<f32>()?, [2.]);
    assert_eq!(p.id(), id);
    let unspecified = rewrite(&bytes, |m| {
        m["state"][0].as_object_mut().unwrap().remove("gradient_dtype");
    })?;
    let defaults = VarStore::from_safetensors(&unspecified, Device::Cpu, LoadMode::Training).await?;
    assert_eq!(defaults.get("p")?.gradient_spec().unwrap().dtype(), DType::F32);
    assert_eq!(defaults.info()[0].gradient_dtype, None);
    let frozen =
        VarStore::from_safetensors(&defaults.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(frozen.info(), defaults.info());
    assert_eq!(frozen.get("p")?.as_slice::<f32>()?, [2.]);
    for dtype in [DType::U8, DType::DECIMAL128] {
        let invalid = rewrite(&bytes, |m| {
            m["state"][0]["gradient_dtype"] = serde_json::to_value(dtype).unwrap()
        })?;
        assert!(
            VarStore::from_safetensors(&invalid, Device::Cpu, LoadMode::Inference)
                .await
                .is_err()
        );
    }
    let invalid = rewrite(&bytes, |m| m["state"][0]["role"] = "buffer".into())?;
    assert!(
        VarStore::from_safetensors(&invalid, Device::Cpu, LoadMode::Inference)
            .await
            .is_err()
    );
    Ok(())
}
macro_rules! policy {
    ($name:ident,$optimizer:ident,$config:expr) => {
        #[clumsy_compute_macros::test]
        async fn $name() -> Result<()> {
            let model = VarStore::for_training()?;
            model.insert_parameter(
                "p",
                TensorMut::from_slice(&[2f32], &[1])?.with_grad_dtype(DType::BF16)?,
            )?;
            let mut bad = model.parameters();
            bad.options_for("p")?.gradient_dtype = Some(DType::F32);
            assert!(
                $optimizer::new(bad, $config, builder(&VarStore::new()))
                    .await
                    .is_err()
            );
            let state = VarStore::new();
            let mut optimizer = $optimizer::new(model.parameters(), $config, builder(&state)).await?;
            let before = model.to_safetensors().await?;
            let state_before = state.to_safetensors().await?;
            let g = Tensor::from_slice(&[3f32], &[1])?;
            assert!(optimizer.step_with(async |_| Ok(Some(g.clone()))).await.is_err());
            assert_eq!(model.to_safetensors().await?, before);
            assert_eq!(state.to_safetensors().await?, state_before);
            let g = g.to_dtype(DType::BF16).await?;
            let input = to_le_bytes(&g).await?;
            assert_eq!(optimizer.step_with(async |_| Ok(Some(g.clone()))).await?, 1);
            assert_eq!(to_le_bytes(&g).await?, input);
            let saved_model = model.to_safetensors().await?;
            let saved_state = state.to_safetensors().await?;
            optimizer.step_with(async |_| Ok(Some(g.clone()))).await?;
            let loaded = VarStore::from_safetensors(&saved_model, Device::Cpu, LoadMode::Inference).await?;
            let loaded_state = VarStore::from_safetensors(&saved_state, Device::Cpu, LoadMode::Inference).await?;
            let mut resumed = $optimizer::new(loaded.parameters(), $config, builder(&loaded_state)).await?;
            resumed.step_with(async |_| Ok(Some(g.clone()))).await?;
            assert_eq!(loaded.to_safetensors().await?, model.to_safetensors().await?);
            assert_eq!(
                loaded_state.to_safetensors().await?,
                state.to_safetensors().await?
            );
            let untracked = VarStore::new();
            untracked.insert_parameter("p", TensorMut::from_slice(&[2f32], &[1])?)?;
            let mut selected = untracked.parameters();
            selected.options_for("p")?.gradient_dtype = Some(DType::BF16);
            let mut explicit = $optimizer::new(selected, $config, builder(&VarStore::new())).await?;
            assert_eq!(explicit.step_with(async |_| Ok(Some(g.clone()))).await?, 1);
            let source = VarStore::new();
            source.insert_parameter("p", TensorMut::from_slice(&[2f32], &[1])?)?;
            let training =
                VarStore::from_safetensors(&source.to_safetensors().await?, Device::Cpu, LoadMode::Training).await?;
            assert_eq!(training.info()[0].gradient_dtype, None);
            let state = VarStore::new();
            let mut optimizer = $optimizer::new(training.parameters(), $config, builder(&state)).await?;
            let gradient = Tensor::from_slice(&[3f32], &[1])?;
            optimizer.step_with(async |_| Ok(Some(gradient.clone()))).await?;
            let loaded = VarStore::from_safetensors(
                &training.to_safetensors().await?,
                Device::Cpu,
                LoadMode::Inference,
            )
            .await?;
            let loaded_state =
                VarStore::from_safetensors(&state.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
            let mut resumed = $optimizer::new(loaded.parameters(), $config, builder(&loaded_state)).await?;
            optimizer.step_with(async |_| Ok(Some(gradient.clone()))).await?;
            resumed.step_with(async |_| Ok(Some(gradient.clone()))).await?;
            assert_eq!(loaded.to_safetensors().await?, training.to_safetensors().await?);
            assert_eq!(
                loaded_state.to_safetensors().await?,
                state.to_safetensors().await?
            );
            Ok(())
        }
    };
}
policy!(
    adamw_binds_input_precision_separately,
    AdamW,
    AdamWConfig {
        nesterov: true,
        ..Default::default()
    }
);
policy!(sgd_binds_input_precision_separately, Sgd, SgdConfig::default());
