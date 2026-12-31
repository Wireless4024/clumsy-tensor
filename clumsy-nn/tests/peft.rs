//! Exchange trained factors using only the public NN and local PEFT interfaces.
use clumsy_nn::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;

#[clumsy_compute_macros::test]
async fn trained_linear_round_trips_through_peft() -> Result<()> {
    let base = VarStore::new();
    base.insert_parameter(
        "readout.weight",
        TensorMut::copy(&Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[2, 3])?).await?,
    )?;
    let bytes = base.to_safetensors().await?;
    let construct = async |config: &LoraConfig| -> Result<(Placement, Linear)> {
        let placement = Placement::from_archive(
            SourceArchive::from_bytes(&bytes)?.into_owned(),
            vec![PlacementOwner::new("cpu", Device::Cpu, 1 << 20)],
        )?;
        placement.configure_lora(config)?;
        let layer = linear_b(3, 2, false, placement.builder(DType::F32)?.pp("readout")).await?;
        Ok((placement, layer))
    };
    let config = LoraConfig {
        targets: Box::new(["readout".into()]),
        rank: 2,
        alpha: 6.,
    };
    let (p, layer) = construct(&config).await?;
    p.resolve(None)?;
    let train = p.materialize_training().await?;
    let input = Tensor::from_slice(&[1f32, -2., 3.], &[1, 3])?;
    let initial = layer.forward_single(&input).await?;
    let grad = backward(&initial.sum(.., false).await?, None, BackwardMode::Detached).await?;
    let mut optimizer = AdamW::new(
        train.parameters(),
        AdamWConfig {
            learning_rate: 0.1,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu),
    )
    .await?;
    assert_eq!(optimizer.step(&grad).await?, 2);
    let expected = to_le_bytes(&layer.forward_single(&input).await?).await?;
    assert_ne!(to_le_bytes(&initial).await?, expected);
    let factors = LoraFactors::from_parameters(&config, &train.parameters()).await?;
    let external = std::env::var_os("CLUMSY_PEFT_REFERENCE_EXPORT");
    let dir = external.as_ref().map(std::path::PathBuf::from).unwrap_or_else(|| {
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("linear-peft-{}", std::process::id()))
    });
    peft::save(&dir, &config, &factors, None, None).await?;
    let metadata: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("adapter_config.json"))?)?;
    assert_eq!(metadata["target_modules"], "(?:readout)");
    assert!(peft::save(&dir, &config, &factors, None, None).await.is_err());
    let file = peft::AdapterFile::open(&dir).await?;
    file.validate_linear_shapes(|_| Ok((3, 2)))?;
    assert!(file.validate_linear_shapes(|_| Ok((3, 4))).is_err());
    let (saved, weights) = file.read().await?;
    assert_eq!(saved, config);
    let (frozen, layer) = construct(&saved).await?;
    frozen.set_lora_factors(weights)?;
    frozen.resolve(None)?;
    frozen.materialize_frozen_lora().await?;
    assert_eq!(to_le_bytes(&layer.forward_single(&input).await?).await?, expected);
    if external.is_none() {
        std::fs::remove_dir_all(dir)?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn component_export_refuses_unrepresentable_b() -> Result<()> {
    let path =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("overflow-{}.safetensors", std::process::id()));
    let mut factors = LoraFactors::new();
    let config = LoraConfig {
        targets: Box::new(["readout".into()]),
        rank: 1,
        alpha: 2.,
    };
    // The unmerged residual on input 1 is 8; folding scale 2 into B alone overflows.
    factors
        .insert(
            "readout",
            &Tensor::from_slice(&[2.0f32.powi(-125)], &[1, 1])?,
            &Tensor::from_slice(&[2.0f32.powi(127)], &[1, 1])?,
        )
        .await?;
    let error = peft::save_component(&path, "transformer", &config, &factors)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("into B for readout"), "{error}");
    assert!(!path.exists());
    Ok(())
}
