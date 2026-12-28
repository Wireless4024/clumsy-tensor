use clumsy_nn::builtin;
use clumsy_nn::*;
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use serde_json::Value;

async fn model(store: VarStore) -> Result<Model> {
    Model::build(
        ModelSpec::new(builtin::Identity.spec()?, DType::F32),
        store,
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await
}
fn rewrite(bytes: &[u8], change: impl FnOnce(&mut Value)) -> Result<Vec<u8>> {
    let (_, metadata) = safetensors::SafeTensors::read_metadata(bytes)?;
    let mut manifest: Value = serde_json::from_str(&metadata.metadata().as_ref().unwrap()[MODEL_METADATA_KEY])?;
    change(&mut manifest);
    let tensors = safetensors::SafeTensors::deserialize(bytes)?;
    let metadata = [(MODEL_METADATA_KEY.to_string(), serde_json::to_string(&manifest)?)]
        .into_iter()
        .collect();
    Ok(safetensors::serialize(tensors.iter(), Some(metadata))?)
}
#[clumsy_compute_macros::test]
async fn all_supported_file_formats_preserve_bits_shapes_and_scalar_attributes() -> Result<()> {
    let store = VarStore::new();
    let mut expected = Vec::new();
    for (index, dtype) in clumsy_compute::DType::ALL.into_iter().enumerate() {
        if matches!(
            dtype,
            DType::F4E2M1FN
                | DType::FloatExpansion32 { .. }
                | DType::FloatExpansion64 { .. }
                | DType::BigInteger { .. }
                | DType::UBigInteger { .. }
                | DType::BigDecimal { .. }
        ) {
            continue;
        }
        let bytes: Vec<_> = (0..dtype.size_in_bytes() * 6)
            .map(|i| [0, 0x80, 0xff, 0x7f, 0x55, 0xaa][i % 6])
            .collect();
        let name = format!("v{index}");
        store.insert_constant(&name, from_le_bytes(&bytes, dtype, &[2, 3], &Device::Cpu).await?)?;
        expected.push((name, dtype, bytes));
    }
    store.insert_constant("empty", Tensor::from_slice(&[] as &[f64], &[0, 2])?)?;
    store.insert_constant(
        "scalar",
        Tensor::from_slice(&[f64::from_bits(0x7ff8_0000_0000_0042)], &[])?,
    )?;
    let loaded = Model::from_safetensors(
        &model(store).await?.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Inference,
        &ModuleRegistry::with_builtins()?,
    )
    .await?;
    for (name, dtype, bytes) in expected {
        let tensor = loaded.store().get(&name)?;
        assert_eq!(tensor.dtype(), dtype);
        assert_eq!(to_le_bytes(&tensor).await?, bytes);
    }
    assert_eq!(
        loaded.store().get("scalar")?.as_slice::<f64>()?[0].to_bits(),
        0x7ff8_0000_0000_0042
    );
    assert_eq!(loaded.store().get("empty")?.numel(), 0);
    for literal in [
        Literal::f32(-0.),
        Literal::f64(-0.),
        Literal::f64(f64::from_bits(0x7ff8_0000_0000_0042)),
        Literal::new(DType::U64, u64::MAX)?,
    ] {
        let text = serde_json::to_string(&literal)?;
        assert!(text.contains("\"bits\":\""));
        assert_eq!(serde_json::from_str::<Literal>(&text)?, literal);
    }
    let spec = builtin::upowi(u32::MAX)?;
    assert_eq!(spec.config["exponent"].as_u64(), Some(u32::MAX as u64));
    Ok(())
}
#[clumsy_compute_macros::test]
async fn saving_views_exports_logical_order_not_unrelated_backing() -> Result<()> {
    let values = Tensor::from_slice(&[0u32, 1, 2, 3, 4, 5], &[2, 3])?;
    let store = VarStore::new();
    store.insert_constant("view", values.permute(&[1, 0])?)?;
    let bytes = model(store).await?.to_safetensors().await?;
    let file = safetensors::SafeTensors::deserialize(&bytes)?;
    let view = file.tensor("view")?;
    assert_eq!(view.shape(), [3, 2]);
    let expected: Vec<_> = [0u32, 3, 1, 4, 2, 5].into_iter().flat_map(u32::to_le_bytes).collect();
    assert_eq!(view.data(), expected);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn restore_preflights_constants_and_metadata_before_mutating_live_parameters() -> Result<()> {
    let store = VarStore::new();
    store.insert_parameter("a", TensorMut::full(3f32, &[], &Device::Cpu).await?)?;
    store.insert_buffer("b", TensorMut::full(9u64, &[2], &Device::Cpu).await?)?;
    store.insert_constant("z", Tensor::from_slice(&[7u8], &[])?)?;
    let model = model(store.clone()).await?;
    let bytes = model.to_safetensors().await?;
    store.put_metadata("stale", "must be removed by successful restore")?;
    let a = store.get("a")?;
    store.get_mutable("a")?.fill(5f32).await?;
    let malformed = rewrite(&bytes, |m| m["state"][1]["shape"] = serde_json::json!([99]))?;
    assert!(model.restore_safetensors(&malformed).await.is_err());
    assert_eq!(a.as_slice::<f32>()?, [5.]);
    let other = VarStore::new();
    other.insert_parameter("a", TensorMut::full(3f32, &[], &Device::Cpu).await?)?;
    other.insert_buffer("b", TensorMut::full(9u64, &[2], &Device::Cpu).await?)?;
    other.insert_constant("z", Tensor::from_slice(&[8u8], &[])?)?;
    let conflicting = Model::build(
        model.spec().clone(),
        other,
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert!(
        model
            .restore_safetensors(&conflicting.to_safetensors().await?)
            .await
            .is_err()
    );
    assert_eq!(a.as_slice::<f32>()?, [5.]);
    model.restore_safetensors(&bytes).await?;
    assert_eq!(a.as_slice::<f32>()?, [3.]);
    assert!(store.metadata().is_empty());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn restore_requires_the_saved_linear_policy_to_match_the_live_declaration() -> Result<()> {
    let store = VarStore::new();
    let registry = ModuleRegistry::with_builtins()?;
    let spec = ModelSpec::new(
        ModuleSpec::typed::<Linear>(LinearConfig {
            in_features: 2,
            out_features: 1,
            bias: true,
            activation: Default::default(),
        })?
        .scoped("linear"),
        DType::F32,
    );
    let model = Model::build(spec, store.clone(), Device::Cpu, &registry, clumsy_nn::Rng::new(0)).await?;
    store.get_mutable("linear.bias")?.fill(3f32).await?;
    let bytes = model.to_safetensors().await?;
    let legacy = rewrite(&bytes, |manifest| {
        for info in manifest["state"].as_array_mut().unwrap() {
            info.as_object_mut().unwrap().remove("policy");
        }
    })?;
    let loaded = Model::from_safetensors(&legacy, Device::Cpu, LoadMode::Inference, &registry).await?;
    let bias = loaded.store().get("linear.bias")?;
    assert_eq!(
        loaded.store().named_parameter("linear.bias")?.policy().decay,
        ParameterDecay::Disabled
    );
    loaded.store().get_mutable("linear.bias")?.fill(9f32).await?;
    assert!(loaded.restore_safetensors(&legacy).await.is_err());
    assert_eq!(bias.as_slice::<f32>()?, [9.]);
    loaded.restore_safetensors(&bytes).await?;
    assert_eq!(bias.as_slice::<f32>()?, [3.]);
    assert!(bias.shares_storage(&loaded.store().get("linear.bias")?));
    let conflicting = rewrite(&bytes, |manifest| {
        for info in manifest["state"].as_array_mut().unwrap() {
            if info["name"] == "linear.bias" {
                info["policy"] = serde_json::to_value(ParameterPolicy::default()).unwrap();
            }
        }
    })?;
    loaded.store().get_mutable("linear.bias")?.fill(7f32).await?;
    assert!(loaded.restore_safetensors(&conflicting).await.is_err());
    assert_eq!(bias.as_slice::<f32>()?, [7.]);
    assert_eq!(
        loaded.store().named_parameter("linear.bias")?.policy().decay,
        ParameterDecay::Disabled
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn malformed_files_and_unsupported_packing_fail_without_fallback() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let store = VarStore::new();
    store.insert_parameter("weight", TensorMut::full(3f32, &[2], &Device::Cpu).await?)?;
    let bytes = model(store).await?.to_safetensors().await?;
    let load = async |bytes: &[u8]| {
        Model::from_safetensors(bytes, Device::Cpu, LoadMode::Inference, &registry)
            .await
            .is_err()
    };
    for length in [0, 1, 7, 8, bytes.len() - 1] {
        assert!(load(&bytes[..length]).await);
    }
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(load(&extra).await);
    assert!(load(&rewrite(&bytes, |m| m["state"][0]["dtype"] = Value::String("u32".into()))?).await);
    assert!(load(&rewrite(&bytes, |m| m["aliases"] = serde_json::json!({"x":"missing"}))?).await);
    assert!(
        load(&rewrite(&bytes, |m| m["model"]["root"]["kind"] =
            Value::String("unknown.code".into()))?)
        .await
    );
    assert!(load(&rewrite(&bytes, |m| m["state"] = serde_json::json!([]))?).await);
    let f4 = VarStore::new();
    f4.insert_constant(
        "f4",
        from_le_bytes(&[1, 2, 3], DType::F4E2M1FN, &[3], &Device::Cpu).await?,
    )?;
    assert!(model(f4).await?.to_safetensors().await.is_err());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn exact_scalar_bits_are_validated_before_constructing_bound_operations() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let variables = VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu);
    assert!(
        builtin::uadd(Literal {
            dtype: DType::F32,
            bits: u64::MAX
        })
        .is_err()
    );
    let mut invalid = builtin::uadd(0.5f32)?;
    invalid.config["value"]["bits"] = serde_json::json!("ffffffffffffffff");
    assert!(registry.load(&invalid, variables.clone()).await.is_err());
    for value in [
        Literal::from(3u32),
        Literal::from(clumsy_compute::F16::from_f32(0.5)),
        Literal::from(clumsy_compute::BF16::from_f32(0.5)),
    ] {
        assert!(builtin::upowf(value).is_err());
        let mut invalid = builtin::upowf(0.5f32)?;
        invalid.config = serde_json::to_value(builtin::ScalarConfig { value })?;
        assert!(registry.load(&invalid, variables.clone()).await.is_err());
    }
    let mut invalid = builtin::upowi(1)?;
    invalid.config["exponent"] = serde_json::json!(-1);
    assert!(registry.load(&invalid, variables).await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn file_save_load_and_restore_use_the_same_single_file_format() -> Result<()> {
    let store = VarStore::new();
    store.insert_parameter("weight", TensorMut::full(3f32, &[2], &Device::Cpu).await?)?;
    let model = model(store.clone()).await?;
    let path = std::env::temp_dir().join(format!(
        "clumsy-model-test-{}-{}.safetensors",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _remove = Remove(path.clone());
    model.save(&path).await?;
    let loaded = Model::load(
        &path,
        Device::Cpu,
        LoadMode::Inference,
        &ModuleRegistry::with_builtins()?,
    )
    .await?;
    assert_eq!(loaded.spec(), model.spec());
    assert_eq!(loaded.store().get("weight")?.as_slice::<f32>()?, [3.; 2]);
    store.get_mutable("weight")?.fill(9f32).await?;
    model.restore(&path).await?;
    assert_eq!(store.get("weight")?.as_slice::<f32>()?, [3.; 2]);
    Ok(())
}
