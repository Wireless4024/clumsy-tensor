//! Encoded state uses the Tensor format catalog and preserves physical bytes.
use clumsy_nn::{
    DType,
    Device,
    LoadMode,
    Tensor,
    VarStore,
};

async fn roundtrip(q: Tensor) {
    let format = q.quantization().unwrap();
    let bytes = q.encoded_bytes().await.unwrap();
    let store = VarStore::new();
    store.insert_quantized_parameter("decoder.weight", q).unwrap();
    assert!(store.parameters().is_empty());
    let snapshot = store.to_safetensors().await.unwrap();
    let manifest = safetensors::SafeTensors::deserialize(&snapshot).unwrap();
    let physical = manifest.tensor("decoder.weight").unwrap();
    assert_eq!(physical.dtype(), safetensors::Dtype::U8);
    assert_eq!(physical.shape(), [bytes.len()]);
    assert_eq!(physical.data(), bytes);
    let restored = VarStore::from_safetensors(&snapshot, Device::Cpu, LoadMode::Inference)
        .await
        .unwrap();
    let imported = restored.get("decoder.weight").unwrap();
    assert_eq!(imported.quantization(), Some(format));
    assert_eq!(imported.quantized_type().unwrap().dequant_dtype, DType::F32);
    assert_eq!(imported.encoded_bytes().await.unwrap(), bytes);
    assert_eq!(
        imported.dequantize::<f32>().await.unwrap().as_slice::<f32>().unwrap(),
        store
            .get("decoder.weight")
            .unwrap()
            .dequantize::<f32>()
            .await
            .unwrap()
            .as_slice::<f32>()
            .unwrap()
    );
    assert!(
        VarStore::from_safetensors(&snapshot, Device::Cpu, LoadMode::Training)
            .await
            .is_err()
    );
}
#[clumsy_compute_macros::test]
async fn unknown_cq_encoding_rejects_the_checkpoint_manifest() -> clumsy_nn::Result<()> {
    let store = VarStore::new();
    store.insert_quantized_parameter(
        "weight",
        Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE], &[1])?
            .with_fp8_scale(1.)
            .await?,
    )?;
    let snapshot = store.to_safetensors().await?;
    let (_, header) = safetensors::SafeTensors::read_metadata(&snapshot)?;
    let mut metadata = header.metadata().clone().unwrap();
    let schema = metadata.get_mut(clumsy_nn::STATE_METADATA_KEY).unwrap();
    let mut manifest: serde_json::Value = serde_json::from_str(schema)?;
    manifest["state"][0]["encoding"] = "cq.q8s8.g8.v2".into();
    *schema = serde_json::to_string(&manifest)?;
    let tensors = safetensors::SafeTensors::deserialize(&snapshot)?;
    let retired = safetensors::serialize(tensors.tensors(), Some(metadata))?;
    let err = VarStore::from_safetensors(&retired, Device::Cpu, LoadMode::Inference)
        .await
        .expect_err("an unknown encoding must not fall back to dense storage");
    assert!(format!("{err:#}").contains("cq.q8s8.g8.v2"), "{err:#}");
    Ok(())
}
#[clumsy_compute_macros::test]
async fn scaled_fp8_state_roundtrip() {
    let e4 = Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 15], &[3, 5]).unwrap();
    let e5 = Tensor::from_slice(&[clumsy_tensor::F8E5M2::ONE; 15], &[3, 5]).unwrap();
    roundtrip(e4.with_fp8_scale(0.7).await.unwrap()).await;
    roundtrip(e5.with_fp8_scale(1.).await.unwrap()).await;
}
