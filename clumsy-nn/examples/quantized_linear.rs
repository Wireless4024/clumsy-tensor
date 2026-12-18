//! Run on CPU by default, or use CLUMSY_DEVICE='cuda(0)' / 'hip(0)' with that feature.
use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_nn::{
    DType,
    Device,
    Fp8Scale,
    LoadMode,
    Module,
    Tensor,
    VarBuilder,
    VarStore,
    linear_b,
};
#[clumsy_tensor::main]
async fn main() -> clumsy_nn::Result<()> {
    let device = Device::from_env()?;
    let encoded = clumsy_tensor::quantized::encoded_bytes(
        &clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
            &Tensor::from_slice(&[1f32; 3 * 64], &[3, 64])?,
            Fp8Scale::Value(1.),
        )
        .await?,
    )
    .await?;
    let weight = clumsy_tensor::quantized::from_encoded::<ScaledF8E4M3FN>(&encoded, &device)
        .await?
        .reshape(&[3, 64])?;
    let store = VarStore::new();
    store.insert_quantized_parameter("projection.weight", weight)?;
    let layer = linear_b(
        64,
        3,
        false,
        VarBuilder::from_store(store.clone(), DType::F32, device.clone()).pp("projection"),
    )
    .await?;
    let input = Tensor::from_slice_on(&[0.25f32; 64], &[64], &device).await?;
    println!("weight: {:?}", layer.weight().as_tensor()?);
    println!("output: {}", layer.forward_single(&input).await?);
    let bytes = store.to_safetensors().await?;
    let loaded = VarStore::from_safetensors(&bytes, device, LoadMode::Inference).await?;
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&loaded.get("projection.weight")?).await?,
        clumsy_tensor::quantized::encoded_bytes(layer.weight().as_tensor()?).await?
    );
    println!(
        "Encoded weight: {} bytes, format={:?}",
        loaded.get("projection.weight")?.storage().num_bytes(),
        loaded.get("projection.weight")?.format()
    );
    Ok(())
}
