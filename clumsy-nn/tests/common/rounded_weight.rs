use clumsy_compute::encoding::{
    Fp8BlockLayout,
    Fp8Grid,
    QuantizedFormat,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    Tensor,
};

/// A 2×32 row-grouped weight: each physical 142.875 reconstructs to 143 in BF16.
pub async fn rounded_weight() -> Result<Tensor> {
    let layout = Fp8BlockLayout::new(2, 32, Fp8Grid::Row32)?;
    let mut bytes = layout.header()?.to_vec();
    bytes.extend([clumsy_tensor::F8E4M3FN::ONE.to_bits(); 64]);
    bytes.extend([142.875f32; 2].map(f32::to_le_bytes).as_flattened());
    clumsy_tensor::quantized::from_encoded_format(QuantizedFormat::BlockScaledF8E4M3FN(layout), &bytes, &Device::Cpu)
        .await?
        .reshape(&[2, 32])?
        .with_dequant_dtype(DType::BF16)
}
