use clumsy_tensor::{
    Device,
    F8E4M3FN,
    Result,
    Tensor,
};

/// Signed E4M3FN bytes paired with an oracle that does not call the codec.
pub async fn signed_weights(count: usize, device: &Device) -> Result<(Tensor, Vec<f32>)> {
    let levels = [
        (0x30, 0.5),
        (0xb8, -1.),
        (0x42, 2.5),
        (0xc7, -3.75),
        (0x2c, 0.375),
        (0x46, 3.5),
        (0xba, -1.25),
        (0x38, 1.),
    ];
    let scale = 1.0037;
    let (codes, values): (Vec<_>, Vec<_>) = (0..count)
        .map(|i| {
            let (code, v) = levels[(i * 5 + i / 32) % levels.len()];
            (F8E4M3FN::from_bits(code), v * scale)
        })
        .unzip();
    let weight =
        clumsy_tensor::quantized::with_fp8_scale(&Tensor::from_slice_on(&codes, &[count], device).await?, scale)
            .await?;
    Ok((weight, values))
}
