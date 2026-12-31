//! Decode a supplied normalized latent grid and write all four channels to PNG.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    SourceArchive,
};
use clumsy_transformer::qwen::image2_1::vae::Decoder;

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|value| value == "prepare") {
        ensure!(
            args.len() == 3,
            "usage: qwen_image_decode prepare <original-vae-directory> <prepared.safetensors>"
        );
        let report = Decoder::prepare(&args[1], &args[2], 1024 * 1024).await?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    ensure!(
        args.len() == 4,
        "usage: qwen_image_decode <prepared.safetensors-or-bf16-directory> <inputs.safetensors> <latent-key> <output.png>; use prepare for original F32 weights"
    );
    let device = Device::from_env()?;
    let mut inputs = SourceArchive::open(&args[1]).await?;
    let latents = inputs.load_tensor(&args[2], &device).await?;
    let decoder = Decoder::load(&args[0], device).await?;
    let rgba = decoder.decode(&latents, Default::default()).await?;
    let weight_bytes = decoder.placement().stats()?.resident_weight_bytes;
    drop(decoder);
    let shape = rgba.shape();
    let (height, width) = (shape[1], shape[2]);
    let host = rgba
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?;
    let values = host.as_slice::<f32>()?;
    let bytes = clumsy_transformer::qwen::image2_1::vae::rgba8_from_planar(&values)?;
    image::RgbaImage::from_raw(u32::try_from(width)?, u32::try_from(height)?, bytes)
        .context("invalid RGBA output geometry")?
        .save_with_format(&args[3], image::ImageFormat::Png)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "component":"qwen_image_2_1_vae", "shape":shape, "dtype":format!("{:?}",rgba.dtype()),
            "weight_bytes":weight_bytes, "output":args[3], "channels":"RGBA"
        }))?
    );
    Ok(())
}
