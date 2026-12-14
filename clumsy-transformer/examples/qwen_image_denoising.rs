//! Run original no-CFG Image 2.1 denoising from supplied latent/text tensors.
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
use clumsy_transformer::qwen::image2_1::{
    dit::Transformer,
    scheduler::{
        Config,
        DenoisingSession,
    },
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (5..=7).contains(&args.len()),
        "usage: qwen_image_denoising <transformer-directory> <scheduler-directory> <inputs.safetensors> <latent-key> <conditioning-key> [steps=40] [prefix-cache-bytes]"
    );
    let steps = args
        .get(5)
        .map(|value| value.parse())
        .transpose()
        .context("invalid step count")?
        .unwrap_or(40);
    let max_cache_bytes = args
        .get(6)
        .map(|value| value.parse())
        .transpose()
        .context("invalid prefix cache byte limit")?;
    let config = Config::load(&args[1])?;
    let device = Device::from_env()?;
    let mut inputs = SourceArchive::open(&args[2]).await?;
    let latents = inputs.load_tensor(&args[3], &device).await?;
    let conditioning = inputs.load_tensor(&args[4], &device).await?;
    let transformer = Transformer::load(&args[0], device).await?;
    let mut session = DenoisingSession::new(&transformer, &conditioning, latents, &config, steps)?;
    if let Some(limit) = max_cache_bytes {
        session = session.with_prefix_cache(limit)?;
    }
    while !session.state().is_complete() {
        session.advance().await?;
    }
    let cache_bytes = session.prefix_cache().map_or(0, |cache| cache.retained_bytes());
    let latents = session.into_latents();
    let weight_bytes = transformer.placement().stats()?.resident_weight_bytes;
    drop(transformer);
    let host = latents
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?;
    let values = host.as_slice::<f32>()?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "component":"qwen_image_2_1_denoising", "shape":latents.shape(),
            "dtype":format!("{:?}",latents.dtype()), "steps":steps,
            "weight_bytes":weight_bytes, "prefix_cache_bytes":cache_bytes,
            "first_values":&values[..values.len().min(8)],
        }))?
    );
    Ok(())
}
