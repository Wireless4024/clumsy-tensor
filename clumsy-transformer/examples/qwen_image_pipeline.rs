//! Run serial conditioning, cached denoising and decoding from supplied latents.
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
use clumsy_transformer::qwen::{
    image2_1::pipeline::{
        Event,
        GenerateOptions,
        Pipeline,
        Sources,
    },
    qwen3_vl::LoadOptions,
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (10..=11).contains(&args.len()),
        "usage: qwen_image_pipeline <processor> <text-encoder> <transformer> <prepared-vae-or-bf16-directory> <scheduler> <inputs.safetensors> <latent-key> <prompt> <prefix-cache-bytes> <output.png> [steps=40]"
    );
    let sources = Sources::open(&args[0], &args[1], &args[2], &args[3], &args[4]).await?;
    let device = Device::from_env()?;
    let latents = SourceArchive::open(&args[5])
        .await?
        .load_tensor(&args[6], &device)
        .await?;
    let mut options = GenerateOptions::new(args[8].parse().context("invalid prefix cache byte limit")?);
    if let Some(steps) = args.get(10) {
        options.steps = steps.parse().context("invalid step count")?;
    }
    let mut pipeline = Pipeline::new(sources, device, LoadOptions::default())?;
    let rgba = pipeline
        .generate_observed(&args[7], latents, options, |event| {
            match event {
                Event::Loaded {
                    phase, weight_bytes, ..
                } => eprintln!("{phase:?}: loaded {weight_bytes} weight bytes"),
                Event::Released { phase, .. } => eprintln!("{phase:?}: released"),
                Event::Step { completed, total, .. } => eprintln!("denoising: {completed}/{total}"),
                Event::Admitted { .. } => {}
            }
            Ok(())
        })
        .await?;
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
        .context("invalid RGBA geometry")?
        .save_with_format(&args[9], image::ImageFormat::Png)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "component":"qwen_image_2_1_pipeline", "shape":shape, "dtype":format!("{:?}",rgba.dtype()),
            "steps":options.steps, "output":args[9], "channels":"RGBA",
        }))?
    );
    Ok(())
}
