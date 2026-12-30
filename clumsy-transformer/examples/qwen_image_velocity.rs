//! Predict one velocity grid from saved BF16 latent/text tensors.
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
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_transformer::{
    PretrainedOptions,
    qwen::image2_1::dit::{
        LoraAdapter,
        Transformer,
    },
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (4..=7).contains(&args.len()),
        "usage: qwen_image_velocity <transformer-directory> <inputs.safetensors> <case> <timestep> [adapter [revision [strength]]]"
    );
    let timestep = args[3].parse().context("invalid normalized timestep")?;
    let device = Device::from_env()?;
    let mut inputs = SourceArchive::open(&args[1]).await?;
    let latents = inputs.load_tensor(&format!("{}.latents", args[2]), &device).await?;
    let text = inputs
        .load_tensor(&format!("{}.conditioning", args[2]), &device)
        .await?;
    let transformer = if let Some(id) = args.get(4) {
        let mut options = PretrainedOptions::default();
        if let Some(revision) = args.get(5) {
            options.revision = Some(revision.as_str().into());
        }
        let strength = args.get(6).map(|arg| arg.parse()).transpose()?.unwrap_or(1.);
        let adapter = LoraAdapter::resolve(id, options).await?.with_strength(strength)?;
        eprintln!("adapter: {:?} strength={strength}", adapter.source());
        Transformer::load_with_adapter(&args[0], device, Default::default(), &adapter).await?
    } else {
        Transformer::load(&args[0], device).await?
    };
    let velocity = transformer.velocity(&latents, &text, &[], timestep).await?;
    let weight_bytes = transformer.placement().stats()?.resident_weight_bytes;
    drop(transformer);
    let host = velocity.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    let values = host.as_slice::<f32>()?;
    ensure!(values.iter().all(|v| v.is_finite()), "nonfinite velocity");
    use sha2::{
        Digest,
        Sha256,
    };
    let digest = Sha256::digest(to_le_bytes(&host).await?);
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "component":"qwen_image_2_1_velocity", "shape":velocity.shape(),
            "dtype":format!("{:?}",velocity.dtype()), "timestep":timestep,
            "weight_bytes":weight_bytes, "first_values":&values[..values.len().min(8)],
            "velocity_f32_sha256":digest.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
        }))?
    );
    Ok(())
}
